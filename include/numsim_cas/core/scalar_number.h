#ifndef SCALAR_NUMBER_H
#define SCALAR_NUMBER_H

#include <numsim_cas/core/hash_functions.h>

#include <complex>
#include <cstdint>
#include <iosfwd>
#include <numeric>
#include <optional>
#include <type_traits>
#include <variant>

namespace numsim::cas {

/// Exact rational number: always GCD-reduced with den > 0.
struct rational_t {
  std::int64_t num;
  std::int64_t den;
};

inline void hash_combine(hash_t &seed, rational_t const &value) {
  hash_combine(seed, value.num);
  hash_combine(seed, value.den);
}

class scalar_number {
public:
  using variant_t =
      std::variant<std::int64_t, double, std::complex<double>, rational_t>;

  scalar_number() : v_(double{0}) {}
  scalar_number(std::int64_t v) : v_(v) {}
  scalar_number(double v) : v_(v) {}
  scalar_number(std::complex<double> v) : v_(v) {}

  /// Construct a rational. Normalizes via GCD; den==1 stores as int64_t.
  scalar_number(std::int64_t num, std::int64_t den);
  scalar_number(rational_t r);

  template <class T>
  requires(std::is_integral_v<T> && !std::is_same_v<T, bool>)
  scalar_number(T v) : v_(static_cast<std::int64_t>(v)) {}

  template <class T>
  requires(std::is_floating_point_v<T>)
  scalar_number(T v) : v_(static_cast<double>(v)) {}

  variant_t const &raw() const noexcept { return v_; }

  friend scalar_number operator+(scalar_number const &a,
                                 scalar_number const &b);
  friend scalar_number operator-(scalar_number const &a,
                                 scalar_number const &b);
  friend scalar_number operator*(scalar_number const &a,
                                 scalar_number const &b);
  friend scalar_number operator/(scalar_number const &a,
                                 scalar_number const &b);
  friend scalar_number operator-(scalar_number const &a);
  friend std::ostream &operator<<(std::ostream &os, scalar_number const &a);
  friend bool operator==(scalar_number const &a, scalar_number const &b);
  friend bool operator<(scalar_number const &a, scalar_number const &b);

  /// Numeric strict-less for comparison-operator folding.
  ///
  /// Compares values numerically after cross-rank promotion, so
  /// `int(3) < double(3.0)` is `false`. `operator<` shares these semantics;
  /// this name states the intent at call sites that fold comparisons.
  ///
  /// Cross-representation comparison is exact: an integer or rational is
  /// compared with a double by value, without rounding either side, so
  /// values that share a rounded double (beyond 2^53) still compare unequal.
  /// A NaN is unordered: neither less nor equal.
  ///
  /// **Known limitations** (locked in by tests in ScalarComparisonTest.h):
  ///
  /// - **Complex pairs are ordered real-then-imag** for totality. This is
  ///   *not* a mathematically meaningful ordering — complex numbers have no
  ///   natural order. The behaviour exists so the comparison operators can
  ///   produce a deterministic answer on complex inputs (which shouldn't
  ///   normally appear in constitutive-modelling use cases). See #144.
  ///
  /// - **NaN inputs are not handled per IEEE-754**. The structural-identity
  ///   fold in `make_comparison` (scalar_std.h) treats two `scalar_constant`
  ///   nodes holding NaN as equal, since they hash identically — so
  ///   `eq(NaN, NaN)` folds to 1 instead of 0. The CAS does not validate
  ///   NaN at construction; if your inputs can be NaN, do not rely on
  ///   comparison-fold semantics. See #143.
  ///
  /// Both behaviours are documented contracts; tightening either (e.g.
  /// refusing NaN at `make_scalar_constant`, asserting on complex inputs)
  /// would be a deliberate API change.
  friend bool numeric_less(scalar_number const &a, scalar_number const &b);

  [[nodiscard]] scalar_number abs() const noexcept;

  /// Exact pow for integer exponents. Returns nullopt for non-integer
  /// exponents.
  friend std::optional<scalar_number> pow(scalar_number const &base,
                                          scalar_number const &exp);

private:
  explicit scalar_number(variant_t vv) : v_(vv) {
    if (auto *r = std::get_if<rational_t>(&v_)) {
      if (r->den == 1)
        v_ = r->num;
    }
  }

  variant_t v_;
};

/// How a number is written out. A whole double gets ".0" where the text is
/// read back, so 2.0 is told apart from the integer 2; typeset output, which
/// nobody parses, leaves the mark out.
struct number_format {
  bool mark_whole_double{true};
};

/// Writes a number in the given format. A double is written in the shortest
/// spelling that reads back to the same value, in one insertion and
/// independent of the stream's precision and locale.
std::ostream &write_number(std::ostream &os, scalar_number const &value,
                           number_format format);

/// True for an exact number (int, rational). An exact number and a double are
/// different constants even at equal value.
[[nodiscard]] inline bool is_exact(scalar_number const &value) noexcept {
  return std::holds_alternative<std::int64_t>(value.raw()) ||
         std::holds_alternative<rational_t>(value.raw());
}

// Consistent with scalar_constant ==: exact numbers hash by value, doubles by
// bit pattern with +-0 together, and an integral double apart from the integer.
inline void hash_combine(hash_t &seed, scalar_number const &value) {
  std::visit(
      [&](auto const &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, double>) {
          // guard BEFORE casting: the int64 cast is UB for NaN/inf and
          // |x| >= 2^63 (review on #361)
          if (x >= -9.2e18 && x <= 9.2e18 &&
              x == static_cast<double>(static_cast<std::int64_t>(x))) {
            // as the integer of the same value, set apart by its kind
            hash_combine(seed, static_cast<std::int64_t>(x));
            hash_combine(seed, !is_exact(value));
            return;
          }
        }
        hash_combine(seed, x);
      },
      value.raw());
}

} // namespace numsim::cas

#endif // SCALAR_NUMBER_H
