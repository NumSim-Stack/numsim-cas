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

inline void hash_combine(std::size_t &seed, rational_t const &value) {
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
  /// Cross-representation comparison promotes to the wider type, so a
  /// rational and a double are compared as doubles. Values beyond 2^53 can
  /// therefore compare equal after rounding while their exact values differ.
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

// Watches the scalar_number arithmetic of this thread while it is alive.
class exactness_scope {
public:
  exactness_scope() noexcept;
  ~exactness_scope();
  exactness_scope(exactness_scope const &) = delete;
  exactness_scope &operator=(exactness_scope const &) = delete;

  // Whether a result was a double, which may have been rounded.
  [[nodiscard]] bool lost() const noexcept;
  // Bound on how much cancelling double sums magnified a relative error;
  // infinite after an underflow.
  [[nodiscard]] double error_growth() const noexcept;

private:
  bool m_outer_lost;
  double m_outer_growth;
};

// Value-normalizing hash: numerically equal constants must hash equal
// across variant alternatives (int64 2 vs double 2.0 vs rational 2/1),
// while doubles otherwise hash by bit pattern (#361).
inline void hash_combine(std::size_t &seed, scalar_number const &value) {
  std::visit(
      [&](auto const &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, double>) {
          // guard BEFORE casting: the int64 cast is UB for NaN/inf and
          // |x| >= 2^63 (review on #361)
          if (x >= -9.2e18 && x <= 9.2e18 &&
              x == static_cast<double>(static_cast<std::int64_t>(x))) {
            hash_combine(seed, static_cast<std::int64_t>(x));
            return;
          }
        }
        hash_combine(seed, x);
      },
      value.raw());
}

} // namespace numsim::cas

#endif // SCALAR_NUMBER_H
