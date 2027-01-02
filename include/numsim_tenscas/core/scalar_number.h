#ifndef SCALAR_NUMBER_H
#define SCALAR_NUMBER_H

#include <numsim_tenscas/core/hash_functions.h>

#include <complex>
#include <cstdint>
#include <iosfwd>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

namespace numsim::tenscas {

/// Exact rational number: always GCD-reduced with den > 0.
struct rational_t {
  std::int64_t num;
  std::int64_t den;

  /// The nearest double, rounded once (ties to even).
  [[nodiscard]] double to_double() const;
};

inline void hash_combine(hash_t &seed, rational_t const &value) {
  hash_combine(seed, value.num);
  hash_combine(seed, value.den);
}

namespace detail {
struct big_rational;
} // namespace detail

/// An exact rational whose numerator or denominator does not fit int64. The
/// value is immutable and shared between copies; its type stays out of the
/// headers.
class big_exact {
public:
  explicit big_exact(std::shared_ptr<detail::big_rational const> value) noexcept
      : m_value(std::move(value)) {}
  // No move: a move copies the pointer, so a moved-from value keeps its
  // number and stays readable.
  big_exact(big_exact const &) = default;
  big_exact &operator=(big_exact const &) = default;
  ~big_exact() = default;

  [[nodiscard]] detail::big_rational const &value() const noexcept {
    return *m_value;
  }
  /// The nearest double, rounded once (ties to even, subnormals included);
  /// +-inf past the double range.
  [[nodiscard]] double to_double() const;
  [[nodiscard]] bool is_integer() const;
  [[nodiscard]] int sign() const;

private:
  std::shared_ptr<detail::big_rational const> m_value;
};

/// Portable: the same value hashes the same on every target.
void hash_combine(hash_t &seed, big_exact const &value);

class scalar_number;
namespace detail {
struct integer_power;
/// m as its smallest integer root, for an exact integer m > 1 of at most
/// 131072 bits; nothing for a larger m, which stays as written, and for an m
/// that is no power (exponent 1) or no integer > 1.
[[nodiscard]] std::optional<integer_power>
smallest_integer_root(scalar_number const &m);
} // namespace detail

/// A real or complex number. Exact numbers (integers and rationals) are
/// unbounded: an int64 or rational_t while they fit, a big_exact past that,
/// so every value has one representation.
class scalar_number {
public:
  using variant_t = std::variant<std::int64_t, double, std::complex<double>,
                                 rational_t, big_exact>;

  scalar_number() : v_(double{0}) {}
  scalar_number(std::int64_t v) : v_(v) {}
  // Every NaN is stored as the one quiet NaN, so it prints and hashes one way.
  scalar_number(double v)
      : v_(v != v ? std::numeric_limits<double>::quiet_NaN() : v) {}
  scalar_number(std::complex<double> v) : v_(v) {}

  /// Construct a rational. Normalizes via GCD; den==1 stores as int64_t.
  scalar_number(std::int64_t num, std::int64_t den);
  scalar_number(rational_t r);

  template <class T>
  requires(std::is_integral_v<T> && !std::is_same_v<T, bool>)
  scalar_number(T v) : v_(std::int64_t{0}) {
    if constexpr (std::is_unsigned_v<T> && sizeof(T) >= sizeof(std::int64_t)) {
      if (v > static_cast<std::uint64_t>(INT64_MAX)) {
        *this = from_unsigned(static_cast<std::uint64_t>(v));
        return;
      }
    }
    v_ = static_cast<std::int64_t>(v);
  }

  /// The exact integer written in decimal digits, with an optional leading
  /// '-'; nothing if the text is not such a number.
  static std::optional<scalar_number>
  from_decimal_integer(std::string_view digits);

  template <class T>
  requires(std::is_floating_point_v<T>)
  scalar_number(T v) : scalar_number(static_cast<double>(v)) {}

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
  /// Compares the exact values, so `int(3) < double(3.0)` is `false` and a
  /// double is never rounded onto an exact number: 1/3 and double(1/3)
  /// differ, as do 2^62 + 1 and double(2^62). `operator==` compares the same
  /// way; `operator<` shares these semantics and orders NaN last; this name
  /// states the intent at call sites that fold comparisons.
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

  /// Allocates for a big exact value.
  [[nodiscard]] scalar_number abs() const;

  /// Exact pow for integer exponents. Returns nullopt for non-integer
  /// exponents.
  friend std::optional<scalar_number> pow(scalar_number const &base,
                                          scalar_number const &exp);

private:
  explicit scalar_number(variant_t vv) : v_(std::move(vv)) {
    if (auto *r = std::get_if<rational_t>(&v_)) {
      if (r->den == 1)
        v_ = r->num;
    } else if (auto *d = std::get_if<double>(&v_)) {
      if (*d != *d)
        *d = std::numeric_limits<double>::quiet_NaN();
    }
  }
  static scalar_number from_unsigned(std::uint64_t v);
  friend std::optional<scalar_number>
  exact_numerator(scalar_number const &value);
  friend std::optional<scalar_number>
  exact_denominator(scalar_number const &value);
  friend std::optional<scalar_number> exact_value(scalar_number const &value);
  friend std::optional<scalar_number> exact_floor(scalar_number const &value);
  friend std::optional<scalar_number> exact_gcd(scalar_number const &a,
                                                scalar_number const &b);
  friend std::optional<detail::integer_power>
  detail::smallest_integer_root(scalar_number const &m);

  variant_t v_;
};

/// How a number is written out. A whole double gets ".0" by default, so 2.0
/// is told apart from the integer 2; the printers, LaTeX included, keep it.
struct number_format {
  bool mark_whole_double{true};
};

/// The text of a number in the given format. No stream is involved, so no
/// locale or format flag can change the digits. A double, and each part of a
/// complex number, takes the shortest spelling that reads back to the same
/// value.
[[nodiscard]] std::string number_string(scalar_number const &value,
                                        number_format format = {});

/// Writes number_string in one insertion, so only the stream's field width
/// applies, to the number as a whole.
std::ostream &write_number(std::ostream &os, scalar_number const &value,
                           number_format format);

/// True for an exact number (int, rational). An exact number and a double are
/// different constants even at equal value.
[[nodiscard]] inline bool is_exact(scalar_number const &value) noexcept {
  return std::holds_alternative<std::int64_t>(value.raw()) ||
         std::holds_alternative<rational_t>(value.raw()) ||
         std::holds_alternative<big_exact>(value.raw());
}

/// True for the exact 1, the identity of a product and of an exponent in every
/// domain. A double 1.0 is a number like any other: 1.0*x stays 1.0*x.
[[nodiscard]] inline bool is_one(scalar_number const &value) {
  return is_exact(value) && value == scalar_number{1};
}

/// The 1 of the kind of v, the value of pow(e, v) for a zero v in every
/// domain: the exact 1 for an exact v, else the double 1.0.
[[nodiscard]] inline scalar_number one_of_kind(scalar_number const &v) {
  return is_exact(v) ? scalar_number{1} : scalar_number{1.0};
}

/// True for an exact integer of any size.
[[nodiscard]] bool is_integer(scalar_number const &value) noexcept;

/// The reduced numerator and the denominator (> 0) of an exact number;
/// nothing for a double or a complex number.
[[nodiscard]] std::optional<scalar_number>
exact_numerator(scalar_number const &value);
[[nodiscard]] std::optional<scalar_number>
exact_denominator(scalar_number const &value);
/// The exact number equal to a number: itself if exact, the value of a finite
/// double; nothing for inf, NaN or a complex number.
[[nodiscard]] std::optional<scalar_number>
exact_value(scalar_number const &value);
/// The largest integer not above an exact number.
[[nodiscard]] std::optional<scalar_number>
exact_floor(scalar_number const &value);
/// The largest g >= 0 of which two exact numbers are integer multiples: the
/// gcd of their numerators over the lcm of their denominators.
[[nodiscard]] std::optional<scalar_number> exact_gcd(scalar_number const &a,
                                                     scalar_number const &b);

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

namespace detail {
/// An exact integer m as base^exponent with the largest exponent > 1, so
/// that base is the smallest integer root of m: 64 is 2^6.
struct integer_power {
  scalar_number base;
  std::int64_t exponent;
};

// Whether v is the NaN constant, or a complex number with a NaN part.
[[nodiscard]] inline bool is_nan(scalar_number const &v) {
  if (auto const *z = std::get_if<std::complex<double>>(&v.raw()))
    return z->real() != z->real() || z->imag() != z->imag();
  auto const *d = std::get_if<double>(&v.raw());
  return d && *d != *d;
}
} // namespace detail

} // namespace numsim::tenscas

#endif // SCALAR_NUMBER_H
