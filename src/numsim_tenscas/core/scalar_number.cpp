#include <numsim_tenscas/core/scalar_number.h>

#include "big_rational.h"
#include <boost/multiprecision/integer.hpp>
#include <numsim_tenscas/core/number_text.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <compare>
#include <iterator>
#include <limits>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace numsim::tenscas {

using detail::big_int;
using detail::big_q;

namespace {

constexpr auto i64_min = std::numeric_limits<std::int64_t>::min();
constexpr auto i64_max = std::numeric_limits<std::int64_t>::max();

template <class T>
constexpr bool is_cplx_v =
    std::is_same_v<std::decay_t<T>, std::complex<double>>;
template <class T>
constexpr bool is_rat_v = std::is_same_v<std::decay_t<T>, rational_t>;
template <class T>
constexpr bool is_big_v = std::is_same_v<std::decay_t<T>, big_exact>;
template <class T>
constexpr bool is_i64_v = std::is_same_v<std::decay_t<T>, std::int64_t>;
template <class T>
constexpr bool is_dbl_v = std::is_same_v<std::decay_t<T>, double>;

bool fits_i64(big_int const &v) { return v >= i64_min && v <= i64_max; }

big_q const &to_big(big_exact const &b) { return b.value().value; }
big_q to_big(std::int64_t v) { return big_q(v); }
big_q to_big(rational_t r) { return big_q(big_int(r.num), big_int(r.den)); }

// The one representation of an exact value: int64, then rational_t (with a
// numerator that can be negated), then big_exact.
scalar_number::variant_t canonical(big_q const &q) {
  big_int const &n = boost::multiprecision::numerator(q);
  big_int const &d = boost::multiprecision::denominator(q);
  if (d == 1 && fits_i64(n))
    return n.convert_to<std::int64_t>();
  if (d != 1 && n > i64_min && fits_i64(n) && d <= i64_max)
    return rational_t{n.convert_to<std::int64_t>(),
                      d.convert_to<std::int64_t>()};
  return big_exact(
      std::make_shared<detail::big_rational const>(detail::big_rational{q}));
}

// Normalize: GCD-reduce, den > 0; int64 if den == 1.
scalar_number::variant_t normalize_rational(std::int64_t num,
                                            std::int64_t den) {
  if (den == 0) // a division by zero is the IEEE inf or NaN
    return static_cast<double>(num) / 0.0;
  if (num == i64_min || den == i64_min)
    return canonical(big_q(big_int(num), big_int(den)));
  if (num == 0)
    return std::int64_t{0};
  if (den < 0) {
    num = -num;
    den = -den;
  }
  auto g = std::gcd(std::abs(num), den);
  num /= g;
  den /= g;
  if (den == 1)
    return num;
  return rational_t{num, den};
}

// The double nearest to n / d (d > 0), ties to even. The quotient is taken
// to the unit in the last place of the result, the subnormal one included,
// so it is rounded once.
double nearest_double(big_int const &n, big_int const &d) {
  using limits = std::numeric_limits<double>;
  if (n == 0)
    return 0.0;
  big_int const a = boost::multiprecision::abs(n);
  // 2^e <= a / d < 2^(e+1)
  auto e = static_cast<std::int64_t>(boost::multiprecision::msb(a)) -
           static_cast<std::int64_t>(boost::multiprecision::msb(d));
  if (e >= 0 ? a < (d << static_cast<unsigned>(e))
             : (a << static_cast<unsigned>(-e)) < d)
    --e;
  double const sign = n < 0 ? -1.0 : 1.0;
  if (e >= limits::max_exponent)
    return sign * limits::infinity();
  constexpr std::int64_t min_ulp = limits::min_exponent - limits::digits;
  if (e < min_ulp - 1) // below half the smallest subnormal
    return sign * 0.0;
  auto const ulp = std::max(e - (limits::digits - 1), min_ulp);
  big_int num = a;
  big_int den = d;
  if (ulp >= 0)
    den <<= static_cast<unsigned>(ulp);
  else
    num <<= static_cast<unsigned>(-ulp);
  big_int q;
  big_int r;
  boost::multiprecision::divide_qr(num, den, q, r);
  r <<= 1;
  if (r > den || (r == den && boost::multiprecision::bit_test(q, 0)))
    ++q;
  // q <= 2^53 converts exactly and ldexp scales exactly (or to +-inf).
  return sign * std::ldexp(q.convert_to<double>(), static_cast<int>(ulp));
}

template <class T> double to_double(T const &v) {
  if constexpr (is_rat_v<T> || is_big_v<T>)
    return v.to_double();
  else
    return static_cast<double>(v);
}

template <class T> std::complex<double> to_complex(T const &v) {
  if constexpr (is_cplx_v<T>)
    return v;
  else
    return {to_double(v), 0.0};
}

template <class T> rational_t to_rational(T const &v) {
  if constexpr (is_rat_v<T>)
    return v;
  else
    return rational_t{static_cast<std::int64_t>(v), 1};
}

// Overflow-checked int64 arithmetic. MSVC has no __builtin_*_overflow.
inline bool add_overflows(std::int64_t a, std::int64_t b, std::int64_t &r) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_add_overflow(a, b, &r);
#else
  if ((b > 0 && a > i64_max - b) || (b < 0 && a < i64_min - b))
    return true;
  r = a + b;
  return false;
#endif
}

inline bool sub_overflows(std::int64_t a, std::int64_t b, std::int64_t &r) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_sub_overflow(a, b, &r);
#else
  if ((b < 0 && a > i64_max + b) || (b > 0 && a < i64_min + b))
    return true;
  r = a - b;
  return false;
#endif
}

inline bool mul_overflows(std::int64_t a, std::int64_t b, std::int64_t &r) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_mul_overflow(a, b, &r);
#else
  if (a == 0 || b == 0) {
    r = 0;
    return false;
  }
  if ((a == -1 && b == i64_min) || (b == -1 && a == i64_min))
    return true;
  if (a > 0 ? (b > 0 ? a > i64_max / b : b < i64_min / a)
            : (b > 0 ? a < i64_min / b : a < i64_max / b))
    return true;
  r = a * b;
  return false;
#endif
}

// An unreduced num/den, or nothing when an intermediate leaves int64 and the
// operation is done on big numbers instead.
using small_result = std::optional<rational_t>;

small_result rat_add(rational_t a, rational_t b) {
  std::int64_t t1, t2, num, den;
  if (mul_overflows(a.num, b.den, t1) || mul_overflows(b.num, a.den, t2) ||
      add_overflows(t1, t2, num) || mul_overflows(a.den, b.den, den))
    return std::nullopt;
  return rational_t{num, den};
}

small_result rat_sub(rational_t a, rational_t b) {
  std::int64_t t1, t2, num, den;
  if (mul_overflows(a.num, b.den, t1) || mul_overflows(b.num, a.den, t2) ||
      sub_overflows(t1, t2, num) || mul_overflows(a.den, b.den, den))
    return std::nullopt;
  return rational_t{num, den};
}

small_result rat_mul(rational_t a, rational_t b) {
  // int64 min cannot be abs'd for the gcd cross-cancel
  if (a.num == i64_min || b.num == i64_min)
    return std::nullopt;
  auto g1 = std::gcd(std::abs(a.num), b.den);
  auto g2 = std::gcd(std::abs(b.num), a.den);
  std::int64_t num, den;
  if (mul_overflows(a.num / g1, b.num / g2, num) ||
      mul_overflows(a.den / g2, b.den / g1, den))
    return std::nullopt;
  return rational_t{num, den};
}

small_result rat_div(rational_t a, rational_t b) {
  if (b.num == i64_min)
    return std::nullopt;
  return rat_mul(a, b.num < 0 ? rational_t{-b.den, -b.num}
                              : rational_t{b.den, b.num});
}

struct add_op {
  static bool i64(std::int64_t a, std::int64_t b, std::int64_t &r) {
    return !add_overflows(a, b, r);
  }
  static small_result rat(rational_t a, rational_t b) { return rat_add(a, b); }
  static big_q big(big_q const &a, big_q const &b) { return a + b; }
  template <class T> static T plain(T const &a, T const &b) { return a + b; }
};

struct sub_op {
  static bool i64(std::int64_t a, std::int64_t b, std::int64_t &r) {
    return !sub_overflows(a, b, r);
  }
  static small_result rat(rational_t a, rational_t b) { return rat_sub(a, b); }
  static big_q big(big_q const &a, big_q const &b) { return a - b; }
  template <class T> static T plain(T const &a, T const &b) { return a - b; }
};

struct mul_op {
  static bool i64(std::int64_t a, std::int64_t b, std::int64_t &r) {
    return !mul_overflows(a, b, r);
  }
  static small_result rat(rational_t a, rational_t b) { return rat_mul(a, b); }
  static big_q big(big_q const &a, big_q const &b) { return a * b; }
  template <class T> static T plain(T const &a, T const &b) { return a * b; }
};

// binary() handles an exact zero divisor and two int64 operands itself.
struct div_op {
  static bool i64(std::int64_t, std::int64_t, std::int64_t &) { return false; }
  static small_result rat(rational_t a, rational_t b) { return rat_div(a, b); }
  static big_q big(big_q const &a, big_q const &b) { return a / b; }
  template <class T> static T plain(T const &a, T const &b) { return a / b; }
};

// Complex beats double beats exact; two exact numbers stay exact, on int64
// parts while they fit and on big numbers past that.
template <class Op>
scalar_number::variant_t binary(scalar_number::variant_t const &a,
                                scalar_number::variant_t const &b) {
  return std::visit(
      [](auto const &x, auto const &y) -> scalar_number::variant_t {
        using X = std::decay_t<decltype(x)>;
        using Y = std::decay_t<decltype(y)>;
        constexpr bool div = std::is_same_v<Op, div_op>;
        if constexpr (is_cplx_v<X> || is_cplx_v<Y>) {
          return Op::plain(to_complex(x), to_complex(y));
        } else if constexpr (is_dbl_v<X> || is_dbl_v<Y>) {
          return Op::plain(to_double(x), to_double(y));
        } else if constexpr (div && is_i64_v<Y>) {
          if (y == 0) // rational_t and big_exact are never zero
            return to_double(x) / 0.0;
          if constexpr (is_i64_v<X>)
            return normalize_rational(x, y);
          else if constexpr (is_rat_v<X>)
            if (auto r = Op::rat(x, to_rational(y)))
              return normalize_rational(r->num, r->den);
          return canonical(Op::big(to_big(x), to_big(y)));
        } else {
          if constexpr (is_i64_v<X> && is_i64_v<Y>) {
            std::int64_t r;
            if (Op::i64(x, y, r))
              return r;
          } else if constexpr (!is_big_v<X> && !is_big_v<Y>) {
            if (auto r = Op::rat(to_rational(x), to_rational(y)))
              return normalize_rational(r->num, r->den);
          }
          return canonical(Op::big(to_big(x), to_big(y)));
        }
      },
      a, b);
}

// The exact value of a finite double.
big_q exact_of(double d) {
  int e = 0;
  double const m = std::frexp(d, &e);
  big_int const mantissa(static_cast<std::int64_t>(std::ldexp(m, 53)));
  e -= 53;
  if (e >= 0)
    return big_q(big_int(mantissa << e));
  return big_q(mantissa, big_int(big_int(1) << -e));
}

// x against a finite double d, exactly.
template <class T> std::strong_ordering exact_compare(T const &x, double d) {
  if constexpr (is_i64_v<T>) {
    constexpr double limit = 9223372036854775808.0; // 2^63
    if (d >= limit)
      return std::strong_ordering::less;
    if (d < -limit)
      return std::strong_ordering::greater;
    // trunc(d) and its int64 cast are exact inside the range
    double const t = std::trunc(d);
    auto const whole = static_cast<std::int64_t>(t);
    if (x != whole)
      return x <=> whole;
    double const fraction = d - t;
    return fraction > 0.0   ? std::strong_ordering::less
           : fraction < 0.0 ? std::strong_ordering::greater
                            : std::strong_ordering::equal;
  } else {
    return to_big(x).compare(exact_of(d)) <=> 0;
  }
}

template <class X, class Y>
std::strong_ordering exact_compare_exact(X const &x, Y const &y) {
  if constexpr (is_i64_v<X> && is_i64_v<Y>) {
    return x <=> y;
  } else if constexpr (!is_big_v<X> && !is_big_v<Y>) {
    auto const a = to_rational(x);
    auto const b = to_rational(y);
#if defined(__SIZEOF_INT128__)
    // Both denominators are positive, so cross-multiplying keeps the order.
    __extension__ using wide = __int128;
    return static_cast<wide>(a.num) * b.den <=>
           static_cast<wide>(b.num) * a.den;
#else
    return to_big(a).compare(to_big(b)) <=> 0;
#endif
  } else {
    return to_big(x).compare(to_big(y)) <=> 0;
  }
}

// The order of two real numbers by exact value; NaN is unordered.
template <class X, class Y>
std::partial_ordering real_compare(X const &x, Y const &y) {
  if constexpr (is_dbl_v<X> && is_dbl_v<Y>) {
    return x <=> y;
  } else if constexpr (is_dbl_v<X>) {
    return 0 <=> real_compare(y, x);
  } else if constexpr (is_dbl_v<Y>) {
    if constexpr (is_i64_v<X>) {
      // |x| < 2^53 converts exactly, so the double comparison is exact
      constexpr std::int64_t exact = std::int64_t{1} << 53;
      if (x > -exact && x < exact)
        return static_cast<double>(x) <=> y;
    }
    if (std::isnan(y))
      return std::partial_ordering::unordered;
    if (std::isinf(y))
      return y > 0 ? std::partial_ordering::less
                   : std::partial_ordering::greater;
    return exact_compare(x, y);
  } else {
    return exact_compare_exact(x, y);
  }
}

// Real part first, then imaginary part; a real number has imaginary part 0.
std::partial_ordering compare(scalar_number::variant_t const &a,
                              scalar_number::variant_t const &b) {
  return std::visit(
      [](auto const &x, auto const &y) -> std::partial_ordering {
        using X = std::decay_t<decltype(x)>;
        using Y = std::decay_t<decltype(y)>;
        if constexpr (is_cplx_v<X> || is_cplx_v<Y>) {
          auto const real = [](auto const &v) {
            if constexpr (is_cplx_v<decltype(v)>)
              return scalar_number::variant_t{v.real()};
            else
              return scalar_number::variant_t{v};
          };
          auto const imag = [](auto const &v) {
            if constexpr (is_cplx_v<decltype(v)>)
              return v.imag();
            else
              return 0.0;
          };
          auto const re = compare(real(x), real(y));
          if (re != 0)
            return re;
          return imag(x) <=> imag(y);
        } else {
          return real_compare(x, y);
        }
      },
      a, b);
}

} // namespace

// ─── Big exact numbers ───────────────────────────────────────────

double rational_t::to_double() const {
  // Both operands exact as doubles: the division rounds once.
  constexpr std::int64_t exact = std::int64_t{1} << 53;
  if (num >= -exact && num <= exact && den <= exact)
    return static_cast<double>(num) / static_cast<double>(den);
  return nearest_double(big_int(num), big_int(den));
}

double big_exact::to_double() const {
  return nearest_double(boost::multiprecision::numerator(value().value),
                        boost::multiprecision::denominator(value().value));
}

bool big_exact::is_integer() const {
  return boost::multiprecision::denominator(value().value) == 1;
}

int big_exact::sign() const { return value().value.sign(); }

// Sign, then the 64-bit chunks of numerator and denominator, most
// significant first: the same on every target.
void hash_combine(hash_t &seed, big_exact const &value) {
  auto const part = [&seed](big_int const &v) {
    std::vector<std::uint64_t> chunks;
    boost::multiprecision::export_bits(big_int(boost::multiprecision::abs(v)),
                                       std::back_inserter(chunks), 64);
    hash_combine(seed, static_cast<std::uint64_t>(chunks.size()));
    for (auto const c : chunks)
      hash_combine(seed, c);
  };
  hash_combine(seed, static_cast<std::uint64_t>(value.sign() < 0));
  part(boost::multiprecision::numerator(to_big(value)));
  part(boost::multiprecision::denominator(to_big(value)));
}

// ─── Construction ────────────────────────────────────────────────

scalar_number::scalar_number(std::int64_t num, std::int64_t den)
    : v_(normalize_rational(num, den)) {}

scalar_number::scalar_number(rational_t r)
    : v_(normalize_rational(r.num, r.den)) {}

scalar_number scalar_number::from_unsigned(std::uint64_t v) {
  return scalar_number(canonical(big_q(big_int(v))));
}

std::optional<scalar_number>
scalar_number::from_decimal_integer(std::string_view digits) {
  bool const negative = !digits.empty() && digits.front() == '-';
  auto body = digits.substr(negative ? 1 : 0);
  if (body.empty() ||
      body.find_first_not_of("0123456789") != std::string_view::npos)
    return std::nullopt;
  std::int64_t small = 0;
  auto const [end, ec] =
      std::from_chars(digits.data(), digits.data() + digits.size(), small);
  if (ec == std::errc{} && end == digits.data() + digits.size())
    return scalar_number(small);
  // A leading 0 would make the string constructor read octal.
  body.remove_prefix(std::min(body.find_first_not_of('0'), body.size() - 1));
  big_int value(std::string{body});
  if (negative)
    value = -value;
  return scalar_number(canonical(big_q(value)));
}

// ─── Arithmetic ──────────────────────────────────────────────────

scalar_number operator+(scalar_number const &a, scalar_number const &b) {
  return scalar_number(binary<add_op>(a.v_, b.v_));
}

scalar_number operator-(scalar_number const &a, scalar_number const &b) {
  return scalar_number(binary<sub_op>(a.v_, b.v_));
}

scalar_number operator*(scalar_number const &a, scalar_number const &b) {
  return scalar_number(binary<mul_op>(a.v_, b.v_));
}

scalar_number operator/(scalar_number const &a, scalar_number const &b) {
  return scalar_number(binary<div_op>(a.v_, b.v_));
}

scalar_number operator-(scalar_number const &a) {
  return scalar_number(std::visit(
      [](auto const &x) -> scalar_number::variant_t {
        using T = std::decay_t<decltype(x)>;
        if constexpr (is_rat_v<T>)
          return rational_t{-x.num, x.den};
        else if constexpr (is_i64_v<T>)
          return x == i64_min ? canonical(big_q(-to_big(x)))
                              : scalar_number::variant_t{-x};
        else if constexpr (is_big_v<T>)
          return canonical(big_q(-to_big(x)));
        else
          return -x;
      },
      a.v_));
}

// ─── I/O ─────────────────────────────────────────────────────────

namespace {
// Shortest spelling that reads back to the same double.
void append_double(std::string &out, double val, bool mark_whole) {
  std::array<char, 32> buf{};
  auto const [end, ec] =
      std::to_chars(buf.data(), buf.data() + buf.size(), val);
  std::string_view const digits(buf.data(), end);
  out += digits;
  if (mark_whole && std::isfinite(val) &&
      digits.find_first_of(".e") == std::string_view::npos)
    out += ".0";
}
} // namespace

std::string number_string(scalar_number const &value, number_format format) {
  std::string out;
  std::visit(
      [&](auto const &val) {
        using T = std::decay_t<decltype(val)>;
        if constexpr (is_rat_v<T>) {
          out = detail::integer_string(val.num) + "/" +
                detail::integer_string(val.den);
        } else if constexpr (is_big_v<T>) {
          out = boost::multiprecision::numerator(to_big(val)).str();
          if (!val.is_integer())
            out += "/" + boost::multiprecision::denominator(to_big(val)).str();
        } else if constexpr (is_dbl_v<T>) {
          append_double(out, val, format.mark_whole_double);
        } else if constexpr (is_cplx_v<T>) {
          out += '(';
          append_double(out, val.real(), false);
          out += ',';
          append_double(out, val.imag(), false);
          out += ')';
        } else {
          out = detail::integer_string(val);
        }
      },
      value.raw());
  return out;
}

// One insertion of finished text: a field width pads the whole number.
std::ostream &write_number(std::ostream &os, scalar_number const &value,
                           number_format format) {
  return os << number_string(value, format);
}

// The form that parse reads back to the same number.
std::ostream &operator<<(std::ostream &os, scalar_number const &a) {
  return write_number(os, a, number_format{});
}

// ─── Comparison ──────────────────────────────────────────────────

// Exact values across kinds: no value is rounded onto another. There is one
// NaN constant, and it is equal to itself.
bool operator==(scalar_number const &a, scalar_number const &b) {
  auto const *x = std::get_if<double>(&a.v_);
  auto const *y = std::get_if<double>(&b.v_);
  if (x && y && *x != *x && *y != *y)
    return true;
  return compare(a.v_, b.v_) == 0;
}

// The same order as operator==, so equal values are incomparable and unequal
// values are ordered. NaN sorts after every number so the order stays a
// strict weak ordering; numeric_less keeps IEEE semantics, where every NaN
// comparison is false.
bool operator<(scalar_number const &a, scalar_number const &b) {
  auto is_nan = [](scalar_number const &n) {
    return std::visit(
        [](auto const &x) {
          using X = std::decay_t<decltype(x)>;
          if constexpr (is_cplx_v<X>)
            return std::isnan(x.real()) || std::isnan(x.imag());
          else if constexpr (is_dbl_v<X>)
            return std::isnan(x) != 0;
          else
            return false;
        },
        n.raw());
  };
  const bool a_nan = is_nan(a);
  const bool b_nan = is_nan(b);
  if (a_nan || b_nan)
    return !a_nan && b_nan;
  return numeric_less(a, b);
}

bool numeric_less(scalar_number const &a, scalar_number const &b) {
  return compare(a.v_, b.v_) < 0;
}

// ─── Misc ────────────────────────────────────────────────────────

scalar_number scalar_number::abs() const {
  if (auto const *c = std::get_if<std::complex<double>>(&v_))
    return scalar_number(std::abs(*c));
  if (auto const *d = std::get_if<double>(&v_))
    return scalar_number(std::fabs(*d));
  return numeric_less(*this, scalar_number{0}) ? -*this : *this;
}

bool is_integer(scalar_number const &value) noexcept {
  if (std::holds_alternative<std::int64_t>(value.raw()))
    return true;
  auto const *b = std::get_if<big_exact>(&value.raw());
  return b && b->is_integer();
}

std::optional<scalar_number> exact_numerator(scalar_number const &value) {
  return std::visit(
      [](auto const &x) -> std::optional<scalar_number> {
        using T = std::decay_t<decltype(x)>;
        if constexpr (is_i64_v<T>)
          return scalar_number(x);
        else if constexpr (is_rat_v<T>)
          return scalar_number(x.num);
        else if constexpr (is_big_v<T>)
          return scalar_number(
              canonical(big_q(boost::multiprecision::numerator(to_big(x)))));
        else
          return std::nullopt;
      },
      value.raw());
}

std::optional<scalar_number> exact_denominator(scalar_number const &value) {
  return std::visit(
      [](auto const &x) -> std::optional<scalar_number> {
        using T = std::decay_t<decltype(x)>;
        if constexpr (is_i64_v<T>)
          return scalar_number(std::int64_t{1});
        else if constexpr (is_rat_v<T>)
          return scalar_number(x.den);
        else if constexpr (is_big_v<T>)
          return scalar_number(
              canonical(big_q(boost::multiprecision::denominator(to_big(x)))));
        else
          return std::nullopt;
      },
      value.raw());
}

std::optional<scalar_number> exact_value(scalar_number const &value) {
  if (is_exact(value))
    return value;
  if (auto const *d = std::get_if<double>(&value.raw()); d && std::isfinite(*d))
    return scalar_number(canonical(exact_of(*d)));
  return std::nullopt;
}

std::optional<scalar_number> exact_floor(scalar_number const &value) {
  if (!is_exact(value))
    return std::nullopt;
  if (std::holds_alternative<std::int64_t>(value.raw()))
    return value;
  auto const q = std::visit(
      [](auto const &x) -> big_q {
        if constexpr (is_rat_v<decltype(x)> || is_big_v<decltype(x)>)
          return to_big(x);
        else
          return big_q{};
      },
      value.raw());
  big_int const &n = boost::multiprecision::numerator(q);
  big_int const &d = boost::multiprecision::denominator(q);
  big_int f = n / d; // toward zero
  if (n < 0 && f * d != n)
    f -= 1;
  return scalar_number(canonical(big_q(f)));
}

std::optional<scalar_number> exact_gcd(scalar_number const &a,
                                       scalar_number const &b) {
  if (!is_exact(a) || !is_exact(b))
    return std::nullopt;
  auto const big = [](scalar_number const &value) {
    return std::visit(
        [](auto const &x) -> big_q {
          using T = std::decay_t<decltype(x)>;
          if constexpr (is_i64_v<T> || is_rat_v<T> || is_big_v<T>)
            return to_big(x);
          else
            return big_q{};
        },
        value.raw());
  };
  auto const p = big(a), q = big(b);
  namespace mp = boost::multiprecision;
  return scalar_number(canonical(
      big_q(big_int(mp::gcd(mp::numerator(p), mp::numerator(q))),
            big_int(mp::lcm(mp::denominator(p), mp::denominator(q))))));
}

// ─── Pow ──────────────────────────────────────────────────────────

namespace {
// An exact power is folded while its numerator and denominator stay within
// this many bits; a larger one stays a power.
constexpr std::uint64_t exact_power_bits = std::uint64_t{1} << 16;

std::uint64_t magnitude_bits(std::int64_t v) {
  auto const m = v < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(v)
                       : static_cast<std::uint64_t>(v);
  return m <= 1 ? 0 : static_cast<std::uint64_t>(std::bit_width(m) - 1);
}

// The bits of |numerator| and denominator beyond the first, so +-1 has none.
template <class T> std::uint64_t extra_bits(T const &v) {
  if constexpr (is_i64_v<T>) {
    return magnitude_bits(v);
  } else if constexpr (is_rat_v<T>) {
    return magnitude_bits(v.num) + magnitude_bits(v.den);
  } else if constexpr (is_big_v<T>) {
    big_int const n =
        boost::multiprecision::abs(boost::multiprecision::numerator(to_big(v)));
    return boost::multiprecision::msb(n) +
           boost::multiprecision::msb(
               boost::multiprecision::denominator(to_big(v)));
  } else {
    return 0;
  }
}

template <class T> double real_part(T const &v) {
  if constexpr (is_cplx_v<T>)
    return v.real();
  else
    return to_double(v);
}

// An integer exponent past int64 folds the real bases whose powers stay
// bounded: 1, -1 and, for a positive exponent, 0. A double base gives a double.
std::optional<scalar_number> unit_base_power(scalar_number const &base,
                                             big_exact const &n) {
  if (std::holds_alternative<std::complex<double>>(base.raw()))
    return std::nullopt;
  bool const double_base = std::holds_alternative<double>(base.raw());
  auto const result = [&](std::int64_t v) {
    return double_base ? scalar_number(static_cast<double>(v))
                       : scalar_number(v);
  };
  if (base == scalar_number{0}) {
    if (n.sign() < 0)
      return std::nullopt; // division by zero
    return result(0);
  }
  if (base == scalar_number{1})
    return result(1);
  if (base == scalar_number{-1}) {
    bool const odd = boost::multiprecision::bit_test(
        boost::multiprecision::numerator(to_big(n)), 0);
    return result(odd ? -1 : 1);
  }
  return std::nullopt;
}
} // namespace

std::optional<scalar_number> pow(scalar_number const &base,
                                 scalar_number const &exp) {
  std::optional<std::int64_t> int_exp;
  bool double_exp = false;
  big_exact const *big_exp = nullptr;
  std::visit(
      [&](auto const &v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (is_i64_v<T>) {
          int_exp = v;
        } else if constexpr (is_big_v<T>) {
          if (v.is_integer())
            big_exp = &v;
        } else if constexpr (is_dbl_v<T>) {
          // A whole value strictly inside the int64 range folds like an
          // integer exponent; the result is then a double.
          constexpr double limit = 9223372036854775808.0; // 2^63
          if (v == std::floor(v) && v > -limit && v < limit) {
            int_exp = static_cast<std::int64_t>(v);
            double_exp = true;
          }
        }
        // a rational, a big rational and a complex exponent are not folded
      },
      exp.raw());

  if (big_exp)
    return unit_base_power(base, *big_exp);
  if (!int_exp)
    return std::nullopt;

  auto n = *int_exp;

  // The result is a double whenever either operand is one.
  bool const double_result =
      double_exp || std::holds_alternative<double>(base.raw());
  auto promote = [&](scalar_number r) -> scalar_number {
    if (!double_result)
      return r;
    return std::visit(
        [&](auto const &v) -> scalar_number {
          using T = std::decay_t<decltype(v)>;
          if constexpr (is_cplx_v<T>)
            return r;
          else
            return scalar_number(to_double(v));
        },
        r.raw());
  };

  // Anything to the exact 0 is the exact 1, 0^0 included; to a double 0 it is
  // the double 1.
  if (n == 0)
    return double_exp ? scalar_number{1.0} : scalar_number{1};

  if (base == scalar_number{0}) {
    if (n < 0)
      return std::nullopt; // division by zero
    return promote(scalar_number{0});
  }

  // A double base goes through std::pow, which rounds once; repeated squaring
  // drifts. n must be exact as a double (it is when it came from one).
  constexpr std::int64_t exact_limit = std::int64_t{1} << 53;
  if (auto const *d = std::get_if<double>(&base.raw());
      d && (double_exp || (n > -exact_limit && n < exact_limit)))
    return scalar_number(std::pow(*d, static_cast<double>(n)));

  // 0u - unsigned(n) computes |n| without the signed negation that is UB
  // for int64 min
  bool const negative = n < 0;
  std::uint64_t abs_n = negative
                            ? std::uint64_t{0} - static_cast<std::uint64_t>(n)
                            : static_cast<std::uint64_t>(n);

  // Too large to hold exactly: with a double exponent std::pow rounds once;
  // an exact exponent leaves the power as it is.
  auto const bits =
      std::visit([](auto const &v) { return extra_bits(v); }, base.raw());
  if (bits != 0 && abs_n > exact_power_bits / bits) {
    if (!double_exp)
      return std::nullopt;
    return scalar_number(std::pow(
        std::visit([](auto const &v) { return real_part(v); }, base.raw()),
        static_cast<double>(n)));
  }

  scalar_number result{1};
  scalar_number b = base;
  while (abs_n > 0) {
    if (abs_n & 1)
      result = result * b;
    abs_n >>= 1;
    if (abs_n > 0)
      b = b * b;
  }

  if (negative)
    result = scalar_number{1} / result;

  return promote(result);
}

// ─── Integer roots ────────────────────────────────────────────────

namespace {
namespace mp = boost::multiprecision;

// The root search covers every integer an exact power folds to: b^n folds
// while n*floor(log2 b) <= exact_power_bits, so it has at most twice as many
// bits. A larger integer stays as written.
constexpr std::uint64_t integer_root_bits = 2 * exact_power_bits;

// The primes below 2^16, built once: no exponent of an integer of at most
// integer_root_bits bits is larger.
std::vector<std::uint64_t> const &small_primes() {
  static std::vector<std::uint64_t> const primes = [] {
    constexpr std::uint64_t limit = std::uint64_t{1} << 16;
    std::vector<bool> composite(limit, false);
    std::vector<std::uint64_t> out;
    for (std::uint64_t p = 2; p < limit; ++p) {
      if (composite[p])
        continue;
      out.push_back(p);
      for (std::uint64_t q = p * p; q < limit; q += p)
        composite[q] = true;
    }
    return out;
  }();
  return primes;
}

bool is_prime_below_2_32(std::uint64_t p) {
  for (auto const d : small_primes()) {
    if (d * d > p)
      return true;
    if (p % d == 0)
      return false;
  }
  return true;
}

std::uint64_t power_mod(std::uint64_t a, std::uint64_t e, std::uint64_t p) {
  std::uint64_t r = 1;
  for (a %= p; e != 0; e >>= 1, a = a * a % p)
    if (e & 1)
      r = r * a % p;
  return r;
}

// x^k, or nothing past 2^64.
std::optional<std::uint64_t> checked_power(std::uint64_t x, std::uint64_t k) {
  std::uint64_t r = 1;
  for (std::uint64_t i = 0; i < k; ++i) {
    if (x != 0 && r > std::numeric_limits<std::uint64_t>::max() / x)
      return std::nullopt;
    r *= x;
  }
  return r;
}

// The k-th root of an odd a modulo 2^64 for an odd k: x -> x^k is one to one
// on the odd residues, a group of exponent 2^62.
std::uint64_t odd_root_mod_2_64(std::uint64_t a, std::uint64_t k) {
  std::uint64_t inverse = k; // k*k is 1 mod 8; each step doubles the bits
  for (int i = 0; i < 5; ++i)
    inverse *= 2 - k * inverse;
  std::uint64_t r = 1;
  for (; inverse != 0; inverse >>= 1, a *= a)
    if (inverse & 1)
      r *= a;
  return r;
}

// The k-th root of an odd m modulo 2^bits (odd k > 1), by Newton from its root
// modulo 2^64; each step doubles the bits, so it costs products of root size,
// not of m size.
big_int odd_root_mod_2(big_int const &m, std::uint64_t k, std::uint64_t bits,
                       std::uint64_t root_64) {
  auto const mask_of = [](std::uint64_t b) {
    return big_int((big_int(1) << b) - 1);
  };
  auto const power = [](big_int x, std::uint64_t e, big_int const &mask) {
    big_int r(1);
    for (; e != 0; e >>= 1) {
      if (e & 1)
        r = (r * x) & mask;
      if (e > 1)
        x = (x * x) & mask;
    }
    return r;
  };
  big_int const low = m & mask_of(bits);
  // z inverts k*x^(k-1) modulo 2^j, all a step from j to 2j bits needs
  std::uint64_t d = k;
  for (std::uint64_t e = k - 1, b = root_64; e != 0; e >>= 1, b *= b)
    if (e & 1)
      d *= b;
  std::uint64_t z64 = d;
  for (int i = 0; i < 5; ++i)
    z64 *= 2 - d * z64;
  big_int x(root_64), z(z64);
  for (std::uint64_t j = 64; j < bits;) {
    auto const next = std::min(2 * j, bits);
    auto const mask = mask_of(next);
    auto const x_k1 = power(x, k - 1, mask);
    if (j > 64) {
      auto const half = mask_of(j);
      big_int const dz = (big_int(k) * x_k1 * z) & half;
      z = (z * big_int((half + 3 - dz) & half)) & half; // z*(2 - d*z)
    }
    big_int const residual = ((x_k1 * x) + mask + 1 - (low & mask)) & mask;
    x = (x + mask + 1 - ((residual * z) & mask)) & mask;
    j = next;
  }
  return x;
}

std::uint64_t bits_of(std::uint64_t m) {
  return static_cast<std::uint64_t>(std::bit_width(m));
}
std::uint64_t bits_of(big_int const &m) {
  return static_cast<std::uint64_t>(mp::msb(m)) + 1;
}
std::uint64_t low_bits_of(big_int const &m) {
  return big_int(m & std::numeric_limits<std::uint64_t>::max())
      .convert_to<std::uint64_t>();
}

// The primes k below 64, each with a prime p = 1 mod k: there a k-th power
// is 0 or a residue r with r^((p-1)/k) = 1.
struct prime_and_modulus {
  std::uint64_t k;
  std::uint64_t p;
};
constexpr std::array<prime_and_modulus, 18> word_primes{{{2, 5},
                                                         {3, 7},
                                                         {5, 11},
                                                         {7, 29},
                                                         {11, 23},
                                                         {13, 53},
                                                         {17, 103},
                                                         {19, 191},
                                                         {23, 47},
                                                         {29, 59},
                                                         {31, 311},
                                                         {37, 149},
                                                         {41, 83},
                                                         {43, 173},
                                                         {47, 283},
                                                         {53, 107},
                                                         {59, 709},
                                                         {61, 367}}};

// An odd m > 1 as root^j with the largest j whose prime factors all divide
// `within` (any j for within = 0). The primes are tried in ascending order,
// each as often as it divides j.
std::pair<std::uint64_t, std::uint64_t> odd_root(std::uint64_t m,
                                                 std::uint64_t within) {
  std::uint64_t j = 1;
  for (auto const [k, p] : word_primes) {
    // the root is at least 3, and 3^k > 2^(1.584*k)
    if ((within != 0 && k > within) || k * 1584 >= bits_of(m) * 1000)
      break;
    if (within != 0 && within % k != 0)
      continue;
    while (k * 1584 < bits_of(m) * 1000) {
      auto const a = m % p;
      if ((k == 2 && (m & 7) != 1) ||
          (a != 0 && power_mod(a, (p - 1) / k, p) != 1))
        break;
      // the root is below 2^32, where the double root is within 1e-6 of it
      auto const r = static_cast<std::uint64_t>(std::llround(
          std::pow(static_cast<double>(m), 1.0 / static_cast<double>(k))));
      if (checked_power(r, k) != m)
        break;
      m = r;
      j *= k;
    }
  }
  return {m, j};
}

// The residue tests of an m for the prime exponents k whose root has more
// than 64 bits. Modulo a prime p = 1 mod k, a k-th power is 0 or a residue r
// with r^((p-1)/k) = 1. The first prime of every k is read at once: several
// share one word modulus, one pass over m. A k that passes gets more primes,
// enough that a non-power passes less than once in 1000.
class power_residues {
public:
  power_residues(big_int const &m, std::vector<std::uint64_t> const &ks) {
    std::uint64_t modulus = 1;
    auto const close = [&] {
      if (modulus != 1)
        m_words.push_back({modulus, mp::integer_modulus(m, modulus)});
      modulus = 1;
    };
    for (auto const k : ks) {
      auto const p = next_prime(k, 2 * k + 1);
      if (modulus > std::numeric_limits<std::uint64_t>::max() / p)
        close();
      modulus *= p;
      m_first.push_back({k, p, m_words.size()});
    }
    close();
  }

  [[nodiscard]] bool passes(big_int const &m, std::uint64_t k) const {
    auto const it = std::ranges::lower_bound(m_first, k, {}, &first::k);
    if (it == m_first.end() || it->k != k)
      return true; // not a k of the search: no filter
    if (!passes(m_words[it->word].residue, k, it->p))
      return false;
    int needed = 0;
    for (std::uint64_t c = k; c < 1000; c *= k)
      ++needed;
    std::uint64_t modulus = 1;
    std::array<std::uint64_t, 16> primes{};
    std::size_t size = 0;
    auto const all_pass = [&] {
      auto const r = mp::integer_modulus(m, modulus);
      for (std::size_t i = 0; i < size; ++i)
        if (!passes(r, k, primes[i]))
          return false;
      modulus = 1;
      size = 0;
      return true;
    };
    for (auto p = it->p; needed > 0; --needed) {
      p = next_prime(k, p + 2 * k);
      if (size == primes.size() ||
          modulus > std::numeric_limits<std::uint64_t>::max() / p)
        if (!all_pass())
          return false;
      primes[size++] = p;
      modulus *= p;
    }
    return size == 0 || all_pass();
  }

private:
  // The first prime p >= from with p = 1 mod k; from is 1 mod 2k.
  static std::uint64_t next_prime(std::uint64_t k, std::uint64_t from) {
    while (!is_prime_below_2_32(from))
      from += 2 * k;
    return from;
  }

  static bool passes(std::uint64_t residue, std::uint64_t k, std::uint64_t p) {
    auto const a = residue % p;
    return a == 0 || power_mod(a, (p - 1) / k, p) == 1;
  }

  struct word {
    std::uint64_t modulus;
    std::uint64_t residue;
  };
  struct first {
    std::uint64_t k;
    std::uint64_t p;
    std::size_t word;
  };
  std::vector<word> m_words;
  std::vector<first> m_first;
};

// An odd m > 1 past 64 bits with what its root search reads of it: its bits,
// its last 64 bits, its residue modulo a word prime and its residue tests.
class odd_base {
public:
  odd_base(big_int m, std::uint64_t within)
      : m_value(std::move(m)), m_bits(bits_of(m_value)),
        m_low(low_bits_of(m_value)),
        m_mod_word(mp::integer_modulus(m_value, word_prime)),
        m_residues(m_value, residue_exponents(within)) {}

  [[nodiscard]] big_int const &value() const { return m_value; }
  [[nodiscard]] std::uint64_t bits() const { return m_bits; }

  // The root if m is a k-th power, k prime.
  [[nodiscard]] std::optional<big_int> root(std::uint64_t k) const {
    if (k == 2 && (m_low & 7) != 1)
      return std::nullopt;
    if (uses_root_mod_2_64(k)) {
      auto const r = odd_root_mod_2_64(m_low, k);
      auto const w = bits_of(r);
      if ((w - 1) * k >= m_bits || w * k < m_bits)
        return std::nullopt;
      return checked_root(big_int(r), k);
    }
    if (!m_residues.passes(m_value, k))
      return std::nullopt;
    if (k == 2)
      return checked_root(mp::sqrt(m_value), k);
    auto const bits = (m_bits + k - 1) / k;
    auto root = odd_root_mod_2(m_value, k, bits, odd_root_mod_2_64(m_low, k));
    if (bits_of(root) != bits)
      return std::nullopt; // a root of m has exactly these bits
    return checked_root(std::move(root), k);
  }

private:
  // The largest prime below 2^32: its products fit a word.
  static constexpr std::uint64_t word_prime = 4294967291;

  // A root of at most 64 bits is the root modulo 2^64.
  [[nodiscard]] bool uses_root_mod_2_64(std::uint64_t k) const {
    return k != 2 && (m_bits + k - 1) / k <= 64;
  }

  // The prime exponents the search tries with the residue tests.
  [[nodiscard]] std::vector<std::uint64_t>
  residue_exponents(std::uint64_t within) const {
    std::vector<std::uint64_t> ks;
    for (auto const k : small_primes()) {
      if ((within != 0 && k > within) || k * 1584 >= m_bits * 1000 ||
          uses_root_mod_2_64(k))
        break;
      if (within == 0 || within % k == 0)
        ks.push_back(k);
    }
    return ks;
  }

  [[nodiscard]] std::optional<big_int> checked_root(big_int root,
                                                    std::uint64_t k) const {
    // modulo the word prime first: the full power is rarely needed
    if (power_mod(mp::integer_modulus(root, word_prime), k, word_prime) !=
            m_mod_word ||
        mp::pow(root, static_cast<unsigned>(k)) != m_value)
      return std::nullopt;
    return root;
  }

  big_int m_value;
  std::uint64_t m_bits;
  std::uint64_t m_low;
  std::uint64_t m_mod_word;
  power_residues m_residues;
};

// odd_root of an m past 64 bits.
std::pair<big_int, std::uint64_t> odd_root(big_int m, std::uint64_t within) {
  std::uint64_t j = 1;
  odd_base base(std::move(m), within);
  for (auto const k : small_primes()) {
    // the root is at least 3, and 3^k > 2^(1.584*k)
    if ((within != 0 && k > within) || k * 1584 >= base.bits() * 1000)
      break;
    if (within != 0 && within % k != 0)
      continue;
    while (k * 1584 < base.bits() * 1000) {
      auto root = base.root(k);
      if (!root)
        break;
      j *= k;
      base = odd_base(std::move(*root), within);
    }
  }
  return {base.value(), j};
}

// m = 2^t * o with o odd is a K-th power exactly where K divides t and o is
// a K-th power.
template <class Int>
std::optional<std::pair<Int, std::uint64_t>> smallest_root(Int value) {
  std::uint64_t const twos = [&] {
    if constexpr (std::is_same_v<Int, std::uint64_t>)
      return static_cast<std::uint64_t>(std::countr_zero(value));
    else
      return static_cast<std::uint64_t>(mp::lsb(value));
  }();
  value >>= twos;
  std::uint64_t k = twos;
  Int root(1);
  if (value != 1) {
    auto [odd, j] = odd_root(std::move(value), twos);
    k = twos == 0 ? j : std::gcd(j, twos);
    if (k <= 1)
      return std::nullopt;
    root = std::move(odd);
    if (j / k > 1) {
      if constexpr (std::is_same_v<Int, std::uint64_t>)
        root = *checked_power(root, j / k);
      else
        root = mp::pow(root, static_cast<unsigned>(j / k));
    }
  }
  if (k <= 1)
    return std::nullopt;
  root <<= twos / k;
  return std::pair{std::move(root), k};
}

// The last roots searched for integers past int64, per thread, so no state
// is shared: a power rebuilt from the same base (a derivative, a
// substitution, a parse) finds it here.
class recent_roots {
public:
  using result = std::optional<std::pair<big_int, std::uint64_t>>;

  template <class Search>
  result const &of(big_int const &value, Search const &search) {
    for (auto const &e : m_entries)
      if (e.used && e.value == value)
        return e.root;
    auto &e = m_entries[m_next];
    m_next = (m_next + 1) % m_entries.size();
    e = {true, value, search(value)};
    return e.root;
  }

private:
  struct entry {
    bool used = false;
    big_int value;
    result root;
  };
  std::array<entry, 8> m_entries;
  std::size_t m_next = 0;
};
} // namespace

std::optional<detail::integer_power>
detail::smallest_integer_root(scalar_number const &m) {
  if (auto const *i = std::get_if<std::int64_t>(&m.raw())) {
    if (*i < 4)
      return std::nullopt;
    auto const r = smallest_root(static_cast<std::uint64_t>(*i));
    if (!r)
      return std::nullopt;
    return integer_power{scalar_number(static_cast<std::int64_t>(r->first)),
                         static_cast<std::int64_t>(r->second)};
  }
  auto const *b = std::get_if<big_exact>(&m.raw());
  if (!b || !b->is_integer() || b->sign() <= 0)
    return std::nullopt;
  big_int const value = mp::numerator(to_big(*b));
  if (bits_of(value) > integer_root_bits)
    return std::nullopt;
  thread_local recent_roots recent;
  auto const &r = recent.of(
      value, [](big_int const &v) { return smallest_root<big_int>(v); });
  if (!r)
    return std::nullopt;
  return integer_power{scalar_number(canonical(big_q(r->first))),
                       static_cast<std::int64_t>(r->second)};
}

} // namespace numsim::tenscas
