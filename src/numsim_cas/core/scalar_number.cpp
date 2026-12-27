#include <numsim_cas/core/scalar_number.h>

#include "big_rational.h"
#include <numsim_cas/core/number_text.h>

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

namespace numsim::cas {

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

double big_exact::frexp(std::int64_t &exponent) const {
  auto const &q = value().value;
  big_int const &n = boost::multiprecision::numerator(q);
  big_int const &d = boost::multiprecision::denominator(q);
  big_int const magnitude = boost::multiprecision::abs(n);
  auto const shift =
      static_cast<std::int64_t>(boost::multiprecision::msb(magnitude)) -
      static_cast<std::int64_t>(boost::multiprecision::msb(d));
  // q / 2^shift lies in (1/2, 2), well inside the double range.
  big_q const scaled =
      shift >= 0 ? big_q(n, big_int(d << static_cast<unsigned>(shift)))
                 : big_q(big_int(n << static_cast<unsigned>(-shift)), d);
  int k = 0;
  double const m =
      std::frexp(nearest_double(boost::multiprecision::numerator(scaled),
                                boost::multiprecision::denominator(scaled)),
                 &k);
  exponent = shift + k;
  return m;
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

  if (base == scalar_number{0}) {
    if (n < 0)
      return std::nullopt; // division by zero
    if (n == 0)
      return promote(scalar_number{1}); // 0^0 = 1 by convention
    return promote(scalar_number{0});
  }

  if (n == 0)
    return promote(scalar_number{1});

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

} // namespace numsim::cas
