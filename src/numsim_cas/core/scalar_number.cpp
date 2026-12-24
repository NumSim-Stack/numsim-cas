#include <numsim_cas/core/scalar_number.h>

#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <ostream>
#include <string_view>

namespace numsim::cas {

// ─── Rational normalization ──────────────────────────────────────

/// Normalize: GCD-reduce, ensure den > 0. Returns variant (int64 if den==1).
static scalar_number::variant_t normalize_rational(std::int64_t num,
                                                   std::int64_t den) {
  if (den == 0) {
    // Division by zero — fall back to double for inf/nan
    return static_cast<double>(num) / 0.0;
  }
  // INT64_MIN cannot be negated/abs'd — demote to double (#349)
  if (num == std::numeric_limits<std::int64_t>::min() ||
      den == std::numeric_limits<std::int64_t>::min()) {
    return static_cast<double>(num) / static_cast<double>(den);
  }
  if (num == 0) {
    return std::int64_t{0};
  }
  // Ensure den > 0
  if (den < 0) {
    num = -num;
    den = -den;
  }
  auto g = std::gcd(std::abs(num), den);
  num /= g;
  den /= g;
  if (den == 1) {
    return num;
  }
  return rational_t{num, den};
}

scalar_number::scalar_number(std::int64_t num, std::int64_t den)
    : v_(normalize_rational(num, den)) {}

scalar_number::scalar_number(rational_t r)
    : v_(normalize_rational(r.num, r.den)) {}

// ─── Helpers ─────────────────────────────────────────────────────

namespace {

template <class T>
constexpr bool is_cplx_v =
    std::is_same_v<std::decay_t<T>, std::complex<double>>;

template <class T>
constexpr bool is_rat_v = std::is_same_v<std::decay_t<T>, rational_t>;

template <class T> std::complex<double> to_complex(T const &v) {
  if constexpr (is_cplx_v<T>) {
    return v;
  } else if constexpr (is_rat_v<T>) {
    return std::complex<double>(
        static_cast<double>(v.num) / static_cast<double>(v.den), 0.0);
  } else {
    return std::complex<double>(static_cast<double>(v), 0.0);
  }
}

template <class T> double to_double(T const &v) {
  if constexpr (is_rat_v<T>) {
    return static_cast<double>(v.num) / static_cast<double>(v.den);
  } else {
    return static_cast<double>(v);
  }
}

template <class T> rational_t to_rational(T const &v) {
  if constexpr (is_rat_v<T>) {
    return v;
  } else {
    // T must be int64_t here
    return rational_t{static_cast<std::int64_t>(v), 1};
  }
}

// Promotion hierarchy: int64 → rational → double → complex
// Index: int64=0, double=1, complex=2, rational=3
// Promotion rank: int64=0, rational=1, double=2, complex=3
constexpr int promotion_rank(std::size_t variant_index) {
  // variant order: int64(0), double(1), complex(2), rational(3)
  constexpr int ranks[] = {0, 2, 3, 1};
  return ranks[variant_index];
}

template <class Op>
scalar_number::variant_t promote_binary(scalar_number::variant_t const &a,
                                        scalar_number::variant_t const &b,
                                        Op op) {
  return std::visit(
      [&](auto const &x, auto const &y) -> scalar_number::variant_t {
        using X = std::decay_t<decltype(x)>;
        using Y = std::decay_t<decltype(y)>;

        // promote to complex if either is complex
        if constexpr (is_cplx_v<X> || is_cplx_v<Y>) {
          return op(to_complex(x), to_complex(y));
        }
        // promote to double if either is double
        else if constexpr (std::is_same_v<X, double> ||
                           std::is_same_v<Y, double>) {
          return op(to_double(x), to_double(y));
        }
        // promote to rational if either is rational
        else if constexpr (is_rat_v<X> || is_rat_v<Y>) {
          return op(to_rational(x), to_rational(y));
        }
        // both int64
        else {
          return op(static_cast<std::int64_t>(x), static_cast<std::int64_t>(y));
        }
      },
      a, b);
}

// Overflow-checked int64 arithmetic (#349). MSVC has no
// __builtin_*_overflow, hence the manual fallbacks.
inline bool add_overflows(std::int64_t a, std::int64_t b, std::int64_t &r) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_add_overflow(a, b, &r);
#else
  constexpr auto mx = std::numeric_limits<std::int64_t>::max();
  constexpr auto mn = std::numeric_limits<std::int64_t>::min();
  if ((b > 0 && a > mx - b) || (b < 0 && a < mn - b))
    return true;
  r = a + b;
  return false;
#endif
}

inline bool sub_overflows(std::int64_t a, std::int64_t b, std::int64_t &r) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_sub_overflow(a, b, &r);
#else
  constexpr auto mx = std::numeric_limits<std::int64_t>::max();
  constexpr auto mn = std::numeric_limits<std::int64_t>::min();
  if ((b < 0 && a > mx + b) || (b > 0 && a < mn + b))
    return true;
  r = a - b;
  return false;
#endif
}

inline bool mul_overflows(std::int64_t a, std::int64_t b, std::int64_t &r) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_mul_overflow(a, b, &r);
#else
  constexpr auto mx = std::numeric_limits<std::int64_t>::max();
  constexpr auto mn = std::numeric_limits<std::int64_t>::min();
  if (a == 0 || b == 0) {
    r = 0;
    return false;
  }
  if (a == -1 && b == mn)
    return true;
  if (b == -1 && a == mn)
    return true;
  if (a > 0 ? (b > 0 ? a > mx / b : b < mn / a)
            : (b > 0 ? a < mn / b : a < mx / b))
    return true;
  r = a * b;
  return false;
#endif
}

inline double rat_to_double(rational_t const &r) {
  return static_cast<double>(r.num) / static_cast<double>(r.den);
}

// Rational arithmetic helpers. Overflowing intermediates demote to double
// instead of wrapping (UB) — value stays correct, exactness is lost (#349).
// The simplifier does not keep such a double for exact operands; see
// "Numbers that are not finite" in docs/definedness.md.
scalar_number::variant_t rat_add(rational_t a, rational_t b) {
  // a.num/a.den + b.num/b.den = (a.num*b.den + b.num*a.den) / (a.den*b.den)
  std::int64_t t1, t2, num, den;
  if (mul_overflows(a.num, b.den, t1) || mul_overflows(b.num, a.den, t2) ||
      add_overflows(t1, t2, num) || mul_overflows(a.den, b.den, den)) {
    return rat_to_double(a) + rat_to_double(b);
  }
  return normalize_rational(num, den);
}

scalar_number::variant_t rat_sub(rational_t a, rational_t b) {
  std::int64_t t1, t2, num, den;
  if (mul_overflows(a.num, b.den, t1) || mul_overflows(b.num, a.den, t2) ||
      sub_overflows(t1, t2, num) || mul_overflows(a.den, b.den, den)) {
    return rat_to_double(a) - rat_to_double(b);
  }
  return normalize_rational(num, den);
}

scalar_number::variant_t rat_mul(rational_t a, rational_t b) {
  // INT64_MIN cannot be abs'd for the gcd cross-cancel; it can arrive via
  // int->rational promotion, which skips normalization (review on #349)
  constexpr auto mn = std::numeric_limits<std::int64_t>::min();
  if (a.num == mn || b.num == mn || a.den == mn || b.den == mn) {
    return rat_to_double(a) * rat_to_double(b);
  }
  // Cross-cancel before multiplying to keep intermediates small
  auto g1 = std::gcd(std::abs(a.num), std::abs(b.den));
  auto g2 = std::gcd(std::abs(b.num), std::abs(a.den));
  std::int64_t num, den;
  if (mul_overflows(a.num / g1, b.num / g2, num) ||
      mul_overflows(a.den / g2, b.den / g1, den)) {
    return rat_to_double(a) * rat_to_double(b);
  }
  return normalize_rational(num, den);
}

scalar_number::variant_t rat_div(rational_t a, rational_t b) {
  if (b.num == 0) {
    // a / 0 → ±inf double, matching the int/int path (#349)
    return rat_to_double(a) / 0.0;
  }
  if (b.num == std::numeric_limits<std::int64_t>::min()) {
    return rat_to_double(a) / rat_to_double(b);
  }
  return rat_mul(a, {b.den, b.num});
}

} // anonymous namespace

// ─── Arithmetic ──────────────────────────────────────────────────

scalar_number operator+(scalar_number const &a, scalar_number const &b) {
  return scalar_number(promote_binary(a.v_, b.v_, [](auto x, auto y) {
    using T = std::decay_t<decltype(x)>;
    if constexpr (is_rat_v<T>) {
      return rat_add(x, y);
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
      std::int64_t r;
      if (add_overflows(x, y, r))
        return scalar_number::variant_t{static_cast<double>(x) +
                                        static_cast<double>(y)};
      return scalar_number::variant_t{r};
    } else {
      return scalar_number::variant_t{x + y};
    }
  }));
}

scalar_number operator-(scalar_number const &a, scalar_number const &b) {
  return scalar_number(promote_binary(a.v_, b.v_, [](auto x, auto y) {
    using T = std::decay_t<decltype(x)>;
    if constexpr (is_rat_v<T>) {
      return rat_sub(x, y);
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
      std::int64_t r;
      if (sub_overflows(x, y, r))
        return scalar_number::variant_t{static_cast<double>(x) -
                                        static_cast<double>(y)};
      return scalar_number::variant_t{r};
    } else {
      return scalar_number::variant_t{x - y};
    }
  }));
}

scalar_number operator*(scalar_number const &a, scalar_number const &b) {
  return scalar_number(promote_binary(a.v_, b.v_, [](auto x, auto y) {
    using T = std::decay_t<decltype(x)>;
    if constexpr (is_rat_v<T>) {
      return rat_mul(x, y);
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
      std::int64_t r;
      if (mul_overflows(x, y, r))
        return scalar_number::variant_t{static_cast<double>(x) *
                                        static_cast<double>(y)};
      return scalar_number::variant_t{r};
    } else {
      return scalar_number::variant_t{x * y};
    }
  }));
}

scalar_number operator/(scalar_number const &a, scalar_number const &b) {
  return scalar_number(promote_binary(a.v_, b.v_, [](auto x, auto y) {
    using T = std::decay_t<decltype(x)>;
    if constexpr (is_rat_v<T>) {
      return rat_div(x, y);
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
      // int / int → rational (exact)
      return normalize_rational(x, y);
    } else {
      return scalar_number::variant_t{x / y};
    }
  }));
}

scalar_number operator-(scalar_number const &a) {
  return scalar_number(std::visit(
      [](auto const &x) -> scalar_number::variant_t {
        using T = std::decay_t<decltype(x)>;
        if constexpr (is_rat_v<T>) {
          if (x.num == std::numeric_limits<std::int64_t>::min())
            return -rat_to_double(x);
          return rational_t{-x.num, x.den};
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
          if (x == std::numeric_limits<std::int64_t>::min())
            return -static_cast<double>(x);
          return -x;
        } else {
          return -x;
        }
      },
      a.v_));
}

// ─── I/O ─────────────────────────────────────────────────────────

std::ostream &write_number(std::ostream &os, scalar_number const &value,
                           number_format format) {
  std::visit(
      [&](auto const &val) {
        using T = std::decay_t<decltype(val)>;
        if constexpr (is_rat_v<T>) {
          os << val.num << "/" << val.den;
        } else if constexpr (std::is_same_v<T, double>) {
          std::array<char, 32> buf{};
          auto [end, ec] =
              std::to_chars(buf.data(), buf.data() + buf.size() - 2, val);
          std::string_view const digits(buf.data(), end);
          if (format.mark_whole_double && std::isfinite(val) &&
              digits.find_first_of(".e") == std::string_view::npos) {
            *end++ = '.';
            *end++ = '0';
          }
          os << std::string_view(buf.data(), end);
        } else {
          os << val;
        }
      },
      value.raw());
  return os;
}

// The form that parse reads back to the same number.
std::ostream &operator<<(std::ostream &os, scalar_number const &a) {
  return write_number(os, a, number_format{});
}

// ─── Comparison ──────────────────────────────────────────────────

bool operator==(scalar_number const &a, scalar_number const &b) {
  int ra = promotion_rank(a.v_.index());
  int rb = promotion_rank(b.v_.index());

  // Same promotion rank: compare directly
  if (ra == rb) {
    return std::visit(
        [](auto const &x, auto const &y) -> bool {
          using X = std::decay_t<decltype(x)>;
          using Y = std::decay_t<decltype(y)>;
          if constexpr (std::is_same_v<X, Y>) {
            if constexpr (is_rat_v<X>) {
              return x.num == y.num && x.den == y.den;
            } else {
              return x == y;
            }
          } else {
            // int vs int (shouldn't happen since same rank), but handle
            return false;
          }
        },
        a.v_, b.v_);
  }

  // Cross-rank comparison: promote to common type
  return std::visit(
      [](auto const &x, auto const &y) -> bool {
        using X = std::decay_t<decltype(x)>;
        using Y = std::decay_t<decltype(y)>;
        if constexpr (is_cplx_v<X> || is_cplx_v<Y>) {
          return to_complex(x) == to_complex(y);
        } else if constexpr (std::is_same_v<X, double> ||
                             std::is_same_v<Y, double>) {
          return to_double(x) == to_double(y);
        } else if constexpr (is_rat_v<X> || is_rat_v<Y>) {
          auto rx = to_rational(x);
          auto ry = to_rational(y);
          return rx.num == ry.num && rx.den == ry.den;
        } else {
          return static_cast<double>(x) == static_cast<double>(y);
        }
      },
      a.v_, b.v_);
}

namespace {
// Compare two rationals safely against int64 overflow in the
// cross-multiplication. With both denominators positive (rational_t
// invariant) the inequality `a.num/a.den < b.num/b.den` is equivalent
// to `a.num*b.den < b.num*a.den`, but each product can overflow int64
// for numerator/denominator pairs near 2^63. (#142)
//
// __int128 path: GCC/Clang. Exact, no precision loss, single multiply.
// long-double fallback: MSVC. Correct for the typical small-rational
// CAS use case (≤ ~2^53 magnitude); loses precision beyond that.
bool rat_less(rational_t a, rational_t b) {
#if defined(__SIZEOF_INT128__)
  __int128 lhs = static_cast<__int128>(a.num) * b.den;
  __int128 rhs = static_cast<__int128>(b.num) * a.den;
  return lhs < rhs;
#else
  return static_cast<long double>(a.num) * static_cast<long double>(b.den) <
         static_cast<long double>(b.num) * static_cast<long double>(a.den);
#endif
}
} // namespace

// Same promotion rules as operator==, so equal values are incomparable and
// unequal values are ordered. Ordering by variant alternative instead would
// separate values that compare equal (int 2 before double 2.0).
// NaN sorts after every number so the order stays a strict weak ordering;
// numeric_less keeps IEEE semantics, where every NaN comparison is false.
bool operator<(scalar_number const &a, scalar_number const &b) {
  auto is_nan = [](scalar_number const &n) {
    return std::visit(
        [](auto const &x) {
          using X = std::decay_t<decltype(x)>;
          if constexpr (is_cplx_v<X>) {
            return std::isnan(x.real()) || std::isnan(x.imag());
          } else if constexpr (std::is_same_v<X, double>) {
            return std::isnan(x) != 0;
          } else {
            return false;
          }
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
  return std::visit(
      [](auto const &x, auto const &y) -> bool {
        using X = std::decay_t<decltype(x)>;
        using Y = std::decay_t<decltype(y)>;
        if constexpr (is_cplx_v<X> || is_cplx_v<Y>) {
          auto cx = to_complex(x);
          auto cy = to_complex(y);
          if (cx.real() != cy.real())
            return cx.real() < cy.real();
          return cx.imag() < cy.imag();
        } else if constexpr (std::is_same_v<X, double> ||
                             std::is_same_v<Y, double>) {
          return to_double(x) < to_double(y);
        } else if constexpr (is_rat_v<X> || is_rat_v<Y>) {
          return rat_less(to_rational(x), to_rational(y));
        } else {
          return static_cast<std::int64_t>(x) < static_cast<std::int64_t>(y);
        }
      },
      a.v_, b.v_);
}

// ─── Misc ────────────────────────────────────────────────────────

scalar_number scalar_number::abs() const noexcept {
  return std::visit(
      [](auto const &x) -> scalar_number {
        using T = std::decay_t<decltype(x)>;

        if constexpr (std::is_same_v<T, std::int64_t>) {
          // avoid overflow on INT64_MIN
          if (x == std::numeric_limits<std::int64_t>::min()) {
            return scalar_number(std::fabs(static_cast<double>(x)));
          }
          return scalar_number(x < 0 ? -x : x);
        } else if constexpr (std::is_same_v<T, double>) {
          return scalar_number(std::fabs(x));
        } else if constexpr (is_rat_v<T>) {
          return scalar_number(rational_t{x.num < 0 ? -x.num : x.num, x.den});
        } else { // std::complex<double>
          return scalar_number(std::abs(x));
        }
      },
      v_);
}

// ─── Pow ──────────────────────────────────────────────────────────

std::optional<scalar_number> pow(scalar_number const &base,
                                 scalar_number const &exp) {
  // Extract integer exponent from the variant.
  std::optional<std::int64_t> int_exp;
  bool double_exp = false;
  std::visit(
      [&](auto const &v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::int64_t>) {
          int_exp = v;
        } else if constexpr (is_rat_v<T>) {
          if (v.den == 1)
            int_exp = v.num;
        } else if constexpr (std::is_same_v<T, double>) {
          // A whole value strictly inside the int64 range folds like an
          // integer exponent; the result is then a double.
          constexpr double limit = 9223372036854775808.0; // 2^63
          if (v == std::floor(v) && v > -limit && v < limit) {
            int_exp = static_cast<std::int64_t>(v);
            double_exp = true;
          }
        }
        // non-whole double, complex → not folded
      },
      exp.raw());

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

  // base == 0 && n < 0 → division by zero
  if (base == scalar_number{0}) {
    if (n < 0)
      return std::nullopt;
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

  // Compute |n| via repeated squaring
  bool negative = n < 0;
  // 0u - unsigned(n) computes |n| without the signed negation that is UB
  // for INT64_MIN (round-2 review)
  std::uint64_t abs_n = negative
                            ? std::uint64_t{0} - static_cast<std::uint64_t>(n)
                            : static_cast<std::uint64_t>(n);

  scalar_number result{1};
  scalar_number b = base;
  while (abs_n > 0) {
    if (abs_n & 1)
      result = result * b;
    b = b * b;
    abs_n >>= 1;
  }

  if (negative)
    result = scalar_number{1} / result;

  // An exact base is raised exactly and rounds once in promote; if the loop
  // overflowed into a double, std::pow rounds once instead.
  if (double_exp && is_exact(base) && !is_exact(result)) {
    auto const *i = std::get_if<std::int64_t>(&base.raw());
    double const d = i ? static_cast<double>(*i)
                       : rat_to_double(std::get<rational_t>(base.raw()));
    return scalar_number(std::pow(d, static_cast<double>(n)));
  }

  return promote(result);
}

} // namespace numsim::cas
