#include <numsim_tenscas/core/limit_algebra.h>
#include <numsim_tenscas/core/limit_sign.h>

#include <algorithm>
#include <cmath>

namespace numsim::tenscas {

namespace {

using dir = limit_result::direction;
using gtype = growth_rate::type;

bool is_infinite(dir d) {
  return d == dir::pos_infinity || d == dir::neg_infinity;
}

bool is_finite(dir d) {
  return d == dir::zero || d == dir::finite_positive ||
         d == dir::finite_negative;
}

bool is_positive(dir d) {
  return d == dir::pos_infinity || d == dir::finite_positive;
}

bool is_negative(dir d) {
  return d == dir::neg_infinity || d == dir::finite_negative;
}

dir flip_sign(dir d) {
  switch (d) {
  case dir::pos_infinity:
    return dir::neg_infinity;
  case dir::neg_infinity:
    return dir::pos_infinity;
  case dir::finite_positive:
    return dir::finite_negative;
  case dir::finite_negative:
    return dir::finite_positive;
  default:
    return d;
  }
}

// Compare growth rates: return >0 if a grows faster, <0 if b grows faster, 0
// if same
int compare_growth(growth_rate a, growth_rate b) {
  // Order: constant < logarithmic < polynomial < exponential
  auto rank = [](gtype t) -> int {
    switch (t) {
    case gtype::constant:
      return 0;
    case gtype::logarithmic:
      return 1;
    case gtype::polynomial:
      return 2;
    case gtype::exponential:
      return 3;
    case gtype::unknown:
      return -1;
    }
    return -1;
  };

  int ra = rank(a.rate);
  int rb = rank(b.rate);
  if (ra != rb)
    return ra - rb;

  // Same rate type: compare exponents
  if (a.exponent > b.exponent)
    return 1;
  if (a.exponent < b.exponent)
    return -1;
  return 0;
}

bool is_unknown(growth_rate r) { return r.rate == gtype::unknown; }

// An unknown rate is absorbing: it may be faster than any known one.
growth_rate faster_growth(growth_rate a, growth_rate b) {
  if (is_unknown(a) || is_unknown(b))
    return {gtype::unknown, 0.0};
  return compare_growth(a, b) >= 0 ? a : b;
}

// exp of a linearly growing argument grows exponentially; exp(x^a) for
// a != 1 is sub- or super-exponential, and other rates leave it unknown.
growth_rate exp_rate(growth_rate arg) {
  if (arg.rate == gtype::polynomial && arg.exponent == 1.0)
    return {gtype::exponential, 1.0};
  return {gtype::unknown, 0.0};
}

// log, asinh and acosh of a power grow logarithmically.
growth_rate log_rate(growth_rate arg) {
  if (arg.rate == gtype::polynomial && arg.exponent > 0)
    return {gtype::logarithmic, 1.0};
  return {gtype::unknown, 0.0};
}

} // namespace

limit_result limit_algebra::combine_add(limit_result a, limit_result b) {
  // Propagate indeterminate/unknown
  if (a.dir == dir::indeterminate || b.dir == dir::indeterminate)
    return {dir::indeterminate};
  if (a.dir == dir::unknown || b.dir == dir::unknown)
    return {dir::unknown};

  // zero is additive identity
  if (a.dir == dir::zero)
    return b;
  if (b.dir == dir::zero)
    return a;

  // inf + inf (same sign): infinity with faster growth
  if (a.dir == dir::pos_infinity && b.dir == dir::pos_infinity)
    return {dir::pos_infinity, faster_growth(a.rate, b.rate)};
  if (a.dir == dir::neg_infinity && b.dir == dir::neg_infinity)
    return {dir::neg_infinity, faster_growth(a.rate, b.rate)};

  // inf - inf: indeterminate
  if (is_infinite(a.dir) && is_infinite(b.dir))
    return {dir::indeterminate};

  // inf + finite: infinity dominates (keep same rate)
  if (is_infinite(a.dir) && is_finite(b.dir))
    return a;
  if (is_finite(a.dir) && is_infinite(b.dir))
    return b;

  // finite + finite: the sign is known only when both signs agree
  if (a.dir == dir::finite_positive && b.dir == dir::finite_positive)
    return {dir::finite_positive};
  if (a.dir == dir::finite_negative && b.dir == dir::finite_negative)
    return {dir::finite_negative};
  return {dir::unknown};
}

limit_result limit_algebra::combine_mul(limit_result a, limit_result b) {
  // Propagate indeterminate/unknown
  if (a.dir == dir::indeterminate || b.dir == dir::indeterminate)
    return {dir::indeterminate};
  if (a.dir == dir::unknown || b.dir == dir::unknown)
    return {dir::unknown};

  // zero * anything
  if (a.dir == dir::zero && b.dir == dir::zero)
    return {dir::zero};
  if (a.dir == dir::zero && is_finite(b.dir))
    return {dir::zero};
  if (is_finite(a.dir) && b.dir == dir::zero)
    return {dir::zero};
  // 0 * inf: indeterminate
  if (a.dir == dir::zero && is_infinite(b.dir))
    return {dir::indeterminate};
  if (is_infinite(a.dir) && b.dir == dir::zero)
    return {dir::indeterminate};

  // Determine result sign
  bool result_positive = (is_positive(a.dir) == is_positive(b.dir)) ||
                         (is_negative(a.dir) == is_negative(b.dir));

  // inf * inf: larger infinity
  if (is_infinite(a.dir) && is_infinite(b.dir)) {
    growth_rate combined{};
    auto const either = [&](gtype t) {
      return a.rate.rate == t || b.rate.rate == t;
    };
    // x*log(x) lies between x and every higher power: no rate describes it
    if (is_unknown(a.rate) || is_unknown(b.rate) ||
        (either(gtype::polynomial) && either(gtype::logarithmic))) {
      combined = {gtype::unknown, 0.0};
    } else if (a.rate.rate == gtype::polynomial &&
               b.rate.rate == gtype::polynomial) {
      combined = {gtype::polynomial, a.rate.exponent + b.rate.exponent};
    } else if (a.rate.rate == gtype::logarithmic &&
               b.rate.rate == gtype::logarithmic) {
      combined = {gtype::logarithmic, a.rate.exponent + b.rate.exponent};
    } else if (a.rate.rate == gtype::exponential &&
               b.rate.rate == gtype::exponential) {
      combined = {gtype::exponential,
                  std::max(a.rate.exponent, b.rate.exponent)};
    } else if (either(gtype::exponential)) {
      // a slower factor does not change the class: x^3*exp(x) is exponential
      combined = a.rate.rate == gtype::exponential ? a.rate : b.rate;
    } else {
      combined = faster_growth(a.rate, b.rate);
    }
    return {result_positive ? dir::pos_infinity : dir::neg_infinity, combined};
  }

  // inf * finite_nonzero: infinity (same rate)
  if (is_infinite(a.dir) && is_finite(b.dir)) {
    return {result_positive ? dir::pos_infinity : dir::neg_infinity, a.rate};
  }
  if (is_finite(a.dir) && is_infinite(b.dir)) {
    return {result_positive ? dir::pos_infinity : dir::neg_infinity, b.rate};
  }

  // finite * finite: finite
  if (is_positive(a.dir) == is_positive(b.dir))
    return {dir::finite_positive};
  return {dir::finite_negative};
}

limit_result limit_algebra::apply_neg(limit_result a) {
  if (a.dir == dir::indeterminate || a.dir == dir::unknown)
    return a;
  return {flip_sign(a.dir), a.rate};
}

limit_result limit_algebra::apply_log(limit_result a, bool zero_from_above,
                                      bool vanishes_like_power) {
  if (a.dir == dir::indeterminate || a.dir == dir::unknown)
    return a;

  switch (a.dir) {
  case dir::zero:
    // log(0+) = -inf; log is undefined when approached from below
    if (!zero_from_above)
      return {dir::unknown};
    if (!vanishes_like_power)
      return {dir::neg_infinity, {gtype::unknown, 0.0}};
    return {dir::neg_infinity, {gtype::logarithmic, 1.0}};
  case dir::pos_infinity:
    return {dir::pos_infinity, log_rate(a.rate)};
  default:
    // log(c) has no provable sign for finite positive c (negative below 1,
    // zero at 1); for a negative value or -inf it is undefined in the reals
    return {dir::unknown};
  }
}

limit_result limit_algebra::apply_pow(limit_result base, limit_result exponent,
                                      bool zero_from_above,
                                      std::optional<double> degree) {
  if (base.dir == dir::indeterminate || exponent.dir == dir::indeterminate)
    return {dir::indeterminate};
  if (base.dir == dir::unknown || exponent.dir == dir::unknown)
    return {dir::unknown};

  // Only handle constant/finite exponents for now
  if (is_finite(exponent.dir) || exponent.dir == dir::zero) {
    if (exponent.dir == dir::zero) {
      // c^0 = 1 for finite positive c; for c < 0 the real power c^t is
      // undefined off the rationals, and 0^0 / inf^0 are indeterminate
      if (base.dir == dir::finite_positive)
        return {dir::finite_positive};
      if (base.dir == dir::zero || is_infinite(base.dir))
        return {dir::indeterminate};
      return {dir::unknown};
    }

    bool exp_positive = is_positive(exponent.dir);

    switch (base.dir) {
    case dir::zero:
      if (exp_positive) {
        // 0^(+c) = 0
        return {dir::zero};
      } else {
        // 0^(-c) = +inf when the base stays positive; the exponent's
        // magnitude is unknown, so the growth rate is too
        if (!zero_from_above)
          return {dir::unknown};
        return {dir::pos_infinity, {gtype::unknown, 0.0}};
      }
    case dir::finite_positive:
      // finite_pos ^ finite = finite_pos
      return {dir::finite_positive};
    case dir::finite_negative:
      // finite_neg ^ finite: sign depends on exponent, treat as unknown
      return {dir::unknown};
    case dir::pos_infinity:
      if (exp_positive) {
        // (x^d)^c grows like x^(d*c); other rates and exponents stay unknown
        if (degree && base.rate.rate == gtype::polynomial)
          return {dir::pos_infinity,
                  {gtype::polynomial, base.rate.exponent * *degree}};
        return {dir::pos_infinity, {gtype::unknown, 0.0}};
      } else {
        // (+inf)^(-c) = 0
        return {dir::zero};
      }
    case dir::neg_infinity:
      // (-inf)^c: sign depends on parity, treat as unknown
      [[fallthrough]];
    default:
      return {dir::unknown};
    }
  }

  // Infinite exponent cases
  if (base.dir == dir::finite_positive) {
    // c^(+inf) or c^(-inf): depends on whether c > 1 or c < 1
    // Can't determine without knowing the actual value
    return {dir::unknown};
  }

  // inf^inf etc: complex
  return {dir::unknown};
}

limit_result limit_algebra::apply_real_pow(
    limit_result base, limit_result exponent, int base_sign,
    std::optional<std::int64_t> int_exponent, std::optional<double> degree) {
  // an even integer power is nonnegative from either side
  bool const even = int_exponent && *int_exponent % 2 == 0;
  // a non-integer power of a base that may reach zero from below is NaN
  if (base.dir == dir::zero && base_sign <= 0 && !int_exponent)
    return {dir::unknown};
  // an odd negative power of a base staying below zero diverges downwards
  if (base.dir == dir::zero && base_sign == -limit_sign::strictly &&
      int_exponent && *int_exponent < 0 && !even)
    return {dir::neg_infinity, {gtype::unknown, 0.0}};
  return apply_pow(base, exponent, base_sign > 0 || even, degree);
}

limit_result limit_algebra::apply_sqrt(limit_result a, bool zero_from_above) {
  if (a.dir == dir::indeterminate || a.dir == dir::unknown)
    return a;

  switch (a.dir) {
  case dir::zero:
    // sqrt is NaN along an approach to zero from below
    if (!zero_from_above)
      return {dir::unknown};
    return {dir::zero};
  case dir::finite_positive:
    return {dir::finite_positive};
  case dir::finite_negative:
    return {dir::unknown}; // sqrt of negative
  case dir::pos_infinity: {
    // sqrt(+inf) = +inf, but slower: x^p -> x^(p/2), log^p -> log^(p/2)
    growth_rate rate = a.rate;
    if (rate.rate == gtype::polynomial || rate.rate == gtype::logarithmic) {
      rate.exponent /= 2.0;
    }
    return {dir::pos_infinity, rate};
  }
  case dir::neg_infinity:
    // sqrt of negative
    [[fallthrough]];
  default:
    return {dir::unknown};
  }
}

limit_result limit_algebra::apply_abs(limit_result a) {
  if (a.dir == dir::indeterminate || a.dir == dir::unknown)
    return a;

  switch (a.dir) {
  case dir::zero:
    return {dir::zero};
  case dir::finite_positive:
  case dir::finite_negative:
    return {dir::finite_positive};
  case dir::pos_infinity:
  case dir::neg_infinity:
    return {dir::pos_infinity, a.rate};
  default:
    return {dir::unknown};
  }
}

limit_result limit_algebra::apply_reciprocal(limit_result a,
                                             bool zero_from_above) {
  if (a.dir == dir::indeterminate || a.dir == dir::unknown)
    return a;

  switch (a.dir) {
  case dir::zero:
    // 1/0+ = +inf (polynomial, degree 1)
    if (!zero_from_above)
      return {dir::unknown};
    return {dir::pos_infinity, {gtype::polynomial, 1.0}};
  case dir::finite_positive:
    return {dir::finite_positive};
  case dir::finite_negative:
    return {dir::finite_negative};
  case dir::pos_infinity:
  case dir::neg_infinity:
    // 1/inf = 0
    return {dir::zero};
  default:
    return {dir::unknown};
  }
}

limit_result limit_algebra::apply_exp(limit_result a) {
  if (a.dir == dir::indeterminate || a.dir == dir::unknown)
    return a;

  switch (a.dir) {
  case dir::zero:
    // exp(0) = 1
  case dir::finite_positive:
  case dir::finite_negative:
    // exp(finite) = finite positive
    return {dir::finite_positive};
  case dir::pos_infinity:
    return {dir::pos_infinity, exp_rate(a.rate)};
  case dir::neg_infinity:
    // exp(-inf) = 0
    return {dir::zero};
  default:
    return {dir::unknown};
  }
}

// sinh keeps the direction of its argument and grows like exp at ±inf.
limit_result limit_algebra::apply_sinh(limit_result a) {
  switch (a.dir) {
  case dir::indeterminate:
  case dir::zero:
  case dir::finite_positive:
  case dir::finite_negative:
    return {a.dir};
  case dir::pos_infinity:
  case dir::neg_infinity:
    return {a.dir, exp_rate(a.rate)};
  default:
    return {dir::unknown};
  }
}

// cosh >= 1 is even and grows like exp at ±inf.
limit_result limit_algebra::apply_cosh(limit_result a) {
  switch (a.dir) {
  case dir::indeterminate:
    return a;
  case dir::zero:
  case dir::finite_positive:
  case dir::finite_negative:
    return {dir::finite_positive};
  case dir::pos_infinity:
  case dir::neg_infinity:
    return {dir::pos_infinity, exp_rate(a.rate)};
  default:
    return {dir::unknown};
  }
}

limit_result limit_algebra::apply_tanh(limit_result a) {
  switch (a.dir) {
  case dir::indeterminate:
    return a;
  case dir::zero:
    return {dir::zero};
  case dir::finite_positive:
  case dir::pos_infinity:
    return {dir::finite_positive};
  case dir::finite_negative:
  case dir::neg_infinity:
    return {dir::finite_negative};
  default:
    return {dir::unknown};
  }
}

// asinh is odd and increasing; it keeps the sign and grows like log at ±inf.
limit_result limit_algebra::apply_asinh(limit_result a) {
  switch (a.dir) {
  case dir::zero:
  case dir::finite_positive:
  case dir::finite_negative:
    return {a.dir};
  case dir::pos_infinity:
  case dir::neg_infinity:
    return {a.dir, log_rate(a.rate)};
  default:
    return a;
  }
}

// acosh grows like log at +inf; a finite argument may lie below 1, where it
// has no value.
limit_result limit_algebra::apply_acosh(limit_result a) {
  if (a.dir == dir::indeterminate)
    return a;
  if (a.dir == dir::pos_infinity)
    return {dir::pos_infinity, log_rate(a.rate)};
  return {dir::unknown};
}

// atanh(0) = 0; a finite argument may lie at or beyond ±1.
limit_result limit_algebra::apply_atanh(limit_result a) {
  if (a.dir == dir::indeterminate)
    return a;
  if (a.dir == dir::zero)
    return {dir::zero};
  return {dir::unknown};
}

// hypot1(a) = sqrt(a^2 + 1) >= 1, even; it grows like |a| at ±inf.
limit_result limit_algebra::apply_hypot1(limit_result a) {
  switch (a.dir) {
  case dir::zero:
  case dir::finite_positive:
  case dir::finite_negative:
    return {dir::finite_positive};
  case dir::pos_infinity:
  case dir::neg_infinity:
    return {dir::pos_infinity, a.rate};
  default:
    return a;
  }
}

} // namespace numsim::tenscas
