#ifndef NUMERICALDIFFTEST_H
#define NUMERICALDIFFTEST_H

// Curated numerical-diff golden tests (#85).
//
// The fuzz tests (FuzzyScalarDiffTest, FuzzyTensorDiffTest) cover
// random smooth expressions and reproduce well under random seeds.
// What they DON'T give:
//   1. Named regression coverage per operator family.
//   2. Coverage of non-smooth operators (max/min, macauley, abs,
//      if_then_else, comparisons) at smooth points, where the
//      symbolic differentiation rule must still produce a result
//      that matches central difference.
//
// This file fills both gaps with deterministic, named tests.

#include "NumericalDiffHelpers.h"
#include "ScalarFixture.h"

#include <numsim_tenscas/scalar/scalar_program.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace numsim::tenscas::numerical_diff_test {

// Inherit the well-stocked fixture from ScalarFixture.h:
// gives us x, y, z, a, b, c, d, _1, _2, _3 etc.
struct NumericalDiffFixture : ScalarFixture {};

// ─── Polynomial ────────────────────────────────────────────────────
// d/dx (x^3 - 2x + 1) = 3 x^2 - 2.  Exact polynomial derivative;
// central difference is also exact up to round-off, so this acts as
// a sanity probe on the harness itself.
TEST_F(NumericalDiffFixture, Polynomial) {
  auto e = x * x * x - _2 * x + _1;
  EXPECT_DIFF_MATCHES(e, x, 0.7);
  EXPECT_DIFF_MATCHES(e, x, -1.3);
  EXPECT_DIFF_MATCHES(e, x, 2.5);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
}

// ─── Trigonometric ─────────────────────────────────────────────────
TEST_F(NumericalDiffFixture, Sin) {
  auto e = sin(x);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 0.7);
  EXPECT_DIFF_MATCHES(e, x, 1.5);
  EXPECT_DIFF_MATCHES(e, x, -2.3);
}

TEST_F(NumericalDiffFixture, Cos) {
  auto e = cos(x);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 0.7);
  EXPECT_DIFF_MATCHES(e, x, 1.5);
  EXPECT_DIFF_MATCHES(e, x, -2.3);
}

// Tan is checked away from its singularities at ±π/2.
TEST_F(NumericalDiffFixture, Tan) {
  auto e = tan(x);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 0.4);
  EXPECT_DIFF_MATCHES(e, x, -0.6);
  EXPECT_DIFF_MATCHES(e, x, 1.0);
}

// ─── Inverse trigonometric ─────────────────────────────────────────
// Inverse trig at points within their domain — well-behaved.
// Use 5-point near the domain edge because the 2nd derivative blows
// up there, eating the 2-point truncation budget.
TEST_F(NumericalDiffFixture, Asin) {
  auto e = asin(x);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, -0.7);
  EXPECT_DIFF_MATCHES_5PT(e, x, 0.95);
}

TEST_F(NumericalDiffFixture, Acos) {
  auto e = acos(x);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, -0.7);
  EXPECT_DIFF_MATCHES_5PT(e, x, 0.95);
}

TEST_F(NumericalDiffFixture, Atan) {
  auto e = atan(x);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 1.7);
  EXPECT_DIFF_MATCHES(e, x, -3.5);
  EXPECT_DIFF_MATCHES(e, x, 12.0);
}

// ─── Exp / log / sqrt ──────────────────────────────────────────────
TEST_F(NumericalDiffFixture, Exp) {
  auto e = exp(x);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 1.5);
  EXPECT_DIFF_MATCHES(e, x, -2.0);
}

TEST_F(NumericalDiffFixture, Log) {
  // Domain x > 0; pick well clear of 0.
  auto e = log(x);
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, 1.0);
  EXPECT_DIFF_MATCHES(e, x, 4.7);
}

TEST_F(NumericalDiffFixture, Sqrt) {
  // Pick well clear of 0, where d/dx sqrt is unbounded.
  auto e = sqrt(x);
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, 2.0);
  EXPECT_DIFF_MATCHES(e, x, 9.0);
}

// ─── Power ─────────────────────────────────────────────────────────
TEST_F(NumericalDiffFixture, PowIntegerExponent) {
  auto e = pow(x, _3); // d/dx = 3 x^2
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, -1.7);
  EXPECT_DIFF_MATCHES(e, x, 2.0);
}

TEST_F(NumericalDiffFixture, PowFractionalExponent) {
  // x^1.5 — derivative is 1.5 x^0.5 — domain x ≥ 0.
  auto half3 = make_scalar_constant(1.5);
  auto e = pow(x, half3);
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, 2.0);
  EXPECT_DIFF_MATCHES(e, x, 9.0);
}

// ─── Zero base ─────────────────────────────────────────────────────
// 0^h is 0 for h > 0, 1 at h = 0 and undefined for h < 0: its derivative
// is 0 for h > 0 and has no value at h <= 0.
TEST_F(NumericalDiffFixture, PowZeroBaseIsFlatForPositiveExponent) {
  for (auto const &zero :
       {make_scalar_constant(0), make_scalar_constant(0.0)}) {
    auto const d = diff(pow(zero, x), x);
    EXPECT_EQ(eval_at(d, x, 0.7), 0.0) << to_string(d);
    EXPECT_EQ(eval_at(d, x, std::numeric_limits<double>::infinity()), 0.0);
    for (double const x0 : {1e-3, 0.7, 1.0, 2.5, 40.0})
      EXPECT_DIFF_MATCHES(pow(zero, x), x, x0);
    EXPECT_DIFF_MATCHES(pow(zero, _2 * x - _1), x, 0.9);
    EXPECT_DIFF_MATCHES(pow(zero, x * x + _1), x, 0.0);
    EXPECT_DIFF_MATCHES(pow(zero, x * x + _1), x, -1.3);
    EXPECT_DIFF_MATCHES(sin(x) + pow(zero, exp(x)), x, -0.4);
  }
  EXPECT_EQ(to_string(diff(pow(make_scalar_constant(0), x), x)), "pow(0,x)/x");
}

TEST_F(NumericalDiffFixture, PowZeroBaseHasNoDerivativeAtNonPositiveExponent) {
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  for (auto const &zero :
       {make_scalar_constant(0), make_scalar_constant(0.0)}) {
    auto const d = diff(pow(zero, x), x);
    for (double const x0 : {0.0, -0.0, -0.5, -1.0, -inf, nan})
      EXPECT_FALSE(std::isfinite(eval_at(d, x, x0)))
          << to_string(d) << " at " << x0;
    auto const shifted = diff(pow(zero, x - _1), x);
    for (double const x0 : {1.0, 0.5, -2.0})
      EXPECT_FALSE(std::isfinite(eval_at(shifted, x, x0)))
          << to_string(shifted) << " at " << x0;
    EXPECT_EQ(eval_at(shifted, x, 2.0), 0.0) << to_string(shifted);
  }
}

// ─── Base zero only at evaluation ──────────────────────────────────
// a^h with a constant in x keeps the log rule a^h * log(a) * dh. At a = 0 that
// is 0 * -inf: the derivative is undefined there, never a finite value, and so
// are the higher and mixed derivatives built from it.
namespace symbol_base_test {
// The value at the point from the evaluator and from scalar_program.
inline std::pair<double, double> values(scalar_expr const &e,
                                        std::vector<scalar_expr> const &in,
                                        std::vector<double> const &point) {
  scalar_evaluator<double> ev;
  for (std::size_t i = 0; i < in.size(); ++i)
    ev.set(in[i], point[i]);
  scalar_program const program({e}, in);
  return {ev.apply(e), program(point)[0]};
}
} // namespace symbol_base_test

TEST_F(NumericalDiffFixture, PowSymbolBaseKeepsTheLogRule) {
  EXPECT_EQ(diff(pow(a, x), x), pow(a, x) * log(a));
  EXPECT_EQ(diff(diff(pow(a, x), x), x), pow(a, x) * pow(log(a), _2));
  // x may be zero, so x*pow(x,y) keeps its factors.
  EXPECT_EQ(diff(pow(x, y + _1), y), pow(x, y + _1) * log(x));
  EXPECT_EQ(to_string(x * diff(pow(x, y), y)), "x*pow(x,y)*log(x)");
  for (auto const &h : {x, _2 * x - _1, x * x + _1, exp(x), sin(x) + _2})
    for (double const a0 : {1e-3, 0.4, 1.0, 2.5})
      EXPECT_DIFF_MATCHES_WITH_ENV(
          pow(a, h), (std::map<scalar_expr, double>{{a, a0}}), x, 0.9);
  auto [p] = make_scalar_variable("p");
  p.assumption(positive{});
  EXPECT_EQ(to_string(diff(pow(p, x), x)), "pow(p,x)*log(p)");
  EXPECT_EQ(to_string(diff(pow(_2, x), x)), "pow(2,x)*log(2)");
}

TEST_F(NumericalDiffFixture, PowSymbolBaseDerivativeIsNaNAtZero) {
  using symbol_base_test::values;
  for (auto const &h : {x, _2 * x - _1, x * x + _1, exp(x), sin(x) + _2}) {
    auto const d = diff(pow(a, h), x);
    for (double const x0 : {0.9, 1.7, 3.0}) {
      auto const [tree, program] = values(d, {a, x}, {0.0, x0});
      EXPECT_TRUE(std::isnan(tree)) << to_string(d) << " at x = " << x0;
      EXPECT_TRUE(std::isnan(program)) << to_string(d) << " at x = " << x0;
    }
  }
  // Second derivatives: in the exponent, and the mixed Hessian entries of x^y
  // at x = 0, where log(x) diverges.
  struct row {
    scalar_expr e;
    std::vector<scalar_expr> in;
    std::vector<double> point;
  };
  auto const d_y = diff(pow(x, y), y);
  for (auto const &[e, in, point] :
       {row{diff(diff(pow(a, x), x), x), {a, x}, {0.0, 0.7}},
        row{diff(d_y, x), {x, y}, {0.0, 1.0}},
        row{diff(diff(d_y, y), x), {x, y}, {0.0, 1.0}},
        row{diff(diff(d_y, x), x), {x, y}, {0.0, 2.0}},
        row{diff(diff(pow(x, y), x), y), {x, y}, {0.0, 2.0}}}) {
    auto const [tree, program] = values(e, in, point);
    EXPECT_TRUE(std::isnan(tree)) << to_string(e);
    EXPECT_TRUE(std::isnan(program)) << to_string(e);
  }
}

TEST_F(NumericalDiffFixture, PowSymbolBaseHasNoDerivativeWhereThePowerHasNone) {
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  auto const d = diff(pow(a, x), x);
  auto const value = [&](auto const &e, double a0, double x0) {
    scalar_evaluator<double> ev;
    ev.set(a, a0);
    ev.set(x, x0);
    return ev.apply(e);
  };
  // a = 0: 0^x jumps at x = 0 and is infinite below
  for (double const x0 : {0.0, -0.0, -0.5, -2.0, -inf, nan})
    EXPECT_FALSE(std::isfinite(value(d, 0.0, x0)))
        << to_string(d) << " at x = " << x0;
  // a < 0: a^x has no value at non-integer x near any x
  for (double const x0 : {0.5, 2.0, -1.0})
    EXPECT_FALSE(std::isfinite(value(d, -2.0, x0)))
        << to_string(d) << " at x = " << x0;
  for (double const x0 : {0.7, 0.0})
    EXPECT_FALSE(std::isfinite(value(d, nan, x0))) << to_string(d);
  // 0^(b x) at b = 0 is 1 along x, while 0^(x^2) jumps at x = 0: both have
  // h = 0 and dh = 0 there, so the value cannot tell them apart.
  auto const zero = make_scalar_constant(0);
  EXPECT_FALSE(std::isfinite(value(diff(pow(zero, a * x), x), 0.0, 0.7)));
  EXPECT_FALSE(std::isfinite(value(diff(pow(zero, x * x), x), 1.0, 0.0)));
  // d/dy of y x^(y-1) at x = 0, y = 1: 0^0 * log(0) is -inf, not a value
  auto const d_yx = diff(diff(pow(x, y), x), y);
  scalar_evaluator<double> ev;
  ev.set(x, 0.0);
  ev.set(y, 1.0);
  EXPECT_FALSE(std::isfinite(ev.apply(d_yx))) << to_string(d_yx);
}

// ─── Compositions ──────────────────────────────────────────────────
TEST_F(NumericalDiffFixture, SinOfXSquared) {
  // d/dx sin(x^2) = 2x cos(x^2). Composition of two rules.
  auto e = sin(x * x);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 0.6);
  EXPECT_DIFF_MATCHES(e, x, -1.1);
}

TEST_F(NumericalDiffFixture, ExpOfSin) {
  auto e = exp(sin(x));
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 0.8);
  EXPECT_DIFF_MATCHES(e, x, -2.4);
}

TEST_F(NumericalDiffFixture, LogOfXSquaredPlusOne) {
  // Always positive — safe at 0.
  auto e = log(x * x + _1);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 1.2);
  EXPECT_DIFF_MATCHES(e, x, -3.5);
}

// ─── abs / sign on the smooth interior ─────────────────────────────
// |x| is smooth at x ≠ 0; central difference there agrees with the
// signum-based derivative. The singularity at x = 0 is intentionally
// excluded: that's a non-differentiable junction by design.
TEST_F(NumericalDiffFixture, AbsOnSmoothInterior) {
  auto e = abs(x);
  EXPECT_DIFF_MATCHES(e, x, 0.7);
  EXPECT_DIFF_MATCHES(e, x, -1.3);
}

// ─── Recently-landed operators: max / min ──────────────────────────
// d/dx max(x, c) at x > c is 1 (slope of x branch). At x < c it
// is 0 (slope of constant branch). The symbolic rule produces
// if_then_else(x > c, 1, 0) — verify both branches numerically.
TEST_F(NumericalDiffFixture, MaxAtUpperBranch) {
  auto e = max(x, _1); // = x for x > 1
  EXPECT_DIFF_MATCHES(e, x, 2.0);
  EXPECT_DIFF_MATCHES(e, x, 5.7);
}

TEST_F(NumericalDiffFixture, MaxAtLowerBranch) {
  auto e = max(x, _1); // = 1 for x < 1
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, -2.3);
}

TEST_F(NumericalDiffFixture, MinAtUpperBranch) {
  auto e = min(x, _1); // = 1 for x > 1
  EXPECT_DIFF_MATCHES(e, x, 2.0);
  EXPECT_DIFF_MATCHES(e, x, 5.7);
}

TEST_F(NumericalDiffFixture, MinAtLowerBranch) {
  auto e = min(x, _1); // = x for x < 1
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, -2.3);
}

// ─── Recently-landed operators: Macauley bracket ───────────────────
// macauley_plus(x) = max(0, x), so d/dx = 1 for x > 0, 0 for x < 0.
TEST_F(NumericalDiffFixture, MacauleyPlusPositiveSide) {
  auto e = macauley_plus(x);
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, 4.2);
}

TEST_F(NumericalDiffFixture, MacauleyPlusNegativeSide) {
  auto e = macauley_plus(x);
  EXPECT_DIFF_MATCHES(e, x, -0.7);
  EXPECT_DIFF_MATCHES(e, x, -3.1);
}

// macauley_minus(x) = max(0, -x), so d/dx = -1 for x < 0, 0 for x > 0.
TEST_F(NumericalDiffFixture, MacauleyMinusNegativeSide) {
  auto e = macauley_minus(x);
  EXPECT_DIFF_MATCHES(e, x, -0.7);
  EXPECT_DIFF_MATCHES(e, x, -3.1);
}

TEST_F(NumericalDiffFixture, MacauleyMinusPositiveSide) {
  auto e = macauley_minus(x);
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, 4.2);
}

// smoothed_macauley is smooth everywhere — including x = 0.
TEST_F(NumericalDiffFixture, SmoothedMacauleySmoothEverywhere) {
  auto eps = make_scalar_constant(0.1);
  auto e = smoothed_macauley(x, eps);
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 1.0);
  EXPECT_DIFF_MATCHES(e, x, -1.0);
  EXPECT_DIFF_MATCHES(e, x, 3.5);
}

// ─── Recently-landed operators: if_then_else ───────────────────────
// A condition built from two literal constants folds at construction
// (`gt(_2, _1) → 1`, then `if_then_else(1, then, else) → then`),
// so the if_then_else node never reaches the differentiator. Lock
// in that the folded expression still differentiates correctly —
// regression coverage for the cond-fold path interaction with diff.
TEST_F(NumericalDiffFixture, IfThenElseConstantCondFoldsAtConstruction) {
  auto cond = gt(_2, _1);                      // folds to scalar_one
  auto e = if_then_else(cond, sin(x), cos(x)); // folds to sin(x)
  // Sanity: the construction-time fold should have collapsed the
  // outer node. The result must NOT still be an if_then_else.
  EXPECT_FALSE(::numsim::tenscas::is_same<scalar_if_then_else>(e))
      << "construction-time fold for constant cond did not fire";
  EXPECT_DIFF_MATCHES(e, x, 0.0);
  EXPECT_DIFF_MATCHES(e, x, 0.7);
  EXPECT_DIFF_MATCHES(e, x, -1.4);
}

// True symbolic-cond test: condition depends on another variable
// (y) that is held constant during differentiation w.r.t. x. The
// if_then_else node survives construction (cond is non-constant)
// so diff really exercises the if_then_else differentiation rule.
TEST_F(NumericalDiffFixture, IfThenElseSymbolicCondPreservesNode) {
  auto cond = gt(y, _zero); // y is symbolic — does not fold
  auto e = if_then_else(cond, sin(x), cos(x));
  EXPECT_TRUE(::numsim::tenscas::is_same<scalar_if_then_else>(e))
      << "non-constant cond should keep if_then_else node alive";

  // Bind y to a strictly positive value and check that d/dx
  // matches d(sin(x))/dx (the "then" branch).
  std::map<scalar_expr, double> env_true{{y, 1.7}};
  for (double x0 : {0.0, 0.7, -1.4}) {
    EXPECT_DIFF_MATCHES_WITH_ENV(e, env_true, x, x0);
  }
  // Bind y negative — cond false, e behaves as cos(x).
  std::map<scalar_expr, double> env_false{{y, -1.7}};
  for (double x0 : {0.0, 0.7, -1.4}) {
    EXPECT_DIFF_MATCHES_WITH_ENV(e, env_false, x, x0);
  }
}

// When the condition depends on x but we evaluate strictly on one
// side of the boundary, the derivative is just the derivative of
// the chosen branch.
TEST_F(NumericalDiffFixture, IfThenElseXDependentCondPositiveSide) {
  auto e = if_then_else(gt(x, _zero), x * x, x * x * x);
  EXPECT_DIFF_MATCHES(e, x, 0.5); // strictly positive → 2x branch
  EXPECT_DIFF_MATCHES(e, x, 3.0);
}

TEST_F(NumericalDiffFixture, IfThenElseXDependentCondNegativeSide) {
  auto e = if_then_else(gt(x, _zero), x * x, x * x * x);
  EXPECT_DIFF_MATCHES(e, x, -0.5); // strictly negative → 3x^2 branch
  EXPECT_DIFF_MATCHES(e, x, -2.4);
}

// ─── Cross-operator composition ────────────────────────────────────
// Realistic constitutive-modeling style expression: a smoothed ramp
// composed with trig. Locks in the chain rule across all of:
// smoothed_macauley, sin, multiplication.
TEST_F(NumericalDiffFixture, SmoothedRampTimesTrig) {
  auto eps = make_scalar_constant(0.05);
  auto e = smoothed_macauley(x, eps) * sin(x);
  EXPECT_DIFF_MATCHES(e, x, 0.5);
  EXPECT_DIFF_MATCHES(e, x, -0.5);
  EXPECT_DIFF_MATCHES(e, x, 2.0);
}

// Multi-variable: differentiate a 2-variable expression w.r.t. each
// variable independently. Catches accidental cross-coupling in the
// differentiation visitor.
TEST_F(NumericalDiffFixture, MultiVariableSeparability) {
  auto e = sin(x) * exp(y) + x * x * y;
  EXPECT_DIFF_MATCHES_WITH_ENV(e, (std::map<scalar_expr, double>{{y, 1.3}}), x,
                               0.5);
  EXPECT_DIFF_MATCHES_WITH_ENV(e, (std::map<scalar_expr, double>{{x, 0.5}}), y,
                               1.3);
}

} // namespace numsim::tenscas::numerical_diff_test

#endif // NUMERICALDIFFTEST_H
