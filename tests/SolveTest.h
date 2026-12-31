#ifndef SOLVETEST_H
#define SOLVETEST_H

#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

// ============================================================================
// Scalar Solve Tests
// ============================================================================

struct ScalarSolveFixture : ::testing::Test {
  using scalar_expr =
      numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;

  scalar_expr x, y;
  scalar_expr a, b, c;
  scalar_expr _1, _2, _3, _4;

  ScalarSolveFixture() {
    std::tie(x, y) = numsim::tenscas::make_scalar_variable("x", "y");
    std::tie(a, b, c) = numsim::tenscas::make_scalar_variable("a", "b", "c");
    std::tie(_1, _2, _3) = numsim::tenscas::make_scalar_constant(1, 2, 3);
    _4 = numsim::tenscas::make_scalar_constant(4);
  }
};

using std::pow;
using std::sqrt;

// --- Coefficient extraction ---

TEST_F(ScalarSolveFixture, PolyCoeff_Constant) {
  auto coeffs = numsim::tenscas::polynomial_coefficients(_3, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_EQ(coeffs->size(), 1u);
  EXPECT_PRINT(coeffs->at(0), "3");
}

TEST_F(ScalarSolveFixture, PolyCoeff_Linear) {
  // 2*x + 3
  auto expr = _2 * x + _3;
  auto coeffs = numsim::tenscas::polynomial_coefficients(expr, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_PRINT(coeffs->at(0), "3");
  EXPECT_PRINT(coeffs->at(1), "2");
}

TEST_F(ScalarSolveFixture, PolyCoeff_Quadratic) {
  // x^2 - 4
  auto expr = pow(x, _2) - _4;
  auto coeffs = numsim::tenscas::polynomial_coefficients(expr, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_PRINT(coeffs->at(2), "1");
}

TEST_F(ScalarSolveFixture, PolyCoeff_SymbolicCoeffs) {
  // a*x + b
  auto expr = a * x + b;
  auto coeffs = numsim::tenscas::polynomial_coefficients(expr, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_PRINT(coeffs->at(0), "b");
  EXPECT_PRINT(coeffs->at(1), "a");
}

TEST_F(ScalarSolveFixture, PolyCoeff_NonPolynomial) {
  // sin(x) is not polynomial
  auto expr = numsim::tenscas::sin(x);
  auto coeffs = numsim::tenscas::polynomial_coefficients(expr, x);
  EXPECT_FALSE(coeffs.has_value());
}

TEST_F(ScalarSolveFixture, PolyCoeff_Undistributed) {
  // 2*(x+1) stays as mul(2, add(x,1)) — not distributed
  auto expr = _2 * (x + _1);
  auto coeffs = numsim::tenscas::polynomial_coefficients(expr, x);
  ASSERT_TRUE(coeffs.has_value());
  // Should have degree 0 and degree 1 terms
  ASSERT_TRUE(coeffs->count(0) > 0 || coeffs->count(1) > 0);
  EXPECT_PRINT(coeffs->at(1), "2");
  EXPECT_PRINT(coeffs->at(0), "2");
}

TEST_F(ScalarSolveFixture, PolyCoeff_JustX) {
  auto coeffs = numsim::tenscas::polynomial_coefficients(x, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_EQ(coeffs->size(), 1u);
  EXPECT_PRINT(coeffs->at(1), "1");
}

// --- Linear solve ---

TEST_F(ScalarSolveFixture, Solve_LinearSimple) {
  // x - 3 = 0  →  x = 3
  auto solutions = numsim::tenscas::solve(x - _3, x).roots();
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0].root, "3");
  EXPECT_TRUE(solutions[0].conditions.empty());
}

TEST_F(ScalarSolveFixture, Solve_LinearWithCoeff) {
  // 2*x - 4 = 0  →  x = 2
  auto solutions = numsim::tenscas::solve(_2 * x - _4, x).roots();
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0].root, "2");
}

TEST_F(ScalarSolveFixture, Solve_LinearSymbolic) {
  // a*x + b = 0  →  x = -b/a
  auto solutions = numsim::tenscas::solve(a * x + b, x).roots();
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0].root, testcas::S(-b / a));
  // -b/a is a root only where a != 0
  ASSERT_EQ(solutions[0].conditions.size(), 1u);
  auto const *cond = std::get_if<
      numsim::tenscas::nonzero_condition<numsim::tenscas::scalar_expression>>(
      &solutions[0].conditions[0]);
  ASSERT_NE(cond, nullptr);
  EXPECT_EQ(cond->expr, a);
}

TEST_F(ScalarSolveFixture, Solve_JustX) {
  // x = 0  →  x = 0
  auto solutions = numsim::tenscas::solve(x, x).roots();
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0].root, "0");
}

// --- Quadratic solve ---

TEST_F(ScalarSolveFixture, Solve_QuadraticSimple) {
  // x^2 - 1 = 0  →  x = 1 or x = -1
  auto solutions = numsim::tenscas::solve(pow(x, _2) - _1, x).roots();
  ASSERT_EQ(solutions.size(), 2u);
  numsim::tenscas::scalar_evaluator<double> ev;
  EXPECT_NEAR(ev.apply(solutions[0].root), 1.0, 1e-12);
  EXPECT_NEAR(ev.apply(solutions[1].root), -1.0, 1e-12);
}

TEST_F(ScalarSolveFixture, Solve_QuadraticDoubleRoot) {
  // x^2 - 2x + 1 = 0  →  x = 1 (double root)
  auto solutions = numsim::tenscas::solve(pow(x, _2) - _2 * x + _1, x).roots();
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0].root, "1");
}

TEST_F(ScalarSolveFixture, Solve_QuadraticSymbolic) {
  // a*x^2 + b*x + c = 0  →  quadratic formula
  auto solutions =
      numsim::tenscas::solve(a * pow(x, _2) + b * x + c, x).roots();
  ASSERT_EQ(solutions.size(), 2u);
  // Each root needs a != 0 and a nonnegative discriminant.
  for (auto const &branch : solutions) {
    ASSERT_EQ(branch.conditions.size(), 2u);
    EXPECT_TRUE(std::holds_alternative<numsim::tenscas::nonzero_condition<
                    numsim::tenscas::scalar_expression>>(branch.conditions[0]));
    EXPECT_TRUE(std::holds_alternative<numsim::tenscas::nonnegative_condition<
                    numsim::tenscas::scalar_expression>>(branch.conditions[1]));
  }
}

TEST_F(ScalarSolveFixture, Solve_QuadraticX2Minus4) {
  // x^2 - 4 = 0  →  x = 2 or x = -2
  auto solutions = numsim::tenscas::solve(pow(x, _2) - _4, x).roots();
  ASSERT_EQ(solutions.size(), 2u);
  numsim::tenscas::scalar_evaluator<double> ev;
  EXPECT_NEAR(ev.apply(solutions[0].root), 2.0, 1e-12);
  EXPECT_NEAR(ev.apply(solutions[1].root), -2.0, 1e-12);
}

// --- Edge cases ---

TEST_F(ScalarSolveFixture, Solve_NoVariable) {
  // 3 + 2 = 0 — no variable x, and 5 = 0 has no solution
  auto result = numsim::tenscas::solve(_3 + _2, x);
  EXPECT_TRUE(result.no_solution());
}

TEST_F(ScalarSolveFixture, Solve_NonPolynomial) {
  // sin(x) = 0 — not polynomial
  auto result = numsim::tenscas::solve(numsim::tenscas::sin(x), x);
  EXPECT_TRUE(result.is<numsim::tenscas::solve_unsupported>());
}

TEST_F(ScalarSolveFixture, Solve_Cubic) {
  // x^3 - 1 = 0 — cubic not supported
  auto result = numsim::tenscas::solve(
      pow(x, numsim::tenscas::make_scalar_constant(3)) - _1, x);
  EXPECT_TRUE(result.is<numsim::tenscas::solve_unsupported>());
}

TEST_F(ScalarSolveFixture, Solve_WrongVariable) {
  // x + 1 = 0 solved for y — y not in equation
  auto result = numsim::tenscas::solve(x + _1, y);
  EXPECT_TRUE(result.is<numsim::tenscas::solve_independent>());
}

// --- Real roots, stable roots and outcomes ---

namespace {

using solve_test_expr =
    numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;
using scalar_nonzero =
    numsim::tenscas::nonzero_condition<numsim::tenscas::scalar_expression>;
using scalar_nonnegative =
    numsim::tenscas::nonnegative_condition<numsim::tenscas::scalar_expression>;

// The roots evaluated in double, in the order solve gives them.
std::vector<double>
root_values(std::vector<numsim::tenscas::solve_branch<
                numsim::tenscas::scalar_expression>> const &branches,
            numsim::tenscas::scalar_evaluator<double> &ev) {
  std::vector<double> values;
  for (auto const &branch : branches)
    values.push_back(ev.apply(branch.root));
  return values;
}

std::vector<double>
sorted_roots(std::vector<numsim::tenscas::solve_branch<
                 numsim::tenscas::scalar_expression>> const &branches,
             numsim::tenscas::scalar_evaluator<double> &ev) {
  auto values = root_values(branches, ev);
  std::sort(values.begin(), values.end());
  return values;
}

// The roots of a*x^2 + b*x + c for the discriminant d, in long double, from
// the cancellation-free form: (-b + sqrt(d))/(2a) first, then -sqrt(d).
std::vector<long double> reference_roots(long double a, long double b,
                                         long double c, long double d) {
  long double const q = -(b + std::copysign(std::sqrt(d), b)) / 2;
  if (b > 0)
    return {c / q, q / a};
  return {q / a, c / q};
}

std::vector<long double> reference_roots(long double a, long double b,
                                         long double c) {
  return reference_roots(a, b, c, b * b - 4 * a * c);
}

struct quadratic_case {
  solve_test_expr a, b, c;
  long double ra, rb, rc;
};

// Two roots without conditions, each within `tol` of the reference, in order.
void expect_reference_roots(solve_test_expr const &x, quadratic_case const &eq,
                            long double tol) {
  auto const result = numsim::tenscas::solve(
      eq.a * pow(x, numsim::tenscas::make_scalar_constant(2)) + eq.b * x + eq.c,
      x);
  ASSERT_TRUE(result.solved()) << static_cast<double>(eq.rb);
  ASSERT_EQ(result.roots().size(), 2u) << static_cast<double>(eq.rb);
  for (auto const &branch : result.roots())
    EXPECT_TRUE(branch.conditions.empty());
  numsim::tenscas::scalar_evaluator<double> ev;
  auto const got = root_values(result.roots(), ev);
  auto const want = reference_roots(eq.ra, eq.rb, eq.rc);
  for (std::size_t i = 0; i < 2; ++i)
    EXPECT_LE(std::abs((got[i] - want[i]) / want[i]), tol)
        << "b = " << static_cast<double>(eq.rb) << ", root " << i << " = "
        << got[i] << ", reference " << static_cast<double>(want[i]);
}

} // namespace

TEST_F(ScalarSolveFixture, Solve_NegativeDiscriminantHasNoRealRoot) {
  EXPECT_TRUE(numsim::tenscas::solve(pow(x, _2) + _1, x).no_solution());
  EXPECT_TRUE(
      numsim::tenscas::solve(_2 * pow(x, _2) + x + _1, x).no_solution());
  auto const half = numsim::tenscas::make_scalar_constant(0.5);
  EXPECT_TRUE(
      numsim::tenscas::solve(pow(x, _2) + half * x + half, x).no_solution());
  EXPECT_TRUE(numsim::tenscas::solve(pow(x, _2) + half, x).no_solution());
}

TEST_F(ScalarSolveFixture, Solve_QuadraticKeepsTheSmallRoot) {
  using numsim::tenscas::make_scalar_constant;
  // b^2 >> 4ac, where (-b + sqrt(b^2 - 4ac)) / 2a cancels. 10^10 squared
  // overflows int64, so its discriminant is a double; 1/3 is not a double, so
  // that case decides the sign with the slack for rounded coefficients.
  std::vector<quadratic_case> const cases{
      {_1, make_scalar_constant(100000000), _1, 1, 1e8L, 1},
      {_1, make_scalar_constant(-100000000), _1, 1, -1e8L, 1},
      {_3, make_scalar_constant(1000000000), make_scalar_constant(7), 3, 1e9L,
       7},
      {_1, make_scalar_constant(10000000000), _2, 1, 1e10L, 2},
      {make_scalar_constant(0.5), make_scalar_constant(1e7),
       make_scalar_constant(0.25), 0.5L, 1e7L, 0.25L},
      {make_scalar_constant(-2.0), make_scalar_constant(-3e8),
       make_scalar_constant(5.0), -2, -3e8L, 5},
      {_1, make_scalar_constant(10000000000), _1 / _3, 1, 1e10L, 1.0L / 3},
  };
  for (auto const &eq : cases)
    expect_reference_roots(x, eq, 1e-14L);
}

TEST_F(ScalarSolveFixture, Solve_QuadraticExtremeMagnitudes) {
  using numsim::tenscas::make_scalar_constant;
  auto const k = [](double v) { return make_scalar_constant(v); };
  // b^2 and 4ac underflow or overflow; scaling by powers of two decides them.
  EXPECT_TRUE(numsim::tenscas::solve(
                  k(1e-200) * pow(x, _2) + k(1e-200) * x + k(1e-200), x)
                  .no_solution());
  EXPECT_TRUE(
      numsim::tenscas::solve(k(1e-300) * pow(x, _2) + k(1.0) * x + k(1e300), x)
          .no_solution());
  std::vector<quadratic_case> const cases{
      // the reference divides by 1e-200 or 1e200, since long double may be
      // double, where b^2 - 4ac itself under- or overflows
      {k(1e-200), k(3e-200), k(1e-200), 1, 3, 1},
      {k(1e200), k(3e200), k(1e200), 1, 3, 1},
      {k(1e-300), k(3.0), k(1e300), 1e-300, 3, 1e300},
      {k(1.0), k(1e-300), k(-1.0), 1, 1e-300, -1},
      {k(1e-300), k(1.0), k(1e-300), 1e-300, 1, 1e-300},
  };
  for (auto const &eq : cases)
    expect_reference_roots(x, eq, 1e-14L);
  // b^2 - 4c overflows int64 but is exactly 0 in unbounded exact integers,
  // so this is the double root -b/2 rather than an undecidable case.
  auto const overflow =
      numsim::tenscas::solve(pow(x, _2) + make_scalar_constant(3037000500) * x +
                                 make_scalar_constant(2305843009250062500),
                             x);
  ASSERT_TRUE(overflow.solved());
  numsim::tenscas::scalar_evaluator<double> ev;
  EXPECT_EQ(root_values(overflow.roots(), ev),
            (std::vector<double>{-1518500250.0}));
}

TEST_F(ScalarSolveFixture, Solve_QuadraticSpecialCoefficients) {
  numsim::tenscas::scalar_evaluator<double> ev;
  // c = 0: x*(x + 3)
  auto const c_zero = numsim::tenscas::solve(pow(x, _2) + _3 * x, x).roots();
  EXPECT_EQ(sorted_roots(c_zero, ev), (std::vector<double>{-3.0, 0.0}));
  // b = 0: 2*x^2 - 8, +sqrt first
  auto const b_zero =
      numsim::tenscas::solve(_2 * pow(x, _2) - _4 * _2, x).roots();
  EXPECT_EQ(root_values(b_zero, ev), (std::vector<double>{2.0, -2.0}));
  // b = c = 0: x^2 = 0
  auto const both = numsim::tenscas::solve(pow(x, _2), x).roots();
  ASSERT_EQ(both.size(), 1u);
  EXPECT_PRINT(both[0].root, "0");
  // a double root in doubles: the discriminant 4.0 - 4.0 is exactly zero
  auto const two = numsim::tenscas::make_scalar_constant(2.0);
  auto const one = numsim::tenscas::make_scalar_constant(1.0);
  auto const twice =
      numsim::tenscas::solve(pow(x, _2) - two * x + one, x).roots();
  ASSERT_EQ(twice.size(), 1u);
  EXPECT_EQ(ev.apply(twice[0].root), 1.0);
  // a = 0 is the linear case
  auto const zero_a = numsim::tenscas::solve(
      numsim::tenscas::get_scalar_zero() * pow(x, _2) + _2 * x - _4, x);
  ASSERT_EQ(zero_a.roots().size(), 1u);
  EXPECT_PRINT(zero_a.roots()[0].root, "2");
}

TEST_F(ScalarSolveFixture, Solve_ZeroRootKeepsTheNumberKind) {
  auto const two = numsim::tenscas::make_scalar_constant(2.0);
  auto const quadratic =
      numsim::tenscas::solve(pow(x, _2) + two * x, x).roots();
  ASSERT_EQ(quadratic.size(), 2u);
  EXPECT_PRINT(quadratic[0].root, "0.0");
  EXPECT_PRINT(quadratic[1].root, "-2.0");
  auto const linear = numsim::tenscas::solve(two * x, x).roots();
  ASSERT_EQ(linear.size(), 1u);
  EXPECT_PRINT(linear[0].root, "0.0");
}

TEST_F(ScalarSolveFixture, Solve_RoundedDiscriminantClaimsNothingFalse) {
  // 0.2^2 - 4*0.01 is 3.6e-18 for these doubles, below the rounding of b^2
  // and 4ac; the roots use the compensated discriminant.
  double const b = 0.2, c = 0.01;
  auto const result = numsim::tenscas::solve(
      pow(x, _2) + numsim::tenscas::make_scalar_constant(b) * x +
          numsim::tenscas::make_scalar_constant(c),
      x);
  ASSERT_TRUE(result.solved());
  ASSERT_EQ(result.roots().size(), 2u);
  // b^2 - 4c in long double from the exact split of both products
  double const p = b * b, ep = std::fma(b, b, -p);
  double const q = 4 * c, eq = std::fma(4.0, c, -q);
  long double const d = ((long double)p - q) + ((long double)ep - eq);
  ASSERT_GT(d, 0);
  numsim::tenscas::scalar_evaluator<double> ev;
  auto const got = root_values(result.roots(), ev);
  auto const want = reference_roots(1, b, c, d);
  for (std::size_t i = 0; i < 2; ++i)
    EXPECT_LE(std::abs((got[i] - want[i]) / want[i]), 1e-12L) << got[i];
}

TEST_F(ScalarSolveFixture, Solve_RoundedZeroCoefficientIsUnsupported) {
  // Expanding the product sums 1e16 + 1.0 - 1e16 to 0.0, which is 1 exactly:
  // the first equation is x = 0, the second x - 2 = 0.
  auto const big = numsim::tenscas::make_scalar_constant(1e16);
  auto const one = numsim::tenscas::make_scalar_constant(1.0);
  auto const lhs = (x + big) * (x + one) - pow(x, _2) - big * x - big;
  EXPECT_TRUE(
      numsim::tenscas::solve(lhs, x).is<numsim::tenscas::solve_unsupported>());
  EXPECT_TRUE(numsim::tenscas::solve(
                  lhs - numsim::tenscas::make_scalar_constant(2.0), x)
                  .is<numsim::tenscas::solve_unsupported>());
}

TEST_F(ScalarSolveFixture, Solve_RoundedExpansionIsUnsupported) {
  // 1e16 + 1.0 rounds in the expansion: the first equation is x^2 + 3x + 2,
  // the second 3x + 6, exactly.
  auto const k = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  auto const product = (x + k(1e16)) * (x + k(1.0));
  auto const m = k(9999999999999998.0);
  EXPECT_TRUE(numsim::tenscas::solve(product - m * x - m, x)
                  .is<numsim::tenscas::solve_unsupported>());
  EXPECT_TRUE(numsim::tenscas::solve(
                  product - pow(x, _2) - m * x - k(9999999999999994.0), x)
                  .is<numsim::tenscas::solve_unsupported>());
}

TEST_F(ScalarSolveFixture, Solve_RoundedSymbolicDiscriminantIsUnsupported) {
  // 4ac rounds: the first has no real root, the second two; 0.1*0.1 rounds
  using numsim::tenscas::solve_unsupported;
  auto const k = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  auto [s] =
      numsim::tenscas::make_scalar_variable("s", numsim::tenscas::positive{});
  auto const a0 = k(1 + 0x1p-30);
  EXPECT_TRUE(
      numsim::tenscas::solve(
          a0 * pow(x, _2) + s * x + k(0.25 - 0x1p-32 + 0x1p-55) * pow(s, _2), x)
          .is<solve_unsupported>());
  EXPECT_TRUE(numsim::tenscas::solve(
                  a0 * pow(x, _2) + y * x + k(0.25 - 0x1p-32) * pow(y, _2), x)
                  .is<solve_unsupported>());
  EXPECT_TRUE(numsim::tenscas::solve(
                  pow(x, _2) + k(0.1) * y * x + k(0.0025) * pow(y, _2), x)
                  .is<solve_unsupported>());
}

TEST_F(ScalarSolveFixture, Solve_ExactDoubleZeroCoefficients) {
  using numsim::tenscas::solve;
  using numsim::tenscas::solve_all_values;
  auto const k = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  numsim::tenscas::scalar_evaluator<double> ev;
  // 0.5 - 0.5 and 1.0 - 1 are exactly 0.0
  EXPECT_TRUE(solve(k(0.0), x).is<solve_all_values>());
  EXPECT_TRUE(solve(x * (y * x + k(1.0)) - x - y * pow(x, _2), x)
                  .is<solve_all_values>());
  EXPECT_TRUE(
      solve(x * (x - k(1.0)) - pow(x, _2) + x, x).is<solve_all_values>());
  auto const roots = solve(x * (x + k(0.5)) - k(0.5) * x - _4, x).roots();
  EXPECT_EQ(root_values(roots, ev), (std::vector<double>{2.0, -2.0}));
  auto const zero = solve(x * (x + k(0.5)) - k(0.5) * x, x).roots();
  ASSERT_EQ(zero.size(), 1u);
  EXPECT_PRINT(zero[0].root, "0.0");
}

TEST_F(ScalarSolveFixture, Solve_RootsFormedInTheScaledRange) {
  auto const k = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  numsim::tenscas::scalar_evaluator<double> ev;
  auto const roots = [&](solve_test_expr const &eq) {
    auto const result = numsim::tenscas::solve(eq, x);
    EXPECT_TRUE(result.solved()) << numsim::tenscas::to_string(eq);
    return result.solved() ? root_values(result.roots(), ev)
                           : std::vector<double>{};
  };
  auto const near = [](std::vector<double> const &got,
                       std::vector<long double> const &want) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i)
      EXPECT_LE(std::abs((got[i] - want[i]) / want[i]), 1e-14L) << got[i];
  };
  // 2a, b^2, 4ac or q overflow, and c/q is below the normal range
  EXPECT_EQ(roots(k(1.7e308) * pow(x, _2) - k(1.7e308)),
            (std::vector<double>{1.0, -1.0}));
  long double const phi = (1 + std::sqrt(5.0L)) / 2;
  near(roots(k(1e308) * pow(x, _2) + k(1e308) * x - k(1e308)), {phi - 1, -phi});
  near(roots(pow(x, _2) + k(1e308) * x + k(1.0)), {-1e-308L, -1e308L});
  near(roots(pow(x, _2) + k(1.5e308) * x + k(1e10)),
       {-1e10L / 1.5e308L, -1.5e308L});
  // b^2 and 4ac are both 4e400: the double root -1, decided exactly
  auto const twice = numsim::tenscas::solve(
      k(1e200) * pow(x, _2) + k(2e200) * x + k(1e200), x);
  ASSERT_TRUE(twice.solved());
  EXPECT_EQ(root_values(twice.roots(), ev), (std::vector<double>{-1.0}));
}

TEST_F(ScalarSolveFixture, Solve_RootOutsideDoubleRangeIsUnsupported) {
  using numsim::tenscas::solve_unsupported;
  auto const k = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  // the roots -1e310, 1e600 and -1e300/y with a kept fold 1e300*1e300
  EXPECT_TRUE(numsim::tenscas::solve(k(1e-310) * pow(x, _2) + x + k(1.0), x)
                  .is<solve_unsupported>());
  EXPECT_TRUE(numsim::tenscas::solve(k(1e-300) * x - k(1e300), x)
                  .is<solve_unsupported>());
  EXPECT_TRUE(numsim::tenscas::solve(y * pow(x, _2) + k(1e300) * x + _1, x)
                  .is<solve_unsupported>());
  // 5e-324 / 1e300 underflows to 0, which is not a root
  EXPECT_TRUE(numsim::tenscas::solve(k(1e300) * x + k(5e-324), x)
                  .is<solve_unsupported>());
}

TEST_F(ScalarSolveFixture, Solve_ExactCoefficientsKeepTheKind) {
  // b^2 = 10^20 overflows int64; the roots stay exact, not doubles.
  auto const result = numsim::tenscas::solve(
      pow(x, _2) + numsim::tenscas::make_scalar_constant(10000000000) * x + _2,
      x);
  ASSERT_TRUE(result.solved());
  ASSERT_EQ(result.roots().size(), 2u);
  for (auto const &branch : result.roots())
    EXPECT_EQ(numsim::tenscas::to_string(branch.root).find('.'),
              std::string::npos)
        << numsim::tenscas::to_string(branch.root);
}

namespace {

// b^2 - 4ac of doubles without rounding: each product is an integer below
// 2^108 times a power of two, held in two 64-bit words.
struct wide_uint {
  std::uint64_t hi, lo;

  static wide_uint product(std::uint64_t a, std::uint64_t b) {
    std::uint64_t const a0 = a & 0xffffffffu, a1 = a >> 32;
    std::uint64_t const b0 = b & 0xffffffffu, b1 = b >> 32;
    std::uint64_t const p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0;
    std::uint64_t const mid =
        (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
    return {a1 * b1 + (p01 >> 32) + (p10 >> 32) + (mid >> 32),
            (mid << 32) | (p00 & 0xffffffffu)};
  }
  [[nodiscard]] int bits() const {
    return hi ? 64 + std::bit_width(hi) : static_cast<int>(std::bit_width(lo));
  }
  [[nodiscard]] wide_uint shifted(int s) const {
    if (s == 0)
      return *this;
    if (s >= 64)
      return {lo << (s - 64), 0};
    return {(hi << s) | (lo >> (64 - s)), lo << s};
  }
  [[nodiscard]] long double value(int exponent) const {
    return std::ldexp(std::ldexp(static_cast<long double>(hi), 64) +
                          static_cast<long double>(lo),
                      exponent);
  }
};

// |v| = mantissa * 2^exponent with an integer mantissa below 2^53.
std::uint64_t integer_mantissa(double v, int &exponent) {
  int e = 0;
  double const f = std::frexp(std::abs(v), &e);
  exponent = e - 53;
  return static_cast<std::uint64_t>(std::ldexp(f, 53));
}

// The sign of b^2 - 4ac, exactly, and its value in long double.
std::pair<int, long double> reference_discriminant(double a, double b,
                                                   double c) {
  int ea = 0, eb = 0, ec = 0;
  auto const ma = integer_mantissa(a, ea), mb = integer_mantissa(b, eb),
             mc = integer_mantissa(c, ec);
  auto const sq = wide_uint::product(mb, mb);
  auto const ac = wide_uint::product(ma, mc);
  int const e1 = 2 * eb, e2 = ea + ec + 2;
  if ((a < 0) != (c < 0))
    return {1, sq.value(e1) + ac.value(e2)};
  if (b == 0)
    return {-1, -ac.value(e2)};
  int const t1 = sq.bits() + e1, t2 = ac.bits() + e2;
  if (std::abs(t1 - t2) >= 2)
    return {t1 > t2 ? 1 : -1, sq.value(e1) - ac.value(e2)};
  // Leading bits within one place: aligned, both fit in 128 bits.
  int const e = std::min(e1, e2);
  auto const p = sq.shifted(e1 - e), q = ac.shifted(e2 - e);
  if (p.hi == q.hi && p.lo == q.lo)
    return {0, 0.0L};
  bool const positive = p.hi > q.hi || (p.hi == q.hi && p.lo > q.lo);
  auto const &big = positive ? p : q;
  auto const &small = positive ? q : p;
  wide_uint const diff{big.hi - small.hi - (big.lo < small.lo ? 1u : 0u),
                       big.lo - small.lo};
  return {positive ? 1 : -1, (positive ? 1 : -1) * diff.value(e)};
}

// A double m * 2^e, |m| in [1, 2), e drawn from [lo, hi].
double random_double(std::mt19937_64 &gen, int lo, int hi) {
  double const m = 1 + std::ldexp(static_cast<double>(gen() >> 11), -53);
  auto const span = static_cast<std::uint64_t>(hi - lo + 1);
  int const e = lo + static_cast<int>(gen() % span);
  return (gen() & 1 ? -1 : 1) * std::ldexp(m, std::min(e, 1022));
}

} // namespace

TEST_F(ScalarSolveFixture, Solve_QuadraticFuzzAgainstExactDiscriminant) {
  if constexpr (std::numeric_limits<long double>::max_exponent < 16000)
    GTEST_SKIP() << "the reference needs a long double exponent range";
  auto const k = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  numsim::tenscas::scalar_evaluator<double> ev;
  std::mt19937_64 gen(488);
  int refused = 0, cases = 0;
  for (int i = 0; i < 3000; ++i) {
    double a = 0, b = 0, c = 0;
    auto const kind = gen() % 10;
    if (kind < 3) {
      // anywhere in the double range
      a = random_double(gen, -1074, 1023);
      b = random_double(gen, -1074, 1023);
      c = random_double(gen, -1074, 1023);
    } else if (kind < 7) {
      // b within a few ulps of 2 sqrt(ac): the sign is decided by the tail
      a = random_double(gen, -1074, 1020);
      c = std::copysign(random_double(gen, -1074, 1020), a);
      b = 2 * std::sqrt(std::abs(a)) * std::sqrt(std::abs(c));
      for (auto steps = gen() % 4; steps > 0; --steps)
        b = std::nextafter(b, gen() & 1 ? 0.0 : HUGE_VAL);
      b = gen() & 1 ? b : -b;
    } else {
      // (p x + q)^2 scaled by powers of two, the middle one ulp off or not
      auto const p = static_cast<double>(gen() % (1u << 26) + 1);
      auto const q = static_cast<double>(gen() % (1u << 26) + 1);
      int const s = static_cast<int>(gen() % 491) - 250;
      int const t = static_cast<int>(gen() % 491) - 250;
      a = std::ldexp(p * p, 2 * s);
      b = std::ldexp(2 * p * q, s + t) * (gen() & 1 ? 1 : -1);
      c = std::ldexp(q * q, 2 * t);
      if (auto const off = gen() % 4; off >= 2)
        b = std::nextafter(b, off == 2 ? 0.0 : std::copysign(HUGE_VAL, b));
    }
    if (a == 0 || b == 0 || c == 0 || !std::isfinite(a) || !std::isfinite(b) ||
        !std::isfinite(c))
      continue;
    ++cases;
    auto const result =
        numsim::tenscas::solve(k(a) * pow(x, _2) + k(b) * x + k(c), x);
    auto const [sign, d] = reference_discriminant(a, b, c);
    std::vector<long double> want;
    if (sign == 0)
      want = {-static_cast<long double>(b) / (2.0L * a)};
    else if (sign > 0)
      want = reference_roots(a, b, c, d);
    if (result.is<numsim::tenscas::solve_unsupported>()) {
      // Exact coefficients decide every sign; only a root out of range or
      // rounding to 0 is refused.
      ++refused;
      EXPECT_TRUE(std::ranges::any_of(
          want,
          [](long double w) {
            return std::abs(w) > 0.99L * std::numeric_limits<double>::max() ||
                   std::abs(w) < 0x1p-1073L;
          }))
          << std::hexfloat << a << " " << b << " " << c;
      continue;
    }
    ASSERT_TRUE(result.solved());
    auto const got = root_values(result.roots(), ev);
    ASSERT_EQ(got.size(), want.size())
        << std::hexfloat << a << " " << b << " " << c << " sign " << sign;
    for (std::size_t j = 0; j < got.size(); ++j)
      EXPECT_LE(std::abs(got[j] - want[j]),
                1e-13L * std::abs(want[j]) + 0x1p-1073L)
          << std::hexfloat << a << " " << b << " " << c << " root " << j;
  }
  EXPECT_GT(cases, 2500);
  EXPECT_LE(refused, cases / 10) << refused << " of " << cases;
}

TEST_F(ScalarSolveFixture, Solve_TemporaryResultIsNotDangling) {
  std::size_t count = 0;
  for (auto const &branch : numsim::tenscas::solve(pow(x, _2) - _4, x).roots())
    count += branch.root.is_valid() ? 1 : 0;
  EXPECT_EQ(count, 2u);
  auto const roots = numsim::tenscas::solve(x - _3, x)
                         .get<numsim::tenscas::solve_roots<
                             numsim::tenscas::scalar_expression>>();
  ASSERT_EQ(roots.branches.size(), 1u);
  EXPECT_PRINT(roots.branches[0].root, "3");
}

TEST_F(ScalarSolveFixture, Solve_StatusTellsWhyTheListIsEmpty) {
  using numsim::tenscas::solve;
  using numsim::tenscas::solve_all_values;
  using numsim::tenscas::solve_independent;
  using numsim::tenscas::solve_unsupported;
  // no real solution
  EXPECT_TRUE(solve(pow(x, _2) + _1, x).no_solution());
  EXPECT_TRUE(solve((x - x) + _1, x).no_solution());
  // every x
  EXPECT_TRUE(solve(_3 - _3, x).is<solve_all_values>());
  EXPECT_TRUE(
      solve(numsim::tenscas::get_scalar_zero() * x, x).is<solve_all_values>());
  // x does not occur and y + 1 may or may not be zero
  EXPECT_TRUE(solve(y + _1, x).is<solve_independent>());
  // shapes without a method
  EXPECT_TRUE(solve(pow(x + _1, _2), x).is<solve_unsupported>());
  EXPECT_TRUE(solve(_1 / x - _1, x).is<solve_unsupported>());
  EXPECT_TRUE(solve(pow(x, _3) - _1, x).is<solve_unsupported>());
  EXPECT_THROW(
      {
        [[maybe_unused]] auto const r =
            solve(numsim::tenscas::sin(x), x).roots();
      },
      numsim::tenscas::not_implemented_error);
  EXPECT_THROW(
      { [[maybe_unused]] auto const r = solve(y + _1, x).roots(); },
      numsim::tenscas::tenscas_error);
  EXPECT_THROW(
      { [[maybe_unused]] auto const r = solve(solve_test_expr{}, x); },
      numsim::tenscas::invalid_expression_error);
}

TEST(ScalarSolveSymbolic, ConditionsOrProvedSigns) {
  using nonnegative_condition = scalar_nonnegative;
  using nonzero_condition = scalar_nonzero;
  using numsim::tenscas::positive;
  using numsim::tenscas::solve;
  solve_test_expr x, y, a, p, s;
  std::tie(x, y, a) = numsim::tenscas::make_scalar_variable("x", "y", "a");
  std::tie(p, s) = numsim::tenscas::make_scalar_variable("p", "s", positive{});
  auto const two = numsim::tenscas::make_scalar_constant(2);
  auto const one = numsim::tenscas::get_scalar_one();
  numsim::tenscas::scalar_evaluator<double> ev;

  // x^2 + p with p > 0: the discriminant -4p is negative
  EXPECT_TRUE(solve(pow(x, two) + p, x).no_solution());

  // x^2 - p: the discriminant 4p is nonnegative, so no condition
  auto const minus_p = solve(pow(x, two) - p, x).roots();
  ASSERT_EQ(minus_p.size(), 2u);
  ev.set(p, 4.0);
  EXPECT_EQ(sorted_roots(minus_p, ev), (std::vector<double>{-2.0, 2.0}));
  for (auto const &branch : minus_p)
    EXPECT_TRUE(branch.conditions.empty());

  // x^2 + y: real only where -4y >= 0
  auto const plus_y = solve(pow(x, two) + y, x).roots();
  ASSERT_EQ(plus_y.size(), 2u);
  for (auto const &branch : plus_y) {
    ASSERT_EQ(branch.conditions.size(), 1u);
    EXPECT_TRUE(
        std::holds_alternative<nonnegative_condition>(branch.conditions[0]));
  }

  // x^2 + s*x + 1 with s > 0 takes the stable form: the small root at
  // s = 1e8 is -1e-8
  auto const stable = solve(pow(x, two) + s * x + one, x).roots();
  ASSERT_EQ(stable.size(), 2u);
  ev.set(s, 1e8);
  auto const got = root_values(stable, ev);
  auto const want = reference_roots(1, 1e8L, 1);
  EXPECT_LE(std::abs((got[1] - want[1]) / want[1]), 1e-14L);
  EXPECT_LE(std::abs((got[0] - want[0]) / want[0]), 1e-14L);

  // a*x^2 + x + 1: q/a needs a != 0; c/q = -2/(1 + sqrt(1 - 4a)) does not
  // and is the linear root -1 at a = 0
  auto const lead = solve(a * pow(x, two) + x + one, x).roots();
  ASSERT_EQ(lead.size(), 2u);
  auto const needs_a = [&](auto const &branch) {
    return std::ranges::any_of(branch.conditions, [&](auto const &cond) {
      auto const *nz = std::get_if<nonzero_condition>(&cond);
      return nz && nz->expr == a;
    });
  };
  auto const free_of_a =
      std::ranges::find_if_not(lead, [&](auto const &b) { return needs_a(b); });
  ASSERT_NE(free_of_a, lead.end());
  EXPECT_EQ(std::ranges::count_if(lead, needs_a), 1);
  ev.set(a, 0.0);
  EXPECT_EQ(ev.apply(free_of_a->root), -1.0);

  // a linear coefficient known to be nonzero needs no condition
  auto const linear = solve(p * x - one, x).roots();
  ASSERT_EQ(linear.size(), 1u);
  EXPECT_TRUE(linear[0].conditions.empty());
}

// ============================================================================
// Tensor Solve Tests
// ============================================================================

namespace {

using numsim::tenscas::expression_holder;
using numsim::tenscas::make_expression;
using numsim::tenscas::tensor;
using numsim::tenscas::tensor_data;
using numsim::tenscas::tensor_evaluator;
using numsim::tenscas::tensor_expression;
using numsim::tenscas::tensor_zero;

template <std::size_t Dim, std::size_t Rank>
auto make_solve_test_data(std::initializer_list<double> values) {
  auto ptr = std::make_shared<tensor_data<double, Dim, Rank>>();
  auto *raw = ptr->raw_data();
  std::size_t i = 0;
  for (auto v : values)
    raw[i++] = v;
  return ptr;
}

template <std::size_t Dim, std::size_t Rank>
tmech::tensor<double, Dim, Rank>
make_solve_tmech(std::initializer_list<double> values) {
  tmech::tensor<double, Dim, Rank> t;
  auto *raw = t.raw_data();
  std::size_t i = 0;
  for (auto v : values)
    raw[i++] = v;
  return t;
}

template <std::size_t Dim, std::size_t Rank>
auto const &
solve_as_tmech(numsim::tenscas::tensor_data_base<double> const &data) {
  return static_cast<tensor_data<double, Dim, Rank> const &>(data).data();
}

constexpr double solve_tol = 1e-10;

} // namespace

TEST(TensorSolve, LinearXMinusA) {
  // solve(X - A, X)  →  A
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto solutions = numsim::tenscas::solve(X - A, X).roots();
  ASSERT_EQ(solutions.size(), 1u);

  // Evaluate numerically
  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<2, 2>({1.0, 2.0,
                                          3.0, 4.0}));
  // clang-format on
  auto result = ev.apply(solutions[0].root);
  ASSERT_NE(result, nullptr);
  auto expected = make_solve_tmech<2, 2>({1.0, 2.0, 3.0, 4.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<2, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, Linear2XMinusA) {
  // solve(2*X - A, X)  →  A/2
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto two = numsim::tenscas::make_scalar_constant(2);
  auto solutions = numsim::tenscas::solve(two * X - A, X).roots();
  ASSERT_EQ(solutions.size(), 1u);

  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<2, 2>({2.0, 4.0,
                                          6.0, 8.0}));
  // clang-format on
  auto result = ev.apply(solutions[0].root);
  ASSERT_NE(result, nullptr);
  auto expected = make_solve_tmech<2, 2>({1.0, 2.0, 3.0, 4.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<2, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, LinearXPlusA) {
  // solve(X + A, X)  →  -A
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto solutions = numsim::tenscas::solve(X + A, X).roots();
  ASSERT_EQ(solutions.size(), 1u);

  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<2, 2>({1.0, 2.0,
                                          3.0, 4.0}));
  // clang-format on
  auto result = ev.apply(solutions[0].root);
  ASSERT_NE(result, nullptr);
  auto expected = make_solve_tmech<2, 2>({-1.0, -2.0, -3.0, -4.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<2, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, NonlinearXSquared) {
  // solve(X*X - A, X)  →  unsupported (nonlinear, X appears in derivative)
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto XX = numsim::tenscas::inner_product(X, numsim::tenscas::sequence{2}, X,
                                           numsim::tenscas::sequence{1});
  auto result = numsim::tenscas::solve(XX - A, X);
  EXPECT_TRUE(result.is<numsim::tenscas::solve_unsupported>());
}

TEST(TensorSolve, LinearAMinusX) {
  // solve(A - X, X)  →  A  (D = -I4, tests tensor_negative(identity) path)
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto solutions = numsim::tenscas::solve(A - X, X).roots();
  ASSERT_EQ(solutions.size(), 1u);

  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<2, 2>({5.0, 6.0,
                                          7.0, 8.0}));
  // clang-format on
  auto result = ev.apply(solutions[0].root);
  ASSERT_NE(result, nullptr);
  auto expected = make_solve_tmech<2, 2>({5.0, 6.0, 7.0, 8.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<2, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, LinearXMinusA_Dim3) {
  // solve(X - A, X)  →  A  (dim=3 to verify generality)
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);

  auto solutions = numsim::tenscas::solve(X - A, X).roots();
  ASSERT_EQ(solutions.size(), 1u);

  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<3, 2>({1.0, 2.0, 3.0,
                                          4.0, 5.0, 6.0,
                                          7.0, 8.0, 9.0}));
  // clang-format on
  auto result = ev.apply(solutions[0].root);
  ASSERT_NE(result, nullptr);
  auto expected =
      make_solve_tmech<3, 2>({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<3, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, VariableNotInEquation) {
  // solve(A + B, X)  →  independent (X not in equation)
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);

  auto result = numsim::tenscas::solve(A + B, X);
  EXPECT_TRUE(result.is<numsim::tenscas::solve_independent>());
}

TEST(TensorSolve, ConstantEquationsAgreeWithScalar) {
  // I = 0 has no solution, as 5 = 0 in the scalar domain; 0 = 0 holds for all
  auto X = make_expression<tensor>("X", 2, 2);
  auto const I = make_expression<numsim::tenscas::identity_tensor>(2, 2);
  EXPECT_TRUE(numsim::tenscas::solve(I, X).no_solution());
  EXPECT_TRUE(numsim::tenscas::solve(make_expression<tensor_zero>(2, 2), X)
                  .is<numsim::tenscas::solve_all_values>());
}

TEST(TensorSolve, ScalarFactorNeedsToBeNonzero) {
  // solve(c*X - A, X)  →  A/c where c != 0
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto [c] = numsim::tenscas::make_scalar_variable("c");

  auto solutions = numsim::tenscas::solve(c * X - A, X).roots();
  ASSERT_EQ(solutions.size(), 1u);
  ASSERT_EQ(solutions[0].conditions.size(), 1u);
  auto const *cond = std::get_if<numsim::tenscas::nonzero_condition<
      numsim::tenscas::tensor_to_scalar_expression>>(
      &solutions[0].conditions[0]);
  ASSERT_NE(cond, nullptr);
  EXPECT_EQ(cond->expr,
            numsim::tenscas::domain_traits<
                numsim::tenscas::tensor_to_scalar_expression>::from_scalar(c));
}

TEST(TensorSolve, ZeroEquationsAgreeWithScalar) {
  // 0.0*I = 0 holds for every X, as 0.0 = 0 does; c*X = 0 at X = 0 for all c
  auto X = make_expression<tensor>("X", 2, 2);
  auto const I = make_expression<numsim::tenscas::identity_tensor>(2, 2);
  auto [c] = numsim::tenscas::make_scalar_variable("c");
  auto const zero = numsim::tenscas::make_scalar_constant(0.0);
  EXPECT_TRUE(numsim::tenscas::solve(zero * I, X)
                  .is<numsim::tenscas::solve_all_values>());
  auto const solutions = numsim::tenscas::solve(c * X, X).roots();
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_TRUE(solutions[0].conditions.empty());
  EXPECT_TRUE(is_same<tensor_zero>(solutions[0].root));
}

TEST(TensorSolve, CoefficientThatMayBeUndefinedAgreesWithScalar) {
  // log(x)*X = 0 holds at X = 0, as y*log(x) = 0 at y = 0; the kept zero
  // log(x)*zero_tensor of X = 0 is no constant term
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto [x, y] = numsim::tenscas::make_scalar_variable("x", "y");
  for (auto const &c : {log(x), sqrt(x)}) {
    auto const scalar = numsim::tenscas::solve(y * c, y).roots();
    ASSERT_EQ(scalar.size(), 1u);
    EXPECT_TRUE(scalar[0].conditions.empty());
    auto const roots = numsim::tenscas::solve(c * X, X).roots();
    ASSERT_EQ(roots.size(), 1u) << c;
    EXPECT_TRUE(roots[0].conditions.empty()) << c;
    EXPECT_TRUE(is_same<tensor_zero>(roots[0].root)) << roots[0].root;

    auto const shifted = numsim::tenscas::solve(c * X - A, X).roots();
    ASSERT_EQ(shifted.size(), 1u) << c;
    EXPECT_EQ(shifted[0].root, (numsim::tenscas::get_scalar_one() / c) * A);
    ASSERT_EQ(shifted[0].conditions.size(), 1u) << c;
  }
  // a kept zero beside X: its derivative is plain zero, so X is linear
  auto B = make_expression<tensor>("B", 2, 2);
  auto const zero = numsim::tenscas::make_scalar_constant(0);
  for (auto const &e : {X + (zero * log(y)) * B, X + log(y) * (B - B)}) {
    auto const roots = numsim::tenscas::solve(e, X).roots();
    ASSERT_EQ(roots.size(), 1u) << e;
    EXPECT_TRUE(roots[0].conditions.empty()) << e;
    EXPECT_TRUE(is_same<tensor_zero>(roots[0].root)) << roots[0].root;
  }
}

TEST(TensorSolve, RootOutsideDoubleRangeAgreesWithScalar) {
  // 1/1e-310 overflows: A/1e-310 is no tensor of doubles, as y/1e-310 is not
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto [x, y] = numsim::tenscas::make_scalar_variable("x", "y");
  auto const tiny = numsim::tenscas::make_scalar_constant(1e-310);
  EXPECT_TRUE(numsim::tenscas::solve(tiny * X - A, X)
                  .is<numsim::tenscas::solve_unsupported>());
  EXPECT_TRUE(numsim::tenscas::solve(tiny * x - y, x)
                  .is<numsim::tenscas::solve_unsupported>());
}

#endif // SOLVETEST_H
