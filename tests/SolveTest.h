#ifndef SOLVETEST_H
#define SOLVETEST_H

#include "cas_test_helpers.h"
#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"

#include <numsim_cas/scalar/visitors/scalar_evaluator.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>

#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <utility>

// ============================================================================
// Scalar Solve Tests
// ============================================================================

struct ScalarSolveFixture : ::testing::Test {
  using scalar_expr =
      numsim::cas::expression_holder<numsim::cas::scalar_expression>;

  scalar_expr x, y;
  scalar_expr a, b, c;
  scalar_expr _1, _2, _3, _4;

  ScalarSolveFixture() {
    std::tie(x, y) = numsim::cas::make_scalar_variable("x", "y");
    std::tie(a, b, c) = numsim::cas::make_scalar_variable("a", "b", "c");
    std::tie(_1, _2, _3) = numsim::cas::make_scalar_constant(1, 2, 3);
    _4 = numsim::cas::make_scalar_constant(4);
  }
};

using std::pow;
using std::sqrt;

// --- Coefficient extraction ---

TEST_F(ScalarSolveFixture, PolyCoeff_Constant) {
  auto coeffs = numsim::cas::polynomial_coefficients(_3, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_EQ(coeffs->size(), 1u);
  EXPECT_PRINT(coeffs->at(0), "3");
}

TEST_F(ScalarSolveFixture, PolyCoeff_Linear) {
  // 2*x + 3
  auto expr = _2 * x + _3;
  auto coeffs = numsim::cas::polynomial_coefficients(expr, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_PRINT(coeffs->at(0), "3");
  EXPECT_PRINT(coeffs->at(1), "2");
}

TEST_F(ScalarSolveFixture, PolyCoeff_Quadratic) {
  // x^2 - 4
  auto expr = pow(x, _2) - _4;
  auto coeffs = numsim::cas::polynomial_coefficients(expr, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_PRINT(coeffs->at(2), "1");
}

TEST_F(ScalarSolveFixture, PolyCoeff_SymbolicCoeffs) {
  // a*x + b
  auto expr = a * x + b;
  auto coeffs = numsim::cas::polynomial_coefficients(expr, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_PRINT(coeffs->at(0), "b");
  EXPECT_PRINT(coeffs->at(1), "a");
}

TEST_F(ScalarSolveFixture, PolyCoeff_NonPolynomial) {
  // sin(x) is not polynomial
  auto expr = numsim::cas::sin(x);
  auto coeffs = numsim::cas::polynomial_coefficients(expr, x);
  EXPECT_FALSE(coeffs.has_value());
}

TEST_F(ScalarSolveFixture, PolyCoeff_Undistributed) {
  // 2*(x+1) stays as mul(2, add(x,1)) — not distributed
  auto expr = _2 * (x + _1);
  auto coeffs = numsim::cas::polynomial_coefficients(expr, x);
  ASSERT_TRUE(coeffs.has_value());
  // Should have degree 0 and degree 1 terms
  ASSERT_TRUE(coeffs->count(0) > 0 || coeffs->count(1) > 0);
  EXPECT_PRINT(coeffs->at(1), "2");
  EXPECT_PRINT(coeffs->at(0), "2");
}

TEST_F(ScalarSolveFixture, PolyCoeff_JustX) {
  auto coeffs = numsim::cas::polynomial_coefficients(x, x);
  ASSERT_TRUE(coeffs.has_value());
  EXPECT_EQ(coeffs->size(), 1u);
  EXPECT_PRINT(coeffs->at(1), "1");
}

// --- Linear solve ---

TEST_F(ScalarSolveFixture, Solve_LinearSimple) {
  // x - 3 = 0  →  x = 3
  auto solutions = numsim::cas::solve(x - _3, x);
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0], "3");
}

TEST_F(ScalarSolveFixture, Solve_LinearWithCoeff) {
  // 2*x - 4 = 0  →  x = 2
  auto solutions = numsim::cas::solve(_2 * x - _4, x);
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0], "2");
}

TEST_F(ScalarSolveFixture, Solve_LinearSymbolic) {
  // a*x + b = 0  →  x = -b/a
  auto solutions = numsim::cas::solve(a * x + b, x);
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0], testcas::S(-b / a));
}

TEST_F(ScalarSolveFixture, Solve_JustX) {
  // x = 0  →  x = 0
  auto solutions = numsim::cas::solve(x, x);
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0], "0");
}

// --- Quadratic solve ---

TEST_F(ScalarSolveFixture, Solve_QuadraticSimple) {
  // x^2 - 1 = 0  →  x = 1 or x = -1
  auto solutions = numsim::cas::solve(pow(x, _2) - _1, x);
  ASSERT_EQ(solutions.size(), 2u);
  numsim::cas::scalar_evaluator<double> ev;
  EXPECT_NEAR(ev.apply(solutions[0]), 1.0, 1e-12);
  EXPECT_NEAR(ev.apply(solutions[1]), -1.0, 1e-12);
}

TEST_F(ScalarSolveFixture, Solve_QuadraticDoubleRoot) {
  // x^2 - 2x + 1 = 0  →  x = 1 (double root)
  auto solutions = numsim::cas::solve(pow(x, _2) - _2 * x + _1, x);
  ASSERT_EQ(solutions.size(), 1u);
  EXPECT_PRINT(solutions[0], "1");
}

TEST_F(ScalarSolveFixture, Solve_QuadraticSymbolic) {
  // a*x^2 + b*x + c = 0  →  quadratic formula
  auto solutions = numsim::cas::solve(a * pow(x, _2) + b * x + c, x);
  ASSERT_EQ(solutions.size(), 2u);
}

TEST_F(ScalarSolveFixture, Solve_QuadraticX2Minus4) {
  // x^2 - 4 = 0  →  x = 2 or x = -2
  auto solutions = numsim::cas::solve(pow(x, _2) - _4, x);
  ASSERT_EQ(solutions.size(), 2u);
  numsim::cas::scalar_evaluator<double> ev;
  EXPECT_NEAR(ev.apply(solutions[0]), 2.0, 1e-12);
  EXPECT_NEAR(ev.apply(solutions[1]), -2.0, 1e-12);
}

// --- Edge cases ---

TEST_F(ScalarSolveFixture, Solve_NoVariable) {
  // 3 + 2 = 0 — no variable x
  auto solutions = numsim::cas::solve(_3 + _2, x);
  EXPECT_TRUE(solutions.empty());
}

TEST_F(ScalarSolveFixture, Solve_NonPolynomial) {
  // sin(x) = 0 — not polynomial
  auto solutions = numsim::cas::solve(numsim::cas::sin(x), x);
  EXPECT_TRUE(solutions.empty());
}

TEST_F(ScalarSolveFixture, Solve_Cubic) {
  // x^3 - 1 = 0 — cubic not supported
  auto solutions =
      numsim::cas::solve(pow(x, numsim::cas::make_scalar_constant(3)) - _1, x);
  EXPECT_TRUE(solutions.empty());
}

TEST_F(ScalarSolveFixture, Solve_WrongVariable) {
  // x + 1 = 0 solved for y — y not in equation
  auto solutions = numsim::cas::solve(x + _1, y);
  EXPECT_TRUE(solutions.empty());
}

// --- Real roots only ---

TEST_F(ScalarSolveFixture, Solve_NegativeDiscriminantHasNoRealRoot) {
  // x^2 + 1 = 0 has no real solution; never a NaN "root"
  auto solutions = numsim::cas::solve(pow(x, _2) + _1, x);
  EXPECT_TRUE(solutions.empty());
  // x^2 + c with c > 0: the discriminant -4c is provably negative
  numsim::cas::assume(c, numsim::cas::positive{});
  EXPECT_TRUE(numsim::cas::solve(pow(x, _2) + c, x).empty());
  // unknown sign keeps the two-root form
  EXPECT_EQ(numsim::cas::solve(pow(x, _2) + a, x).size(), 2u);
}

// --- Stable quadratic formula ---

TEST_F(ScalarSolveFixture, Solve_QuadraticKeepsTheSmallRoot) {
  numsim::cas::scalar_evaluator<double> ev;
  auto big = numsim::cas::make_scalar_constant(1e8);
  auto check =
      [&](numsim::cas::expression_holder<numsim::cas::scalar_expression> const
              &eq,
          double small, double large) {
        auto solutions = numsim::cas::solve(eq, x);
        ASSERT_EQ(solutions.size(), 2u) << to_string(eq);
        double r0 = ev.apply(solutions[0]);
        double r1 = ev.apply(solutions[1]);
        if (std::abs(r0) > std::abs(r1))
          std::swap(r0, r1);
        EXPECT_NEAR(r0, small, std::abs(small) * 1e-12) << to_string(eq);
        EXPECT_NEAR(r1, large, std::abs(large) * 1e-12) << to_string(eq);
      };
  // x^2 + 1e8 x + 1: roots -1e-8 (to 1e-16) and -1e8
  check(pow(x, _2) + big * x + _1, -1e-8, -1e8);
  // x^2 - 1e8 x + 1: the small root is positive
  check(pow(x, _2) - big * x + _1, 1e-8, 1e8);

  // the emitted symbolic form must be stable too when b's sign is known
  numsim::cas::assume(b, numsim::cas::positive{});
  auto symbolic = numsim::cas::solve(pow(x, _2) + b * x + _1, x);
  ASSERT_EQ(symbolic.size(), 2u);
  ev.set(b, 1e8);
  double s0 = ev.apply(symbolic[0]);
  double s1 = ev.apply(symbolic[1]);
  if (std::abs(s0) > std::abs(s1))
    std::swap(s0, s1);
  EXPECT_NEAR(s0, -1e-8, 1e-20);
  EXPECT_NEAR(s1, -1e8, 1e-4);
}

// Every returned root satisfies its equation.
TEST_F(ScalarSolveFixture, Solve_RootsSatisfyTheEquation) {
  numsim::cas::scalar_evaluator<double> ev;
  auto k = [](double v) { return numsim::cas::make_scalar_constant(v); };
  std::vector<numsim::cas::expression_holder<numsim::cas::scalar_expression>>
      corpus{
          _2 * x - _4,
          k(3.5) * x + k(0.25),
          pow(x, _2) - _4,
          pow(x, _2) - _2 * x + _1,
          k(2.0) * pow(x, _2) + k(3.0) * x - k(5.0),
          pow(x, _2) + k(1e8) * x + _1,
          pow(x, _2) - k(1e8) * x + _1,
          k(1e-6) * pow(x, _2) + k(2.0) * x + k(1e-6),
          k(-3.0) * pow(x, _2) + k(7.0) * x + k(11.0),
      };
  for (auto const &eq : corpus) {
    auto solutions = numsim::cas::solve(eq, x);
    ASSERT_FALSE(solutions.empty()) << to_string(eq);
    for (auto const &root : solutions) {
      double r = ev.apply(root);
      ASSERT_TRUE(std::isfinite(r)) << to_string(eq);
      ev.set(x, r);
      double residual = ev.apply(eq);
      // scale by the size of the terms so a large root is judged fairly
      double scale = 1.0 + r * r + std::abs(r);
      EXPECT_LE(std::abs(residual), 1e-9 * scale)
          << to_string(eq) << " at x=" << r;
    }
  }
}

// --- Status ---

TEST_F(ScalarSolveFixture, Solve_StatusTellsWhyTheListIsEmpty) {
  using numsim::cas::solve;
  using numsim::cas::solve_status;
  EXPECT_EQ(solve(pow(x, _2) + _1, x).status(), solve_status::no_solution);
  EXPECT_EQ(solve(_3 - _3, x).status(), solve_status::all_values);
  EXPECT_EQ(solve(x + _1, y).status(), solve_status::independent);
  EXPECT_EQ(solve(numsim::cas::sin(x), x).status(), solve_status::unsupported);
  EXPECT_EQ(
      solve(pow(x, numsim::cas::make_scalar_constant(3)) - _1, x).status(),
      solve_status::unsupported);
  auto solved = solve(pow(x, _2) - _4, x);
  EXPECT_EQ(solved.status(), solve_status::solved);
  EXPECT_EQ(solved.size(), 2u);
}

// An equation without the unknown has no solution only if what is left is
// provably nonzero.
TEST_F(ScalarSolveFixture, Solve_ResidualWithoutTheUnknown) {
  using numsim::cas::solve;
  using numsim::cas::solve_status;
  EXPECT_EQ(solve(_3 + _2, x).status(), solve_status::no_solution);
  EXPECT_EQ(solve(a, x).status(), solve_status::independent);

  // x cancels in the coefficients: c = 1 makes every x a solution
  auto cancelled = (x + _1) * (x - _1) - pow(x, _2);
  EXPECT_EQ(solve(cancelled + c, x).status(), solve_status::independent);
  EXPECT_EQ(solve(cancelled + _1, x).status(), solve_status::all_values);
  EXPECT_EQ(solve(cancelled + _3, x).status(), solve_status::no_solution);

  b.assumption(numsim::cas::positive{});
  EXPECT_EQ(solve(b, x).status(), solve_status::no_solution);
}

TEST_F(ScalarSolveFixture, Solve_NanResidualIsNotNoSolution) {
  using numsim::cas::solve;
  using numsim::cas::solve_status;
  auto nan = numsim::cas::make_scalar_constant(std::nan(""));
  EXPECT_EQ(solve(nan, x).status(), solve_status::independent);
}

TEST_F(ScalarSolveFixture, Solve_NonFiniteCoefficientsAreUnsupported) {
  using numsim::cas::solve;
  using numsim::cas::solve_status;
  auto k = [](double v) { return numsim::cas::make_scalar_constant(v); };
  auto inf = k(std::numeric_limits<double>::infinity());
  EXPECT_EQ(solve(pow(x, _2) + inf * x + _1, x).status(),
            solve_status::unsupported);
  EXPECT_EQ(solve(x + k(std::nan("")), x).status(), solve_status::unsupported);
  // finite coefficients whose discriminant overflows
  EXPECT_EQ(solve(pow(x, _2) + k(1e200) * x + _1, x).status(),
            solve_status::unsupported);
}

// An overflowed or undefined residual proves nothing about its sign.
TEST_F(ScalarSolveFixture, Solve_NonFiniteResidualIsNotProvablyNonzero) {
  using numsim::cas::solve;
  using numsim::cas::solve_status;
  auto k = [](double v) { return numsim::cas::make_scalar_constant(v); };
  auto inf = k(std::numeric_limits<double>::infinity());
  EXPECT_EQ(solve(inf, x).status(), solve_status::independent);
  EXPECT_EQ(solve(-inf, x).status(), solve_status::independent);
  EXPECT_EQ(solve(k(std::nan("")), x).status(), solve_status::independent);
}

// --- Conditions ---

TEST_F(ScalarSolveFixture, Solve_LinearNeedsNonzeroLeadingCoefficient) {
  using numsim::cas::condition_kind;
  auto r = numsim::cas::solve(a * x + b, x);
  ASSERT_EQ(r.size(), 1u);
  auto const &conditions = r.branches()[0].conditions;
  ASSERT_EQ(conditions.size(), 1u);
  EXPECT_EQ(conditions[0].kind, condition_kind::nonzero);
  EXPECT_EQ(conditions[0].expr, a);

  a.assumption(numsim::cas::positive{});
  auto proven = numsim::cas::solve(a * x + b, x);
  ASSERT_EQ(proven.size(), 1u);
  EXPECT_TRUE(proven.branches()[0].conditions.empty());
  EXPECT_TRUE(
      numsim::cas::solve(_2 * x - _4, x).branches()[0].conditions.empty());
}

TEST_F(ScalarSolveFixture, Solve_QuadraticNeedsNonnegativeDiscriminant) {
  using numsim::cas::condition_kind;
  auto r = numsim::cas::solve(a * pow(x, _2) + b * x + c, x);
  ASSERT_EQ(r.size(), 2u);
  for (auto const &branch : r.branches()) {
    ASSERT_EQ(branch.conditions.size(), 2u);
    EXPECT_EQ(branch.conditions[0].kind, condition_kind::nonzero);
    EXPECT_EQ(branch.conditions[0].expr, a);
    EXPECT_EQ(branch.conditions[1].kind, condition_kind::nonnegative);
    EXPECT_EQ(branch.conditions[1].expr, b * b - _4 * a * c);
  }
  for (auto const &branch : numsim::cas::solve(pow(x, _2) - _4, x).branches())
    EXPECT_TRUE(branch.conditions.empty());
}

// --- Assumptions on the unknown ---

TEST_F(ScalarSolveFixture, Solve_RootsRespectTheSignOfTheUnknown) {
  using numsim::cas::solve;
  using numsim::cas::solve_status;
  numsim::cas::scalar_evaluator<double> ev;
  auto [p, n] = numsim::cas::make_scalar_variable("p", "n");
  p.assumption(numsim::cas::positive{});
  n.assumption(numsim::cas::negative{});

  auto pos = solve(pow(p, _2) - _4, p);
  ASSERT_EQ(pos.size(), 1u);
  EXPECT_NEAR(ev.apply(pos[0]), 2.0, 1e-12);
  EXPECT_TRUE(pos.branches()[0].conditions.empty());

  auto neg = solve(pow(n, _2) - _4, n);
  ASSERT_EQ(neg.size(), 1u);
  EXPECT_NEAR(ev.apply(neg[0]), -2.0, 1e-12);

  EXPECT_EQ(solve(p + _3, p).status(), solve_status::no_solution);
  EXPECT_EQ(solve(p, p).status(), solve_status::no_solution);
}

TEST_F(ScalarSolveFixture, Solve_UnprovableSignBecomesACondition) {
  using numsim::cas::condition_kind;
  auto p = numsim::cas::make_expression<numsim::cas::scalar>("p");
  p.assumption(numsim::cas::positive{});
  auto r = numsim::cas::solve(p - a, p);
  ASSERT_EQ(r.size(), 1u);
  auto const &conditions = r.branches()[0].conditions;
  ASSERT_EQ(conditions.size(), 2u);
  EXPECT_EQ(conditions[0].kind, condition_kind::nonnegative);
  EXPECT_EQ(conditions[0].expr, a);
  EXPECT_EQ(conditions[1].kind, condition_kind::nonzero);
  EXPECT_EQ(conditions[1].expr, a);
}

// Dropping every branch proves nothing while the leading coefficient may be 0.
TEST_F(ScalarSolveFixture,
       Solve_DroppedBranchesNeedANonzeroLeadingCoefficient) {
  using numsim::cas::solve_status;
  x.assumption(numsim::cas::positive{});
  y.assumption(numsim::cas::nonzero{});
  auto status = [](auto const &e, auto const &u) {
    return numsim::cas::solve(e, u).status();
  };
  EXPECT_EQ(status(a * x, x), solve_status::unsupported);
  EXPECT_EQ(status(a * pow(x, _2), x), solve_status::unsupported);
  EXPECT_EQ(status((a - b) * x, x), solve_status::unsupported);
  EXPECT_EQ(status(y * a, y), solve_status::unsupported);
  EXPECT_EQ(status(_2 * x, x), solve_status::no_solution);
  a.assumption(numsim::cas::positive{});
  EXPECT_EQ(status(a * x, x), solve_status::no_solution);
}

TEST_F(ScalarSolveFixture, Solve_RoundedDiscriminantIsNotProof) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  auto status = [&](auto const &e) {
    return numsim::cas::solve(e, x).status();
  };
  // 3*(x - 1400000015)^2
  EXPECT_EQ(
      status(_3 * pow(x, _2) - k(8400000090LL) * x + k(5880000126000000675LL)),
      solve_status::unsupported);
  // exact discriminants -4 and 1
  EXPECT_EQ(status(pow(x, _2) + k(4294967296LL) * x + k(4611686018427387905LL)),
            solve_status::unsupported);
  EXPECT_EQ(status(pow(x, _2) + k(4294967297LL) * x + k(4611686020574871552LL)),
            solve_status::unsupported);
  // a large discriminant keeps its sign when rounded
  EXPECT_EQ(status(pow(x, _2) + k(10000000000LL) * x - _1),
            solve_status::solved);
  EXPECT_EQ(status(pow(x, _2) + k(1000000LL) * x + _1), solve_status::solved);
}

TEST_F(ScalarSolveFixture, Solve_UnderflowIsUnsupported) {
  using numsim::cas::solve_status;
  auto tiny = numsim::cas::make_scalar_constant(1e-200);
  auto status = [&](auto const &e) {
    return numsim::cas::solve(e, x).status();
  };
  EXPECT_EQ(status(tiny * pow(x, _2) - tiny), solve_status::unsupported);
  EXPECT_EQ(status(tiny * pow(x, _2) + tiny), solve_status::unsupported);
  EXPECT_EQ(status(pow(x, _2) + tiny * x), solve_status::unsupported);
  EXPECT_EQ(status(tiny * y * pow(x, _2) + tiny * a),
            solve_status::unsupported);
  // quotients that leave the double range
  auto huge = numsim::cas::make_scalar_constant(1e300);
  EXPECT_EQ(status(tiny * x + huge), solve_status::unsupported);
  EXPECT_EQ(status(huge * x + tiny), solve_status::unsupported);
  // zero stays a root when the constant term is zero
  EXPECT_PRINT(numsim::cas::solve(_2 * pow(x, _2), x)[0], "0");
}

TEST_F(ScalarSolveFixture, Solve_NonFiniteInsideASymbolicTermIsUnsupported) {
  using numsim::cas::solve_status;
  auto inf = numsim::cas::make_scalar_constant(
      std::numeric_limits<double>::infinity());
  auto nan = numsim::cas::make_scalar_constant(
      std::numeric_limits<double>::quiet_NaN());
  auto status = [&](auto const &e) {
    return numsim::cas::solve(e, x).status();
  };
  EXPECT_EQ(status(x + inf * y), solve_status::unsupported);
  EXPECT_EQ(status(x + (nan + y)), solve_status::unsupported);
  EXPECT_EQ(status(pow(x, _2) + inf * y * x + c), solve_status::unsupported);
  auto [p] = numsim::cas::make_scalar_variable("p");
  p.assumption(numsim::cas::positive{});
  EXPECT_EQ(status(inf * p), solve_status::independent);
  EXPECT_EQ(status(p / inf), solve_status::independent);
  EXPECT_EQ(status(nan + p), solve_status::independent);
}

TEST_F(ScalarSolveFixture, Solve_RootsRespectArithmeticAssumptions) {
  using numsim::cas::solve_status;
  auto unknown = [](auto fact) {
    auto [v] = numsim::cas::make_scalar_variable("v");
    v.assumption(fact);
    return v;
  };
  auto status = [](auto const &e, auto const &u) {
    return numsim::cas::solve(e, u).status();
  };
  auto n = unknown(numsim::cas::integer{});
  EXPECT_EQ(status(_2 * n - _1, n), solve_status::no_solution);
  EXPECT_EQ(status(_2 * n - _4, n), solve_status::solved);
  EXPECT_EQ(status(n - y, n), solve_status::unsupported);
  auto e = unknown(numsim::cas::even{});
  EXPECT_EQ(status(e - _3, e), solve_status::no_solution);
  EXPECT_EQ(status(e - _4, e), solve_status::solved);
  auto o = unknown(numsim::cas::odd{});
  EXPECT_EQ(status(o - _4, o), solve_status::no_solution);
  auto p = unknown(numsim::cas::prime{});
  EXPECT_EQ(status(p - _4, p), solve_status::no_solution);
  EXPECT_EQ(status(p - _3, p), solve_status::solved);
  auto q = unknown(numsim::cas::rational{});
  EXPECT_EQ(status(_2 * q - _1, q), solve_status::solved);
  EXPECT_EQ(status(pow(q, _2) - _2, q), solve_status::unsupported);
  // a symbolic leading coefficient may vanish
  EXPECT_EQ(status(a * (_2 * n - _1), n), solve_status::unsupported);
}

TEST_F(ScalarSolveFixture, PolyCoeff_DegreeOverflowIsNotPolynomial) {
  auto big = pow(x, numsim::cas::make_scalar_constant(1LL << 62));
  EXPECT_FALSE(numsim::cas::polynomial_coefficients((big + _1) * (big - _1), x)
                   .has_value());
}

// Decimal literals are exact, so a double root is recognised as one.
TEST_F(ScalarSolveFixture, Solve_RoundedFactorsNeverHaveNoSolution) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  auto status = [&](auto const &e) {
    return numsim::cas::solve(e, x).status();
  };
  auto double_root = [&](auto const &e, char const *root) {
    auto r = numsim::cas::solve(e, x);
    ASSERT_EQ(r.size(), 1u) << e;
    EXPECT_TRUE(r.branches()[0].conditions.empty());
    EXPECT_PRINT(r[0], root);
  };
  double_root((k(0.2) * x + k(0.65)) * (k(0.4) * x + k(1.3)), "-13/4");
  double_root(pow(x, _2) - k(1.4) * x + k(0.49), "7/10");
  // the products leave the int64 range
  EXPECT_EQ(status((x - k(3000000019LL)) * (_3 * x - k(9000000057LL))),
            solve_status::unsupported);
  // the product of the literals is already rounded, but both roots are real
  for (int i = 1; i < 40; ++i)
    for (int j = 1; j < 40; ++j) {
      auto r = k(i / 10.0);
      EXPECT_NE(status((x - r) * (k(j / 10.0) * x - k(j / 10.0) * r)),
                solve_status::no_solution)
          << i << " " << j;
    }
}

TEST_F(ScalarSolveFixture, Solve_ClearDiscriminantsStaySolved) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  auto status = [&](auto const &e) {
    return numsim::cas::solve(e, x).status();
  };
  auto [p] = numsim::cas::make_scalar_variable("p");
  p.assumption(numsim::cas::positive{});
  EXPECT_EQ(status(k(1.5) * pow(x, _2) - k(2.3) * x + k(0.1)),
            solve_status::solved);
  EXPECT_EQ(status(k(0.1) * pow(x, _2) + k(0.1) * x + k(0.1)),
            solve_status::no_solution);
  // the discriminant of these literals is exactly zero
  EXPECT_PRINT(numsim::cas::solve(k(0.5) * pow(x, _2) + x + k(0.5), x)[0],
               "-1");
  EXPECT_PRINT(numsim::cas::solve(k(0.3) * (x + _1) - k(0.3), x)[0], "0");
  auto symbolic = numsim::cas::solve(pow(x, _2) - k(5.5) * p * x + p * p, x);
  ASSERT_EQ(symbolic.size(), 2u);
  EXPECT_TRUE(symbolic.branches()[0].conditions.empty());
  EXPECT_EQ(status(k(2.1e11) * pow(x, _2) + k(1e-3) * p * x - a),
            solve_status::solved);
}

TEST_F(ScalarSolveFixture, Solve_CancelledByRoundingIsUnsupported) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  auto status = [&](auto const &e) {
    return numsim::cas::solve(e, x).status();
  };
  auto B = k(4000000000000000000LL);
  EXPECT_EQ(status(B * (x + _1) + B * (x + _2) + B * (x + _3) + (x + k(5)) -
                   B * (x + k(6)) - B * (x + k(7)) - B * (x + k(8))),
            solve_status::unsupported);
  EXPECT_EQ(status(B * (x + a) + B * (x + b) + B * (x + c) + (x + k(5)) -
                   B * (x + _2 * a) - B * (x + _2 * b) - B * (x + _2 * c)),
            solve_status::unsupported);
  EXPECT_EQ(status(k(0.1) * (x + _1) + k(0.2) * (x + _2) - k(0.3) * (x + _3)),
            solve_status::no_solution);
}

TEST_F(ScalarSolveFixture, Solve_SymbolicTermsCancelledByRounding) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  auto status = [&](auto const &e) {
    return numsim::cas::solve(e, x).status();
  };
  y.assumption(numsim::cas::positive{});
  auto small = k(0.3) * y;
  // the double root 7/10*y
  EXPECT_EQ(
      numsim::cas::solve((x - k(0.7) * y) * (_3 * x - k(2.1) * y), x).size(),
      1u);
  EXPECT_EQ(numsim::cas::solve(pow(x, _2) - k(1.4) * y * x + k(0.49) * y * y, x)
                .size(),
            1u);
  // coefficients of very different size do not cancel
  EXPECT_EQ(status(k(1e-9) * y * pow(x, _2) + k(1e9) * y * x + k(1e-9) * y),
            solve_status::solved);
  // exact literals whose sum leaves the integers
  auto B = k(4000000000000000000LL) * y;
  EXPECT_EQ(status(B * (x + _1) + B * (x + _2) + B * (x + _3) + y * (x + k(5)) -
                   B * (x + k(6)) - B * (x + k(7)) - B * (x + k(8))),
            solve_status::unsupported);
  auto N = k(4000000000000000000LL);
  EXPECT_EQ(
      status((N * y) * (x + _1) + (N * y) * (x + _2) + (N * y) * (x + _3)),
      solve_status::unsupported);
  // the same literal cancels exactly, and decimals may merge
  EXPECT_EQ(status(small * (x + _1) - small * (x + _2)),
            solve_status::independent);
  EXPECT_PRINT(numsim::cas::solve(small * (x + _1) - small, x)[0], "0");
  EXPECT_EQ(status((k(1.1) * x + k(0.3) * y) * (k(2.2) * x + k(0.7) * y)),
            solve_status::solved);
}

// Literals that double arithmetic would absorb or cancel. The variables are
// renamed because the order of the terms follows hashes.
TEST_F(ScalarSolveFixture, Solve_AbsorbedLiteralsAreExact) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  for (int i = 0; i < 30; ++i) {
    auto name = [i](char const *base) { return base + std::to_string(i); };
    auto [u, w] = numsim::cas::make_scalar_variable(name("u"), name("w"));
    auto [p, q] = numsim::cas::make_scalar_variable(name("p"), name("q"));
    p.assumption(numsim::cas::positive{});
    q.assumption(numsim::cas::positive{});
    auto solve = [&](auto const &e) { return numsim::cas::solve(e, u); };
    numsim::cas::scalar_evaluator<double> ev;
    ev.set(p, 2.0);
    ev.set(q, 3.0);
    ev.set(w, 0.5);

    // 1*u + 1e16 + 2 - p + 1e16*w
    auto linear = solve((k(1e16) + p) * (u + _1) + (_1 - p) * (u + _2) +
                        k(1e16) * (w - u));
    ASSERT_EQ(linear.size(), 1u);
    EXPECT_NEAR(ev.apply(linear[0]), -1.5e16, 8);
    // 0.06*u - 0.06*u + 0.6/(p + q) + 0.06*q
    EXPECT_EQ(solve((k(0.1) * (p + q) * u + _1) * (k(0.6) * pow(p + q, k(-1))) +
                    k(0.06) * (q - u))
                  .status(),
              solve_status::no_solution);
    // lead*u^2 + mid*p*u + p^2
    auto quadratic = [&](double lead, double mid) {
      return solve((k(1e16) * u + _1) * u + (k(lead) * u + _2) * u -
                   (k(1e16) * u + _3) * u + k(mid) * p * u + p * p);
    };
    auto two = quadratic(99.1, 19.95);
    ASSERT_EQ(two.size(), 2u);
    EXPECT_TRUE(two.branches()[0].conditions.empty());
    EXPECT_NEAR(ev.apply(two[0]) * ev.apply(two[1]), 4 / 99.1, 1e-12);
    EXPECT_EQ(quadratic(101.0, 20.05).status(), solve_status::no_solution);
    EXPECT_EQ(
        solve(pow(p, k(0.1)) * (pow(p, k(0.3)) * u + _1) - pow(p, k(0.4)) * u)
            .status(),
        solve_status::no_solution);
    EXPECT_EQ(solve(exp(k(0.1) * p) * (exp(k(0.3) * p) * u + _1) -
                    exp(k(0.4) * p) * u)
                  .status(),
              solve_status::no_solution);
    // p*u + p*(1e16 + 2 - 3e16)
    auto absorbed =
        solve(k(1e16) * p * (u + _1) + p * (u + _2) - k(1e16) * p * (u + _3));
    EXPECT_EQ(absorbed.status(), solve_status::solved);
    // u cancels
    EXPECT_NE(solve(k(0.1) * p * (u + _1) + k(0.2) * p * (u + _2) -
                    k(0.3) * p * (u + _3))
                  .status(),
              solve_status::solved);
    // the square of the middle coefficient overflows, so its sign is open
    auto v1 = _1 + p;
    auto v2 = _2 + p;
    for (auto const &branch :
         solve((k(1e16) * v1 * u + _1) * u + (k(0.3) * v1 * u + _2) * u +
               (k(1e5) * v2 * u + k(7)) * u - (k(1e16) * v1 * u + k(10)) * u +
               k(std::sqrt(4e5 * (1 + 1e-7))) * v2 * u + v2)
             .branches())
      EXPECT_FALSE(branch.conditions.empty());
  }
}

// Literals and products that leave the exact range prove nothing.
TEST_F(ScalarSolveFixture, Solve_InexactNumbersProveNothing) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  auto status = [&](auto const &e) {
    return numsim::cas::solve(e, x).status();
  };
  auto tiny = k(1e-20);
  auto linear = numsim::cas::solve(tiny * x - y, x);
  ASSERT_EQ(linear.size(), 1u);
  EXPECT_EQ(linear.branches()[0].conditions.size(), 1u);
  EXPECT_EQ(status(tiny * pow(x, _2) + _1), solve_status::unsupported);

  // sixteen digits: b^2 overflows
  auto roots = numsim::cas::solve(
      pow(x, _2) - k(80769.23076923077) * x + k(0.3333333333333333), x);
  ASSERT_EQ(roots.size(), 2u);
  for (auto const &branch : roots.branches())
    EXPECT_EQ(branch.conditions.size(), 2u);
  EXPECT_EQ(
      status(pow(x, _2) + k(0.3333333333333333) * x + k(80769.23076923077)),
      solve_status::unsupported);
  // a coefficient overflows
  EXPECT_EQ(status((x - k(0.3333333333333333)) * (x - k(0.1428571428571428))),
            solve_status::unsupported);
  // 4e18 + 0.2 rounds to 4e18, which then cancels
  auto [p] = numsim::cas::make_scalar_variable("p");
  p.assumption(numsim::cas::positive{});
  auto big = k(4000000000000000000LL);
  EXPECT_EQ(status((big * p * x + k(0.2)) * x + (k(0.2) * p * x + k(0.2)) * x -
                   (big * p * x + _2) * x - k(5) * p),
            solve_status::unsupported);

  // b^2 and 4ac round to the same multiple of y^2, but differ by y^2
  EXPECT_EQ(status(pow(x, _2) - k(4049691347LL) * y * x +
                   k(4100000001491668602LL) * y * y),
            solve_status::unsupported);

  // an assumption cannot be decided either
  EXPECT_EQ(numsim::cas::solve(p + tiny, p).status(),
            solve_status::unsupported);
  auto [n] = numsim::cas::make_scalar_variable("n");
  n.assumption(numsim::cas::integer{});
  EXPECT_EQ(numsim::cas::solve(n - tiny, n).status(),
            solve_status::unsupported);
  // absent unknown: the number is what was written
  EXPECT_EQ(numsim::cas::solve(y - y + tiny, x).status(),
            solve_status::no_solution);
}

TEST_F(ScalarSolveFixture, Solve_DoublesDecideLikeIntegers) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  EXPECT_EQ(numsim::cas::solve(pow(x, _2) + k(1.0), x).status(),
            solve_status::no_solution);
  auto [p] = numsim::cas::make_scalar_variable("p");
  p.assumption(numsim::cas::positive{});
  y.assumption(numsim::cas::positive{});
  auto r = numsim::cas::solve(
      k(0.1) * p * (x + _2) + y * (x + k(5)) - k(0.1) * p * (x + _4), x);
  ASSERT_EQ(r.size(), 1u);
  EXPECT_TRUE(r.branches()[0].conditions.empty());
  numsim::cas::scalar_evaluator<double> ev;
  ev.set(p, 3.0);
  ev.set(y, 2.0);
  EXPECT_NEAR(ev.apply(r[0]), 0.2 * 3 / 2 - 5, 1e-12);
}

TEST_F(ScalarSolveFixture, Solve_LiteralsInExponentsStaySolvable) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  auto [K, e0, s0] = numsim::cas::make_scalar_variable("K", "e0", "s0");
  K.assumption(numsim::cas::positive{});
  e0.assumption(numsim::cas::positive{});
  auto eq = K * pow(e0, k(0.2)) * (x - e0) + k(3.5) * x - s0;
  EXPECT_EQ(numsim::cas::solve(eq, x).status(), solve_status::solved);
}

// The sign of a lower coefficient is irrelevant to an unconstrained root.
TEST_F(ScalarSolveFixture, Solve_NoiseInALowerCoefficientIsSolved) {
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  numsim::cas::scalar_evaluator<double> ev;
  auto root = [&](auto const &e, double expected) {
    auto r = numsim::cas::solve(e, x);
    ASSERT_GE(r.size(), 1u) << e;
    EXPECT_NEAR(ev.apply(r[0]), expected, 1e-9) << e;
  };
  root(k(2.1e5) * (x - k(0.0013)) + k(273.0), 0);
  root(k(1.1) * (x + k(0.2)) + k(2.2) * (x - k(0.1)), 0);
  root(k(0.1) * (x + _3) - k(0.3), 0);
  root((x - k(0.7)) * (_3 * x + k(2.1)), 0.7);
  EXPECT_EQ(numsim::cas::solve((x + k(0.1)) * (x + k(0.2)) - k(0.02), x).size(),
            2u);
  // zero is not positive
  auto [p] = numsim::cas::make_scalar_variable("p");
  p.assumption(numsim::cas::positive{});
  EXPECT_EQ(numsim::cas::solve(k(0.1) * (p + _3) - k(0.3), p).status(),
            numsim::cas::solve_status::no_solution);
}

TEST_F(ScalarSolveFixture, Solve_DecimalRootsMatchIntegers) {
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };
  for (auto const &assume : {std::function<void(scalar_expr &)>([](auto &v) {
                               v.assumption(numsim::cas::integer{});
                             }),
                             std::function<void(scalar_expr &)>([](auto &v) {
                               v.assumption(numsim::cas::prime{});
                             })}) {
    auto [n] = numsim::cas::make_scalar_variable("n");
    assume(n);
    auto status = [&](auto const &e) {
      return numsim::cas::solve(e, n).status();
    };
    EXPECT_EQ(status(k(0.1) * n - k(0.5)), solve_status::solved);
    // in doubles the quotient is the integer 8e15
    EXPECT_EQ(status(k(3.0) * n - k(24000000000000004.0)),
              solve_status::no_solution);
    EXPECT_EQ(status(k(0.5) * n - k(1.5)), solve_status::solved);
  }
}

TEST_F(ScalarSolveFixture, Solve_SharedFactorsAreJudgedOnce) {
  auto [n, m] = numsim::cas::make_scalar_variable("n", "m");
  n.assumption(numsim::cas::integer{});
  m.assumption(numsim::cas::integer{});
  a.assumption(numsim::cas::positive{});
  auto whole = m;
  auto sign_open = sqrt(a);
  for (int i = 0; i < 40; ++i) {
    auto name = [i](char const *base) { return base + std::to_string(i); };
    auto [v, w] = numsim::cas::make_scalar_variable(name("v"), name("w"));
    v.assumption(numsim::cas::positive{});
    w.assumption(numsim::cas::positive{});
    sign_open = (sign_open + v) * (sign_open + w);
    auto [g, h] = numsim::cas::make_scalar_variable(name("g"), name("h"));
    g.assumption(numsim::cas::integer{});
    h.assumption(numsim::cas::integer{});
    whole = (whole + g) * (whole + h);
  }
  EXPECT_EQ(numsim::cas::solve(sign_open * x - _1, x).size(), 1u);
  EXPECT_EQ(numsim::cas::solve(n - whole, n).size(), 1u);
}

TEST_F(ScalarSolveFixture, Solve_IntegerCombinationsAreIntegers) {
  using numsim::cas::solve_status;
  auto [n, m, e, f, o, q] =
      numsim::cas::make_scalar_variable("n", "m", "e", "f", "o", "q");
  n.assumption(numsim::cas::integer{});
  m.assumption(numsim::cas::integer{});
  e.assumption(numsim::cas::even{});
  f.assumption(numsim::cas::even{});
  o.assumption(numsim::cas::odd{});
  q.assumption(numsim::cas::rational{});
  auto status = [](auto const &eq, auto const &u) {
    return numsim::cas::solve(eq, u).status();
  };
  for (auto const &eq : {n + m, n + o, n - _2 * m, n - m - _1, n - m * o,
                         n - numsim::cas::make_scalar_constant(2.0)})
    EXPECT_EQ(status(eq, n), solve_status::solved) << eq;
  EXPECT_EQ(status(n - sign(y), n), solve_status::solved);
  EXPECT_EQ(status(q - sign(y), q), solve_status::solved);
  EXPECT_EQ(status(e + f, e), solve_status::solved);
  EXPECT_EQ(status(q + m, q), solve_status::solved);
  EXPECT_EQ(status(n - y, n), solve_status::unsupported);
  EXPECT_EQ(status(n - q, n), solve_status::unsupported);
  EXPECT_EQ(status(e - m, e), solve_status::unsupported);
  EXPECT_EQ(status(n - numsim::cas::make_scalar_constant(2.5), n),
            solve_status::no_solution);
  EXPECT_PRINT(numsim::cas::solve(pow(n, _2) - _4, n)[0], "2");
  // parity of negative numbers
  EXPECT_EQ(status(o + _3, o), solve_status::solved);
  EXPECT_EQ(status(e + _3, e), solve_status::no_solution);
}

// Doubles per level if a shared node is visited through every parent.
TEST_F(ScalarSolveFixture, Solve_SharedSubexpressionsAreVisitedOnce) {
  auto e = y;
  for (int i = 0; i < 40; ++i)
    e = sin(e) * cos(e);
  EXPECT_EQ(numsim::cas::solve(x - e, x).size(), 1u);
}

// The stable root c/q is a quotient, so its sign has to be read through the
// reciprocal power.
TEST_F(ScalarSolveFixture, Solve_SignOfAQuotientRootIsDecided) {
  using numsim::cas::solve;
  using numsim::cas::solve_status;
  numsim::cas::scalar_evaluator<double> ev;
  auto [p] = numsim::cas::make_scalar_variable("p");
  p.assumption(numsim::cas::positive{});

  // both roots are negative
  EXPECT_EQ(solve(pow(p, _2) + _3 * p + _1, p).status(),
            solve_status::no_solution);

  // one root of each sign
  auto mixed = solve(pow(p, _2) - p - _1, p);
  ASSERT_EQ(mixed.size(), 1u);
  EXPECT_NEAR(ev.apply(mixed[0]), (1.0 + std::sqrt(5.0)) / 2.0, 1e-12);
  EXPECT_TRUE(mixed.branches()[0].conditions.empty());

  // both roots are positive, so neither keeps a condition
  auto both = solve(pow(p, _2) - _3 * p + _1, p);
  ASSERT_EQ(both.size(), 2u);
  for (auto const &branch : both.branches())
    EXPECT_TRUE(branch.conditions.empty()) << branch.value;
  EXPECT_NEAR(ev.apply(both[0]) + ev.apply(both[1]), 3.0, 1e-12);
  EXPECT_NEAR(ev.apply(both[0]) * ev.apply(both[1]), 1.0, 1e-12);
}

TEST_F(ScalarSolveFixture, Solve_RationalSquareDiscriminantsGiveExactRoots) {
  using numsim::cas::solve;
  using numsim::cas::solve_status;
  auto k = [](auto v) { return numsim::cas::make_scalar_constant(v); };

  auto r = solve(pow(x, _2) - k(1.5) * x + k(0.5), x);
  ASSERT_EQ(r.size(), 2u);
  EXPECT_PRINT(r[0], "1");
  EXPECT_PRINT(r[1], "1/2");

  auto [n] = numsim::cas::make_scalar_variable("n");
  n.assumption(numsim::cas::integer{});
  auto whole = solve(pow(n, _2) - k(1.5) * n + k(0.5), n);
  ASSERT_EQ(whole.status(), solve_status::solved);
  ASSERT_EQ(whole.size(), 1u);
  EXPECT_PRINT(whole[0], "1");

  // x^2 = 4/9 through rational coefficients
  auto four_ninths = numsim::cas::make_scalar_constant(
      numsim::cas::scalar_number{std::int64_t{4}, std::int64_t{9}});
  auto q = solve(pow(x, _2) - four_ninths, x);
  ASSERT_EQ(q.size(), 2u);
  EXPECT_PRINT(q[0], "2/3");
  EXPECT_PRINT(q[1], "-2/3");
}

// The integer root is exact over the whole int64 range, not only below 2^52.
TEST_F(ScalarSolveFixture, Solve_LargePerfectSquaresGiveExactRoots) {
  using numsim::cas::solve;
  auto k = [](std::int64_t v) { return numsim::cas::make_scalar_constant(v); };
  // discriminant 4 * 2^60 = (2^31)^2
  auto r = solve(pow(x, _2) - k(std::int64_t{1} << 60), x);
  ASSERT_EQ(r.size(), 2u);
  EXPECT_PRINT(r[0], "1073741824");
  EXPECT_PRINT(r[1], "-1073741824");

  // one off a square: the root must not be rounded to an integer
  auto off = solve(pow(x, _2) - k((std::int64_t{1} << 60) + 1), x);
  ASSERT_EQ(off.size(), 2u);
  EXPECT_FALSE(
      numsim::cas::domain_traits<numsim::cas::scalar_expression>::try_numeric(
          off[0])
          .has_value());
}

TEST(ExactLiterals, ReadAsShortestDecimals) {
  using namespace numsim::cas;
  auto is = [](double value, scalar_number const &expected) {
    auto const exact = exact_value(value);
    ASSERT_TRUE(exact.has_value()) << value;
    EXPECT_FALSE(is_inexact(*exact)) << value;
    EXPECT_TRUE(*exact == expected) << value << " " << *exact;
  };
  is(0.1, {1, 10});
  is(-0.25, {-1, 4});
  is(99.1, {991, 10});
  is(0.30000000000000004, {30000000000000004, 100000000000000000});
  is(1e-9, {1, 1000000000});
  is(1e-18, {1, 1000000000000000000});
  is(3.0, scalar_number{3});
  is(-0.0, scalar_number{0});
  is(1e16, scalar_number{10000000000000000LL});
  is(0x1p60, scalar_number{std::int64_t{1} << 60});
  for (double const value : {1e-19, 5.551115123125783e-17, 0x1p63, -0x1p63,
                             1e300, std::numeric_limits<double>::denorm_min(),
                             std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()})
    EXPECT_FALSE(exact_value(value).has_value()) << value;
  // every exact value converts back to the double it was read from
  std::mt19937_64 gen(7);
  for (int i = 0; i < 2000; ++i) {
    double const value =
        std::ldexp(double(gen() >> 11) / 0x1p53, int(gen() % 40) - 10);
    if (auto const exact = exact_value(value)) {
      scalar_evaluator<double> ev;
      EXPECT_DOUBLE_EQ(ev.apply(make_expression<scalar_constant>(*exact)),
                       value);
    }
  }
}

TEST(ExactLiterals, ReachEveryDomainAndKeepTheRest) {
  using namespace numsim::cas;
  auto k = make_scalar_constant(0.5);
  auto [s] = make_scalar_variable("s");
  auto A = make_expression<tensor>("A", 3, 2);
  auto scalar = sin(k * s);
  auto tensorial = if_then_else(trace(sin(k) * A), scalar * A, A);
  EXPECT_TRUE(any_number(tensorial, is_inexact));
  EXPECT_FALSE(any_number(with_exact_literals(scalar), is_inexact));
  EXPECT_FALSE(any_number(with_exact_literals(tensorial), is_inexact));
  EXPECT_FALSE(any_number(with_exact_literals(trace(scalar * A)), is_inexact));

  // nothing to rewrite, or nothing that fits: the same node
  auto exact = sin(s) + s;
  EXPECT_EQ(with_exact_literals(exact).data().get(), exact.data().get());
  auto tiny = make_scalar_constant(1e-30) * s;
  EXPECT_EQ(with_exact_literals(tiny).data().get(), tiny.data().get());
}

TEST(ExactLiterals, ScopeSeesOnlyItsOwnArithmetic) {
  using namespace numsim::cas;
  scalar_number const big{std::numeric_limits<std::int64_t>::max()};
  exactness_scope outer;
  {
    exactness_scope inner;
    static_cast<void>(scalar_number{1, 3} + scalar_number{1, 6});
    EXPECT_FALSE(inner.lost());
    static_cast<void>(big + big);
    EXPECT_TRUE(inner.lost());
    EXPECT_EQ(inner.error_growth(), 1.0);
  }
  EXPECT_TRUE(outer.lost());
  {
    exactness_scope inner;
    EXPECT_FALSE(inner.lost());
    static_cast<void>(scalar_number{1.0} - scalar_number{0.999});
    EXPECT_GT(inner.error_growth(), 900.0);
    static_cast<void>(scalar_number{1e-200} * scalar_number{1e-200});
    EXPECT_FALSE(inner.error_growth() < 1e300);
  }
  {
    exactness_scope clean;
    EXPECT_FALSE(clean.lost());
  }
  EXPECT_TRUE(outer.lost());
  // sums over a common denominator, and no square beyond the last one needed
  exactness_scope exact;
  static_cast<void>(scalar_number{1, 1000000000000000000} +
                    scalar_number{3, 1000000000000000000});
  static_cast<void>(pow(scalar_number{3000000000LL}, scalar_number{2}));
  EXPECT_FALSE(exact.lost());
}

TEST(AnyNumber, ReachesEveryDomain) {
  using namespace numsim::cas;
  auto inf = make_scalar_constant(std::numeric_limits<double>::infinity());
  auto [s] = make_scalar_variable("s");
  auto A = make_expression<tensor>("A", 3, 2);
  auto scalar = sin(inf * s);
  EXPECT_TRUE(any_number(scalar, is_non_finite));
  EXPECT_TRUE(any_number(scalar * A, is_non_finite));
  EXPECT_TRUE(any_number(trace(scalar * A + A * A), is_non_finite));
  EXPECT_TRUE(any_number(scalar * trace(A), is_non_finite));
  EXPECT_TRUE(any_number((scalar * trace(A)) * A, is_non_finite));
  EXPECT_FALSE(any_number((s * trace(A)) * A + A, is_non_finite));
}

TEST_F(ScalarSolveFixture, Solve_InvalidHolderThrows) {
  using holder = numsim::cas::expression_holder<numsim::cas::scalar_expression>;
  EXPECT_THROW((void)numsim::cas::solve(holder{}, x),
               numsim::cas::invalid_expression_error);
  EXPECT_THROW((void)numsim::cas::solve(x, holder{}),
               numsim::cas::invalid_expression_error);
}

TEST(SolveResult, StatusAndBranchesCannotDisagree) {
  using result = numsim::cas::solve_result<numsim::cas::scalar_expression>;
  EXPECT_THROW((void)result::solved({}), numsim::cas::internal_error);
  EXPECT_THROW(
      (void)result::without_solution(numsim::cas::solve_status::solved),
      numsim::cas::internal_error);
  EXPECT_TRUE(
      result::without_solution(numsim::cas::solve_status::unsupported).empty());
}

// ============================================================================
// Tensor Solve Tests
// ============================================================================

namespace {

using numsim::cas::expression_holder;
using numsim::cas::make_expression;
using numsim::cas::tensor;
using numsim::cas::tensor_data;
using numsim::cas::tensor_evaluator;
using numsim::cas::tensor_expression;
using numsim::cas::tensor_zero;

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
auto const &solve_as_tmech(numsim::cas::tensor_data_base<double> const &data) {
  return static_cast<tensor_data<double, Dim, Rank> const &>(data).data();
}

constexpr double solve_tol = 1e-10;

} // namespace

TEST(TensorSolve, LinearXMinusA) {
  // solve(X - A, X)  →  A
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto solutions = numsim::cas::solve(X - A, X);
  ASSERT_EQ(solutions.size(), 1u);

  // Evaluate numerically
  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<2, 2>({1.0, 2.0,
                                          3.0, 4.0}));
  // clang-format on
  auto result = ev.apply(solutions[0]);
  ASSERT_NE(result, nullptr);
  auto expected = make_solve_tmech<2, 2>({1.0, 2.0, 3.0, 4.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<2, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, Linear2XMinusA) {
  // solve(2*X - A, X)  →  A/2
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto two = numsim::cas::make_scalar_constant(2);
  auto solutions = numsim::cas::solve(two * X - A, X);
  ASSERT_EQ(solutions.size(), 1u);

  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<2, 2>({2.0, 4.0,
                                          6.0, 8.0}));
  // clang-format on
  auto result = ev.apply(solutions[0]);
  ASSERT_NE(result, nullptr);
  auto expected = make_solve_tmech<2, 2>({1.0, 2.0, 3.0, 4.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<2, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, LinearXPlusA) {
  // solve(X + A, X)  →  -A
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto solutions = numsim::cas::solve(X + A, X);
  ASSERT_EQ(solutions.size(), 1u);

  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<2, 2>({1.0, 2.0,
                                          3.0, 4.0}));
  // clang-format on
  auto result = ev.apply(solutions[0]);
  ASSERT_NE(result, nullptr);
  auto expected = make_solve_tmech<2, 2>({-1.0, -2.0, -3.0, -4.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<2, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, NonlinearXSquared) {
  // solve(X*X - A, X)  →  {} (nonlinear, X appears in derivative)
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto XX = numsim::cas::inner_product(X, numsim::cas::sequence{2}, X,
                                       numsim::cas::sequence{1});
  auto solutions = numsim::cas::solve(XX - A, X);
  EXPECT_TRUE(solutions.empty());
}

TEST(TensorSolve, LinearAMinusX) {
  // solve(A - X, X)  →  A  (D = -I4, tests tensor_negative(identity) path)
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);

  auto solutions = numsim::cas::solve(A - X, X);
  ASSERT_EQ(solutions.size(), 1u);

  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<2, 2>({5.0, 6.0,
                                          7.0, 8.0}));
  // clang-format on
  auto result = ev.apply(solutions[0]);
  ASSERT_NE(result, nullptr);
  auto expected = make_solve_tmech<2, 2>({5.0, 6.0, 7.0, 8.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<2, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, LinearXMinusA_Dim3) {
  // solve(X - A, X)  →  A  (dim=3 to verify generality)
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);

  auto solutions = numsim::cas::solve(X - A, X);
  ASSERT_EQ(solutions.size(), 1u);

  tensor_evaluator<double> ev;
  // clang-format off
  ev.set(A, make_solve_test_data<3, 2>({1.0, 2.0, 3.0,
                                          4.0, 5.0, 6.0,
                                          7.0, 8.0, 9.0}));
  // clang-format on
  auto result = ev.apply(solutions[0]);
  ASSERT_NE(result, nullptr);
  auto expected =
      make_solve_tmech<3, 2>({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0});
  EXPECT_TRUE(
      tmech::almost_equal(solve_as_tmech<3, 2>(*result), expected, solve_tol));
}

TEST(TensorSolve, VariableNotInEquation) {
  // solve(A + B, X)  →  {} (X not in equation)
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);

  auto solutions = numsim::cas::solve(A + B, X);
  EXPECT_TRUE(solutions.empty());
}

TEST(TensorSolve, StatusTellsWhyTheListIsEmpty) {
  using numsim::cas::solve_status;
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);
  EXPECT_EQ(numsim::cas::solve(X - A, X).status(), solve_status::solved);
  EXPECT_EQ(numsim::cas::solve(X - X, X).status(), solve_status::all_values);
  EXPECT_EQ(numsim::cas::solve(A, X).status(), solve_status::independent);
  EXPECT_EQ(numsim::cas::solve(X * X - A, X).status(),
            solve_status::unsupported);
}

TEST(TensorSolve, SymbolicFactorIsAConditionUnlessProven) {
  using numsim::cas::condition_kind;
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);
  auto k = make_expression<numsim::cas::scalar>("k");
  auto r = numsim::cas::solve(k * X - A, X);
  ASSERT_EQ(r.size(), 1u);
  ASSERT_EQ(r.branches()[0].conditions.size(), 1u);
  auto const &condition = r.branches()[0].conditions[0];
  EXPECT_EQ(condition.kind, condition_kind::nonzero);
  ASSERT_TRUE(
      numsim::cas::is_same<numsim::cas::tensor_to_scalar_scalar_wrapper>(
          condition.expr));
  EXPECT_EQ(
      condition.expr.get<numsim::cas::tensor_to_scalar_scalar_wrapper>().expr(),
      k);

  k.assumption(numsim::cas::positive{});
  EXPECT_TRUE(
      numsim::cas::solve(k * X - A, X).branches()[0].conditions.empty());
}

// diff treats a piecewise condition as constant, so a constant derivative does
// not make the equation affine.
TEST(TensorSolve, PiecewiseEquationIsUnsupported) {
  using namespace numsim::cas;
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);
  auto zero = make_expression<tensor_zero>(2, 2);
  for (auto const &e :
       {if_then_else(trace(X), A, zero), if_then_else(trace(X), A, B),
        X + if_then_else(trace(X), A, B), if_then_else(trace(X), X - A, X - B)})
    EXPECT_EQ(solve(e, X).status(), solve_status::unsupported);
  // a condition that does not involve X is fine
  EXPECT_EQ(solve(X + if_then_else(trace(A), A, B), X).size(), 1u);
}

// X cancels out: the constant that remains decides.
TEST(TensorSolve, PiecewiseWithAFreeConditionIsSolved) {
  using namespace numsim::cas;
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);
  auto [s] = make_scalar_variable("s");
  for (auto const &e :
       {if_then_else(s, X - A, X - B), if_then_else(trace(A), X - A, X - B)})
    EXPECT_EQ(solve(e, X).status(), solve_status::solved);
  EXPECT_EQ(solve(if_then_else(trace(X), X - A, X - B), X).status(),
            solve_status::unsupported);
  EXPECT_EQ(solve(if_then_else(s, 2 * X - A, X - B), X).status(),
            solve_status::unsupported);
}

TEST(TensorSolve, NonFiniteNumbersAreUnsupported) {
  using namespace numsim::cas;
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto nan = make_scalar_constant(std::numeric_limits<double>::quiet_NaN());
  auto inf = make_scalar_constant(std::numeric_limits<double>::infinity());
  for (auto const &e : {nan * X - A, inf * X - A, X - nan * A,
                        make_scalar_constant(1e-320) * X - A})
    EXPECT_EQ(solve(e, X).status(), solve_status::unsupported);
}

TEST(TensorSolve, SolutionMustShareTheAssumptionsOfTheUnknown) {
  using namespace numsim::cas;
  auto Q = make_expression<tensor>("Q", 3, 2);
  auto M = make_expression<tensor>("M", 3, 2);
  auto N = make_expression<tensor>("N", 3, 2);
  assume_proper_rotation(Q);
  assume_improper_rotation(M);
  assume_proper_rotation(N);
  EXPECT_EQ(solve(Q - M, Q).status(), solve_status::unsupported);
  EXPECT_EQ(solve(Q - N, Q).status(), solve_status::solved);
  auto P = make_expression<tensor>("P", 3, 4);
  auto D = make_expression<tensor>("D", 3, 4);
  assume_positive_definite(P);
  EXPECT_EQ(solve(P, P).status(), solve_status::unsupported);
  EXPECT_EQ(solve(P + D, P).status(), solve_status::unsupported);
}

TEST(TensorSolve, FactorCancelledByRoundingIsUnsupported) {
  using namespace numsim::cas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  auto big = make_scalar_constant(1e16);
  EXPECT_EQ(
      solve(big * (X + A) + make_scalar_constant(0.3) * (X + C) - big * X, X)
          .status(),
      solve_status::unsupported);
}

TEST(TensorSolve, InexactNumbersProveNothing) {
  using namespace numsim::cas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  auto S = make_expression<tensor>("S", 3, 2);
  auto T = make_expression<tensor>("T", 3, 2);
  assume_orthogonal(S);
  assume_orthogonal(T);
  auto tiny = make_scalar_constant(1e-20);
  auto found = solve(tiny * X - A, X);
  ASSERT_EQ(found.size(), 1u);
  EXPECT_EQ(found.branches()[0].conditions.size(), 1u);
  EXPECT_EQ(solve(S - T, S).status(), solve_status::solved);
  EXPECT_EQ(solve(tiny * S - tiny * T, S).status(), solve_status::unsupported);
  // 4e18 + 0.2 rounds to 4e18, which then cancels
  auto big = make_scalar_constant(4000000000000000000LL);
  EXPECT_EQ(
      solve(big * (X + A) + make_scalar_constant(0.2) * (X + C) - big * X, X)
          .status(),
      solve_status::unsupported);
}

TEST(TensorSolve, ConstantTermLostToRoundingIsUnsupported) {
  using namespace numsim::cas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);
  auto k = [](double v) { return make_scalar_constant(v); };
  EXPECT_EQ(solve(k(0x1p54) * (A + k(0x1p-54) * X) + (A + X) -
                      k(0x1p54) * (A + k(0x1p-53) * X),
                  X)
                .status(),
            solve_status::unsupported);
  // -7/10*X + 3/10*A, where doubles would lose the 3/10*A
  EXPECT_PRINT(solve(k(1e16) * (A + k(1e-16) * X) + k(0.3) * (A + X) +
                         k(-1e16) * (A + k(2e-16) * X),
                     X)[0],
               "-(10/7)*-((3/10)*A)");
  auto [s] = make_scalar_variable("s");
  EXPECT_EQ(
      solve(if_then_else(
                s, k(1e16) * (A + X) + k(0.3) * A - k(1e16) * (A + k(0.5) * X),
                k(5e15) * X),
            X)
          .status(),
      solve_status::unsupported);
  EXPECT_EQ(solve(k(0.3) * (X + A) - k(0.3) * A, X).status(),
            solve_status::solved);
  EXPECT_EQ(solve(X - k(0.1) * A - k(0.2) * A, X).status(),
            solve_status::solved);
}

TEST(TensorSolve, RotationsAreRecognisedStructurally) {
  using namespace numsim::cas;
  auto leaf = [](char const *name) {
    return make_expression<tensor>(name, 3, 2);
  };
  auto Q = leaf("Q"), R = leaf("R"), U = leaf("U"), V = leaf("V");
  assume_orthogonal(Q);
  assume_orthogonal(R);
  assume_proper_rotation(U);
  assume_proper_rotation(V);
  auto status = [](auto const &e, auto const &x) {
    return solve(e, x).status();
  };
  EXPECT_EQ(status(Q + R, Q), solve_status::solved);
  EXPECT_EQ(status(Q - trans(R), Q), solve_status::solved);
  EXPECT_EQ(status(2 * Q - 2 * R, Q), solve_status::solved);
  EXPECT_EQ(status(Q - 2 * R, Q), solve_status::unsupported);
  EXPECT_EQ(status(2 * Q + 2 * R, Q), solve_status::solved);
  EXPECT_EQ(status(2 * R - 2 * Q, Q), solve_status::solved);
  EXPECT_EQ(status(3 * (Q + R), Q), solve_status::solved);
  EXPECT_EQ(status(make_scalar_constant(49.0) * (Q + R), Q),
            solve_status::solved);
  EXPECT_EQ(status(make_scalar_constant(1e-20) * (Q + R), Q),
            solve_status::unsupported);
  EXPECT_EQ(status(U - make_expression<identity_tensor>(3, 2), U),
            solve_status::solved);
  EXPECT_EQ(status(U - trans(V), U), solve_status::solved);
  // -V has determinant -1 in three dimensions, and R's is open
  EXPECT_EQ(status(U + V, U), solve_status::unsupported);
  EXPECT_EQ(status(U - R, U), solve_status::unsupported);
  auto U2 = make_expression<tensor>("U", 2, 2);
  auto V2 = make_expression<tensor>("V", 2, 2);
  assume_proper_rotation(U2);
  assume_proper_rotation(V2);
  EXPECT_EQ(status(U2 + V2, U2), solve_status::solved);
}

TEST(TensorSolve, CancelledUnknownLeavesTheConstant) {
  using namespace numsim::cas;
  auto X = make_expression<tensor>("X", 2, 2);
  auto A = make_expression<tensor>("A", 2, 2);
  auto e = 3 * (2 * X - A) - 6 * X;
  ASSERT_TRUE(contains_expression(e, X));
  EXPECT_EQ(solve(e, X).status(), solve_status::independent);
}

TEST(TensorSolve, OrthogonalUnknownNeedsAnOrthogonalSolution) {
  using numsim::cas::solve_status;
  auto Q = make_expression<tensor>("Q", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);
  auto R = make_expression<tensor>("R", 3, 2);
  Q.assumption(numsim::cas::orthogonal{});
  R.assumption(numsim::cas::orthogonal{});
  EXPECT_EQ(numsim::cas::solve(Q - A, Q).status(), solve_status::unsupported);
  EXPECT_EQ(numsim::cas::solve(Q - R, Q).status(), solve_status::solved);
}

TEST(TensorSolve, InvalidHolderThrows) {
  auto X = make_expression<tensor>("X", 3, 2);
  using holder = expression_holder<numsim::cas::tensor_expression>;
  EXPECT_THROW((void)numsim::cas::solve(holder{}, X),
               numsim::cas::invalid_expression_error);
  EXPECT_THROW((void)numsim::cas::solve(X, holder{}),
               numsim::cas::invalid_expression_error);
}

#endif // SOLVETEST_H
