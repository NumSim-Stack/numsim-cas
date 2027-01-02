#ifndef LIMITVISITORTEST_H
#define LIMITVISITORTEST_H

#include <gtest/gtest.h>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/contains_expression.h>
#include <numsim_tenscas/core/limit_result.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/scalar/visitors/scalar_limit_visitor.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_limit_visitor.h>

#include <limits>

namespace numsim::tenscas {

using dir = limit_result::direction;
using gtype = growth_rate::type;
using pt = limit_target::point;

// ═══════════════════════════════════════════════════════════════════
// contains_expression tests
// ═══════════════════════════════════════════════════════════════════

// #519 — contains_symbol is defined: true if any scalar symbol occurs.
TEST(ContainsSymbol, FindsASymbolAnywhere) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](double v) { return make_scalar_constant(v); };
  EXPECT_TRUE(contains_symbol(x));
  EXPECT_TRUE(contains_symbol(2.5 * sin(x) + 1));
  EXPECT_TRUE(contains_symbol(pow(c(2.5), y)));
  EXPECT_TRUE(contains_symbol(if_then_else(lt(x, c(2)), c(3), c(4))));
  EXPECT_FALSE(contains_symbol(c(2.5)));
  EXPECT_FALSE(contains_symbol(get_scalar_zero()));
  EXPECT_FALSE(contains_symbol(sin(c(2.5)) + exp(c(1.5))));
  EXPECT_THROW(contains_symbol(expression_holder<scalar_expression>{}),
               invalid_expression_error);
}

TEST(ContainsExpr, ScalarSelf) {
  auto x = make_expression<scalar>("x");
  EXPECT_TRUE(contains_expression(x, x));
}

TEST(ContainsExpr, ScalarInAdd) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto expr = x + y;
  EXPECT_TRUE(contains_expression(expr, x));
  EXPECT_TRUE(contains_expression(expr, y));
}

TEST(ContainsExpr, ScalarNotPresent) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto z = make_expression<scalar>("z");
  auto expr = x + y;
  EXPECT_FALSE(contains_expression(expr, z));
}

TEST(ContainsExpr, ScalarNested) {
  auto x = make_expression<scalar>("x");
  auto expr = log(sin(x));
  EXPECT_TRUE(contains_expression(expr, x));
}

TEST(ContainsExpr, TensorSelf) {
  auto F = make_expression<tensor>("F", 3, 2);
  EXPECT_TRUE(contains_expression(F, F));
}

TEST(ContainsExpr, TensorNotPresent) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  EXPECT_FALSE(contains_expression(F, G));
}

TEST(ContainsExpr, DependsOnTensorTrue) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto expr = det(F);
  EXPECT_TRUE(depends_on_tensor(expr, F));
}

TEST(ContainsExpr, DependsOnTensorFalse) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  auto expr = det(F);
  EXPECT_FALSE(depends_on_tensor(expr, G));
}

TEST(ContainsExpr, DependsOnTensorInArithmetic) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  // log(det(F)) + trace(G)
  auto expr = log(det(F)) + trace(G);
  EXPECT_TRUE(depends_on_tensor(expr, F));
  EXPECT_TRUE(depends_on_tensor(expr, G));
}

TEST(ContainsExpr, DependsOnTensorScalarWrapperFalse) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto c = make_expression<scalar_constant>(2.0);
  auto expr = make_expression<tensor_to_scalar_scalar_wrapper>(c);
  EXPECT_FALSE(depends_on_tensor(expr, F));
}

TEST(ContainsExpr, DependsOnTensorPowExponent) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  auto c = make_expression<tensor_to_scalar_scalar_wrapper>(
      make_expression<scalar_constant>(2.0));
  auto expr = pow(c, trace(F));
  ASSERT_TRUE(is_same<tensor_to_scalar_pow>(expr)) << to_string(expr);
  EXPECT_TRUE(depends_on_tensor(expr, F));
  EXPECT_FALSE(depends_on_tensor(expr, G));
  EXPECT_TRUE(depends_on_tensor(pow(trace(F), c), F));
}

// A t2s factor of a tensor can carry the needle.
TEST(ContainsExpr, TensorContainsThroughT2sFactor) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  auto H = make_expression<tensor>("H", 3, 2);
  auto expr = trace(F) * G;
  ASSERT_TRUE(is_same<tensor_to_scalar_with_tensor_mul>(expr))
      << to_string(expr);
  EXPECT_TRUE(contains_expression(expr, F));
  EXPECT_TRUE(contains_expression(expr, G));
  EXPECT_FALSE(contains_expression(expr, H));
  EXPECT_TRUE(depends_on_tensor(trace(expr), F));
}

// A t2s condition can carry the needle; a scalar condition cannot.
TEST(ContainsExpr, TensorContainsThroughT2sCondition) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  auto H = make_expression<tensor>("H", 3, 2);
  auto K = make_expression<tensor>("K", 3, 2);
  auto expr = if_then_else(trace(F), G, H);
  ASSERT_TRUE(is_same<tensor_if_then_else_t2s>(expr)) << to_string(expr);
  EXPECT_TRUE(contains_expression(expr, F));
  EXPECT_TRUE(contains_expression(expr, H));
  EXPECT_FALSE(contains_expression(expr, K));
  EXPECT_TRUE(depends_on_tensor(det(expr), F));
}

// ═══════════════════════════════════════════════════════════════════
// Scalar limit visitor tests
// ═══════════════════════════════════════════════════════════════════

TEST(ScalarLimit, ConstantLimit) {
  auto x = make_expression<scalar>("x");
  auto c = make_scalar_constant(5);
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(c);
  EXPECT_EQ(result.dir, dir::finite_positive);
}

TEST(ScalarLimit, ZeroLimit) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(get_scalar_zero());
  EXPECT_EQ(result.dir, dir::zero);
}

TEST(ScalarLimit, OneLimit) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(get_scalar_one());
  EXPECT_EQ(result.dir, dir::finite_positive);
}

TEST(ScalarLimit, VariableToZeroPlus) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(x);
  EXPECT_EQ(result.dir, dir::zero);
}

TEST(ScalarLimit, VariableToPosInfinity) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(x);
  EXPECT_EQ(result.dir, dir::pos_infinity);
}

TEST(ScalarLimit, OtherVariableFinite) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(y);
  // y is constant in x but may have either sign
  EXPECT_EQ(result.dir, dir::unknown);
}

// ─── log(x) as x -> 0+ ────────────────────────────────────────────

TEST(ScalarLimit, LogToZeroPlus) {
  auto x = make_expression<scalar>("x");
  auto expr = log(x);
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::neg_infinity);
  EXPECT_EQ(result.rate.rate, gtype::logarithmic);
}

// ─── log(x) as x -> +inf ──────────────────────────────────────────

TEST(ScalarLimit, LogToPosInfinity) {
  auto x = make_expression<scalar>("x");
  auto expr = log(x);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::pos_infinity);
  EXPECT_EQ(result.rate.rate, gtype::logarithmic);
}

// ─── x^(-1) as x -> 0+ ────────────────────────────────────────────

TEST(ScalarLimit, ReciprocalToZeroPlus) {
  auto x = make_expression<scalar>("x");
  auto expr = pow(x, make_scalar_constant(-1));
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::pos_infinity);
}

// ─── sin(x) as x -> +inf ──────────────────────────────────────────

TEST(ScalarLimit, SinToInfinity) {
  auto x = make_expression<scalar>("x");
  auto expr = sin(x);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::unknown);
}

// ─── exp(x) as x -> +inf ──────────────────────────────────────────

TEST(ScalarLimit, ExpToPosInfinity) {
  auto x = make_expression<scalar>("x");
  auto expr = exp(x);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::pos_infinity);
  EXPECT_EQ(result.rate.rate, gtype::exponential);
}

// ─── exp(-x) as x -> +inf ─────────────────────────────────────────

TEST(ScalarLimit, ExpNegToPosInfinity) {
  auto x = make_expression<scalar>("x");
  auto expr = exp(-x);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::zero);
}

// ─── sqrt(x) as x -> +inf ─────────────────────────────────────────

TEST(ScalarLimit, SqrtToPosInfinity) {
  auto x = make_expression<scalar>("x");
  auto expr = sqrt(x);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::pos_infinity);
}

// ─── abs(-x) as x -> +inf ─────────────────────────────────────────

TEST(ScalarLimit, AbsNegToPosInfinity) {
  auto x = make_expression<scalar>("x");
  auto expr = abs(-x);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::pos_infinity);
}

// ─── Indeterminate: x * log(x) as x -> 0+ ─────────────────────────

TEST(ScalarLimit, IndeterminateZeroTimesLog) {
  auto x = make_expression<scalar>("x");
  auto expr = x * log(x);
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(expr);
  // 0 * (-inf) = indeterminate
  EXPECT_EQ(result.dir, dir::indeterminate);
}

// ─── x + log(x) as x -> 0+ ────────────────────────────────────────

TEST(ScalarLimit, AddFiniteAndNegInf) {
  auto x = make_expression<scalar>("x");
  auto expr = x + log(x);
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(expr);
  // 0 + (-inf) = -inf
  EXPECT_EQ(result.dir, dir::neg_infinity);
}

// ─── atan(x) as x -> +inf ─────────────────────────────────────────

TEST(ScalarLimit, AtanToPosInfinity) {
  auto x = make_expression<scalar>("x");
  auto expr = atan(x);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::finite_positive);
}

// ─── atan(x) as x -> -inf ─────────────────────────────────────────

TEST(ScalarLimit, AtanToNegInfinity) {
  auto x = make_expression<scalar>("x");
  auto expr = atan(x);
  scalar_limit_visitor v(x, {pt::neg_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::finite_negative);
}

// ─── Negative constant ─────────────────────────────────────────────

TEST(ScalarLimit, NegativeConstant) {
  auto x = make_expression<scalar>("x");
  auto c = make_scalar_constant(-3);
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto result = v.apply(c);
  EXPECT_EQ(result.dir, dir::finite_negative);
}

// ─── Negation ───────────────────────────────────────────────────────

TEST(ScalarLimit, NegationFlips) {
  auto x = make_expression<scalar>("x");
  auto expr = -x;
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::neg_infinity);
}

// ─── Signs are reported only when provable ─────────────────────────

struct limit_algebra_probe : limit_algebra {
  using limit_algebra::apply_log;
  using limit_algebra::apply_pow;
  using limit_algebra::apply_reciprocal;
  using limit_algebra::apply_sqrt;
  using limit_algebra::combine_add;
  using limit_algebra::combine_mul;
};

TEST(LimitAlgebra, AddSigns) {
  using A = limit_algebra_probe;
  struct row {
    dir a, b, expected;
  };
  for (auto [a, b, expected] : {
           row{dir::finite_positive, dir::finite_positive,
               dir::finite_positive},
           row{dir::finite_negative, dir::finite_negative,
               dir::finite_negative},
           row{dir::finite_positive, dir::finite_negative, dir::unknown},
           row{dir::finite_negative, dir::finite_positive, dir::unknown},
           row{dir::zero, dir::finite_negative, dir::finite_negative},
           row{dir::pos_infinity, dir::finite_negative, dir::pos_infinity},
           row{dir::pos_infinity, dir::neg_infinity, dir::indeterminate},
       }) {
    EXPECT_EQ(A::combine_add({a}, {b}).dir, expected)
        << static_cast<int>(a) << " + " << static_cast<int>(b);
  }
}

TEST(LimitAlgebra, MulSigns) {
  using A = limit_algebra_probe;
  struct row {
    dir a, b, expected;
  };
  for (auto [a, b, expected] : {
           row{dir::finite_positive, dir::finite_negative,
               dir::finite_negative},
           row{dir::finite_negative, dir::finite_negative,
               dir::finite_positive},
           row{dir::finite_negative, dir::pos_infinity, dir::neg_infinity},
           row{dir::zero, dir::pos_infinity, dir::indeterminate},
           row{dir::unknown, dir::pos_infinity, dir::unknown},
       }) {
    EXPECT_EQ(A::combine_mul({a}, {b}).dir, expected)
        << static_cast<int>(a) << " * " << static_cast<int>(b);
  }
}

TEST(LimitAlgebra, ZeroNeedsApproachSide) {
  using A = limit_algebra_probe;
  limit_result zero{dir::zero}, neg{dir::finite_negative};
  EXPECT_EQ(A::apply_reciprocal(zero, false).dir, dir::unknown);
  EXPECT_EQ(A::apply_reciprocal(zero, true).dir, dir::pos_infinity);
  EXPECT_EQ(A::apply_pow(zero, neg, false).dir, dir::unknown);
  EXPECT_EQ(A::apply_pow(zero, neg, true).dir, dir::pos_infinity);
  EXPECT_EQ(A::apply_log(zero, false).dir, dir::unknown);
  EXPECT_EQ(A::apply_log(zero, true).dir, dir::neg_infinity);
}

TEST(LimitAlgebra, LogAndPowOfFiniteValues) {
  using A = limit_algebra_probe;
  // log(c) < 0 for c < 1
  EXPECT_EQ(A::apply_log({dir::finite_positive}, false).dir, dir::unknown);
  // 0^0 and inf^0 are indeterminate forms
  EXPECT_EQ(A::apply_pow({dir::zero}, {dir::zero}, true).dir,
            dir::indeterminate);
  EXPECT_EQ(A::apply_pow({dir::pos_infinity}, {dir::zero}, false).dir,
            dir::indeterminate);
  EXPECT_EQ(A::apply_pow({dir::finite_positive}, {dir::zero}, false).dir,
            dir::finite_positive);
  // c^t with c < 0 has no real limit as t -> 0
  EXPECT_EQ(A::apply_pow({dir::finite_negative}, {dir::zero}, false).dir,
            dir::unknown);
  EXPECT_EQ(A::apply_sqrt({dir::zero}, false).dir, dir::unknown);
  EXPECT_EQ(A::apply_sqrt({dir::zero}, true).dir, dir::zero);
}

TEST(ScalarLimit, OddFunctionsAtZero) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(sin(x)).dir, dir::zero);
  EXPECT_EQ(v.apply(tan(x)).dir, dir::zero);
  EXPECT_EQ(v.apply(asin(x)).dir, dir::zero);
  EXPECT_EQ(v.apply(atan(x)).dir, dir::zero);
  EXPECT_EQ(v.apply(cos(x)).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(acos(x)).dir, dir::finite_positive);
}

TEST(ScalarLimit, ReciprocalOfSinAtZeroIsNotFinite) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::zero_plus});
  auto r = v.apply(pow(sin(x), make_scalar_constant(-1))).dir;
  EXPECT_NE(r, dir::finite_positive);
  EXPECT_NE(r, dir::finite_negative);
  EXPECT_NE(r, dir::zero);
}

TEST(ScalarLimit, ZeroFromBelowHasNoLogButASignedReciprocal) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::zero_minus});
  EXPECT_EQ(v.apply(log(x)).dir, dir::unknown);
  EXPECT_EQ(v.apply(pow(x, make_scalar_constant(-1))).dir, dir::neg_infinity);
}

TEST(ScalarLimit, SignAtZeroFollowsApproachSide) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor right(x, {pt::zero_plus});
  scalar_limit_visitor left(x, {pt::zero_minus});
  EXPECT_EQ(right.apply(sign(x)).dir, dir::finite_positive);
  EXPECT_EQ(left.apply(sign(x)).dir, dir::finite_negative);
}

TEST(ScalarLimit, AssumedSignOfOtherSymbols) {
  auto x = make_expression<scalar>("x");
  auto [a, b, c, y] = make_scalar_variable("a", "b", "c", "y");
  a.assumption(negative{});
  c.assumption(negative{});
  b.assumption(positive{});
  scalar_limit_visitor v(x, {pt::pos_infinity});
  EXPECT_EQ(v.apply(a).dir, dir::finite_negative);
  EXPECT_EQ(v.apply(b).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(y).dir, dir::unknown);
  EXPECT_EQ(v.apply(a + c).dir, dir::finite_negative);
  EXPECT_EQ(v.apply(a + b).dir, dir::unknown);
  EXPECT_EQ(v.apply(a * x).dir, dir::neg_infinity);
}

TEST(ScalarLimit, InverseTrigSigns) {
  auto x = make_expression<scalar>("x");
  auto [a] = make_scalar_variable("a");
  a.assumption(negative{});
  auto half = make_scalar_constant(-0.5);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  EXPECT_EQ(v.apply(atan(a)).dir, dir::finite_negative);
  EXPECT_EQ(v.apply(asin(half)).dir, dir::finite_negative);
  EXPECT_EQ(v.apply(acos(half)).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(asin(sign(a))).dir, dir::finite_negative);
  EXPECT_EQ(v.apply(cos(a)).dir, dir::unknown);
}

// asin and acos are NaN outside [-1, 1], so an argument of unknown magnitude
// has no provable sign.
TEST(ScalarLimit, InverseTrigOutsideDomainIsUnknown) {
  auto x = make_expression<scalar>("x");
  auto [a] = make_scalar_variable("a");
  a.assumption(negative{});
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(asin(x + make_scalar_constant(2))).dir, dir::unknown);
  EXPECT_EQ(v.apply(acos(x - make_scalar_constant(2))).dir, dir::unknown);
  EXPECT_EQ(v.apply(asin(a)).dir, dir::unknown);
  EXPECT_EQ(v.apply(acos(a)).dir, dir::unknown);
  scalar_limit_visitor at_infinity(x, {pt::pos_infinity});
  EXPECT_EQ(at_infinity.apply(asin(x)).dir, dir::unknown);
  // in range: asin(0) = 0 and acos(0) = pi/2 need no magnitude bound
  EXPECT_EQ(v.apply(asin(x)).dir, dir::zero);
  EXPECT_EQ(v.apply(acos(x)).dir, dir::finite_positive);
}

// sqrt and non-integer powers are NaN along an approach to zero from below.
TEST(ScalarLimit, RootsNeedANonnegativeApproach) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor from_below(x, {pt::zero_minus});
  scalar_limit_visitor from_above(x, {pt::zero_plus});
  EXPECT_EQ(from_below.apply(sqrt(x)).dir, dir::unknown);
  EXPECT_EQ(from_above.apply(sqrt(x)).dir, dir::zero);
  EXPECT_EQ(from_below.apply(sqrt(sin(x))).dir, dir::unknown);
  EXPECT_EQ(from_below.apply(pow(x, make_scalar_constant(0.5))).dir,
            dir::unknown);
  EXPECT_EQ(from_above.apply(pow(x, make_scalar_constant(0.5))).dir, dir::zero);
  // an integer power stays defined from either side
  EXPECT_EQ(from_below.apply(pow(x, make_scalar_constant(3))).dir, dir::zero);
  // sqrt of a nonnegative argument keeps its side
  EXPECT_EQ(from_below.apply(sqrt(abs(x))).dir, dir::zero);
  EXPECT_EQ(from_above.apply(log(sqrt(x))).dir, dir::neg_infinity);
}

// sqrt() is nonnegative only where it is defined, so it cannot lend its sign
// to an argument that reaches zero from below.
TEST(ScalarLimit, SignOfRootFollowsTheOperand) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor from_below(x, {pt::zero_minus});
  scalar_limit_visitor from_above(x, {pt::zero_plus});
  EXPECT_EQ(from_below.apply(sign(sqrt(x))).dir, dir::unknown);
  EXPECT_EQ(from_above.apply(sign(sqrt(x))).dir, dir::finite_positive);
  EXPECT_EQ(from_below.apply(sign(sqrt(abs(x)))).dir, dir::finite_positive);
}

// c^t with c < 0 and t -> 0 has no real limit.
TEST(ScalarLimit, ZeroPowerOfANegativeBaseIsUnknown) {
  auto x = make_expression<scalar>("x");
  auto [n, p] = make_scalar_variable("n", "p");
  n.assumption(negative{});
  p.assumption(positive{});
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(pow(n, x)).dir, dir::unknown);
  EXPECT_EQ(v.apply(pow(p, x)).dir, dir::finite_positive);
}

// A structurally nonnegative argument reaches zero from above, whichever side
// the limit variable approaches from.
TEST(ScalarLimit, NonnegativeArgumentsKeepTheirZeroSide) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::zero_minus});
  EXPECT_EQ(
      v.apply(pow(pow(x, make_scalar_constant(2)), make_scalar_constant(-1)))
          .dir,
      dir::pos_infinity);
  EXPECT_EQ(v.apply(pow(abs(x), make_scalar_constant(-1))).dir,
            dir::pos_infinity);
  EXPECT_EQ(v.apply(log(abs(x))).dir, dir::neg_infinity);
  EXPECT_EQ(v.apply(log(sqrt(abs(x)))).dir, dir::neg_infinity);
  // an odd power keeps the sign of x, so its reciprocal diverges downwards
  EXPECT_EQ(
      v.apply(pow(pow(x, make_scalar_constant(3)), make_scalar_constant(-1)))
          .dir,
      dir::neg_infinity);
}

// ═══════════════════════════════════════════════════════════════════
// T2S limit visitor tests (exact match mode)
// ═══════════════════════════════════════════════════════════════════

TEST(T2sLimit, ExactMatchZero) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  tensor_to_scalar_limit_visitor v(J, {pt::zero_plus});
  auto result = v.apply(make_expression<tensor_to_scalar_zero>());
  EXPECT_EQ(result.dir, dir::zero);
}

TEST(T2sLimit, ExactMatchOne) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  tensor_to_scalar_limit_visitor v(J, {pt::zero_plus});
  auto result = v.apply(make_expression<tensor_to_scalar_one>());
  EXPECT_EQ(result.dir, dir::finite_positive);
}

TEST(T2sLimit, ExactMatchSelf) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  tensor_to_scalar_limit_visitor v(J, {pt::zero_plus});
  auto result = v.apply(J);
  EXPECT_EQ(result.dir, dir::zero);
}

TEST(T2sLimit, ExactMatchLogDetToZeroPlus) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto expr = log(J);
  tensor_to_scalar_limit_visitor v(J, {pt::zero_plus});
  auto result = v.apply(expr);
  // log(0+) = -inf (logarithmic)
  EXPECT_EQ(result.dir, dir::neg_infinity);
  EXPECT_EQ(result.rate.rate, gtype::logarithmic);
}

TEST(T2sLimit, ExactMatchLogDetSquaredToZeroPlus) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  // (log(J))^2 as J -> 0+
  auto expr = pow(log(J), make_scalar_constant(2));
  tensor_to_scalar_limit_visitor v(J, {pt::zero_plus});
  auto result = v.apply(expr);
  // log(0+) = -inf, (-inf)^2 -> unknown (sign depends on parity)
  // Actually: pow(neg_inf, finite_positive) -> unknown for neg base
  EXPECT_EQ(result.dir, dir::unknown);
}

TEST(T2sLimit, ExactMatchDetToPosInfinity) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  tensor_to_scalar_limit_visitor v(J, {pt::pos_infinity});
  auto result = v.apply(J);
  EXPECT_EQ(result.dir, dir::pos_infinity);
}

TEST(T2sLimit, ExactMatchNegativeLog) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto expr = -log(J);
  tensor_to_scalar_limit_visitor v(J, {pt::zero_plus});
  auto result = v.apply(expr);
  // -log(0+) = -(−inf) = +inf
  EXPECT_EQ(result.dir, dir::pos_infinity);
}

// ═══════════════════════════════════════════════════════════════════
// T2S limit visitor tests (tensor dependency mode)
// ═══════════════════════════════════════════════════════════════════

TEST(T2sLimit, TensorDepNormToPosInfinity) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto expr = norm(F);
  tensor_to_scalar_limit_visitor v(F, {pt::pos_infinity});
  auto result = v.apply(expr);
  // norm(F) as ||F|| -> inf should be +inf
  EXPECT_EQ(result.dir, dir::pos_infinity);
}

TEST(T2sLimit, TensorDepIndependentExpr) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  auto expr = det(G); // independent of F, but det(G) may have either sign
  tensor_to_scalar_limit_visitor v(F, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::unknown);
}

TEST(T2sLimit, TensorDepDetIsUnknown) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto expr = det(F);
  tensor_to_scalar_limit_visitor v(F, {pt::pos_infinity});
  auto result = v.apply(expr);
  // det(F) as F -> inf is unknown (det can be anything)
  EXPECT_EQ(result.dir, dir::unknown);
}

TEST(T2sLimit, TensorDepThroughT2sFactorIsUnknown) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  auto expr = trace(trace(F) * G);
  tensor_to_scalar_limit_visitor v(F, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::unknown);
}

TEST(T2sLimit, TensorDepScalarWrapperFinite) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto c = make_expression<scalar_constant>(3.0);
  auto expr = make_expression<tensor_to_scalar_scalar_wrapper>(c);
  tensor_to_scalar_limit_visitor v(F, {pt::pos_infinity});
  auto result = v.apply(expr);
  EXPECT_EQ(result.dir, dir::finite_positive);
}

TEST(T2sLimit, ConstantSignsComeFromValuesAndAssumptions) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto G = make_expression<tensor>("G", 3, 2);
  auto P = make_expression<tensor>("P", 3, 2);
  P.assumption(positive_definite{});
  tensor_to_scalar_limit_visitor v(F, {pt::pos_infinity});
  auto neg = make_expression<tensor_to_scalar_scalar_wrapper>(
      make_expression<scalar_constant>(-2.0));
  EXPECT_EQ(v.apply(neg).dir, dir::finite_negative);
  EXPECT_EQ(v.apply(trace(G)).dir, dir::unknown);
  EXPECT_EQ(v.apply(det(P)).dir, dir::finite_positive);
}

TEST(T2sLimit, ExactMatchReciprocalFollowsApproachSide) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto inv_J = pow(J, make_scalar_constant(-1));
  tensor_to_scalar_limit_visitor right(J, {pt::zero_plus});
  tensor_to_scalar_limit_visitor left(J, {pt::zero_minus});
  EXPECT_EQ(right.apply(inv_J).dir, dir::pos_infinity);
  EXPECT_EQ(left.apply(inv_J).dir, dir::neg_infinity);
  EXPECT_EQ(left.apply(log(J)).dir, dir::unknown);
}

// t2s limits must honour the same real-domain guards as the scalar side.

TEST(T2sLimit, FractionalPowerNeedsANonnegativeApproach) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto half = pow(J, make_scalar_constant(rational_t{1, 2}));
  tensor_to_scalar_limit_visitor right(J, {pt::zero_plus});
  tensor_to_scalar_limit_visitor left(J, {pt::zero_minus});
  EXPECT_EQ(right.apply(half).dir, dir::zero);
  // J^(1/2) is NaN along an approach from below
  EXPECT_EQ(left.apply(half).dir, dir::unknown);
}

TEST(T2sLimit, NonnegativeArgumentsKeepTheirZeroSide) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  tensor_to_scalar_limit_visitor left(J, {pt::zero_minus});
  tensor_to_scalar_limit_visitor right(J, {pt::zero_plus});
  // J^2 reaches zero from above whichever side J approaches from
  auto inv_sq = pow(J, make_scalar_constant(-2));
  EXPECT_EQ(left.apply(inv_sq).dir, dir::pos_infinity);
  // sqrt is nonnegative where it is defined
  EXPECT_EQ(right.apply(log(sqrt(J))).dir, dir::neg_infinity);
}

TEST(T2sLimit, ProductSignDeterminesZeroSide) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto ps = make_expression<scalar>("p");
  ps.assumption(positive{});
  auto p = make_expression<tensor_to_scalar_scalar_wrapper>(ps);
  auto inv_pJ = pow(p * J, make_scalar_constant(-1));
  tensor_to_scalar_limit_visitor right(J, {pt::zero_plus});
  EXPECT_EQ(right.apply(inv_pJ).dir, dir::pos_infinity);
}

TEST(ScalarLimit, ProductSignDeterminesZeroSide) {
  auto x = make_expression<scalar>("x");
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(pow(p * x, make_scalar_constant(-1))).dir,
            dir::pos_infinity);
  EXPECT_EQ(v.apply(log(p * x)).dir, dir::neg_infinity);
}

// ═══════════════════════════════════════════════════════════════════
// Growth rate tracking
// ═══════════════════════════════════════════════════════════════════

TEST(GrowthRate, LogIsLogarithmic) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(log(x));
  EXPECT_EQ(result.rate.rate, gtype::logarithmic);
}

TEST(GrowthRate, ExpIsExponential) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(exp(x));
  EXPECT_EQ(result.rate.rate, gtype::exponential);
}

TEST(GrowthRate, DegradedDirectionsCarryNoRate) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  scalar_limit_visitor v(x, {pt::pos_infinity});
  y.assumption(positive{});
  auto unknown_result = v.apply(sin(x));
  ASSERT_EQ(unknown_result.dir, dir::unknown);
  EXPECT_EQ(unknown_result.rate.rate, gtype::unknown);
  // the exponent's magnitude is not known, so neither is the growth
  auto powered = v.apply(pow(x, y));
  ASSERT_EQ(powered.dir, dir::pos_infinity);
  EXPECT_EQ(powered.rate.rate, gtype::unknown);
}

TEST(GrowthRate, VariableIsPoly) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto result = v.apply(x);
  EXPECT_EQ(result.rate.rate, gtype::polynomial);
}

// ═══════════════════════════════════════════════════════════════════
// Neo-Hookean-style energy function
// W = mu/2*(tr(F^T F) - 3) - mu*log(J) + lambda/2*(log(J))^2
// As J -> 0+, -mu*log(J) -> +inf (logarithmic)
// So W -> +inf
// ═══════════════════════════════════════════════════════════════════

TEST(T2sLimit, NeoHookeanCompressionLimit) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);

  // Build: -mu*log(J) where mu > 0
  // Using exact match mode with J as limit variable
  auto mu =
      make_expression<tensor_to_scalar_scalar_wrapper>(make_scalar_constant(1));
  auto neg_mu_log_J = -(mu * log(J));

  tensor_to_scalar_limit_visitor v(J, {pt::zero_plus});
  auto result = v.apply(neg_mu_log_J);
  // -log(0+) = -(-inf) = +inf
  EXPECT_EQ(result.dir, dir::pos_infinity);
}

// The limit variable's side of zero is the target's: an assumption that
// contradicts it must not flip a product factor to "from above".
TEST(ScalarLimit, ProductFactorSideFollowsTargetNotAssumption) {
  auto x = make_expression<scalar>("x");
  x.assumption(positive{});
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  scalar_limit_visitor v(x, {pt::zero_minus});
  auto minus_one = make_scalar_constant(-1);
  auto bare = v.apply(pow(x, minus_one));
  EXPECT_EQ(v.apply(pow(p * x, minus_one)).dir, bare.dir);
  EXPECT_NE(v.apply(pow(p * x, minus_one)).dir, dir::pos_infinity);
  // p*x^3 < 0 on the approach from below: log and sqrt are NaN there
  auto cubed = p * pow(x, make_scalar_constant(3));
  EXPECT_EQ(v.apply(log(cubed)).dir, dir::unknown);
  EXPECT_EQ(v.apply(sqrt(cubed)).dir, dir::unknown);
}

// A fact on an expression that depends on the limit variable may rest on an
// assumption the target contradicts, so its sign is derived from the parts.
TEST(ScalarLimit, AssumedSignDoesNotLeakThroughDependentParts) {
  auto x = make_expression<scalar>("x");
  x.assumption(positive{});
  scalar_limit_visitor v(x, {pt::zero_minus});
  auto three = make_scalar_constant(3);
  auto sum = pow(x, three) + pow(x, make_scalar_constant(5));
  EXPECT_EQ(v.apply(log(sum)).dir, dir::unknown);
  EXPECT_EQ(v.apply(sqrt(pow(x, three))).dir, dir::unknown);
}

// A target on the side the limit variable's assumption excludes has no limit,
// even for an expression the assumption folded to a constant.
TEST(ScalarLimit, SideExcludedByAssumptionIsUnknown) {
  auto x = make_expression<scalar>("x");
  x.assumption(positive{});
  auto const s = sign(x);
  auto const r = abs(x) / x;
  ASSERT_EQ(to_string(s), "1");
  for (auto t : {pt::zero_minus, pt::neg_infinity}) {
    scalar_limit_visitor v(x, {t});
    for (auto const &e : {s, r, x, log(x), pow(x, make_scalar_constant(-1))}) {
      auto const result = v.apply(e);
      EXPECT_EQ(result.dir, dir::unknown) << e;
      EXPECT_EQ(result.rate.rate, gtype::unknown) << e;
    }
  }
  scalar_limit_visitor right(x, {pt::zero_plus});
  EXPECT_EQ(right.apply(s).dir, dir::finite_positive);
  EXPECT_EQ(right.apply(r).dir, dir::finite_positive);
  EXPECT_EQ(right.apply(x).dir, dir::zero);
}

// 0- approaches from strictly below, which a nonnegative variable excludes;
// 0+ stays allowed. The mirrored facts exclude 0+ and +inf.
TEST(ScalarLimit, SideExcludedByWeakOrNegativeAssumptionIsUnknown) {
  auto x = make_expression<scalar>("x");
  x.assumption(nonnegative{});
  auto const two = make_scalar_constant(2);
  for (auto t : {pt::zero_minus, pt::neg_infinity}) {
    scalar_limit_visitor v(x, {t});
    EXPECT_EQ(v.apply(x).dir, dir::unknown);
    EXPECT_EQ(v.apply(abs(x) + two).dir, dir::unknown);
  }
  scalar_limit_visitor right(x, {pt::zero_plus});
  EXPECT_EQ(right.apply(abs(x) + two).dir, dir::finite_positive);

  auto n = make_expression<scalar>("n");
  n.assumption(negative{});
  auto m = make_expression<scalar>("m");
  m.assumption(nonpositive{});
  ASSERT_EQ(to_string(sign(n)), "-1");
  for (auto t : {pt::zero_plus, pt::pos_infinity}) {
    scalar_limit_visitor vn(n, {t});
    EXPECT_EQ(vn.apply(sign(n)).dir, dir::unknown);
    EXPECT_EQ(vn.apply(abs(n) / n).dir, dir::unknown);
    scalar_limit_visitor vm(m, {t});
    EXPECT_EQ(vm.apply(m + two).dir, dir::unknown);
  }
  scalar_limit_visitor left(n, {pt::zero_minus});
  EXPECT_EQ(left.apply(sign(n)).dir, dir::finite_negative);
  EXPECT_EQ(left.apply(abs(n) / n).dir, dir::finite_negative);
}

// A limit variable whose sign follows from its construction, such as abs(x),
// excludes the same side.
TEST(ScalarLimit, SideExcludedForDerivedLimitVariable) {
  auto x = make_expression<scalar>("x");
  auto const u = abs(x);
  auto const two = make_scalar_constant(2);
  scalar_limit_visitor left(u, {pt::zero_minus});
  EXPECT_EQ(left.apply(u + two).dir, dir::unknown);
  scalar_limit_visitor right(u, {pt::zero_plus});
  EXPECT_EQ(right.apply(u + two).dir, dir::finite_positive);
}

// Two factors below zero make a product above it.
TEST(ScalarLimit, TwoNegativeFactorsReachZeroFromAbove) {
  auto x = make_expression<scalar>("x");
  auto n = make_expression<scalar>("n");
  n.assumption(negative{});
  scalar_limit_visitor v(x, {pt::zero_minus});
  EXPECT_EQ(v.apply(log(n * x)).dir, dir::neg_infinity);
  EXPECT_EQ(v.apply(sqrt(n * x)).dir, dir::zero);
}

TEST(T2sLimit, ProductFactorSideFollowsTargetNotAssumption) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = trace(F);
  J.data()->assumptions().insert(positive{});
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  auto wp = make_expression<tensor_to_scalar_scalar_wrapper>(p);
  tensor_to_scalar_limit_visitor v(J, {pt::zero_minus});
  auto minus_one = make_expression<tensor_to_scalar_scalar_wrapper>(
      make_scalar_constant(-1));
  EXPECT_NE(v.apply(pow(wp * J, minus_one)).dir, dir::pos_infinity);
}

TEST(T2sLimit, AssumedSignDoesNotLeakThroughDependentParts) {
  auto G = make_expression<tensor>("G", 3, 2);
  auto K = trace(G);
  K.data()->assumptions().insert(positive{});
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  auto w = [](auto s) {
    return make_expression<tensor_to_scalar_scalar_wrapper>(s);
  };
  auto cubed = pow(K, w(make_scalar_constant(3)));
  tensor_to_scalar_limit_visitor v(K, {pt::zero_minus});
  // K^3 < 0 on the approach from below, whatever K's tag says
  EXPECT_EQ(v.apply(log(w(p) * cubed)).dir, dir::unknown);
  EXPECT_EQ(v.apply(sqrt(cubed)).dir, dir::unknown);
  EXPECT_EQ(
      v.apply(pow(w(p) * cubed, w(make_scalar_constant(rational_t{1, 2})))).dir,
      dir::unknown);
  EXPECT_EQ(v.apply(log(cubed + pow(K, w(make_scalar_constant(5))))).dir,
            dir::unknown);
}

// The t2s limit variable's tag or construction excludes a side as well.
TEST(T2sLimit, SideExcludedByAssumptionIsUnknown) {
  auto G = make_expression<tensor>("G", 3, 2);
  auto K = trace(G);
  K.data()->assumptions().insert(positive{});
  auto const two =
      make_expression<tensor_to_scalar_scalar_wrapper>(make_scalar_constant(2));
  for (auto t : {pt::zero_minus, pt::neg_infinity}) {
    tensor_to_scalar_limit_visitor v(K, {t});
    EXPECT_EQ(v.apply(K).dir, dir::unknown);
    EXPECT_EQ(v.apply(K + two).dir, dir::unknown);
    EXPECT_EQ(v.apply(two).dir, dir::unknown);
  }
  tensor_to_scalar_limit_visitor right(K, {pt::zero_plus});
  EXPECT_EQ(right.apply(K + two).dir, dir::finite_positive);

  auto const N = norm(G);
  tensor_to_scalar_limit_visitor below(N, {pt::zero_minus});
  EXPECT_EQ(below.apply(N + two).dir, dir::unknown);
  tensor_to_scalar_limit_visitor above(N, {pt::zero_plus});
  EXPECT_EQ(above.apply(N + two).dir, dir::finite_positive);
}

// Two factors below zero make a product above it.
TEST(T2sLimit, TwoNegativeFactorsReachZeroFromAbove) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto n = make_expression<scalar>("n");
  n.assumption(negative{});
  auto wn = make_expression<tensor_to_scalar_scalar_wrapper>(n);
  tensor_to_scalar_limit_visitor left(J, {pt::zero_minus});
  EXPECT_EQ(left.apply(log(wn * J)).dir, dir::neg_infinity);
  EXPECT_EQ(left.apply(sqrt(wn * J)).dir, dir::zero);
}

// A power's growth rate follows its exponent at +inf; a blow-up at zero has no
// known rate.
TEST(GrowthRate, PowerRateIsPolynomialAtInfinityUnknownAtZero) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor to_inf(x, {pt::pos_infinity});
  auto grown = to_inf.apply(pow(x, make_scalar_constant(3)));
  ASSERT_EQ(grown.dir, dir::pos_infinity);
  EXPECT_EQ(grown.rate.rate, gtype::polynomial);
  EXPECT_EQ(grown.rate.exponent, 3.0);

  scalar_limit_visitor to_zero(x, {pt::zero_plus});
  auto blown = to_zero.apply(pow(x, make_scalar_constant(-2)));
  ASSERT_EQ(blown.dir, dir::pos_infinity);
  EXPECT_EQ(blown.rate.rate, gtype::unknown);
}

// An unknown rate is absorbing: a known rate must not replace it.
TEST(GrowthRate, UnknownRateSurvivesProductAndQuotient) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor to_inf(x, {pt::pos_infinity});
  auto product = to_inf.apply(pow(x, make_scalar_constant(2)) * log(x));
  ASSERT_EQ(product.dir, dir::pos_infinity);
  EXPECT_EQ(product.rate.rate, gtype::unknown);

  scalar_limit_visitor to_zero(x, {pt::zero_plus});
  auto quotient = to_zero.apply(log(x) / x);
  ASSERT_EQ(quotient.dir, dir::neg_infinity);
  EXPECT_EQ(quotient.rate.rate, gtype::unknown);
}

// log, asinh, acosh, exp, sinh and cosh know their growth only for an
// argument that grows like a power.
TEST(GrowthRate, UnaryFunctionsOfAnUnknownRateHaveUnknownRate) {
  auto x = make_expression<scalar>("x");
  auto one = make_scalar_constant(1);
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto unrated = [&](auto const &e) {
    auto r = v.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::unknown) << e;
  };
  // ~2x, x and sqrt(1+x)
  unrated(asinh(pow(one + exp(x), make_scalar_constant(2))));
  unrated(log(one + exp(x)));
  unrated(exp(make_scalar_constant(0.5) * log(one + x)));
  unrated(acosh(one + exp(x)));
  EXPECT_EQ(v.apply(log(x)).rate.rate, gtype::logarithmic);
  EXPECT_EQ(v.apply(asinh(x)).rate.rate, gtype::logarithmic);
  EXPECT_EQ(v.apply(acosh(x)).rate.rate, gtype::logarithmic);
}

TEST(GrowthRate, HyperbolicFunctionsGrowExponentially) {
  auto x = make_expression<scalar>("x");
  auto two_x = make_scalar_constant(2) * x;
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto s = v.apply(sinh(x) + two_x);
  ASSERT_EQ(s.dir, dir::pos_infinity);
  EXPECT_EQ(s.rate.rate, gtype::exponential);
  auto c = v.apply(cosh(x) + two_x);
  ASSERT_EQ(c.dir, dir::pos_infinity);
  EXPECT_EQ(c.rate.rate, gtype::exponential);
  scalar_limit_visitor to_minus(x, {pt::neg_infinity});
  auto sm = to_minus.apply(sinh(x));
  ASSERT_EQ(sm.dir, dir::neg_infinity);
  EXPECT_EQ(sm.rate.rate, gtype::exponential);
  EXPECT_EQ(to_minus.apply(cosh(x)).rate.rate, gtype::exponential);
}

// log(0) grows logarithmically only for an argument vanishing like a power.
TEST(GrowthRate, LogAtZeroNeedsAPowerLikeArgument) {
  auto x = make_expression<scalar>("x");
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  scalar_limit_visitor v(x, {pt::zero_plus});
  // log(x) - 1/x: the pole wins
  auto r = v.apply(log(x * exp(-pow(x, make_scalar_constant(-1)))));
  ASSERT_EQ(r.dir, dir::neg_infinity);
  EXPECT_EQ(r.rate.rate, gtype::unknown);
  auto q = v.apply(log(p * pow(x, make_scalar_constant(3))));
  ASSERT_EQ(q.dir, dir::neg_infinity);
  EXPECT_EQ(q.rate.rate, gtype::logarithmic);
}

TEST(GrowthRate, T2sUnaryFunctionsOfAnUnknownRateHaveUnknownRate) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto w = [](auto s) {
    return make_expression<tensor_to_scalar_scalar_wrapper>(s);
  };
  auto one = w(make_scalar_constant(1));
  tensor_to_scalar_limit_visitor v(J, {pt::pos_infinity});
  auto unrated = [&](auto const &e) {
    auto r = v.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::unknown) << e;
  };
  unrated(log(pow(one + exp(J), w(make_scalar_constant(2)))));
  unrated(asinh(pow(one + exp(J), w(make_scalar_constant(2)))));
  unrated(exp(w(make_scalar_constant(0.5)) * log(one + J)));
  unrated(acosh(one + exp(J)));
  EXPECT_EQ(v.apply(log(J)).rate.rate, gtype::logarithmic);
  EXPECT_EQ(v.apply(exp(J)).rate.rate, gtype::exponential);

  tensor_to_scalar_limit_visitor right(J, {pt::zero_plus});
  auto r = right.apply(log(J * exp(-pow(J, w(make_scalar_constant(-1))))));
  ASSERT_EQ(r.dir, dir::neg_infinity);
  EXPECT_EQ(r.rate.rate, gtype::unknown);
}

TEST(GrowthRate, UnknownRateIsAbsorbingInTheAlgebra) {
  using A = limit_algebra_probe;
  const limit_result unrated{dir::pos_infinity, {gtype::unknown, 0.0}};
  for (auto known : {gtype::logarithmic, gtype::polynomial, gtype::exponential,
                     gtype::constant}) {
    const limit_result rated{dir::pos_infinity, {known, 1.0}};
    EXPECT_EQ(A::combine_mul(unrated, rated).rate.rate, gtype::unknown);
    EXPECT_EQ(A::combine_mul(rated, unrated).rate.rate, gtype::unknown);
    EXPECT_EQ(A::combine_add(unrated, rated).rate.rate, gtype::unknown);
    EXPECT_EQ(A::combine_add(rated, unrated).rate.rate, gtype::unknown);
  }
}

// exp(x^a) grows exponentially only for a = 1: exp(sqrt(x)) is slower and
// exp(x^(3/2)) faster than any exponential.
TEST(GrowthRate, ExpOfANonlinearPowerHasUnknownRate) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto unrated = [&](auto const &e) {
    auto r = v.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::unknown) << e;
  };
  unrated(exp(sqrt(x)));
  unrated(sinh(sqrt(x)));
  unrated(x + cosh(sqrt(x)));
  unrated(exp(x * sqrt(x)));
  EXPECT_EQ(v.apply(exp(x)).rate.rate, gtype::exponential);

  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  tensor_to_scalar_limit_visitor t(J, {pt::pos_infinity});
  for (auto const &e : {exp(sqrt(J)), exp(J * sqrt(J))}) {
    auto r = t.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::unknown) << e;
  }
}

// x*log(x) grows faster than x and slower than any higher power: no rate
// type describes it, nor exp of it.
TEST(GrowthRate, ProductOfPowerAndLogHasUnknownRate) {
  using A = limit_algebra_probe;
  limit_result const poly{dir::pos_infinity, {gtype::polynomial, 1.0}};
  limit_result const logr{dir::pos_infinity, {gtype::logarithmic, 1.0}};
  EXPECT_EQ(A::combine_mul(poly, logr).rate.rate, gtype::unknown);
  EXPECT_EQ(A::combine_mul(logr, poly).rate.rate, gtype::unknown);
  auto const squared = A::combine_mul(poly, poly).rate;
  EXPECT_EQ(squared.rate, gtype::polynomial);
  EXPECT_EQ(squared.exponent, 2.0);
  auto const log_squared = A::combine_mul(logr, logr).rate;
  EXPECT_EQ(log_squared.rate, gtype::logarithmic);
  EXPECT_EQ(log_squared.exponent, 2.0);

  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::pos_infinity});
  for (auto const &e : {exp(x * log(x)), exp(x * asinh(x)), sinh(x * log(x))}) {
    auto r = v.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::unknown) << e;
  }

  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  tensor_to_scalar_limit_visitor t(J, {pt::pos_infinity});
  for (auto const &e : {exp(J * log(J)), exp(J * asinh(J))}) {
    auto r = t.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::unknown) << e;
  }
}

// sqrt halves the power of a log as it halves a polynomial degree.
TEST(GrowthRate, SqrtHalvesTheLogPower) {
  auto x = make_expression<scalar>("x");
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto log_power = [](auto &visitor, auto const &e, double power) {
    auto r = visitor.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::logarithmic) << e;
    EXPECT_EQ(r.rate.exponent, power) << e;
  };
  log_power(v, sqrt(log(x) * asinh(x)), 1.0);
  log_power(v, sqrt(log(x)) * sqrt(log(1 + x)), 1.0);
  log_power(v, sqrt(log(x)) * log(1 + x), 1.5);

  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  tensor_to_scalar_limit_visitor t(J, {pt::pos_infinity});
  log_power(t, sqrt(log(J) * asinh(J)), 1.0);
}

// A t2s sub-expression is found inside the tensor operands of trace, det,
// norm and dot as well.
TEST(ContainsExpression, FindsT2sInsideTensorOperands) {
  auto G = make_expression<tensor>("G", 3, 2);
  auto H = make_expression<tensor>("H", 3, 2);
  auto K = trace(G);
  auto I = make_expression<identity_tensor>(3, 2);
  auto KI = K * I;
  EXPECT_TRUE(detail::contains_t2s_expression(KI, K));
  EXPECT_FALSE(detail::contains_t2s_expression(H * I, K));
  for (auto const &e : {trace(KI), det(KI), norm(KI), dot(KI)})
    EXPECT_TRUE(detail::contains_t2s_expression(e, K)) << e;
  EXPECT_FALSE(detail::contains_t2s_expression(trace(H * I), K));
}

// tr(K*I) holds the limit variable K, so its tag does not give it a constant
// sign: -tr(K*I)*K = -3K^2 < 0 near K = 0.
TEST(T2sLimit, TensorOperandHoldingTheLimitVariableIsNotConstant) {
  auto G = make_expression<tensor>("G", 3, 2);
  auto K = trace(G);
  K.data()->assumptions().insert(positive{});
  auto I = make_expression<identity_tensor>(3, 2);
  auto tKI = trace(K * I);
  tKI.data()->assumptions().insert(positive{});
  auto minus_one = make_expression<tensor_to_scalar_scalar_wrapper>(
      make_scalar_constant(-1));
  tensor_to_scalar_limit_visitor v(K, {pt::zero_minus});
  EXPECT_EQ(v.apply(log(-(tKI * K))).dir, dir::unknown);
  EXPECT_EQ(v.apply(sqrt(-(tKI * K))).dir, dir::unknown);
  // 1/(3K) -> -inf, not a positive constant
  EXPECT_EQ(v.apply(pow(tKI, minus_one)).dir, dir::unknown);
  for (auto const &e : {det(K * I), norm(K * I), dot(K * I)})
    EXPECT_EQ(v.apply(e).dir, dir::unknown) << e;
}

// sign(0) = 0: a value that is only nonnegative may be zero near the target,
// so its sign has no limit of 1. The nodes are built directly, since sign()
// rewrites sign(u^2) as sign(u)^2.
TEST(ScalarLimit, SignOfANonnegativeValueNeedsAStrictSide) {
  auto x = make_expression<scalar>("x");
  auto two = make_scalar_constant(2);
  auto sign_of = [](auto const &e) { return make_expression<scalar_sign>(e); };
  scalar_limit_visitor v(x, {pt::zero_minus});
  // (x + |x|)^2 = 0 for x < 0
  EXPECT_EQ(v.apply(sign_of(pow(x + abs(x), two))).dir, dir::unknown);
  EXPECT_EQ(v.apply(sign_of(abs(x))).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(sign_of(pow(x, two))).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(sign_of(sqrt(-x))).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(sign_of(abs(x) + pow(x, two))).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(sign(x)).dir, dir::finite_negative);
}

// Each log of a product asks whether its argument vanishes like a power,
// which needs the limits of the other factors; each node is evaluated once,
// so nesting n logs costs work linear in n, not 2^n.
TEST(ScalarLimit, NestedLogsEvaluateEachNodeOnce) {
  auto const evaluations = [](std::size_t n) {
    auto const x = make_expression<scalar>("x");
    auto const two = make_scalar_constant(2);
    expression_holder<scalar_expression> e = x;
    for (std::size_t k = 0; k < n; ++k)
      e = log(x * (two + exp(e)));
    scalar_limit_visitor v(x, {pt::zero_plus});
    EXPECT_EQ(v.apply(e).dir, dir::neg_infinity);
    return static_cast<double>(v.node_evaluations());
  };
  EXPECT_LT(evaluations(16) / evaluations(8), 2.6);
}

TEST(T2sLimit, NestedLogsEvaluateEachNodeOnce) {
  auto const evaluations = [](std::size_t n) {
    auto const F = make_expression<tensor>("F", 3, 2);
    auto const J = det(F);
    auto const two = make_expression<tensor_to_scalar_scalar_wrapper>(
        make_scalar_constant(2));
    expression_holder<tensor_to_scalar_expression> e = J;
    for (std::size_t k = 0; k < n; ++k)
      e = log(J * (two + exp(e)));
    tensor_to_scalar_limit_visitor v(J, {pt::zero_plus});
    EXPECT_EQ(v.apply(e).dir, dir::neg_infinity);
    return static_cast<double>(v.node_evaluations());
  };
  EXPECT_LT(evaluations(16) / evaluations(8), 2.6);
}

// x^n at +inf grows like a polynomial of degree n; sums and products follow.
TEST(GrowthRate, ConstantPowerOfAPowerLikeBaseIsPolynomial) {
  auto x = make_expression<scalar>("x");
  auto a = make_expression<scalar>("a");
  a.assumption(positive{});
  auto half = make_scalar_constant(0.5);
  auto two = make_scalar_constant(2);
  auto three_halves = make_scalar_constant(3) / two;
  scalar_limit_visitor v(x, {pt::pos_infinity});
  auto degree = [](auto &visitor, auto const &e, double expected) {
    auto r = visitor.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::polynomial) << e;
    EXPECT_EQ(r.rate.exponent, expected) << e;
  };
  degree(v, pow(x, two), 2.0);
  degree(v, pow(x, half), 0.5);
  degree(v, pow(x, three_halves), 1.5);
  degree(v, pow(x, two) + x, 2.0);
  degree(v, pow(x, half) + pow(x, three_halves), 1.5);
  degree(v, two * pow(x, three_halves), 1.5);
  degree(v, pow(x, two) * sqrt(x), 2.5);
  degree(v, pow(x, two) * pow(1 + x, half), 2.5);
  degree(v, pow(pow(x, two) + x, half), 1.0);

  // an exponent without a known value sets no degree, nor does a log base
  for (auto const &e :
       {pow(x, a), pow(log(x), two), pow(x, two) * log(x), exp(pow(x, two))}) {
    auto r = v.apply(e);
    EXPECT_EQ(r.dir, dir::pos_infinity) << e;
    EXPECT_EQ(r.rate.rate, gtype::unknown) << e;
  }

  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto w = [](auto s) {
    return make_expression<tensor_to_scalar_scalar_wrapper>(s);
  };
  tensor_to_scalar_limit_visitor t(J, {pt::pos_infinity});
  degree(t, pow(J, w(two)), 2.0);
  degree(t, pow(J, w(half)), 0.5);
  degree(t, pow(J, w(three_halves)), 1.5);
  degree(t, pow(J, w(two)) * sqrt(J) + J, 2.5);
}

// 1/x and x^-3 diverge with the sign of x, x^-2 upwards from both sides.
TEST(ScalarLimit, NegativeIntegerPowersAtZero) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto inv = [](auto const &e, int n) {
    return pow(e, make_scalar_constant(-n));
  };
  scalar_limit_visitor right(x, {pt::zero_plus});
  scalar_limit_visitor left(x, {pt::zero_minus});
  for (int n : {1, 3}) {
    EXPECT_EQ(right.apply(inv(x, n)).dir, dir::pos_infinity) << n;
    EXPECT_EQ(left.apply(inv(x, n)).dir, dir::neg_infinity) << n;
  }
  EXPECT_EQ(right.apply(inv(x, 2)).dir, dir::pos_infinity);
  EXPECT_EQ(left.apply(inv(x, 2)).dir, dir::pos_infinity);
  EXPECT_EQ(left.apply(inv(-x, 1)).dir, dir::pos_infinity);
  EXPECT_EQ(left.apply(exp(inv(x, 1))).dir, dir::zero);
  // a base of unknown side, or one that may be zero, has no signed limit
  for (auto const &e :
       {inv(sin(x), 1), inv(x * y, 1),
        inv(x + pow(x, make_scalar_constant(2)), 1), inv(x + abs(x), 1)}) {
    EXPECT_EQ(left.apply(e).dir, dir::unknown) << e;
  }
}

TEST(T2sLimit, NegativeIntegerPowersAtZero) {
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto inv = [&](int n) {
    return pow(J, make_expression<tensor_to_scalar_scalar_wrapper>(
                      make_scalar_constant(-n)));
  };
  tensor_to_scalar_limit_visitor right(J, {pt::zero_plus});
  tensor_to_scalar_limit_visitor left(J, {pt::zero_minus});
  for (int n : {1, 3}) {
    EXPECT_EQ(right.apply(inv(n)).dir, dir::pos_infinity) << n;
    EXPECT_EQ(left.apply(inv(n)).dir, dir::neg_infinity) << n;
  }
  EXPECT_EQ(right.apply(inv(2)).dir, dir::pos_infinity);
  EXPECT_EQ(left.apply(inv(2)).dir, dir::pos_infinity);
}

// inf and -inf are infinite: a product with one is that infinity wherever its
// other factors are nonzero, so inf*x is inf on the way to 0+.
TEST(ScalarLimit, InfNumbersAreInfinite) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto const c = [](double v) { return make_scalar_constant(v); };
  scalar_limit_visitor right(x, {pt::zero_plus});
  scalar_limit_visitor left(x, {pt::zero_minus});
  for (auto *v : {&right, &left}) {
    EXPECT_EQ(v->apply(c(inf)).dir, dir::pos_infinity);
    EXPECT_EQ(v->apply(c(-inf)).dir, dir::neg_infinity);
    EXPECT_EQ(v->apply(c(2.5)).dir, dir::finite_positive);
  }
  EXPECT_EQ(right.apply(c(inf) * x).dir, dir::pos_infinity);
  EXPECT_EQ(left.apply(c(inf) * x).dir, dir::neg_infinity);
  EXPECT_EQ(right.apply(c(-inf) * x).dir, dir::neg_infinity);
  EXPECT_EQ(left.apply(c(-inf) * x).dir, dir::pos_infinity);
  EXPECT_EQ(right.apply(c(inf) * pow(x, c(2.0))).dir, dir::pos_infinity);
  EXPECT_EQ(left.apply(c(inf) * pow(x, c(2.0))).dir, dir::pos_infinity);
  // a factor of unknown sign gives no signed limit, and no zero
  auto const unsigned_product = c(inf) * x * y;
  EXPECT_NE(right.apply(unsigned_product).dir, dir::pos_infinity);
  EXPECT_NE(right.apply(unsigned_product).dir, dir::zero);
}

TEST(T2sLimit, InfNumbersAreInfinite) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  auto F = make_expression<tensor>("F", 3, 2);
  auto J = det(F);
  auto const c = [](double v) {
    return make_expression<tensor_to_scalar_scalar_wrapper>(
        make_scalar_constant(v));
  };
  tensor_to_scalar_limit_visitor right(J, {pt::zero_plus});
  tensor_to_scalar_limit_visitor left(J, {pt::zero_minus});
  EXPECT_EQ(right.apply(c(inf)).dir, dir::pos_infinity);
  EXPECT_EQ(right.apply(c(-inf)).dir, dir::neg_infinity);
  EXPECT_EQ(right.apply(c(inf) * J).dir, dir::pos_infinity);
  EXPECT_EQ(left.apply(c(inf) * J).dir, dir::neg_infinity);
  EXPECT_EQ(right.apply(c(-inf) * J).dir, dir::neg_infinity);
  EXPECT_EQ(left.apply(c(-inf) * J).dir, dir::pos_infinity);
}

} // namespace numsim::tenscas

#endif // LIMITVISITORTEST_H
