#ifndef TENSORTOSCALAREVALUATORTEST_H
#define TENSORTOSCALAREVALUATORTEST_H

#include "TensorDataHelpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <memory>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/eigen_decomposition.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

namespace numsim::tenscas {

namespace {
constexpr double t2s_tol = 1e-12;
} // namespace

// ─── Individual node tests ────────────────────────────────────────────

TEST(T2sEval, EvalT2sZero) {
  tensor_to_scalar_evaluator<double> ev;
  auto expr = make_expression<tensor_to_scalar_zero>();
  EXPECT_NEAR(ev.apply(expr), 0.0, t2s_tol);
}

TEST(T2sEval, EvalT2sOne) {
  tensor_to_scalar_evaluator<double> ev;
  auto expr = make_expression<tensor_to_scalar_one>();
  EXPECT_NEAR(ev.apply(expr), 1.0, t2s_tol);
}

TEST(T2sEval, EvalT2sScalarWrapper) {
  tensor_to_scalar_evaluator<double> ev;
  auto c = make_expression<scalar_constant>(42.0);
  auto expr = make_expression<tensor_to_scalar_scalar_wrapper>(c);
  EXPECT_NEAR(ev.apply(expr), 42.0, t2s_tol);
}

TEST(T2sEval, EvalTrace2x2) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  // A = [1 2; 3 4], trace = 5
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  auto expr = trace(A);
  EXPECT_NEAR(ev.apply(expr), 5.0, t2s_tol);
}

TEST(T2sEval, EvalTrace3x3) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({1.0, 0.0, 0.0,
                                   0.0, 5.0, 0.0,
                                   0.0, 0.0, 9.0}));
  // clang-format on
  auto expr = trace(A);
  EXPECT_NEAR(ev.apply(expr), 15.0, t2s_tol);
}

// Same real-domain limit as the scalar pow-of-pow fold: (t^2)^(1/2) is |t|.
TEST(T2sEval, PowOfPowKeepsRealDomain) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  // trace = -4
  ev.set(A, make_test_data<2, 2>({-1.0, 2.0, 3.0, -3.0}));
  auto half = make_expression<scalar_constant>(scalar_number{1, 2});
  auto tr = trace(A);

  auto squared_root = pow(pow(tr, 2), half);
  EXPECT_NEAR(ev.apply(squared_root), 4.0, t2s_tol);

  // integer exponents still compose
  EXPECT_NEAR(ev.apply(pow(pow(tr, 2), 3)), 4096.0, t2s_tol);
}

TEST(T2sEval, EvalDet2x2) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  // A = [1 2; 3 4], det = 1*4 - 2*3 = -2
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  auto expr = det(A);
  EXPECT_NEAR(ev.apply(expr), -2.0, t2s_tol);
}

TEST(T2sEval, EvalDet3x3) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({2.0, 1.0, 0.0,
                                   1.0, 3.0, 1.0,
                                   0.0, 1.0, 2.0}));
  // clang-format on
  auto A_val = make_tmech<3, 2>({2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0});
  auto expr = det(A);
  EXPECT_NEAR(ev.apply(expr), tmech::det(A_val), t2s_tol);
}

TEST(T2sEval, EvalNorm) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  // A = [1 2; 3 4], Frobenius norm = sqrt(1+4+9+16) = sqrt(30)
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  auto expr = norm(A);
  EXPECT_NEAR(ev.apply(expr), std::sqrt(30.0), t2s_tol);
}

TEST(T2sEval, EvalDot) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  // dot(A) = A:A = sum of squares = 1+4+9+16 = 30
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  auto expr = dot(A);
  EXPECT_NEAR(ev.apply(expr), 30.0, t2s_tol);
}

TEST(T2sEval, EvalInnerProductToScalar) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);
  // clang-format off
  ev.set(A, make_test_data<2, 2>({1.0, 2.0,
                                   3.0, 4.0}));
  ev.set(B, make_test_data<2, 2>({5.0, 6.0,
                                   7.0, 8.0}));
  // clang-format on
  // A:B = 1*5 + 2*6 + 3*7 + 4*8 = 5+12+21+32 = 70
  auto expr = dot_product(A, sequence{1, 2}, B, sequence{1, 2});
  EXPECT_NEAR(ev.apply(expr), 70.0, t2s_tol);
}

TEST(T2sEval, EvalT2sNegative) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  auto expr = -trace(A);
  EXPECT_NEAR(ev.apply(expr), -5.0, t2s_tol);
}

TEST(T2sEval, EvalT2sLog) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  // trace = 5, log(5)
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  auto expr = log(trace(A));
  EXPECT_NEAR(ev.apply(expr), std::log(5.0), t2s_tol);
}

TEST(T2sEval, EvalT2sAdd) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  ev.set(B, make_test_data<2, 2>({5.0, 6.0, 7.0, 8.0}));
  // trace(A) + trace(B) = 5 + 13 = 18
  auto expr = trace(A) + trace(B);
  EXPECT_NEAR(ev.apply(expr), 18.0, t2s_tol);
}

TEST(T2sEval, EvalT2sMul) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  ev.set(B, make_test_data<2, 2>({5.0, 6.0, 7.0, 8.0}));
  // trace(A) * trace(B) = 5 * 13 = 65
  auto expr = trace(A) * trace(B);
  EXPECT_NEAR(ev.apply(expr), 65.0, t2s_tol);
}

TEST(T2sEval, EvalT2sPow) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  // trace(A)^3 = 5^3 = 125
  auto expr = pow(trace(A), 3);
  EXPECT_NEAR(ev.apply(expr), 125.0, t2s_tol);
}

// ─── Combination tests ────────────────────────────────────────────────

TEST(T2sEval, EvalDetPlusTrace) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  // det(A) + trace(A) = -2 + 5 = 3
  auto expr = det(A) + trace(A);
  EXPECT_NEAR(ev.apply(expr), 3.0, t2s_tol);
}

TEST(T2sEval, EvalLogDet) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({2.0, 0.0, 0.0,
                                   0.0, 3.0, 0.0,
                                   0.0, 0.0, 5.0}));
  // clang-format on
  // det = 30, log(30)
  auto expr = log(det(A));
  EXPECT_NEAR(ev.apply(expr), std::log(30.0), t2s_tol);
}

TEST(T2sEval, EvalNormSquaredVsDot) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  // norm(A)^2 should equal dot(A) = A:A
  auto norm_sq = pow(norm(A), 2);
  auto dot_val = dot(A);
  EXPECT_NEAR(ev.apply(norm_sq), ev.apply(dot_val), t2s_tol);
}

TEST(T2sEval, EvalTraceOfSum) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);
  // clang-format off
  ev.set(A, make_test_data<2, 2>({1.0, 2.0,
                                   3.0, 4.0}));
  ev.set(B, make_test_data<2, 2>({5.0, 6.0,
                                   7.0, 8.0}));
  // clang-format on
  // trace(A+B) = trace(A) + trace(B) = 5 + 13 = 18
  auto lhs = trace(A + B);
  auto rhs = trace(A) + trace(B);
  EXPECT_NEAR(ev.apply(lhs), ev.apply(rhs), t2s_tol);
}

TEST(T2sEval, EvalScalarTimesTrace) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  auto x = make_expression<scalar>("x");
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  ev.set_scalar(x, 3.0);
  // x * trace(A) = 3 * 5 = 15
  auto x_wrapped = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  auto expr = x_wrapped * trace(A);
  EXPECT_NEAR(ev.apply(expr), 15.0, t2s_tol);
}

// ─── Principal invariants (#226) ──────────────────────────────────────

TEST(T2sEval, FirstInvariantEqualsTrace) {
  // I1(A) = tr(A). Aliases trace; this lock-in catches any future
  // accidental divergence (e.g. someone makes I1 mean something else).
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({2.0, 1.0, 0.0,
                                   1.0, 3.0, 1.0,
                                   0.0, 1.0, 5.0}));
  // clang-format on
  EXPECT_NEAR(ev.apply(first_invariant(A)), ev.apply(trace(A)), t2s_tol);
  EXPECT_NEAR(ev.apply(first_invariant(A)), 10.0, t2s_tol);
}

TEST(T2sEval, ThirdInvariantEqualsDet) {
  // I3(A) = det(A).
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({2.0, 1.0, 0.0,
                                   1.0, 3.0, 1.0,
                                   0.0, 1.0, 2.0}));
  // clang-format on
  auto tmech_A =
      make_tmech<3, 2>({2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0});
  EXPECT_NEAR(ev.apply(third_invariant(A)), ev.apply(det(A)), t2s_tol);
  EXPECT_NEAR(ev.apply(third_invariant(A)), tmech::det(tmech_A), t2s_tol);
}

TEST(T2sEval, SecondInvariantMatchesFormula) {
  // I2(A) = (tr(A)^2 - tr(A·A)) / 2. Verify against the explicit
  // formula computed independently and against a hand-checked value.
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // Diagonal A=diag(2,3,5): A^2=diag(4,9,25), tr=10, tr(A^2)=38,
  // I2 = (100 - 38)/2 = 31.
  // clang-format off
  ev.set(A, make_test_data<3, 2>({2.0, 0.0, 0.0,
                                   0.0, 3.0, 0.0,
                                   0.0, 0.0, 5.0}));
  // clang-format on
  EXPECT_NEAR(ev.apply(second_invariant(A)), 31.0, t2s_tol);
}

TEST(T2sEval, SecondInvariantSymmetricMatrix) {
  // Symmetric (non-diagonal) case: A = [[2,1,0],[1,3,1],[0,1,2]].
  // A^2 = [[5,5,1],[5,11,5],[1,5,5]]; tr(A^2)=21; tr(A)=7; tr(A)^2=49;
  // I2 = (49 - 21)/2 = 14.
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({2.0, 1.0, 0.0,
                                   1.0, 3.0, 1.0,
                                   0.0, 1.0, 2.0}));
  // clang-format on
  EXPECT_NEAR(ev.apply(second_invariant(A)), 14.0, t2s_tol);
}

TEST(T2sEval, SecondInvariantNonSymmetric) {
  // tr(A^2) for non-symmetric A is A_ij A_ji, NOT A:A — exercises the
  // tensor-tensor product path (rather than the squared Frobenius norm
  // shortcut for symmetric A).
  // A = [[1,2],[3,4]]; A^2 = [[7,10],[15,22]]; tr=29; tr(A)=5; tr(A)^2=25;
  // I2 = (25 - 29)/2 = -2.
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 4.0}));
  EXPECT_NEAR(ev.apply(second_invariant(A)), -2.0, t2s_tol);
}

TEST(T2sEval, InvariantsCharacteristicPolynomial) {
  // For a rank-2 tensor A, the characteristic polynomial is
  //   det(A - λ I) = -λ^3 + I1·λ^2 - I2·λ + I3   (dim=3 sign convention)
  // At λ=1 this reads -1 + I1 - I2 + I3 = det(A - I).
  // Use it as a structural lock-in: invariants reconstruct the
  // characteristic polynomial.
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({4.0, 1.0, 0.0,
                                   1.0, 2.0, 1.0,
                                   0.0, 1.0, 3.0}));
  // clang-format on
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto det_A_minus_I = det(A - I);

  auto i1 = first_invariant(A);
  auto i2 = second_invariant(A);
  auto i3 = third_invariant(A);

  // Reconstructed value of det(A - I) via the characteristic polynomial
  // evaluated at λ = 1: -1 + I1 - I2 + I3.
  auto neg_one = make_expression<tensor_to_scalar_scalar_wrapper>(
      make_expression<scalar_constant>(-1));
  auto reconstructed = neg_one + i1 - i2 + i3;

  EXPECT_NEAR(ev.apply(det_A_minus_I), ev.apply(reconstructed), 1e-10);
}

// ─── Error tests ──────────────────────────────────────────────────────

TEST(T2sEval, EvalMissingTensorSymbol) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  EXPECT_THROW(ev.apply(trace(A)), evaluation_error);
}

TEST(T2sEval, EvalMissingScalarSymbol) {
  tensor_to_scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto expr = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  EXPECT_THROW(ev.apply(expr), evaluation_error);
}

TEST(T2sEval, EvaluationErrorIsCatchableAsTensCasError) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  EXPECT_THROW(ev.apply(trace(A)), tenscas_error);
}

TEST(T2sEval, EvaluationErrorIsCatchableAsRuntimeError) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  EXPECT_THROW(ev.apply(trace(A)), std::runtime_error);
}

// ─── if_then_else lazy-evaluation lock-in (#242) ─────────────────
// Mirror of TensorEval.IfThenElseLazyOnUnselectedBranch and the
// scalar IfThenElseEvaluatorLazyOnUnselectedBranch. The unselected
// branch contains trace(A) where A is deliberately unbound — eager
// evaluation would throw evaluation_error. Lazy evaluation skips it.
TEST(T2sEval, IfThenElseLazyOnUnselectedBranch) {
  tensor_to_scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 2, 2); // deliberately UNBOUND
  // Wrap the scalar so the cond is a t2s expression (matches the
  // tensor_to_scalar_if_then_else node's cond type). A wrapped variable
  // also escapes the construction-time `if cond is constant` fold in
  // tensor_to_scalar_std.h's factory.
  auto cond = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  auto safe = make_expression<tensor_to_scalar_scalar_wrapper>(
      make_expression<scalar_constant>(42.0));
  auto unsafe = trace(A);

  // cond truthy (x=1) → then = safe.
  ev.set_scalar(x, 1.0);
  auto expr_then_safe = if_then_else(cond, safe, unsafe);
  EXPECT_NEAR(ev.apply(expr_then_safe), 42.0, t2s_tol);

  // cond falsy (x=0) → else = safe.
  ev.set_scalar(x, 0.0);
  auto expr_else_safe = if_then_else(cond, unsafe, safe);
  EXPECT_NEAR(ev.apply(expr_else_safe), 42.0, t2s_tol);
}

// ─── Eigenvalue (#226) ────────────────────────────────────────────────

TEST(T2sEval, EigenvalueDiagonal3x3Ascending) {
  // diag(5,3,2): eigenvalues are the diagonal entries. The node returns
  // them ascending regardless of input order, so eig_0=2, eig_1=3, eig_2=5.
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({5.0, 0.0, 0.0,
                                   0.0, 3.0, 0.0,
                                   0.0, 0.0, 2.0}));
  // clang-format on
  EXPECT_NEAR(ev.apply(eigen_decomposition(A).value(0)), 2.0, t2s_tol);
  EXPECT_NEAR(ev.apply(eigen_decomposition(A).value(1)), 3.0, t2s_tol);
  EXPECT_NEAR(ev.apply(eigen_decomposition(A).value(2)), 5.0, t2s_tol);
}

TEST(T2sEval, EigenvalueSumEqualsTraceProductEqualsDet) {
  // Cross-check on a non-diagonal symmetric matrix without hardcoding the
  // (irrational) eigenvalues: Σλ_i = tr(A), Πλ_i = det(A).
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  // clang-format off
  ev.set(A, make_test_data<3, 2>({2.0, 1.0, 0.0,
                                   1.0, 3.0, 1.0,
                                   0.0, 1.0, 2.0}));
  // clang-format on
  auto const l0 = ev.apply(eigen_decomposition(A).value(0));
  auto const l1 = ev.apply(eigen_decomposition(A).value(1));
  auto const l2 = ev.apply(eigen_decomposition(A).value(2));
  EXPECT_LE(l0, l1);
  EXPECT_LE(l1, l2);
  // Symbolic composition: eigenvalues are opaque atoms that flow through
  // the t2s add/mul simplifiers like any other scalar node.
  auto sum = eigen_decomposition(A).value(0) + eigen_decomposition(A).value(1) +
             eigen_decomposition(A).value(2);
  auto prod = eigen_decomposition(A).value(0) *
              eigen_decomposition(A).value(1) * eigen_decomposition(A).value(2);
  EXPECT_NEAR(ev.apply(sum), ev.apply(trace(A)), 1e-10);
  EXPECT_NEAR(ev.apply(prod), ev.apply(det(A)), 1e-10);
}

TEST(T2sEval, Eigenvalue2x2) {
  // A = [[2,1],[1,2]] has eigenvalues 1 and 3.
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  ev.set(A, make_test_data<2, 2>({2.0, 1.0, 1.0, 2.0}));
  EXPECT_NEAR(ev.apply(eigen_decomposition(A).value(0)), 1.0, 1e-10);
  EXPECT_NEAR(ev.apply(eigen_decomposition(A).value(1)), 3.0, 1e-10);
}

TEST(T2sEval, EigenvalueIndexOutOfRangeThrows) {
  // index must be < dim; the factory rejects it at construction.
  auto A = make_expression<tensor>("A", 3, 2);
  EXPECT_THROW((void)eigen_decomposition(A).value(3), invalid_expression_error);
}

// The shared decomposition cache (#325) is content-keyed: changing the
// tensor's value between evaluations must invalidate it (no stale result).
TEST(T2sEval, SpectralCacheNoStaleAcrossValues) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  eigen_decomposition eig(A);

  ev.set(A, make_test_data<3, 2>({4, 0, 0, 0, 1, 0, 0, 0, 9}));
  EXPECT_NEAR(ev.apply(eig.value(0)), 1.0, t2s_tol); // smallest of {4,1,9}

  ev.set(A, make_test_data<3, 2>({2, 0, 0, 0, 2, 0, 0, 0, 5})); // changed
  EXPECT_NEAR(ev.apply(eig.value(0)), 2.0, t2s_tol); // smallest of {2,2,5}
  EXPECT_NEAR(ev.apply(eig.value(2)), 5.0, t2s_tol);
}

// Interleaving two different tensors thrashes the single-entry cache but
// must stay correct — each read decomposes the tensor it was given.
TEST(T2sEval, SpectralCacheInterleavedTensors) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  ev.set(A, make_test_data<3, 2>({4, 0, 0, 0, 1, 0, 0, 0, 9})); // {1,4,9}
  ev.set(B, make_test_data<3, 2>({6, 0, 0, 0, 3, 0, 0, 0, 2})); // {2,3,6}
  eigen_decomposition eigA(A);
  eigen_decomposition eigB(B);
  for (int rep = 0; rep < 3; ++rep) {
    EXPECT_NEAR(ev.apply(eigA.value(0)), 1.0, t2s_tol);
    EXPECT_NEAR(ev.apply(eigB.value(0)), 2.0, t2s_tol);
    EXPECT_NEAR(ev.apply(eigA.value(2)), 9.0, t2s_tol);
    EXPECT_NEAR(ev.apply(eigB.value(2)), 6.0, t2s_tol);
  }
}

// ─── log10 and hyperbolic functions ──────────────────────────────────────

TEST(T2sEval, T2sLog10MatchesNumerical) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  ev.set(A, make_test_data<2, 2>({1.0, 2.0, 3.0, 99.0}));
  EXPECT_NEAR(ev.apply(log10(trace(A))), 2.0, t2s_tol);
}

TEST(T2sEval, T2sHyperbolicMatchNumerical) {
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 2, 2);
  auto tr = trace(A);
  auto check = [&](double t) {
    ev.set(A, make_test_data<2, 2>({0.25 * t, 1.0, -2.0, 0.75 * t}));
    EXPECT_NEAR(ev.apply(sinh(tr)), std::sinh(t), t2s_tol) << t;
    EXPECT_NEAR(ev.apply(cosh(tr)), std::cosh(t), t2s_tol) << t;
    EXPECT_NEAR(ev.apply(tanh(tr)), std::tanh(t), t2s_tol) << t;
    EXPECT_NEAR(ev.apply(asinh(tr)), std::asinh(t), t2s_tol) << t;
  };
  check(0.5);
  check(-1.3);

  ev.set(A, make_test_data<2, 2>({1.0, 0.0, 0.0, 1.5}));
  EXPECT_NEAR(ev.apply(acosh(tr)), std::acosh(2.5), t2s_tol);
  ev.set(A, make_test_data<2, 2>({-0.2, 0.0, 0.0, 0.7}));
  EXPECT_NEAR(ev.apply(atanh(tr)), std::atanh(0.5), t2s_tol);
  ev.set(A, make_test_data<2, 2>({-0.2, 0.0, 0.0, -0.3}));
  EXPECT_NEAR(ev.apply(atanh(tr)), std::atanh(-0.5), t2s_tol);
}

TEST(T2sEval, T2sHyperbolicSpecialValues) {
  auto zero = make_expression<tensor_to_scalar_zero>();
  auto one = make_expression<tensor_to_scalar_one>();
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(sinh(zero)));
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(cosh(zero)));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(tanh(zero)));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(asinh(zero)));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(atanh(zero)));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(acosh(one)));
  auto wrapped_one = make_expression<tensor_to_scalar_scalar_wrapper>(
      make_expression<scalar_constant>(1));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(acosh(wrapped_one)));
}

TEST(T2sEval, T2sHyperbolicParity) {
  auto A = make_expression<tensor>("A", 2, 2);
  auto tr = trace(A);
  EXPECT_EQ(cosh(-tr), cosh(tr));
  EXPECT_EQ(tanh(-tr), -tanh(tr));
}

} // namespace numsim::tenscas

// #353 — the evaluator must honor the stored contraction sequences.
TEST(T2sContractionSequences, TransposedRank2AndRank1Dot) {
  using namespace numsim::tenscas;
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  tensor_to_scalar_evaluator<double> ev;
  const std::array<double, 9> av{1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::array<double, 9> bv{2, 3, 1, 0.5, -1, 4, 2, 2, -3};
  ev.set(A, make_test_data<3, 2>({1, 2, 3, 4, 5, 6, 7, 8, 9}));
  ev.set(B, make_test_data<3, 2>({2, 3, 1, 0.5, -1, 4, 2, 2, -3}));
  double sum_plain = 0.0, sum_trans = 0.0;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) {
      sum_plain += av[i * 3 + j] * bv[i * 3 + j];
      sum_trans += av[i * 3 + j] * bv[j * 3 + i];
    }
  auto plain = dot_product(A, sequence{1, 2}, B, sequence{1, 2});
  auto transp = dot_product(A, sequence{1, 2}, B, sequence{2, 1});
  EXPECT_NEAR(ev.apply(plain), sum_plain, 1e-12);
  EXPECT_NEAR(ev.apply(transp), sum_trans, 1e-12); // was sum_plain (#353)

  auto [u, v] =
      make_tensor_variable(std::tuple{"u", std::size_t{3}, std::size_t{1}},
                           std::tuple{"v", std::size_t{3}, std::size_t{1}});
  ev.set(u, make_test_data<3, 1>({1, 2, 3}));
  ev.set(v, make_test_data<3, 1>({4, 3, 2}));
  auto d = dot_product(u, sequence{1}, v, sequence{1});
  EXPECT_NEAR(ev.apply(d), 4.0 + 6.0 + 6.0, 1e-12); // threw pre-#353
}

#endif // TENSORTOSCALAREVALUATORTEST_H
