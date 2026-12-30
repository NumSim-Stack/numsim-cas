#ifndef TENSORINVDIFFSYMTEST_H
#define TENSORINVDIFFSYMTEST_H

#include "cas_test_helpers.h"
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <tmech/tmech.h>

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>

// ─── β-1: Symmetric-aware rank-2 inv differentiation (#246 / #250 rank-2) ──
//
// The rank-2 branch of tensor_differentiation::operator()(tensor_inv)
// switches kernels based on is_symmetric() / is_skew() (which consult both
// the projector-space tag and the algebra-assumption manager):
//
//   - Symmetric  → minor-symmetric kernel (½(A⁻¹_im A⁻¹_nj + A⁻¹_in A⁻¹_mj))
//   - Skew       → minor-antisymmetric kernel
//                  (½(A⁻¹_im A⁻¹_nj − A⁻¹_in A⁻¹_mj))
//   - General    → unchanged Magnus kernel (A⁻¹_im A⁻¹_nj)
//
// These tests use tmech::num_diff_central with type-matching perturbations
// (sym for symmetric inputs, skew for skew inputs) as the ground truth.
//
// Lambdas inside num_diff_central use an intermediate `auto data = ev.apply(
// expr)` to keep the shared_ptr alive during the implicit copy that the
// lambda's auto-return-by-value performs. The helper's `auto const&` return
// is safe-but-brittle; the local binding makes the lifetime explicit.

namespace numsim::tenscas {

namespace {

template <std::size_t Dim, std::size_t Rank>
auto const &as_tmech_invdiff(tensor_data_base<double> const &data) {
  return static_cast<tensor_data<double, Dim, Rank> const &>(data).data();
}

} // namespace

// ── SymmetricRank2InvDiffMatchesNumeric ───────────────────────────────────
// Annotate X symmetric, eval d(inv(X))/dX symbolically, compare to
// numerical diff that perturbs only the symmetric part of X. Locks in the
// minor-symmetric kernel via tmech::num_diff_central.
TEST(TensorInvDiffSym, SymmetricRank2InvDiffMatchesNumeric) {
  auto X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  X.assumption(Symmetric{});
  auto expr = inv(X);
  auto d = diff(expr, X);
  ASSERT_TRUE(d.is_valid()) << "Expected valid derivative for inv(X)";

  // Build a well-conditioned symmetric PD input: random sym matrix + 10·I
  // to keep eigenvalues bounded away from 0 for numerical stability of inv.
  std::mt19937 rng(2026);
  std::normal_distribution<double> dist(0.0, 1.0);
  tmech::tensor<double, 3, 2> X_t;
  for (std::size_t i = 0; i < 9; ++i)
    X_t.raw_data()[i] = dist(rng);
  X_t = tmech::eval(tmech::sym(X_t));
  for (std::size_t i = 0; i < 3; ++i)
    X_t(i, i) += 10.0;
  auto X_ptr = std::make_shared<tensor_data<double, 3, 2>>(X_t);

  tensor_evaluator<double> ev;
  ev.set(X, X_ptr);

  auto result = ev.apply(d);
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->rank(), 4u);

  auto numdiff = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(
      [&](auto const &x) {
        X_ptr->data() = tmech::eval(tmech::sym(x));
        auto data = ev.apply(expr); // keep shared_ptr alive past `.data()` ref
        return as_tmech_invdiff<3, 2>(*data);
      },
      X_t);
  X_ptr->data() = X_t;

  EXPECT_TRUE(
      tmech::almost_equal(as_tmech_invdiff<3, 4>(*result), numdiff, 1e-6))
      << "Symmetric inv-diff kernel must match num_diff_central with sym "
         "perturbations";
}

// ── SkewRank2Dim2InvDiffMatchesNumeric ────────────────────────────────────
// Smallest (and only currently testable) even dim. The evaluator's
// MaxDim=3 ceiling blocks a dim=4 numerical lock-in that would exercise
// all 6 free off-diagonal entries of a 4×4 skew (and catch sign-flip /
// transpose errors in T_swap that 2D can't surface). Tracked: extending
// MaxDim would let us add the dim=4 case here.
TEST(TensorInvDiffSym, SkewRank2Dim2InvDiffMatchesNumeric) {
  auto X = make_expression<tensor>("X", std::size_t{2}, std::size_t{2});
  X.assumption(Skew{});
  auto expr = inv(X);
  auto d = diff(expr, X);
  ASSERT_TRUE(d.is_valid()) << "Expected valid derivative for inv(skew X)";

  tmech::tensor<double, 2, 2> X_t;
  X_t(0, 0) = 0.0;
  X_t(0, 1) = 2.5;
  X_t(1, 0) = -2.5;
  X_t(1, 1) = 0.0;
  auto X_ptr = std::make_shared<tensor_data<double, 2, 2>>(X_t);

  tensor_evaluator<double> ev;
  ev.set(X, X_ptr);

  auto result = ev.apply(d);
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(result->rank(), 4u);

  auto numdiff = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(
      [&](auto const &x) {
        X_ptr->data() = tmech::eval(tmech::skew(x));
        auto data = ev.apply(expr);
        return as_tmech_invdiff<2, 2>(*data);
      },
      X_t);
  X_ptr->data() = X_t;

  EXPECT_TRUE(
      tmech::almost_equal(as_tmech_invdiff<2, 4>(*result), numdiff, 1e-6))
      << "Skew inv-diff kernel must match num_diff_central with skew "
         "perturbations (dim=2)";
}

// ── GeneralRank2InvDiffUnchanged ──────────────────────────────────────────
// No annotation: the general Magnus kernel still fires. Lock-in regression
// test for the unannotated path so a future change to the branch ordering
// (e.g., always go through the sym branch) is caught.
TEST(TensorInvDiffSym, GeneralRank2InvDiffUnchanged) {
  auto X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  // No annotation — general tensor.
  auto expr = inv(X);
  auto d = diff(expr, X);
  ASSERT_TRUE(d.is_valid()) << "Expected valid derivative for inv(general X)";

  std::mt19937 rng(4242);
  std::normal_distribution<double> dist(0.0, 1.0);
  tmech::tensor<double, 3, 2> X_t;
  for (std::size_t i = 0; i < 9; ++i)
    X_t.raw_data()[i] = dist(rng);
  // Make diagonally dominant so the inverse is well-conditioned.
  for (std::size_t i = 0; i < 3; ++i)
    X_t(i, i) += 10.0;
  auto X_ptr = std::make_shared<tensor_data<double, 3, 2>>(X_t);

  tensor_evaluator<double> ev;
  ev.set(X, X_ptr);

  auto result = ev.apply(d);
  ASSERT_NE(result, nullptr);

  // Numerical perturbation is unconstrained (no sym/skew projection).
  auto numdiff = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(
      [&](auto const &x) {
        X_ptr->data() = x;
        auto data = ev.apply(expr);
        return as_tmech_invdiff<3, 2>(*data);
      },
      X_t);
  X_ptr->data() = X_t;

  EXPECT_TRUE(
      tmech::almost_equal(as_tmech_invdiff<3, 4>(*result), numdiff, 1e-6))
      << "General inv-diff kernel (Magnus) must match num_diff_central with "
         "unconstrained perturbations — regression check on the un-annotated "
         "path";
}

// A skew symbol keeps its constraints. A distinct, equally named general
// symbol exercises the unconstrained kernel, so only the kernel can differ.
TEST(TensorInvDiffSym, SkewAndGeneralSymbolsUseDistinctKernels) {
  auto X = make_expression<tensor>("X", std::size_t{2}, std::size_t{2});
  X.assumption(Skew{});
  auto diff_with_skew = diff(inv(X), X);
  ASSERT_TRUE(diff_with_skew.is_valid());
  EXPECT_THROW(X.data()->clear_space(), invalid_assumption_error);
  EXPECT_TRUE(is_skew(X));
  auto general = make_expression<tensor>("X", std::size_t{2}, std::size_t{2});
  ASSERT_EQ(X.get().hash_value(), general.get().hash_value());
  ASSERT_FALSE(is_skew(general));
  auto diff_general = diff(inv(general), general);
  ASSERT_TRUE(diff_general.is_valid());
  EXPECT_NE(diff_with_skew.get().hash_value(), diff_general.get().hash_value());
}

// ── VolumetricDispatchEndToEndDiffersFromUnannotated ──────────────────────
// `assumption(VolumetricTag)` sets {perm=Symmetric, trace=VolumetricTag}.
// is_symmetric(X) returns true (Vol is a Sym subspace per classify_space),
// so the dispatch routes through the sym kernel.
//
// The hash inequality below catches a Vol-dispatch regression but the
// signal is end-to-end: diff(inv(vol_X)) differs from diff(inv(unann_Y))
// in TWO ways — (a) the leaf base case diff(X,X) returns P_vol for vol-X
// vs identity_tensor for unannotated Y (per tensor_differentiation.h:73-92's
// classify_space switch), AND (b) the inv-diff kernel choice (sym vs
// Magnus). Either regressing would break the hash inequality, so this
// test is a coverage net for "annotation is respected end-to-end" rather
// than an isolated "sym kernel fired" lock-in. The kernel-isolation
// version lives in PdAlgebraDispatchIsolatesSymKernel below.
TEST(TensorInvDiffSym, VolumetricDispatchEndToEndDiffersFromUnannotated) {
  auto X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  X.assumption(VolumetricTag{});
  ASSERT_TRUE(is_symmetric(X)) << "Vol implies symmetric";
  auto diff_with_vol = diff(inv(X), X);
  ASSERT_TRUE(diff_with_vol.is_valid());

  auto Y = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  // Y has the same name as X so leaf hashes match. Annotation is the
  // only meaningful difference between the two inputs.
  ASSERT_FALSE(is_symmetric(Y));
  auto diff_unannotated = diff(inv(Y), Y);
  ASSERT_TRUE(diff_unannotated.is_valid());

  EXPECT_NE(diff_with_vol.get().hash_value(),
            diff_unannotated.get().hash_value())
      << "Vol-annotated input must produce a different diff AST than the "
         "unannotated case (via leaf base case P_vol AND/OR sym kernel)";
}

// Raw PD insertion isolates algebra-driven symmetry from the structural
// leaf projector, without first adding and then withdrawing a space tag.
TEST(TensorInvDiffSym, PdAlgebraDispatchIsolatesSymKernel) {
  auto X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  X.data()->tensor_algebra_assumptions().insert(positive_definite{});
  ASSERT_TRUE(is_symmetric(X))
      << "precondition: PD-without-space still classifies as symmetric "
         "via the algebra-manager path";
  ASSERT_FALSE(X.get().space().has_value())
      << "precondition: leaf base case will return identity_tensor (no "
         "projector dispatch), matching the unannotated path";
  auto diff_with_pd = diff(inv(X), X);
  ASSERT_TRUE(diff_with_pd.is_valid());

  auto Y = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  ASSERT_FALSE(is_symmetric(Y));
  auto diff_unannotated = diff(inv(Y), Y);
  ASSERT_TRUE(diff_unannotated.is_valid());

  EXPECT_NE(diff_with_pd.get().hash_value(),
            diff_unannotated.get().hash_value())
      << "With identical leaf base cases (both return identity_tensor), "
         "the hash inequality MUST come from the kernel choice (sym vs "
         "Magnus). A future change that breaks the algebra-manager → "
         "sym-kernel dispatch would be caught here.";
}

// LIMITATIONS NOTE — dim=4 sign-flip detection is not currently testable.
// TODO(#266): when the inner_product_wrapper hash gap closes, the deleted
// SkewRank2Dim4StructuralLockIn test (removed in commit ad4d824) can be
// revived; see the issue for the kernel signature mismatch.
//
// A naive hash-comparison structural lock-in at dim=4 cannot distinguish
// the sym kernel (T_base + T_swap)·½ from the skew kernel
// (T_base − T_swap)·½ for THREE independent reasons:
//
//   1. n_ary_tree's hash EXCLUDES coefficients (documented design in
//      CLAUDE.md / n_ary_tree.h), so the sign of T_swap (via tensor_negative
//      wrapping) doesn't flow into the add-node's hash beyond the child
//      node's own hash, which is the same for +T_swap and -T_swap-wrapped-
//      in-negative... actually subtle: tensor_negative IS a distinct node,
//      so this one is partly covered. The deeper issue is below.
//   2. tensor_scalar_mul's hash, when LHS is a scalar_constant, COLLAPSES
//      to the RHS hash (intentional design rule for `c·T == T` hash
//      equality — see operators/scalar/tensor_scalar_mul.h:31-39). So
//      `(T_base + T_swap) * half` hashes identically to `T_base + T_swap`,
//      and `(T_base - T_swap) * half` hashes identically to `T_base -
//      T_swap`. The ½ factor is invisible.
//   3. inner_product_wrapper does NOT hash its contraction indices
//      (issue #266) — so a swap of {3,4}/{1,2} → {1,2}/{3,4} on the
//      outer contraction wouldn't be caught either.
//
// And the evaluator's MaxDim=3 ceiling blocks numerical validation at
// dim=4.
//
// What we DO catch:
//   - sym vs general dispatch (different node hierarchy via the
//     tensor_add/tensor_scalar_mul wrappers) — locked in by
//     SkewAndGeneralSymbolsUseDistinctKernels,
//     VolumetricDispatchEndToEndDiffersFromUnannotated, and
//     PdAlgebraDispatchIsolatesSymKernel.
//   - sym kernel correctness at dim=3 — SymmetricRank2InvDiffMatchesNumeric.
//   - skew kernel sign correctness at dim=2 —
//     SkewRank2Dim2InvDiffMatchesNumeric (only 1 free off-diagonal entry —
//     not a thorough check; the kernel works there but doesn't exercise
//     the full minor-antisymmetric structure).
//
// What we DON'T catch:
//   - Sign-flip in T_swap at dim ≥ 4 (sym ↔ skew kernel swap).
//   - Transpose errors in T_swap's index sequences at dim ≥ 4.
//   - A ½-coefficient regression at any dim (per reason 2 above).
//
// Until #266 lands (and ideally also a hash extension to capture
// scalar_constant coefficients in tensor_scalar_mul), the math has to be
// trusted from the derivation in tensor_differentiation.cpp's doc comment.

// Raw PD insertion leaves space unset. Dispatch must use the PD-implies-
// symmetric query rather than inspecting the space variant alone.
TEST(TensorInvDiffSym, PdAnnotationWithoutSpaceStillRoutesToSymKernel) {
  auto X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  X.data()->tensor_algebra_assumptions().insert(positive_definite{});
  ASSERT_FALSE(X.get().space().has_value())
      << "precondition: no space, only algebra-manager PD";
  ASSERT_TRUE(is_symmetric(X))
      << "precondition: PD ⇒ symmetric via algebra-manager path";

  auto expr = inv(X);
  auto d = diff(expr, X);
  ASSERT_TRUE(d.is_valid());

  // Build a PD input numerically.
  std::mt19937 rng(9001);
  std::normal_distribution<double> dist(0.0, 1.0);
  tmech::tensor<double, 3, 2> X_t;
  for (std::size_t i = 0; i < 9; ++i)
    X_t.raw_data()[i] = dist(rng);
  X_t = tmech::eval(tmech::sym(X_t));
  for (std::size_t i = 0; i < 3; ++i)
    X_t(i, i) += 10.0;
  auto X_ptr = std::make_shared<tensor_data<double, 3, 2>>(X_t);

  tensor_evaluator<double> ev;
  ev.set(X, X_ptr);

  auto result = ev.apply(d);
  ASSERT_NE(result, nullptr);

  auto numdiff = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(
      [&](auto const &x) {
        X_ptr->data() = tmech::eval(tmech::sym(x));
        auto data = ev.apply(expr);
        return as_tmech_invdiff<3, 2>(*data);
      },
      X_t);
  X_ptr->data() = X_t;

  EXPECT_TRUE(
      tmech::almost_equal(as_tmech_invdiff<3, 4>(*result), numdiff, 1e-6))
      << "PD-with-cleared-space must still route through sym kernel via "
         "is_symmetric()'s algebra-manager check";
}

} // namespace numsim::tenscas

#endif // TENSORINVDIFFSYMTEST_H
