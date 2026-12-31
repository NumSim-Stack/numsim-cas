#ifndef TENSORALGEBRAASSUMETEST_H
#define TENSORALGEBRAASSUMETEST_H

#include "SealTestHelpers.h"
#include <cmath>
#include <gtest/gtest.h>
#include <memory>
#include <numbers>

#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_limit_visitor.h>

namespace numsim::tenscas {

// ─── #228: algebraic-property annotations (orthogonal / PD / PSD) ────

TEST(TensorAlgebraAssume, AssumeOrthogonalAndQuery) {
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  EXPECT_FALSE(is_orthogonal(R)) << "default state: no annotation";
  R.assumption(orthogonal{});
  EXPECT_TRUE(is_orthogonal(R));
  // Orthogonal does NOT imply any other algebra kind.
  EXPECT_FALSE(is_positive_definite(R));
  EXPECT_FALSE(is_positive_semidefinite(R));
}

TEST(TensorAlgebraAssume, AssumePositiveDefiniteAndQuery) {
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  EXPECT_FALSE(is_positive_definite(C));
  C.assumption(positive_definite{});
  EXPECT_TRUE(is_positive_definite(C));
  // PD => PSD by definition.
  EXPECT_TRUE(is_positive_semidefinite(C));
  // PD => symmetric (auto-propagated to the projector-space tag).
  EXPECT_TRUE(is_symmetric(C));
  EXPECT_FALSE(is_orthogonal(C));
}

TEST(TensorAlgebraAssume, AssumePositiveSemidefiniteAndQuery) {
  auto H = std::get<0>(make_tensor_variable(std::tuple{"H", 3, 2}));
  EXPECT_FALSE(is_positive_semidefinite(H));
  H.assumption(positive_semidefinite{});
  EXPECT_TRUE(is_positive_semidefinite(H));
  // PSD does NOT imply PD (the strict-vs-weak direction).
  EXPECT_FALSE(is_positive_definite(H));
  // PSD => symmetric (auto-propagated).
  EXPECT_TRUE(is_symmetric(H));
  EXPECT_FALSE(is_orthogonal(H));
}

TEST(TensorAlgebraAssume, OrthogonalDoesNotImplySymmetric) {
  // Rotations are generally not symmetric — annotating orthogonal must
  // leave the projector-space tag alone.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  EXPECT_FALSE(is_symmetric(R));
  EXPECT_FALSE(is_skew(R));
  // The space tag was never set.
  EXPECT_FALSE(R.get().space().has_value());
}

TEST(TensorAlgebraAssume, AssumesAccumulate) {
  // The manager is set-based (mirrors numeric_assumption_manager), so
  // multiple annotations coexist — assuming PD after orthogonal does NOT
  // remove orthogonal. (Orthogonal-and-PD together is rare in practice
  // but the API shouldn't silently throw away information.)
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(orthogonal{});
  EXPECT_TRUE(is_orthogonal(A));
  A.assumption(positive_definite{});
  EXPECT_TRUE(is_orthogonal(A)) << "set-based manager should retain orthogonal";
  EXPECT_TRUE(is_positive_definite(A));
  EXPECT_TRUE(is_positive_semidefinite(A));
}

TEST(TensorAlgebraAssume, AlgKindSharedAcrossHoldersOfSameNode) {
  // expression_holder is shared_ptr-based, so copies of a holder see the
  // same underlying tensor_expression. Sanity-check that an annotation set
  // through one holder is visible through another holder to the same node.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  auto C_alias = C; // shared_ptr aliasing
  C.assumption(positive_definite{});
  EXPECT_TRUE(is_positive_definite(C_alias));
  EXPECT_TRUE(is_symmetric(C_alias));
}

TEST(TensorAlgebraAssume, PdPreservesPriorVolumetricSubspace) {
  // Volumetric PD = positive multiple of identity is a real case (e.g.
  // isotropic pressure). assumption(positive_definite{}) must NOT downgrade an
  // already-specified Vol space to {Sym, AnyTrace}.
  auto P = std::get<0>(make_tensor_variable(std::tuple{"P", 3, 2}));
  P.assumption(VolumetricTag{});
  EXPECT_TRUE(is_volumetric(P));
  P.assumption(positive_definite{});
  EXPECT_TRUE(is_positive_definite(P));
  EXPECT_TRUE(is_volumetric(P)) << "Vol subspace was destroyed by PD assume";
}

TEST(TensorAlgebraAssume, PsdPreservesPriorDeviatoricSubspace) {
  auto D = std::get<0>(make_tensor_variable(std::tuple{"D", 3, 2}));
  D.assumption(DeviatoricTag{});
  EXPECT_TRUE(is_deviatoric(D));
  D.assumption(positive_semidefinite{});
  EXPECT_TRUE(is_positive_semidefinite(D));
  EXPECT_TRUE(is_deviatoric(D));
}

TEST(TensorAlgebraAssume, PdRejectsIncompatibleSkewSpace) {
  // Skew is incompatible with PD (PD requires symmetric), so the assertion
  // is refused rather than silently replacing the skew tag.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(Skew{});
  EXPECT_TRUE(is_skew(A));
  EXPECT_THROW(A.assumption(positive_definite{}), invalid_assumption_error);
  EXPECT_TRUE(is_skew(A));
  EXPECT_FALSE(is_symmetric(A));
  EXPECT_FALSE(is_positive_definite(A));
}

TEST(TensorAlgebraAssume, IsSymmetricFollowsAlgebraAssumptionWithoutSpace) {
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.data()->tensor_algebra_assumptions().insert(positive_definite{});
  EXPECT_FALSE(C.get().space().has_value());
  EXPECT_TRUE(is_symmetric(C));
}

TEST(TensorAlgebraAssume, ClearingSymbolManagerIsRejected) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(orthogonal{}, positive_definite{});
  EXPECT_THROW(A.data()->tensor_algebra_assumptions().clear(),
               invalid_assumption_error);
  EXPECT_TRUE(is_orthogonal(A));
  EXPECT_TRUE(is_positive_definite(A));
  EXPECT_TRUE(is_positive_semidefinite(A));
}

TEST(TensorAlgebraAssume, EraseSymbolAssumptionIsRejected) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(positive_definite{});
  EXPECT_THROW(
      A.data()->tensor_algebra_assumptions().erase(positive_definite{}),
      invalid_assumption_error);
  EXPECT_TRUE(is_positive_definite(A));
  EXPECT_TRUE(is_positive_semidefinite(A));
}

TEST(TensorAlgebraAssume, RemoveAssumptionFreeFunction) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(orthogonal{});
  EXPECT_THROW(remove_assumption(A, orthogonal{}), invalid_assumption_error);
  EXPECT_TRUE(is_orthogonal(A));
}

TEST(TensorAlgebraAssume, WithdrawalCannotBreakCrossMechanismImplications) {
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  EXPECT_THROW(remove_assumption(C, positive_definite{}),
               invalid_assumption_error);
  EXPECT_THROW(remove_assumption(C, positive_semidefinite{}),
               invalid_assumption_error);
  EXPECT_THROW(C.data()->clear_space(), invalid_assumption_error);
  EXPECT_TRUE(is_positive_definite(C));
  EXPECT_TRUE(is_positive_semidefinite(C));
  EXPECT_TRUE(C.get().space().has_value());
  EXPECT_TRUE(is_symmetric(C));
}

TEST(TensorAlgebraAssume, AlgebraAssumptionOrthogonalToProjectorSpace) {
  // The two annotation systems are independent: assumption(Skew) leaves the
  // algebra_kind alone, and assumption(orthogonal) leaves the space alone.
  auto W = std::get<0>(make_tensor_variable(std::tuple{"W", 3, 2}));
  W.assumption(Skew{});
  EXPECT_TRUE(is_skew(W));
  EXPECT_FALSE(is_orthogonal(W));
  W.assumption(orthogonal{});
  EXPECT_TRUE(is_orthogonal(W));
  // The earlier Skew space tag survives — orthogonal does not clear it.
  EXPECT_TRUE(is_skew(W));
}

// ─── #246 algebra-rule folds (α-2a): inv / det for orthogonal ──────────

TEST(TensorAlgebraFold, TransOrthogonalIsOrthogonal) {
  // Algebra fact: trans of orthogonal is orthogonal. The propagation
  // lives in trans() itself so callers that go through trans() directly
  // (not via the inv() fold) also see it. This is the primary
  // propagation test; InvOrthogonalFoldsToTrans below verifies the fold
  // composes with it.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto rT = trans(R);
  EXPECT_TRUE(is_orthogonal(rT)) << "trans(orthogonal) should be orthogonal";
}

TEST(TensorAlgebraFold, InvOrthogonalFoldsToTrans) {
  // inv(R) = trans(R) when R is annotated orthogonal — closes the
  // dominant simplification for rotation tensors. The result must also
  // carry the orthogonal annotation so downstream queries / further
  // folds see it.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto r = inv(R);
  // Structural form is the transpose, NOT a tensor_inv node.
  EXPECT_FALSE(is_same<tensor_inv>(r))
      << "inv(orthogonal) should fold, not build a tensor_inv node";
  EXPECT_TRUE(is_same<permute_indices_wrapper>(r))
      << "expected trans(R) = permute_indices_wrapper";
  // Annotation propagation: inv(orthogonal) is still orthogonal.
  EXPECT_TRUE(is_orthogonal(r))
      << "result should carry orthogonal annotation for downstream folds";
}

TEST(TensorAlgebraFold, InvOrthogonalDoesNotFireAtRank4) {
  // The fold requires rank == 2 (trans() is rank-2 only and orthogonality
  // at rank-4 isn't standardly defined). A rank-4 tensor with orthogonal
  // annotation should still build a tensor_inv (routed to invf at eval).
  auto A4 = make_expression<tensor>("A4", std::size_t{3}, std::size_t{4});
  A4.assumption(orthogonal{});
  auto r = inv(A4);
  EXPECT_TRUE(is_same<tensor_inv>(r))
      << "rank-4 orthogonal should NOT trigger the trans fold";
}

TEST(TensorAlgebraFold, InvUnannotatedDoesNotFireFold) {
  // Negative case: without the orthogonal annotation the fold must NOT
  // fire — guards against accidental over-eager folding.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto r = inv(A);
  EXPECT_TRUE(is_same<tensor_inv>(r))
      << "inv(unannotated rank-2) should build tensor_inv as before";
}

TEST(TensorAlgebraFold, DetProperRotationFoldsToOne) {
  // det(R) = +1 for a proper rotation (#269).
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  assume_proper_rotation(R);
  auto d = det(R);
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(d))
      << "det(proper rotation) should fold to tensor_to_scalar_one";
}

TEST(TensorAlgebraFold, DetImproperRotationFoldsToNegOne) {
  // det(R) = -1 for an improper rotation / reflection (#269).
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  assume_improper_rotation(R);
  auto d = det(R);
  auto neg_one = -make_expression<tensor_to_scalar_one>();
  EXPECT_EQ(d.get().hash_value(), neg_one.get().hash_value())
      << "det(improper rotation) should fold to -1";
  EXPECT_FALSE(is_same<tensor_det>(d));
}

TEST(TensorAlgebraFold, DetBareOrthogonalDoesNotFold) {
  // A bare `orthogonal` annotation leaves chirality unspecified, so det is
  // ±1 and MUST NOT fold — folding to +1 would be silently wrong for a
  // reflection (#269).
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto d = det(R);
  EXPECT_TRUE(is_same<tensor_det>(d))
      << "det(bare orthogonal) must not fold — chirality unknown";
}

TEST(TensorAlgebraFold, RotationChiralityImpliesOrthogonal) {
  // proper/improper both satisfy RᵀR = I, so is_orthogonal (which chirality-
  // agnostic folds like inv(R) → trans(R) key on) is true for both (#269).
  auto P = std::get<0>(make_tensor_variable(std::tuple{"P", 3, 2}));
  auto I = std::get<0>(make_tensor_variable(std::tuple{"Im", 3, 2}));
  assume_proper_rotation(P);
  assume_improper_rotation(I);
  EXPECT_TRUE(is_orthogonal(P));
  EXPECT_TRUE(is_orthogonal(I));
  EXPECT_TRUE(is_proper_rotation(P));
  EXPECT_FALSE(is_proper_rotation(I));
  EXPECT_TRUE(is_improper_rotation(I));
  EXPECT_FALSE(is_improper_rotation(P));
}

TEST(TensorAlgebraFold, DetUnannotatedDoesNotFireFold) {
  // Negative case: det of an un-annotated tensor must build a tensor_det
  // node — fold gated correctly.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto d = det(A);
  EXPECT_TRUE(is_same<tensor_det>(d))
      << "det(unannotated) should build tensor_det as before";
}

TEST(TensorAlgebraFold, InvSkewOrthogonalOddDimThrowsContradiction) {
  // User asserts BOTH skew and orthogonal on an odd-dim tensor —
  // logical contradiction (skew odd-dim ⇒ det = 0 by the (-1)^n det
  // theorem; orthogonal ⇒ det = ±1). The skew-singularity guard
  // (rank-2, odd-dim, contains_skew_factor) is ordered BEFORE the
  // orthogonal fold so the contradiction is rejected loudly rather
  // than silently folded to trans(R).
  //
  // The 2D case is legitimate (2D rotation by π/2 IS both skew and
  // orthogonal: R=[[0,-1],[1,0]], R^T=-R, R^T R = I). That case is
  // covered by InvSkewOrthogonal2DStillFolds below.
  auto R3 = make_expression<tensor>("R3", std::size_t{3}, std::size_t{2});
  R3.assumption(Skew{});
  R3.assumption(orthogonal{});
  try {
    [[maybe_unused]] auto r = inv(R3);
    FAIL() << "Expected throw for skew+orthogonal at odd dim "
              "(logical contradiction)";
  } catch (invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("skew"), std::string::npos)
        << "error message should mention skew singularity";
  }
}

TEST(TensorAlgebraFold, InvSkewOrthogonal2DStillFolds) {
  // Even-dim skew-and-orthogonal IS mathematically valid (e.g. 2D
  // rotation by π/2 satisfies both). Skew guard doesn't fire (even
  // dim) so the orthogonal fold runs: inv(R) → trans(R) = -R.
  auto R2 = make_expression<tensor>("R2", std::size_t{2}, std::size_t{2});
  R2.assumption(Skew{});
  R2.assumption(orthogonal{});
  auto r = inv(R2);
  // Even-dim skew + orthogonal is legit; fold to trans which for
  // skew returns -R (trans()'s skew short-circuit). So inv = -R.
  EXPECT_TRUE(is_same<tensor_negative>(r))
      << "2D skew-orthogonal inv folds to -R via trans short-circuit";
  // (-R) is itself orthogonal: (-R)^T (-R) = R^T R = I. trans()'s skew
  // branch inserts the orthogonal annotation onto the negated result;
  // lock that in so a refactor of the short-circuit doesn't drop it.
  EXPECT_TRUE(is_orthogonal(r))
      << "negated result should still carry the orthogonal annotation";
}

TEST(TensorAlgebraFold, InvScalarMulOrthogonalRecursesCorrectly) {
  // inv(α·R) → inv(R)/α = trans(R)/α. Locks in the inv() factory
  // ordering: the orthogonal-fold check (gated on rank-2) sits BEFORE
  // the scalar_mul fold but must NOT fire on α·R, because
  // tensor_scalar_mul does NOT propagate the orthogonal algebra
  // annotation (verified in operators/scalar/tensor_scalar_mul.h —
  // only `space` is forwarded). If a future change to scalar_mul
  // wrongly propagated orthogonal, the fold would silently collapse
  // α·R → trans(R) instead of preserving the 1/α factor.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto alpha = std::get<0>(make_scalar_variable("alpha"));
  auto r = inv(alpha * R);
  // POSITIVE structural check (not negative). In the bug case where
  // is_orthogonal(α·R) wrongly returned true, the orthogonal fold
  // would build permute_indices_wrapper(α·R, {2,1}) — that's
  // neither identity_tensor nor tensor_inv, so absence-only
  // assertions would silently miss the bug. Assert presence of the
  // 1/α scalar factor: a tensor_scalar_mul wrapping trans(R).
  ASSERT_TRUE(is_same<tensor_scalar_mul>(r))
      << "expected (1/α)·trans(R); bare trans/permute means the orth "
         "fold wrongly fired on α·R without preserving the scalar factor";
  // Belt and braces: the inner tensor of the scalar_mul is trans(R),
  // i.e. a permute_indices_wrapper.
  auto const &sm = r.template get<tensor_scalar_mul>();
  EXPECT_TRUE(is_same<permute_indices_wrapper>(sm.expr_rhs()))
      << "inner of the scalar_mul should be trans(R)";
}

TEST(TensorAlgebraFold, DetScalarMulOrthogonalIsNotOne) {
  // det(α·R) = α^d · det(R) = α^d for orthogonal R. The result MUST
  // NOT collapse to 1 — that would be the bug case where the
  // orthogonal fold fired on α·R despite the scalar factor.
  // Companion to InvScalarMulOrthogonalRecursesCorrectly above.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto alpha = std::get<0>(make_scalar_variable("alpha"));
  auto d = det(alpha * R);
  EXPECT_FALSE(is_same<tensor_to_scalar_one>(d))
      << "det(α·R) is α^d, not 1 — orthogonal fold must not fire on α·R";
}

TEST(TensorAlgebraFold, InvOrthogonalEvaluatesCorrectly) {
  // End-to-end: inv(R) folded to trans(R) must evaluate to the actual
  // matrix inverse for a numerically-orthogonal rotation. Build a 3D
  // rotation about z by π/6 and verify inv(R) equals R^T componentwise.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  const double c = std::cos(std::numbers::pi / 6.0);
  const double s = std::sin(std::numbers::pi / 6.0);
  auto R_data = std::make_shared<tensor_data<double, 3, 2>>();
  auto *raw = R_data->raw_data();
  raw[0] = c;
  raw[1] = -s;
  raw[2] = 0;
  raw[3] = s;
  raw[4] = c;
  raw[5] = 0;
  raw[6] = 0;
  raw[7] = 0;
  raw[8] = 1;
  tensor_evaluator<double> ev;
  ev.set(R, std::static_pointer_cast<tensor_data_base<double>>(R_data));
  auto inv_R_data = ev.apply(inv(R));
  ASSERT_NE(inv_R_data, nullptr);
  // For a rotation, transpose IS the inverse: R^T(0,1) = R(1,0) = s.
  auto const &inv_R =
      static_cast<tensor_data<double, 3, 2> const &>(*inv_R_data).data();
  EXPECT_NEAR(inv_R(0, 1), s, 1e-12);
  EXPECT_NEAR(inv_R(1, 0), -s, 1e-12);
  EXPECT_NEAR(inv_R(2, 2), 1.0, 1e-12);
}

// ─── T2S constant default annotations (#261, H1 from α-2 review) ────

TEST(TensorAlgebraConstants, TensorToScalarOneCarriesPositiveTags) {
  // The constant 1 IS mathematically positive, nonnegative, nonzero,
  // real, integer, rational. Annotated in the ctor so downstream
  // queries see it without a separate fold needing to insert them.
  // This closes the H1 inconsistency: det(orthogonal R) returns
  // tensor_to_scalar_one which now carries positive directly, matching
  // det(PD C)'s tensor_det with positive — semantically equivalent
  // results.
  auto one = make_expression<tensor_to_scalar_one>();
  auto const &a = one.data()->assumptions();
  EXPECT_TRUE(a.contains(positive{}));
  EXPECT_TRUE(a.contains(nonnegative{}));
  EXPECT_TRUE(a.contains(nonzero{}));
  EXPECT_TRUE(a.contains(real_tag{}));
  EXPECT_TRUE(a.contains(integer{}));
  EXPECT_TRUE(a.contains(rational{}));
}

TEST(TensorAlgebraConstants, TensorToScalarZeroCarriesNonnegativeNonpositive) {
  // The constant 0 is nonnegative AND nonpositive (both inequalities
  // are non-strict). NOT positive, NOT negative, NOT nonzero. Real,
  // integer, rational by trivial inclusion.
  auto zero = make_expression<tensor_to_scalar_zero>();
  auto const &a = zero.data()->assumptions();
  EXPECT_TRUE(a.contains(nonnegative{}));
  EXPECT_TRUE(a.contains(nonpositive{}));
  EXPECT_TRUE(a.contains(real_tag{}));
  EXPECT_TRUE(a.contains(integer{}));
  EXPECT_TRUE(a.contains(rational{}));
  // Negative cases:
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(negative{}));
  EXPECT_FALSE(a.contains(nonzero{}));
}

// ─── #246 α-2d: det(PD) > 0 scalar-assumption propagation ──────────

TEST(TensorAlgebraDetPropagation, DetPdIsPositive) {
  // det of a PD tensor is strictly positive — product of positive
  // eigenvalues. The propagation lives in det()'s generic return
  // path; folds for identity/zero/orthogonal/etc. don't go through
  // this annotation (those produce constants that are trivially
  // positive or zero by construction).
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  auto d = det(C);
  // Direct manager access — scalar_assume.h's is_positive is typed
  // for scalar_expression, not t2s; both inherit assumptions() from
  // the expression base class.
  auto const &a = d.data()->assumptions();
  EXPECT_TRUE(a.contains(positive{}));
  // Joint insertions per scalar_assume convention:
  EXPECT_TRUE(a.contains(nonnegative{}));
  EXPECT_TRUE(a.contains(nonzero{}));
  EXPECT_TRUE(a.contains(real_tag{}));
}

TEST(TensorAlgebraDetPropagation, DetPsdIsNonnegativeNotPositive) {
  // det of PSD is ≥ 0 — could be zero (singular case). Propagate
  // nonnegative but NOT positive / nonzero.
  auto H = std::get<0>(make_tensor_variable(std::tuple{"H", 3, 2}));
  H.assumption(positive_semidefinite{});
  auto d = det(H);
  auto const &a = d.data()->assumptions();
  EXPECT_TRUE(a.contains(nonnegative{}));
  EXPECT_TRUE(a.contains(real_tag{}));
  EXPECT_FALSE(a.contains(positive{}))
      << "PSD det may be zero; must not assert strictly positive";
  EXPECT_FALSE(a.contains(nonzero{}))
      << "PSD det may be zero; must not assert nonzero";
}

TEST(TensorAlgebraDetPropagation, DetUnannotatedHasNoPositivity) {
  // Negative case: det of an un-annotated tensor must NOT gain
  // positivity tags. Guards against over-eager propagation.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto d = det(A);
  auto const &a = d.data()->assumptions();
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonnegative{}));
  EXPECT_FALSE(a.contains(nonzero{}));
}

TEST(TensorAlgebraDetPropagation, DetSkewDoesNotFirePropagation) {
  // Skew tensor is not PD/PSD — no propagation. In odd dimensions det of a
  // skew tensor is 0 and folds (#634), so the check uses an even dimension.
  auto W = std::get<0>(make_tensor_variable(std::tuple{"W", 2, 2}));
  W.assumption(Skew{});
  auto d = det(W);
  ASSERT_TRUE(is_same<tensor_det>(d));
  auto const &a = d.data()->assumptions();
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonnegative{}));
  auto W3 = std::get<0>(make_tensor_variable(std::tuple{"W3", 3, 2}));
  W3.assumption(Skew{});
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(det(W3)));
}

TEST(TensorAlgebraDetPropagation, DetPdConstantFoldsBypassThePropagationPath) {
  // Sanity: det(identity) folds to tensor_to_scalar_one (a constant),
  // not a tensor_det node — so the annotation insertion path doesn't
  // run. The result is already known to be 1, so positivity is
  // implicit. Just verify the fold still fires unchanged.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto d = det(I);
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(d));
}

// ─── Recursive-path gap documentation (#246 α-2d) ─────────────────
// The propagation block in det() fires only on the terminal
// tensor_det node. The recursive paths compose results via t2s
// mul/div/pow which do NOT yet propagate `positive` through the
// operation (#260, t2s op propagation through mul/div/pow).
//
// Status of the recursive paths:
//   - det(α·A) — gap open. Outer composition is pow(α,d) * det(A);
//     even though det(A) carries positive via the recursive call,
//     the t2s mul doesn't propagate. Test below pins the current
//     incomplete behavior.
//   - det(inv(C)) — gap CLOSED by PR #264, which projects PD directly
//     onto the composed 1/det(C) result at the is_same<tensor_inv>
//     fold site. The positive lock-in for that case lives in PR #264's
//     composition test suite (TensorAlgebraDetPropagation.
//     DetInvPdIsPositiveViaWrapperProjection) so we don't duplicate
//     here. Once #260 lands generically, the projection at the fold
//     site becomes redundant but remains correct.
//   - det(tensor_mul) — also gap-open via #260; not specifically
//     tested here (covered by composition-test PR's broader matrix).

// ─── #260: t2s operator positivity propagation ──────────────────────
// Each rule from the issue table gets a positive + a negative test.
// Using det(PD) and det(PSD) as the positivity / nonneg sources since
// those are the t2s leaves with stable annotation contracts from α-2d.

TEST(TensorAlgebraOperatorPropagation, MulOfTwoPositivesIsPositive) {
  // pos × pos → pos. det(PD) × det(PD) — both factors carry positive
  // via α-2d, and the t2s mul should compose them.
  auto C1 = std::get<0>(make_tensor_variable(std::tuple{"C1", 3, 2}));
  auto C2 = std::get<0>(make_tensor_variable(std::tuple{"C2", 3, 2}));
  C1.assumption(positive_definite{});
  C2.assumption(positive_definite{});
  auto p = det(C1) * det(C2);
  auto const &a = p.data()->assumptions();
  EXPECT_TRUE(a.contains(positive{}));
  EXPECT_TRUE(a.contains(nonnegative{}));
  EXPECT_TRUE(a.contains(nonzero{}));
  EXPECT_TRUE(a.contains(real_tag{}));
}

TEST(TensorAlgebraOperatorPropagation, MulOfTwoNonnegativesIsNonnegative) {
  // nonneg × nonneg → nonneg. det(PSD) × det(PSD).
  auto H1 = std::get<0>(make_tensor_variable(std::tuple{"H1", 3, 2}));
  auto H2 = std::get<0>(make_tensor_variable(std::tuple{"H2", 3, 2}));
  H1.assumption(positive_semidefinite{});
  H2.assumption(positive_semidefinite{});
  auto p = det(H1) * det(H2);
  auto const &a = p.data()->assumptions();
  EXPECT_TRUE(a.contains(nonnegative{}));
  EXPECT_TRUE(a.contains(real_tag{}));
  // PSD × PSD is nonneg but possibly zero — must NOT conclude
  // positive / nonzero.
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonzero{}));
}

TEST(TensorAlgebraOperatorPropagation, MulOfUnannotatedAndPositiveHasNoSign) {
  // Negative: unknown × positive → unknown. Guards against the rule
  // firing on one-operand annotation.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  C.assumption(positive_definite{});
  auto p = det(C) * det(A);
  auto const &a = p.data()->assumptions();
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonnegative{}));
}

TEST(TensorAlgebraOperatorPropagation, NegOfPositiveIsNegative) {
  // -pos → neg.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  auto n = -det(C);
  auto const &a = n.data()->assumptions();
  EXPECT_TRUE(a.contains(negative{}));
  EXPECT_TRUE(a.contains(nonpositive{}));
  EXPECT_TRUE(a.contains(nonzero{}));
  EXPECT_TRUE(a.contains(real_tag{}));
  EXPECT_FALSE(a.contains(positive{}));
}

TEST(TensorAlgebraOperatorPropagation, NegOfNonnegativeIsNonpositive) {
  // -nonneg → nonpos (may include zero).
  auto H = std::get<0>(make_tensor_variable(std::tuple{"H", 3, 2}));
  H.assumption(positive_semidefinite{});
  auto n = -det(H);
  auto const &a = n.data()->assumptions();
  EXPECT_TRUE(a.contains(nonpositive{}));
  EXPECT_TRUE(a.contains(real_tag{}));
  EXPECT_FALSE(a.contains(negative{}));
  EXPECT_FALSE(a.contains(nonzero{}));
}

TEST(TensorAlgebraOperatorPropagation, NegOfUnannotatedHasNoSign) {
  // Negative: -(unknown) → unknown.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto n = -det(A);
  auto const &a = n.data()->assumptions();
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(negative{}));
  EXPECT_FALSE(a.contains(nonpositive{}));
  EXPECT_FALSE(a.contains(nonnegative{}));
}

TEST(TensorAlgebraOperatorPropagation,
     PowOfPositiveBaseRealExponentIsPositive) {
  // pow(pos, real-exponent) → pos. Use pow(det(PD), 2) — the integer
  // exponent 2 is wrapped as a scalar_constant, which is real_tag by
  // construction of any numeric constant in the codebase.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  auto p = pow(det(C), 2);
  auto const &a = p.data()->assumptions();
  EXPECT_TRUE(a.contains(positive{}));
  EXPECT_TRUE(a.contains(nonzero{}));
  EXPECT_TRUE(a.contains(real_tag{}));
}

TEST(TensorAlgebraOperatorPropagation, PowOfNonnegBaseNonnegExpIsNonneg) {
  // pow(nonneg, nonneg-exp) → nonneg. Use pow(det(PSD), 2).
  auto H = std::get<0>(make_tensor_variable(std::tuple{"H", 3, 2}));
  H.assumption(positive_semidefinite{});
  auto p = pow(det(H), 2);
  auto const &a = p.data()->assumptions();
  EXPECT_TRUE(a.contains(nonnegative{}));
  EXPECT_TRUE(a.contains(real_tag{}));
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonzero{}));
}

TEST(TensorAlgebraOperatorPropagation, PowOfUnannotatedBaseHasNoSign) {
  // Negative: pow(unknown, anything) is unknown.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto p = pow(det(A), 2);
  auto const &a = p.data()->assumptions();
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonnegative{}));
}

TEST(TensorAlgebraOperatorPropagation, DivOfTwoPositivesIsPositive) {
  // div decomposes to lhs * pow(rhs, -1). Both mul and pow propagation
  // need to fire for the composite to land positive.
  auto C1 = std::get<0>(make_tensor_variable(std::tuple{"C1", 3, 2}));
  auto C2 = std::get<0>(make_tensor_variable(std::tuple{"C2", 3, 2}));
  C1.assumption(positive_definite{});
  C2.assumption(positive_definite{});
  auto q = det(C1) / det(C2);
  auto const &a = q.data()->assumptions();
  EXPECT_TRUE(a.contains(positive{}));
  EXPECT_TRUE(a.contains(nonzero{}));
  EXPECT_TRUE(a.contains(real_tag{}));
}

TEST(TensorAlgebraOperatorPropagation, DivOfTwoUnknownsHasNoSign) {
  // Negative case for div: two unannotated operands → no propagation.
  // Symmetric counterpart to MulOfUnannotatedAndPositiveHasNoSign,
  // closes the coverage gap for div.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  auto q = det(A) / det(B);
  auto const &a = q.data()->assumptions();
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonnegative{}));
  EXPECT_FALSE(a.contains(negative{}));
}

TEST(TensorAlgebraOperatorPropagation, NegOfDoubleNegativeFoldsToOperand) {
  // -(-x) → x at the construction-time fold in the t2s_negative
  // factory. Tests an INTERACTION between the fold and the
  // propagation helper rather than the helper alone: the fold
  // short-circuits before propagate_neg runs, so the
  // helper never executes — but the user-visible contract
  // (-(-positive) is positive) is what we care about. The
  // operand's tags survive the round-trip because the fold
  // returns x's own holder, so x's assumption manager is the
  // result manager. A future fold change that wraps for hash
  // consistency (or any other reason builds a fresh node) would
  // need the helper to re-derive positivity from the operand;
  // this test catches that regression.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  auto d = det(C);
  EXPECT_TRUE(d.data()->assumptions().contains(positive{}));
  auto neg_neg_d = -(-d);
  auto const &a = neg_neg_d.data()->assumptions();
  EXPECT_TRUE(a.contains(positive{}));
  EXPECT_TRUE(a.contains(nonzero{}));
  EXPECT_TRUE(a.contains(real_tag{}));
}

TEST(TensorAlgebraOperatorPropagation,
     PosTagOnlyTimesNonnegTagOnlyExercisesHardening) {
  // Direct-manager construction: insert `positive{}` alone (no joint
  // `nonnegative{}`) into lhs, and `nonnegative{}` alone into rhs.
  // This is the exact brittle shape the at_least_nonneg()
  // hardening was added for — joint-insertion paths (assume_positive_*)
  // can't produce this state, so the public API never reaches it
  // through the normal flow. This test pins the rule's behavior on
  // a manually-malformed-but-individually-coherent manager.
  //
  // Without the hardening, the mul rule would test
  // `lhs.nonnegative && rhs.nonnegative` and skip — lhs.nonnegative
  // is false here (only positive was inserted). The hardening's
  // `at_least_nonneg()` reads "positive OR nonnegative", so the
  // rule still fires correctly.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  auto H = std::get<0>(make_tensor_variable(std::tuple{"H", 3, 2}));
  auto d1 = det(C);
  auto d2 = det(H);
  // Defeat any α-2d propagation by clearing, then insert single tags.
  d1.data()->assumptions().clear();
  d1.data()->assumptions().insert(positive{}); // no joint nonneg
  d2.data()->assumptions().clear();
  d2.data()->assumptions().insert(nonnegative{}); // no joint anything
  auto p = d1 * d2;
  auto const &a = p.data()->assumptions();
  EXPECT_TRUE(a.contains(nonnegative{}))
      << "Hardening should fire: at_least_nonneg covers the "
         "pos-only × nonneg-only case";
  EXPECT_TRUE(a.contains(real_tag{}));
  // Can't conclude positive (rhs is only nonneg, may be zero) nor
  // nonzero.
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonzero{}));
}

TEST(TensorAlgebraOperatorPropagation, PosTimesMixedNonnegIsNonneg) {
  // Robustness: pos × nonneg → nonneg. The lock-in covers the joint-
  // insertion convention (positive ⇒ nonneg in the manager) but the
  // implementation also handles the brittle path where a direct
  // manager caller writes positive{} alone.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  auto H = std::get<0>(make_tensor_variable(std::tuple{"H", 3, 2}));
  C.assumption(positive_definite{});     // det(C) carries positive ⇒ nonneg
  H.assumption(positive_semidefinite{}); // det(H) carries nonneg only
  auto p = det(C) * det(H);
  auto const &a = p.data()->assumptions();
  EXPECT_TRUE(a.contains(nonnegative{}));
  EXPECT_TRUE(a.contains(real_tag{}));
  // PD × PSD can be zero (PSD may be zero) so must NOT conclude
  // positive / nonzero.
  EXPECT_FALSE(a.contains(positive{}));
  EXPECT_FALSE(a.contains(nonzero{}));
}

TEST(TensorAlgebraDetPropagation, DetTransPdGetsPositiveViaSymmetricShortcut) {
  // det(trans(PD C)) — actually DOES get the positive annotation,
  // for a non-obvious reason: PD ⇒ symmetric, and trans()'s symmetric
  // short-circuit returns the operand unchanged (since A^T = A for
  // symmetric A). So trans(C) IS C, and the recursive det(C) fires
  // the propagation normally. The "trans loses PD" gap I worried
  // about doesn't bite here because trans never builds a wrapper in
  // the first place. Lock in this happy-path behavior — a future
  // change to trans()'s symmetric-shortcut (e.g. always wrap for
  // hash consistency) would catch this test.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  auto d = det(trans(C));
  EXPECT_TRUE(d.data()->assumptions().contains(positive{}))
      << "PD ⇒ symmetric, so trans() returns C unchanged and the "
         "recursive det(C) fires the propagation";
}

// ─── #305: scalar operator positivity propagation ────────────────────
// Mirror of TensorAlgebraOperatorPropagation but for scalar mul/pow/neg.
// Uses scalar variables annotated via expression_holder::assumption()
// rather than detn(PD)-style indirection.

TEST(ScalarAlgebraOperatorPropagation, MulOfTwoPositivesIsPositive) {
  auto a = std::get<0>(make_scalar_variable("a"));
  auto b = std::get<0>(make_scalar_variable("b"));
  a.assumption(positive{});
  b.assumption(positive{});
  auto p = a * b;
  // #310 — positivity is inferred lazily; query via is_* (not raw tags).
  EXPECT_TRUE(is_positive(p));
  EXPECT_TRUE(is_nonzero(p));
  EXPECT_TRUE(is_real(p));
}

TEST(ScalarAlgebraOperatorPropagation, MulOfPositiveAndUnknownHasNoSign) {
  auto a = std::get<0>(make_scalar_variable("a"));
  auto b = std::get<0>(make_scalar_variable("b"));
  a.assumption(positive{});
  auto p = a * b;
  EXPECT_FALSE(is_positive(p));
  EXPECT_FALSE(is_nonnegative(p));
}

TEST(ScalarAlgebraOperatorPropagation, NegOfPositiveIsNegative) {
  auto a = std::get<0>(make_scalar_variable("a"));
  a.assumption(positive{});
  auto n = -a;
  EXPECT_TRUE(is_negative(n));
  EXPECT_TRUE(is_nonpositive(n));
  EXPECT_TRUE(is_nonzero(n));
  EXPECT_TRUE(is_real(n));
}

TEST(ScalarAlgebraOperatorPropagation, PowOfPositiveBaseRealExpIsPositive) {
  auto a = std::get<0>(make_scalar_variable("a"));
  a.assumption(positive{});
  auto p = pow(a, 3);
  EXPECT_TRUE(is_positive(p));
  EXPECT_TRUE(is_nonzero(p));
  EXPECT_TRUE(is_real(p));
}

TEST(ScalarAlgebraOperatorPropagation, DivOfTwoPositivesIsPositive) {
  // scalar div decomposes to lhs * pow(rhs, -1).
  auto a = std::get<0>(make_scalar_variable("a"));
  auto b = std::get<0>(make_scalar_variable("b"));
  a.assumption(positive{});
  b.assumption(positive{});
  auto q = a / b;
  EXPECT_TRUE(is_positive(q));
  EXPECT_TRUE(is_nonzero(q));
  EXPECT_TRUE(is_real(q));
}

TEST(ScalarAlgebraOperatorPropagation,
     DetPositiveScalarMulPdIsPositiveCrossDomainLockIn) {
  // The flagship cross-domain lock-in from #260's review and #305's
  // body. det(α·C) decomposes structurally in the det() factory to
  // pow(α, d) · det(C). For positive α and PD C:
  //   - scalar pow(α, 3) → positive (via #305's scalar pow rule)
  //   - det(C) → positive (via α-2d's terminal det propagation)
  //   - t2s mul of (scalar_wrapper(scalar_pow), tensor_det) →
  //     positive (via #260's t2s mul rule, which reads through the
  //     scalar_wrapper to the inner scalar's positivity)
  // All three pieces need to work for the dcontract identity to
  // hold via assumption alone.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  auto alpha = std::get<0>(make_scalar_variable("alpha"));
  C.assumption(positive_definite{});
  alpha.assumption(positive{});
  auto d = det(alpha * C);
  auto const &x = d.data()->assumptions();
  EXPECT_TRUE(x.contains(positive{}));
  EXPECT_TRUE(x.contains(nonnegative{}));
  EXPECT_TRUE(x.contains(nonzero{}));
  EXPECT_TRUE(x.contains(real_tag{}));
}

TEST(ScalarAlgebraOperatorPropagation, DetUnknownScalarMulPdHasNoSign) {
  // Negative-case sibling: un-annotated α means det(α·C) has
  // unknown sign even if C is PD. The rules must NOT fire.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  auto alpha = std::get<0>(make_scalar_variable("alpha"));
  C.assumption(positive_definite{});
  auto d = det(alpha * C);
  EXPECT_FALSE(d.data()->assumptions().contains(positive{}));
  EXPECT_FALSE(d.data()->assumptions().contains(nonnegative{}));
}

// ─── #246 α-2c: trans(orthogonal) · orthogonal → I ──────────────────

TEST(TensorAlgebraMulFold, TransOrthogonalTimesOrthogonalIsIdentity) {
  // R^T · R = I for orthogonal R (the defining relation). Fires the
  // construction-time fold so the AST collapses to identity_tensor
  // without needing evaluator support.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto result = trans(R) * R;
  EXPECT_TRUE(is_same<identity_tensor>(result))
      << "trans(orthogonal R) * R should fold to identity_tensor";
  EXPECT_EQ(result.get().rank(), 2u);
  EXPECT_EQ(result.get().dim(), 3u);
}

TEST(TensorAlgebraMulFold, OrthogonalTimesTransOrthogonalIsIdentity) {
  // R · R^T = I — the other ordering. Symmetric to the above.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto result = R * trans(R);
  EXPECT_TRUE(is_same<identity_tensor>(result))
      << "R * trans(orthogonal R) should fold to identity_tensor";
}

TEST(TensorAlgebraMulFold, UnannotatedTransTimesItselfDoesNotFold) {
  // Negative case: trans(A) * A does NOT fold to identity when A
  // lacks the orthogonal annotation. The generic mul simplifier
  // handles it.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto result = trans(A) * A;
  EXPECT_FALSE(is_same<identity_tensor>(result))
      << "trans(unannotated) * unannotated must NOT fold to identity";
}

TEST(TensorAlgebraMulFold, OrthogonalTimesUnrelatedOrthogonalDoesNotFold) {
  // R · S where both are orthogonal but unrelated does NOT fold to I
  // (it equals some other orthogonal tensor, not the identity).
  // The detection requires one operand to be the transpose of the
  // other — same-symbol check, not just orthogonality on both.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  auto S = std::get<0>(make_tensor_variable(std::tuple{"S", 3, 2}));
  R.assumption(orthogonal{});
  S.assumption(orthogonal{});
  auto result = R * S;
  EXPECT_FALSE(is_same<identity_tensor>(result))
      << "two unrelated orthogonals must not collapse to identity";
}

TEST(TensorAlgebraMulFold, OrthogonalSelfMultiplyDoesNotFold) {
  // R · R for orthogonal R is NOT identity (unless R = ±I, which the
  // annotation doesn't promise). The detection requires the transpose
  // pattern. Negative case to ensure no over-eager match.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto result = R * R;
  EXPECT_FALSE(is_same<identity_tensor>(result))
      << "R * R must not fold (would only equal I if R = ±I)";
}

TEST(TensorAlgebraMulFold, TransOrthogonalTimesTransOrthogonalDoesNotFold) {
  // R^T · R^T = (R · R)^T which is NOT identity unless R = ±I (and
  // the annotation doesn't promise that). The detection requires the
  // inner of one trans to match the OTHER operand — here both
  // operands are trans(R), so neither's inner (= R) matches the other
  // (= trans(R)). Locks in the symmetric negative case.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto result = trans(R) * trans(R);
  EXPECT_FALSE(is_same<identity_tensor>(result))
      << "trans(R) * trans(R) must not fold to identity";
}

TEST(TensorAlgebraMulFold, TransUnannotatedTimesOrthogonalDoesNotFold) {
  // trans(B) * R where B ≠ R: the inner of the transpose (B) doesn't
  // match the other operand (R), so is_trans_of(lhs=trans(B), rhs=R)
  // returns false. The fold requires both: (i) one operand IS the
  // transpose of the other, AND (ii) the non-transposed operand is
  // orthogonal. The orthogonal annotation on R alone isn't enough
  // because requirement (i) fails. Lock-in against widening the gate
  // to "either side orthogonal, either side a transpose of anything".
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  auto result = trans(B) * R;
  EXPECT_FALSE(is_same<identity_tensor>(result))
      << "trans(B) * R with B ≠ R must not fold";
}

TEST(TensorAlgebraMulFold, IdentityResultMatchesNumerically) {
  // End-to-end: build a 3D rotation about z by π/3, annotate
  // orthogonal, compute trans(R) * R via the fold, verify the
  // numerical result equals the rank-2 identity.
  auto R = std::get<0>(make_tensor_variable(std::tuple{"R", 3, 2}));
  R.assumption(orthogonal{});
  const double c = std::cos(std::numbers::pi / 3.0);
  const double s = std::sin(std::numbers::pi / 3.0);
  auto R_data = std::make_shared<tensor_data<double, 3, 2>>();
  auto *raw = R_data->raw_data();
  raw[0] = c;
  raw[1] = -s;
  raw[2] = 0;
  raw[3] = s;
  raw[4] = c;
  raw[5] = 0;
  raw[6] = 0;
  raw[7] = 0;
  raw[8] = 1;
  tensor_evaluator<double> ev;
  ev.set(R, std::static_pointer_cast<tensor_data_base<double>>(R_data));
  // The fold collapses trans(R)*R to identity_tensor — eval bypasses
  // any actual matrix multiplication.
  auto folded = trans(R) * R;
  ASSERT_TRUE(is_same<identity_tensor>(folded));
  auto result_data = ev.apply(folded);
  ASSERT_NE(result_data, nullptr);
  auto const &result =
      static_cast<tensor_data<double, 3, 2> const &>(*result_data).data();
  EXPECT_NEAR(result(0, 0), 1.0, 1e-12);
  EXPECT_NEAR(result(1, 1), 1.0, 1e-12);
  EXPECT_NEAR(result(2, 2), 1.0, 1e-12);
  EXPECT_NEAR(result(0, 1), 0.0, 1e-12);
  EXPECT_NEAR(result(1, 0), 0.0, 1e-12);
}
// ─── #246 α-2b: PD/PSD propagation through tensor_inv ──────────────

TEST(TensorAlgebraPropagation, InvPdIsAlsoPd) {
  // inv(PD) is PD by definition — positive eigenvalues stay positive
  // under inversion. The propagation lives in tensor_inv's constructor
  // so all paths that produce a tensor_inv (including direct calls,
  // not via the factory fold for orthogonal) see it.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  auto invC = inv(C);
  // The factory doesn't fold inv(PD) (only inv(orthogonal) folds);
  // so invC is a tensor_inv. Sanity-check that path.
  ASSERT_TRUE(is_same<tensor_inv>(invC));
  EXPECT_TRUE(is_positive_definite(invC));
  // PD => PSD (joint insertion); also implies symmetric.
  EXPECT_TRUE(is_positive_semidefinite(invC));
  EXPECT_TRUE(is_symmetric(invC));
}

TEST(TensorAlgebraPropagation, InvPsdStaysPsd) {
  // inv(PSD) propagates PSD. (A non-singular PSD is actually PD, but
  // we don't know that symbolically — stay conservative; eval throws
  // if actually singular.) PSD does NOT imply PD.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_semidefinite{});
  auto invC = inv(C);
  ASSERT_TRUE(is_same<tensor_inv>(invC));
  EXPECT_TRUE(is_positive_semidefinite(invC));
  EXPECT_FALSE(is_positive_definite(invC))
      << "PSD should not strengthen to PD through propagation";
  EXPECT_TRUE(is_symmetric(invC));
}

TEST(TensorAlgebraPropagation, InvUnannotatedHasNoPdAnnotation) {
  // Negative case: an un-annotated rank-2 tensor's inv must NOT
  // gain PD/PSD on its own. Guards against over-eager propagation.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto invA = inv(A);
  ASSERT_TRUE(is_same<tensor_inv>(invA));
  EXPECT_FALSE(is_positive_definite(invA));
  EXPECT_FALSE(is_positive_semidefinite(invA));
}

TEST(TensorAlgebraPropagation, InvPdWithoutSpaceStillSymmetric) {
  // Raw PD insertion exercises the algebra-driven implication without
  // adding a space tag on the symbol. Inversion derives Sym on the result.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.data()->tensor_algebra_assumptions().insert(positive_definite{});
  ASSERT_FALSE(C.get().space().has_value());
  // Despite absent space on input, the inv() result has the space
  // re-derived from the PD propagation.
  auto invC = inv(C);
  EXPECT_TRUE(is_positive_definite(invC));
  EXPECT_TRUE(invC.get().space().has_value())
      << "PD propagation should re-derive the symmetric space tag";
  EXPECT_TRUE(is_symmetric(invC));
}

TEST(TensorAlgebraPropagation, InvPdRank4MinorMajorPropagates) {
  // Rank-4 PD (e.g., a positive-definite elasticity tangent). The
  // factory rank-gate accepts rank-4 with Minor/MinorMajor annotation,
  // and the tensor_inv ctor's algebra-propagation path fires regardless
  // of rank.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 4}));
  C.assumption(MinorMajor{});
  C.assumption(positive_definite{});
  auto invC = inv(C);
  ASSERT_TRUE(is_same<tensor_inv>(invC));
  EXPECT_TRUE(is_positive_definite(invC));
  EXPECT_TRUE(is_positive_semidefinite(invC));
  // The minor-major space tag is preserved by the rank-4 branch of
  // tensor_inv's space-propagation, independently of the algebra
  // propagation.
  EXPECT_TRUE(is_minor_major(invC));
}

TEST(TensorAlgebraPropagation, AssumePdAfterSkewIsRefusedAtCallSite) {
  // Pre-condition for the ctor-defense test below: the assumption() call site
  // refuses the contradiction outright, so the typical path never reaches
  // tensor_inv's ctor with that state. Only a direct-manager caller can
  // build it — which is what the next test exercises.
  auto W = std::get<0>(make_tensor_variable(std::tuple{"W", 3, 2}));
  W.assumption(Skew{});
  EXPECT_THROW(W.assumption(positive_definite{}), invalid_assumption_error);
  EXPECT_TRUE(is_skew(W));
  EXPECT_FALSE(is_positive_definite(W));
  // W stays skew, so inv() reaches its own singularity guard rather than
  // the PD propagation the overwriting behaviour used to expose.
  EXPECT_THROW({ [[maybe_unused]] auto r = inv(W); }, tenscas_error);
}

TEST(TensorAlgebraPropagation, InvCtorDefendsAgainstSkewSpaceWithPdAlgebra) {
  // Exercise tensor_inv's ctor ordering on the pathological state that
  // the assumption() call sites prevent but a direct-manager caller can
  // construct: Skew on the space field AND positive_definite in the
  // algebra manager. The ctor's space block propagates Skew to the
  // result first; then the algebra block calls
  // set_symmetric_unless_more_specific which overwrites Skew with Sym
  // (Skew is not a recognised sym subspace). Lock that ordering in so
  // a refactor doesn't reverse it and produce an inv that claims to
  // be both PD and Skew.
  //
  // Dim 2 (even): the inv() factory's odd-dim skew-singularity guard
  // doesn't fire, so we actually reach the tensor_inv ctor.
  auto W = std::get<0>(make_tensor_variable(std::tuple{"W", 2, 2}));
  W.assumption(Skew{});
  // Bypass assumption(positive_definite{}) (which would overwrite the Skew
  // space). Insert PD/PSD directly into the algebra manager, leaving
  // the Skew space intact. This is the state the ctor must handle.
  W.data()->tensor_algebra_assumptions().insert(positive_definite{});
  W.data()->tensor_algebra_assumptions().insert(positive_semidefinite{});
  ASSERT_TRUE(is_skew(W));
  ASSERT_TRUE(is_positive_definite(W));
  auto invW = inv(W);
  EXPECT_TRUE(is_positive_definite(invW));
  EXPECT_TRUE(is_symmetric(invW))
      << "ctor's algebra block must overwrite the propagated Skew with Sym";
  EXPECT_FALSE(is_skew(invW));
}

TEST(TensorAlgebraPropagation, InvPdComposesWithVolumetric) {
  // assumption(VolumetricTag) sets {Sym, Vol}; assumption(positive_definite{})
  // preserves the Vol subspace via the more-specific rule from #245.
  // inv(C) propagates both: PD remains, and the more-specific Vol
  // space ALSO remains (because detail::set_symmetric_unless_more_specific
  // only widens to {Sym, AnyTrace} if no Sym subspace was set).
  auto P = std::get<0>(make_tensor_variable(std::tuple{"P", 3, 2}));
  P.assumption(VolumetricTag{});
  P.assumption(positive_definite{});
  ASSERT_TRUE(is_volumetric(P));
  ASSERT_TRUE(is_positive_definite(P));
  auto invP = inv(P);
  EXPECT_TRUE(is_positive_definite(invP));
  // Vol IS preserved by tensor_inv's rank-2 space-propagation
  // (Volumetric perm in {Sym subspaces}; not Dev/Harm so kept).
  EXPECT_TRUE(is_volumetric(invP));
}

TEST(TensorAlgebraPropagation, InvInvPdReducesToCWithPdIntact) {
  // inv() factory's inv(inv(A)) → A short-circuit returns the inner
  // expression unchanged. Since C carried PD/PSD/Sym before, the
  // collapsed result trivially still has them — no separate
  // propagation step needed. Lock in the transitivity: a fold that
  // sheds annotations on collapse would silently weaken downstream
  // reasoning.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  auto invInvC = inv(inv(C));
  EXPECT_EQ(invInvC, C) << "inv(inv(A)) should structurally collapse to A";
  EXPECT_TRUE(is_positive_definite(invInvC));
  EXPECT_TRUE(is_positive_semidefinite(invInvC));
  EXPECT_TRUE(is_symmetric(invInvC));
}

TEST(TensorAlgebraPropagation, AssumePdOnRank4WithNoSpaceLeavesSpaceUnset) {
  // Rank-gate on detail::set_symmetric_unless_more_specific: when the
  // input is rank-4 with no recognised sym subspace, the helper is a
  // no-op (writing a rank-2 Symmetric{} tag to a rank-4 tensor would
  // be a structural mismatch). The PD algebra annotation still goes
  // in. Lock in this defensive behavior: a regression that wrote
  // rank-2 Sym to rank-4 would silently produce malformed nodes.
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 4}));
  C.assumption(positive_definite{});
  EXPECT_TRUE(is_positive_definite(C));
  EXPECT_TRUE(is_positive_semidefinite(C));
  // Space stays unset — the user can opt in via assumption(MinorMajor{})
  // or assumption(Major{}) if they want a sym subspace at rank-4.
  EXPECT_FALSE(C.get().space().has_value())
      << "rank-4 PD with no prior space must NOT get a rank-2 Sym tag";
}

// ─── tensor_zero closed-form short-circuit (SymPy step 2) ────────────
// tensor_zero is the unique expression where Sym and Skew can BOTH be true:
// 0 = 0^T (symmetric) AND 0 = -0^T (skew). Every other expression has a
// single perm classification. This is safe to special-case in the helpers
// because tensor_zero never appears as a subterm — operators and factories
// collapse to a top-level zero, never wrap one as a child. See
// docs/sympy-assumption-redesign.md.

TEST(TensorAlgebraZeroAssumptions, ZeroIsSymmetricAtRank2) {
  auto Z = make_expression<tensor_zero>(std::size_t{3}, std::size_t{2});
  EXPECT_TRUE(is_symmetric(Z));
}

TEST(TensorAlgebraZeroAssumptions, ZeroIsSkewAtRank2) {
  auto Z = make_expression<tensor_zero>(std::size_t{3}, std::size_t{2});
  EXPECT_TRUE(is_skew(Z));
}

TEST(TensorAlgebraZeroAssumptions, ZeroIsBothSymmetricAndSkew) {
  // The simultaneity is the load-bearing fact for the SymPy redesign:
  // closed-form constants can satisfy multiple structural predicates
  // that would otherwise be mutually exclusive on the tensor_space variant.
  auto Z = make_expression<tensor_zero>(std::size_t{3}, std::size_t{2});
  EXPECT_TRUE(is_symmetric(Z) && is_skew(Z));
}

TEST(TensorAlgebraZeroAssumptions, ZeroIsSymmetricAtRank4) {
  // Rank-independent: 0 at any rank satisfies vacuous symmetry.
  auto Z = make_expression<tensor_zero>(std::size_t{3}, std::size_t{4});
  EXPECT_TRUE(is_symmetric(Z));
  EXPECT_TRUE(is_skew(Z));
}

TEST(TensorAlgebraZeroAssumptions, ZeroIsNotOtherAlgebraicProperties) {
  // Negative lock-ins on every helper that might develop a short-circuit:
  // zero has no space tag, so all the space-based helpers other than the
  // two explicitly short-circuited ones (is_symmetric, is_skew) must
  // return false. Zero is NOT orthogonal (0·0 ≠ I), NOT PD (0 is not
  // strictly positive), and we deliberately do NOT claim PSD here either
  // (PSD on zero is mathematically true but is_positive_semidefinite
  // queries the algebra-manager set, which doesn't include zero). If a
  // future helper develops its own short-circuit, this test will surface
  // the new behavior.
  auto Z = make_expression<tensor_zero>(std::size_t{3}, std::size_t{2});
  EXPECT_FALSE(is_volumetric(Z));
  EXPECT_FALSE(is_deviatoric(Z));
  EXPECT_FALSE(is_minor(Z));
  EXPECT_FALSE(is_minor_major(Z));
  EXPECT_FALSE(is_orthogonal(Z));
  EXPECT_FALSE(is_positive_definite(Z));
  EXPECT_FALSE(is_positive_semidefinite(Z));
}

// ─── identity_tensor closed-form pre-annotation (SymPy step 2) ────────
// Same pattern as tensor_to_scalar_zero/one: the constructor writes the
// structural classification into m_tensor_space. is_symmetric(I) etc. now
// answer true automatically. No visitor walk needed at this step.

TEST(TensorAlgebraIdentityAssumptions, Rank2IsSymmetric) {
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_TRUE(is_symmetric(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank2IsNotSkew) {
  // I ≠ -I, so the identity is symmetric but NOT skew. Negative lock-in.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_FALSE(is_skew(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank4IdentityIsMajorOnly) {
  // I_{ijkl} = δ_ik · δ_jl has MAJOR symmetry only (#351): swapping i↔j
  // gives δ_jk·δ_il ≠ δ_ik·δ_jl. The MinorMajor tag routed inv() through
  // the symmetric Voigt path and evaluated inv(-I4) wrongly.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{4});
  EXPECT_TRUE(is_major(I));
  EXPECT_FALSE(is_minor_major(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank4MinorIdentityIsSymmetric) {
  // C1 lock-in: is_symmetric must also return true for the rank-4 minor
  // identity. Pre-fix the answer was false because classify_space mapped
  // MinorMajor → Other; the explicit MinorMajor branch in is_symmetric
  // fixes this. The rank-4 minor identity is the canonical fully-
  // symmetric rank-4 tensor.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{4});
  EXPECT_TRUE(is_symmetric(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank6IsUnclassified_OpenDecision) {
  // Doc open decision #3: higher-rank identity is left unset because the
  // variant has no general "all-pairs-minor" alternative. Lock in the
  // CURRENT behavior so a future change is explicit. Mathematically,
  // rank-6 minor identity δ_il·δ_jm·δ_kn does have full symmetry; if
  // 1.1 adds a rank-6 classification, this test should flip.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{6});
  EXPECT_FALSE(is_symmetric(I))
      << "rank-6 identity unclassified — see open decision in scoping doc";
  EXPECT_FALSE(is_minor_major(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank2NegativeAlgebraicProperties) {
  // Negative-test matrix for rank-2 identity. I is symmetric, NOT skew,
  // NOT volumetric (vol(I) = (1/d)·tr(I)·I = I, so I has nonzero
  // volumetric part but is not ITSELF in the volumetric subspace as a
  // strict subspace classification — the codebase keeps the Symmetric
  // tag, not the VolumetricTag), NOT a rank-4 classification.
  // Orthogonal / PD / PSD now lock in to true at construction (#258),
  // exercised in the positive tests below.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_FALSE(is_volumetric(I));
  EXPECT_FALSE(is_deviatoric(I));
  EXPECT_FALSE(is_minor(I));
  EXPECT_FALSE(is_major(I));
  EXPECT_FALSE(is_minor_major(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank2IsOrthogonal) {
  // #258: identity_tensor self-classifies as orthogonal at rank 2.
  // Mathematical justification: I^T · I = I (the trivial rotation).
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_TRUE(is_orthogonal(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank2IsPositiveDefinite) {
  // #258: rank-2 identity self-classifies as positive-definite.
  // Justification: x_i δ_ij x_j = ||x||² > 0 for any nonzero x.
  // PD implies PSD by definition; mirror assumption(positive_definite)'s
  // double insert.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_TRUE(is_positive_definite(I));
  EXPECT_TRUE(is_positive_semidefinite(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank4IsPositiveDefinite) {
  // #258: rank-4 minor identity δ_ik·δ_jl is positive-definite at the
  // standard rank-4 quadratic form C_ijkl x_ij x_kl = x_kl x_kl = ||x||²
  // for any nonzero rank-2 x.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{4});
  EXPECT_TRUE(is_positive_definite(I));
  EXPECT_TRUE(is_positive_semidefinite(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank4IsNotOrthogonal) {
  // Negative lock-in: orthogonality is a rank-2 concept (R^T·R = I).
  // The rank-4 minor identity is NOT annotated orthogonal — the rank-4
  // generalization isn't well-defined here. If a future rank-4 algebra
  // convention adds it, flip this test.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{4});
  EXPECT_FALSE(is_orthogonal(I));
}

TEST(TensorAlgebraIdentityAssumptions, Rank6IsNotAlgebraicallyClassified) {
  // Parallel to Rank6IsUnclassified_OpenDecision: higher ranks get
  // no algebra annotations either. Lock-in for the deliberate omission.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{6});
  EXPECT_FALSE(is_orthogonal(I));
  EXPECT_FALSE(is_positive_definite(I));
  EXPECT_FALSE(is_positive_semidefinite(I));
}

TEST(TensorAlgebraIdentityAssumptions, MovePreservesAnnotationRank2) {
  // Defaulted move ctor routes through tensor_expression's 1-arg move
  // (preserves m_tensor_space AND m_tensor_algebra_assumptions). The
  // previous explicit-ctor + re-apply pattern was a footgun; this test
  // guards against a regression that reintroduces the 3-arg base ctor
  // path. Pass-1 review on #258: extended to assert the algebra-set
  // also survives, so the field isn't accidentally preserved by side
  // effect of m_tensor_space preservation alone.
  identity_tensor src{std::size_t{3}, std::size_t{2}};
  identity_tensor moved{std::move(src)};
  ASSERT_TRUE(moved.space().has_value());
  EXPECT_TRUE(std::holds_alternative<Symmetric>(moved.space()->perm));
  EXPECT_TRUE(moved.tensor_algebra_assumptions().contains(orthogonal{}));
  EXPECT_TRUE(moved.tensor_algebra_assumptions().contains(positive_definite{}));
  EXPECT_TRUE(
      moved.tensor_algebra_assumptions().contains(positive_semidefinite{}));
}

TEST(TensorAlgebraIdentityAssumptions, CopyPreservesAnnotationRank2) {
  identity_tensor src{std::size_t{3}, std::size_t{2}};
  identity_tensor copy{src};
  ASSERT_TRUE(copy.space().has_value());
  EXPECT_TRUE(std::holds_alternative<Symmetric>(copy.space()->perm));
  EXPECT_TRUE(copy.tensor_algebra_assumptions().contains(orthogonal{}));
  EXPECT_TRUE(copy.tensor_algebra_assumptions().contains(positive_definite{}));
  EXPECT_TRUE(
      copy.tensor_algebra_assumptions().contains(positive_semidefinite{}));
}

TEST(TensorAlgebraIdentityAssumptions, MovePreservesAnnotationRank4) {
  // Rank-4 move ctor coverage (cpp-pro F7 gap): the rank-4 branch
  // produces Major (#351), distinct from rank-2 Symmetric. Both must
  // survive move construction. Pass-1 review on #258: also assert PD
  // survives (orthogonal is rank-2-only by design).
  identity_tensor src{std::size_t{3}, std::size_t{4}};
  identity_tensor moved{std::move(src)};
  ASSERT_TRUE(moved.space().has_value());
  EXPECT_TRUE(std::holds_alternative<Major>(moved.space()->perm));
  EXPECT_TRUE(moved.tensor_algebra_assumptions().contains(positive_definite{}));
  EXPECT_TRUE(
      moved.tensor_algebra_assumptions().contains(positive_semidefinite{}));
  EXPECT_FALSE(moved.tensor_algebra_assumptions().contains(orthogonal{}));
}

TEST(TensorAlgebraIdentityAssumptions, HashIsIndependentOfSpaceAnnotation) {
  // m_tensor_space is not part of update_hash_value, so two symbols of the
  // same name hash equal whether or not one carries a space.
  tensor without_space{"A", std::size_t{3}, std::size_t{2}};
  tensor with_space{"A", std::size_t{3}, std::size_t{2}};
  with_space.set_space({Skew{}, AnyTraceTag{}});
  EXPECT_EQ(without_space.hash_value(), with_space.hash_value())
      << "m_tensor_space must not contribute to the content-addressed hash";
}

TEST(TensorAlgebraIdentityAssumptions,
     HashIsIndependentOfSpaceAnnotationRank4) {
  // Rank-4 companion of the rank-2 test above.
  tensor without_space{"C", std::size_t{3}, std::size_t{4}};
  tensor with_space{"C", std::size_t{3}, std::size_t{4}};
  with_space.set_space({Skew{}, AnyTraceTag{}});
  EXPECT_EQ(without_space.hash_value(), with_space.hash_value());
}

TEST(TensorAlgebraIdentityAssumptions, CopyPreservesAnnotationRank4) {
  // QA Q6 companion to MovePreservesAnnotationRank4.
  identity_tensor src{std::size_t{3}, std::size_t{4}};
  identity_tensor copy{src};
  ASSERT_TRUE(copy.space().has_value());
  EXPECT_TRUE(std::holds_alternative<Major>(copy.space()->perm));
  EXPECT_TRUE(copy.tensor_algebra_assumptions().contains(positive_definite{}));
  EXPECT_TRUE(
      copy.tensor_algebra_assumptions().contains(positive_semidefinite{}));
  EXPECT_FALSE(copy.tensor_algebra_assumptions().contains(orthogonal{}));
}

TEST(TensorAlgebraIdentityAssumptions, HashIsIndependentOfAlgebraAnnotation) {
  // Pass-1 review on #258: parity with HashIsIndependentOfSpaceAnnotation.
  // m_tensor_algebra_assumptions is NOT part of update_hash_value (only
  // id + dim + rank are hashed), so two identity_tensor instances must
  // hash equal regardless of their algebra-set state. Force a difference
  // by erasing the closed-form orthogonal annotation from one — the
  // erase succeeds because tensor_algebra_assumptions() returns a
  // non-const ref (this is the "erase surface" the reviewer flagged as
  // a residual mutator path; the test exercises it intentionally).
  identity_tensor with_default_annotation{std::size_t{3}, std::size_t{2}};
  identity_tensor with_erased_orthogonal{std::size_t{3}, std::size_t{2}};
  with_erased_orthogonal.tensor_algebra_assumptions().erase(orthogonal{});
  EXPECT_EQ(with_default_annotation.hash_value(),
            with_erased_orthogonal.hash_value())
      << "m_tensor_algebra_assumptions must not contribute to the "
         "content-addressed hash";
}

TEST(TensorAlgebraIdentityAssumptions, SetSpaceCannotChangeSpace) {
  // The identity's space is its classification by rank: a set_space that
  // changes it is rejected at every rank, one that keeps it is accepted.
  auto I2 = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_THROW(I2.data()->set_space({Skew{}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_THROW(I2.data()->set_space({Symmetric{}, DeviatoricTag{}}),
               invalid_assumption_error);
  EXPECT_NO_THROW(I2.data()->set_space({Symmetric{}, AnyTraceTag{}}));
  EXPECT_EQ(*I2.get().space(), (tensor_space{Symmetric{}, AnyTraceTag{}}));

  auto I4 = make_expression<identity_tensor>(std::size_t{3}, std::size_t{4});
  EXPECT_THROW(I4.data()->set_space({MinorMajor{}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_NO_THROW(I4.data()->set_space({Major{}, AnyTraceTag{}}));
  EXPECT_EQ(*I4.get().space(), (tensor_space{Major{}, AnyTraceTag{}}));

  // Rank 6 has no classification, and none can be added.
  auto I6 = make_expression<identity_tensor>(std::size_t{3}, std::size_t{6});
  EXPECT_THROW(I6.data()->set_space({Major{}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_FALSE(I6.get().space().has_value());
}

TEST(TensorAlgebraIdentityAssumptions, ClearSpaceIsNoOp) {
  // C1 lock-in: closed-form constants override clear_space() to a no-op
  // because the structural classification is intrinsic to the type. A
  // caller that clears via a tensor_expression* base pointer must NOT
  // leave the constant unclassified. Without this override the projector
  // would return a UB-deref'd value from space() in release builds.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  ASSERT_TRUE(is_symmetric(I));
  I.data()->clear_space();
  EXPECT_TRUE(is_symmetric(I))
      << "clear_space on closed-form identity must be a no-op";
}

TEST(TensorAlgebraIdentityAssumptions, AssumeSkewThrowsOnConstant) {
  // SymPy step 4 supersedes the previous "user assertion overwrites
  // pre-annotation" contract: identity_tensor is a closed-form constant,
  // not a Symbol, so assumption(Skew) is a category error. Constants are
  // classified by their type, not by user assertion. The contradictory
  // case (I ≠ -I^T) the old test described is now impossible to write.
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  ASSERT_TRUE(is_symmetric(I));
  EXPECT_THROW(I.assumption(Skew{}), invalid_assumption_error);
  EXPECT_TRUE(is_symmetric(I))
      << "throw must not partially mutate state before failing";
}

// ─── tensor_projector closed-form pre-annotation (SymPy step 2) ───────

TEST(TensorAlgebraProjectorAssumptions, PSymIsSymmetric) {
  auto P = P_sym(std::size_t{3});
  EXPECT_TRUE(is_symmetric(P));
}

TEST(TensorAlgebraProjectorAssumptions, PSkewIsSkew) {
  auto P = P_skew(std::size_t{3});
  EXPECT_TRUE(is_skew(P));
}

TEST(TensorAlgebraProjectorAssumptions, PVolIsVolumetric) {
  auto P = P_vol(std::size_t{3});
  EXPECT_TRUE(is_volumetric(P));
  // Vol is a subspace of Sym, so symmetric must also hold.
  EXPECT_TRUE(is_symmetric(P));
}

TEST(TensorAlgebraProjectorAssumptions, PDevIsDeviatoric) {
  auto P = P_devi(std::size_t{3});
  EXPECT_TRUE(is_deviatoric(P));
  EXPECT_TRUE(is_symmetric(P));
}

TEST(TensorAlgebraProjectorAssumptions, PSymIsNotOtherSpaceClassifications) {
  auto P = P_sym(std::size_t{3});
  EXPECT_FALSE(is_skew(P));
  EXPECT_FALSE(is_volumetric(P));
  EXPECT_FALSE(is_deviatoric(P));
  EXPECT_FALSE(is_minor_major(P));
  EXPECT_FALSE(is_orthogonal(P));
  EXPECT_FALSE(is_positive_definite(P));
}

TEST(TensorAlgebraProjectorAssumptions, PVolIsNotSkewOrDeviatoric) {
  auto P = P_vol(std::size_t{3});
  EXPECT_FALSE(is_skew(P));
  EXPECT_FALSE(is_deviatoric(P));
  EXPECT_FALSE(is_minor_major(P));
  EXPECT_FALSE(is_orthogonal(P));
}

TEST(TensorAlgebraProjectorAssumptions, PSkewIsNotOtherSpaceClassifications) {
  // QA Q1: P_skew had only one positive cell pinned (is_skew). Any
  // regression that incorrectly tags P_skew as symmetric (e.g. a wrong
  // classify_space branch) was invisible. Pin every negative cell.
  auto P = P_skew(std::size_t{3});
  EXPECT_FALSE(is_symmetric(P));
  EXPECT_FALSE(is_volumetric(P));
  EXPECT_FALSE(is_deviatoric(P));
  EXPECT_FALSE(is_minor_major(P));
  EXPECT_FALSE(is_orthogonal(P));
  EXPECT_FALSE(is_positive_definite(P));
}

TEST(TensorAlgebraProjectorAssumptions, PDevIsNotOtherSpaceClassifications) {
  // QA Q1: P_dev had 2/10 cells pinned. Companion negative matrix.
  auto P = P_devi(std::size_t{3});
  EXPECT_FALSE(is_skew(P));
  EXPECT_FALSE(is_volumetric(P));
  EXPECT_FALSE(is_minor_major(P));
  EXPECT_FALSE(is_orthogonal(P));
  EXPECT_FALSE(is_positive_definite(P));
}

TEST(TensorAlgebraProjectorAssumptions, AssumeSymmetricOnPSkewThrows) {
  // SymPy step 4: projectors are closed-form constants, not Symbols.
  // Was previously locked in as an overwrite contract; under SymPy that
  // contract is a category error.
  auto P = P_skew(std::size_t{3});
  ASSERT_TRUE(is_skew(P));
  EXPECT_THROW(P.assumption(Symmetric{}), invalid_assumption_error);
  EXPECT_TRUE(is_skew(P)) << "throw must not mutate state";
}

TEST(TensorAlgebraProjectorAssumptions, ClearSpaceIsNoOp) {
  // C1 companion: closed-form constant override applies to projectors too.
  // The release-mode UB was specifically because tensor_projector::space()
  // dereferences m_tensor_space.value() — if clear_space() had emptied
  // the optional, the next space() call would UB-deref.
  auto P = P_vol(std::size_t{3});
  ASSERT_TRUE(is_volumetric(P));
  P.data()->clear_space();
  EXPECT_TRUE(is_volumetric(P)) << "clear_space on projector must be a no-op";
}

TEST(TensorAlgebraProjectorAssumptions, SetSpaceCannotChangeSpace) {
  // == and the cached hash read the projector's space, so a set_space that
  // changes it is rejected; one that keeps it is accepted.
  auto P = P_sym(std::size_t{3});
  auto const hash = P.get().hash_value();
  EXPECT_THROW(P.data()->set_space({Skew{}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_THROW(P.data()->set_space({Symmetric{}, DeviatoricTag{}}),
               invalid_assumption_error);
  EXPECT_NO_THROW(P.data()->set_space({Symmetric{}, AnyTraceTag{}}));
  EXPECT_EQ(*P.get().space(), (tensor_space{Symmetric{}, AnyTraceTag{}}));
  EXPECT_EQ(P, P_sym(std::size_t{3}));
  EXPECT_EQ(P.get().hash_value(), hash);
  EXPECT_NE(P, P_skew(std::size_t{3}));
}

TEST(TensorAlgebraProjectorAssumptions, AssumeSkewOnPVolThrows) {
  // SymPy step 4 supersedes the previous overwrite contract: P_vol is
  // a closed-form constant and rejects user assertion. The contradictory
  // case the old test described (Skew on a Vol projector) is now
  // impossible to express.
  auto P = P_vol(std::size_t{3});
  ASSERT_TRUE(is_volumetric(P));
  EXPECT_THROW(P.assumption(Skew{}), invalid_assumption_error);
  EXPECT_TRUE(is_volumetric(P)) << "throw must not mutate state";
}

// ─── Compound regression guards on pre-annotated identity ────────────
// Compound propagation for identity_tensor already works via the
// existing per-wrapper space-propagation in n_ary_tree (binary add) and
// tensor_scalar_mul. Lock in that the step-2 pre-annotation composes
// correctly with those existing folds — a step-3 visitor migration must
// not silently regress these.

TEST(TensorAlgebraCompoundRegression, IsSymmetricOfIdentityPlusIdentity) {
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto I2 = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  // I + I propagates Sym through binary_op space-propagation. Already
  // works today via the n_ary_tree merge of two Sym tagged children.
  EXPECT_TRUE(is_symmetric(I + I2));
}

TEST(TensorAlgebraCompoundRegression, IsSymmetricOfTransOfIdentity) {
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  // trans(I) collapses to I via trans()'s Sym-space short-circuit — I is
  // now Sym-tagged so the fold fires. Regression guard: a future trans
  // change that misses the Sym check would here return false.
  EXPECT_TRUE(is_symmetric(trans(I)));
}

TEST(TensorAlgebraCompoundRegression, IsSymmetricOfScalarTimesIdentity) {
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto [alpha] = make_scalar_variable("alpha");
  // α·I — tensor_scalar_mul wrapper propagates m_rhs's space onto the
  // result. Already works today; locks in composition with the step-2
  // identity pre-annotation.
  EXPECT_TRUE(is_symmetric(alpha * I));
}

TEST(TensorAlgebraCompoundRegression,
     IsSymmetricOfVolPlusDevEqualsSymProjector) {
  // QA Q9: round-trip through projector algebra. P_vol + P_dev → P_sym
  // mathematically; binary_op's Vol + Dev join (or the projector
  // simplifier folding to P_sym) must surface as is_symmetric == true.
  // The architecturally interesting case: a future regression that loses
  // space-tag propagation on this exact compound would silently break
  // continuum-mechanics projector decompositions.
  auto Pv = P_vol(std::size_t{3});
  auto Pd = P_devi(std::size_t{3});
  EXPECT_TRUE(is_symmetric(Pv + Pd))
      << "P_vol + P_dev should resolve to a symmetric projector";
}

// ─── Step 3a: structural_propagation::preserve_unary lock-ins ─────────
// Two compound wrappers (tensor_negative and tensor_scalar_mul) now share
// a single helper for the pass-through pattern. Tests below exercise the
// helper through each caller separately, catching divergence between the
// two migration sites.

TEST(TensorAlgebraStructuralPropagation, PreserveUnaryCopiesChildSpace) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(Symmetric{});
  // tensor_negative as consumer — its ctor calls preserve_unary(this, child).
  auto neg_A = -A;
  ASSERT_TRUE(neg_A.get().space().has_value());
  EXPECT_TRUE(std::holds_alternative<Symmetric>(neg_A.get().space()->perm));
}

TEST(TensorAlgebraStructuralPropagation, PreserveUnaryNoopWhenChildHasNoSpace) {
  // Negative case: child with no space tag must NOT cause the result to
  // get a wrong default. preserve_unary is no-op when the optional is empty.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto neg_A = -A;
  EXPECT_FALSE(neg_A.get().space().has_value());
}

TEST(TensorAlgebraStructuralPropagation, ScalarMulPreservesRhsSpace) {
  // Different caller (tensor_scalar_mul) — independent behavioral lock-in.
  // Note: this tests OBSERVABLE behavior at the caller site, not that the
  // helper is shared with tensor_negative. A correct re-inline at either
  // call site would still pass; the test catches a regression, not a
  // refactor.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto [alpha] = make_scalar_variable("alpha");
  A.assumption(Skew{});
  auto scaled = alpha * A;
  ASSERT_TRUE(scaled.get().space().has_value());
  EXPECT_TRUE(std::holds_alternative<Skew>(scaled.get().space()->perm));
}

// ─── Step 4: tensor assumption() throws on non-Symbols ─────────────────
// SymPy-style strictness — only Symbols (named tensors) accept user
// assertions. Compounds, constants, and wrappers throw
// invalid_assumption_error. The compounds case is the most important
// (it was the silent-noop footgun); the constant/wrapper cases protect
// against accidental misuse of the API.

TEST(TensorAlgebraStrictAssume, AssumeSymmetricOnCompoundThrows) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  auto sum = A + B;
  EXPECT_THROW(sum.assumption(Symmetric{}), invalid_assumption_error);
}

TEST(TensorAlgebraStrictAssume, AssumeSkewOnCompoundThrows) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto neg = -A;
  EXPECT_THROW(neg.assumption(Skew{}), invalid_assumption_error);
}

TEST(TensorAlgebraStrictAssume, AssumePositiveDefiniteOnCompoundThrows) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  EXPECT_THROW((A + B).assumption(positive_definite{}),
               invalid_assumption_error);
}

TEST(TensorAlgebraStrictAssume, AssumeOrthogonalOnCompoundThrows) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  EXPECT_THROW((A + B).assumption(orthogonal{}), invalid_assumption_error);
}

TEST(TensorAlgebraStrictAssume, AssumeSymmetricOnIdentityConstantThrows) {
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_THROW(I.assumption(Symmetric{}), invalid_assumption_error);
}

TEST(TensorAlgebraStrictAssume, AssumeSymmetricOnZeroConstantThrows) {
  auto Z = make_expression<tensor_zero>(std::size_t{3}, std::size_t{2});
  EXPECT_THROW(Z.assumption(Symmetric{}), invalid_assumption_error);
}

TEST(TensorAlgebraStrictAssume, AssumeMinorMajorOnCompoundThrows) {
  // QA Q1: assumption(MinorMajor{}) is rank-4-specific (every other helper is
  // rank-2). If a future change adds a separate code path for rank-4
  // and forgets the guard, the shared-guard rank-2 tests miss it.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 4}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 4}));
  EXPECT_THROW((A + B).assumption(MinorMajor{}), invalid_assumption_error);
}

TEST(TensorAlgebraStrictAssume, AssumeOnSymbolSucceeds) {
  // Positive case: the same call that throws on a compound succeeds on
  // a Symbol. Guards against an over-aggressive guard that throws on
  // legitimate inputs.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  EXPECT_NO_THROW(A.assumption(Symmetric{}));
  EXPECT_TRUE(is_symmetric(A));
}

// ─── Step 5: expression_holder::assumption() variadic API (tensor) ───

TEST(TensorAlgebraAssumption, SingleStructuralFactSucceeds) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(Symmetric{});
  EXPECT_TRUE(is_symmetric(A));
}

TEST(TensorAlgebraAssumption, SingleAlgebraicFactSucceeds) {
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(positive_definite{});
  EXPECT_TRUE(is_positive_definite(C));
  EXPECT_TRUE(is_positive_semidefinite(C)); // PD implies PSD
  EXPECT_TRUE(is_symmetric(C));             // PD implies Sym
}

TEST(TensorAlgebraAssumption, MultiFactCombinesStructuralAndAlgebraic) {
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  C.assumption(Symmetric{}, positive_definite{});
  EXPECT_TRUE(is_symmetric(C));
  EXPECT_TRUE(is_positive_definite(C));
}

TEST(TensorAlgebraAssumption, ChainableReturnsSelf) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(Symmetric{}).assumption(positive_definite{});
  EXPECT_TRUE(is_symmetric(A));
  EXPECT_TRUE(is_positive_definite(A));
}

TEST(TensorAlgebraAssumption, ZeroFactsIsNoOp) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  EXPECT_NO_THROW(A.assumption());
  EXPECT_FALSE(A.get().space().has_value())
      << "0-fact assumption() must not assert anything";
}

TEST(TensorAlgebraAssumption, OnCompoundThrows) {
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  auto sum = A + B;
  EXPECT_THROW(sum.assumption(Symmetric{}), invalid_assumption_error);
}

TEST(TensorAlgebraAssumption, OnClosedFormConstantThrows) {
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  EXPECT_THROW(I.assumption(Skew{}), invalid_assumption_error);
}

TEST(TensorAlgebraAssumption, OrthogonalDoesNotImplySymmetric) {
  // QA: orthogonal is the only algebraic fact WITHOUT the symmetric
  // cross-mechanism implication (PD/PSD both imply Sym via
  // set_symmetric_unless_more_specific). A future refactor that
  // accidentally routes orthogonal through that helper would silently
  // change semantics. Pin the distinction.
  auto Q = std::get<0>(make_tensor_variable(std::tuple{"Q", 3, 2}));
  Q.assumption(orthogonal{});
  EXPECT_TRUE(is_orthogonal(Q));
  EXPECT_FALSE(is_symmetric(Q))
      << "orthogonal must NOT imply Sym (R^T R = I doesn't make R symmetric)";
  EXPECT_FALSE(is_positive_definite(Q));
}

TEST(TensorAlgebraAssumption, LastWriterWinsLeftToRight) {
  // Pin the documented left-to-right ordering with a pair that refines
  // rather than contradicts: Symmetric then Volumetric leaves Vol, the
  // narrower tag; right-to-left would have left the wider Sym.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(Symmetric{}, VolumetricTag{});
  EXPECT_TRUE(is_volumetric(A));
  EXPECT_TRUE(is_symmetric(A)) << "Vol is a symmetric subspace";

  // Skew with definiteness is a contradiction, not an ordering question:
  // it throws whichever way round it is written, and the first fact of
  // the pack has already been applied when the second one throws.
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  EXPECT_THROW(B.assumption(Skew{}, positive_definite{}),
               invalid_assumption_error);
  EXPECT_TRUE(is_skew(B));
  EXPECT_FALSE(is_positive_definite(B));
}

TEST(TensorAlgebraAssumption, ChainableReturnsSelfByIdentity) {
  // QA: address-of identity check, same as the scalar counterpart.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto &ref = A.assumption(Symmetric{});
  EXPECT_EQ(&ref, &A);
}

// ─── Step 6: tensor side of the cross-domain consistency sweep ──────

TEST(TensorAlgebraStep6, TensorAssumeUniformGuardSampling) {
  // Sample all 10 tensor facts on a compound. Each must
  // throw via require_symbol. Uniformity lock-in against a future
  // helper that forgets the guard.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  auto sum = A + B;
  EXPECT_THROW(sum.assumption(Symmetric{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(Skew{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(VolumetricTag{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(DeviatoricTag{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(Minor{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(Major{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(MinorMajor{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(orthogonal{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(positive_definite{}), invalid_assumption_error);
  EXPECT_THROW(sum.assumption(positive_semidefinite{}),
               invalid_assumption_error);
}

// ─── Step 6: tensor compound propagation through Symbols ─────────────
// Parallel to the scalar PropagateAddBothPositive family — verify that
// space-propagation through n_ary_tree / tensor_scalar_mul / tensor_negative
// works for SYMBOL operands, not just constants (step-2's
// IsSymmetricOfIdentityPlusIdentity et al. covered constants only).

TEST(TensorAlgebraStep6, SymPlusSymIsSymmetric_Symbols) {
  // QA-flagged gap: tensor parallel to PropagateAddBothPositive. Sum of
  // two Sym Symbols inherits Sym via n_ary_tree's binary_op space join.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  A.assumption(Symmetric{});
  B.assumption(Symmetric{});
  EXPECT_TRUE(is_symmetric(A + B));
}

TEST(TensorAlgebraStep6, SkewPlusSkewIsSkew_Symbols) {
  // Mirror for the Skew classification — separate variant alternative,
  // distinct space-join path.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  A.assumption(Skew{});
  B.assumption(Skew{});
  EXPECT_TRUE(is_skew(A + B));
}

TEST(TensorAlgebraStep6, ScalarTimesSymIsSymmetric_Symbol) {
  // tensor_scalar_mul preserves rhs's space (step-3's preserve_unary
  // helper).
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto [alpha] = make_scalar_variable("alpha");
  A.assumption(Symmetric{});
  EXPECT_TRUE(is_symmetric(alpha * A));
}

TEST(TensorAlgebraStep6, NegOfSymIsSymmetric_Symbol) {
  // tensor_negative preserves the child's space (same preserve_unary
  // helper). Sym Symbol → -Sym still Sym.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  A.assumption(Symmetric{});
  EXPECT_TRUE(is_symmetric(-A));
}

TEST(TensorAlgebraStep6, SymPlusUnannotatedIsNotSymmetric) {
  // Negative-case lock-in: the propagation requires BOTH operands to be
  // Sym. Without that the result has no space tag.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", 3, 2}));
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", 3, 2}));
  A.assumption(Symmetric{});
  // B is left unannotated
  EXPECT_FALSE(is_symmetric(A + B))
      << "n_ary_tree space-join requires all children to carry the tag";
}

TEST(TensorAlgebraStep6, ClosedFormConstantQueryConsistency) {
  // All closed-form constants answer is_* queries consistently — either
  // via helper short-circuit (tensor_zero) or ctor pre-annotation
  // (identity_tensor, tensor_projector). Pin a representative answer
  // from each category to lock in the consistency invariant.
  auto Z = make_expression<tensor_zero>(std::size_t{3}, std::size_t{2});
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto P = P_vol(std::size_t{3});

  EXPECT_TRUE(is_symmetric(Z)) << "zero via helper short-circuit";
  EXPECT_TRUE(is_symmetric(I)) << "identity via ctor pre-annotation";
  EXPECT_TRUE(is_symmetric(P)) << "projector via ctor pre-annotation";

  // is_orthogonal: tensor_zero is NOT orthogonal (Z·Z^T = 0 ≠ I); the
  // rank-2 identity IS orthogonal (#258, I·I^T = I); P_vol is a singular
  // projector and not orthogonal in the rank-2 R·R^T = I sense.
  EXPECT_FALSE(is_orthogonal(Z));
  EXPECT_TRUE(is_orthogonal(I));
  EXPECT_FALSE(is_orthogonal(P));
}

// #256 — a positive scalar preserves PD/PSD through tensor_scalar_mul,
// so positive · PD stays PD (both operand orders) and inv(2·mu·C) is PD.
TEST(TensorAlgebraScalarMul, PositiveScalarPreservesPD) {
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  auto [mu] = make_scalar_variable("mu");
  C.assumption(positive_definite{});
  mu.assumption(positive{});
  EXPECT_TRUE(is_positive_definite(mu * C));
  EXPECT_TRUE(is_positive_definite(C * mu));
  EXPECT_TRUE(is_positive_definite(inv(2 * mu * C)));
}

// (-n)*Q is PD for a negative n, so its inverse is PD too.
TEST(TensorAlgebraScalarMul, NegatedNegativeScalarInverseKeepsPD) {
  auto Q = std::get<0>(make_tensor_variable(std::tuple{"Q", 3, 2}));
  auto [n] = make_scalar_variable("n");
  Q.assumption(positive_definite{});
  n.assumption(negative{});
  EXPECT_TRUE(is_positive_definite((-n) * Q));
  EXPECT_TRUE(is_positive_definite(inv((-n) * Q)));
  EXPECT_FALSE(is_positive_semidefinite(inv(n * Q)));
}

// With k odd, -pow(n,k)*Q is PD and so is its inverse.
TEST(TensorAlgebraScalarMul, OddPowerCoefficientInverseKeepsPD) {
  auto Q = std::get<0>(make_tensor_variable(std::tuple{"Q", 3, 2}));
  auto [n, k] = make_scalar_variable("n", "k");
  Q.assumption(positive_definite{});
  n.assumption(negative{});
  k.assumption(odd{});
  EXPECT_TRUE(is_positive_definite(-pow(n, k) * Q));
  EXPECT_TRUE(is_positive_definite(inv(-pow(n, k) * Q)));
}

// The sign of an unassumed n is unknown, so no definiteness follows.
TEST(TensorAlgebraScalarMul, UnknownScalarInverseIsNotPD) {
  auto Q = std::get<0>(make_tensor_variable(std::tuple{"Q", 3, 2}));
  auto [n] = make_scalar_variable("n");
  Q.assumption(positive_definite{});
  EXPECT_FALSE(is_positive_definite(inv((-n) * Q)));
}

TEST(TensorAlgebraScalarMul, PositiveScalarPreservesPSD) {
  auto H = std::get<0>(make_tensor_variable(std::tuple{"H", 3, 2}));
  auto [mu] = make_scalar_variable("mu");
  H.assumption(positive_semidefinite{});
  mu.assumption(positive{});
  EXPECT_TRUE(is_positive_semidefinite(mu * H));
  EXPECT_FALSE(is_positive_definite(mu * H)); // PSD, not PD
}

TEST(TensorAlgebraScalarMul, UnknownSignScalarDropsPD) {
  auto C = std::get<0>(make_tensor_variable(std::tuple{"C", 3, 2}));
  auto [a] = make_scalar_variable("a"); // no sign assumption
  C.assumption(positive_definite{});
  EXPECT_FALSE(is_positive_definite(a * C));
}

// A nonnegative scalar may be zero, so it keeps PSD but not PD.
TEST(TensorAlgebraScalarMul, NonnegativeScalarKeepsPSD) {
  auto [C, X] =
      make_tensor_variable(std::tuple{"C", 3, 2}, std::tuple{"X", 3, 2});
  auto [a, k] = make_scalar_variable("a", "k"); // a has no sign assumption
  C.assumption(positive_definite{});
  k.assumption(nonnegative{});
  auto const gram = trans(X) * X;
  ASSERT_TRUE(is_positive_semidefinite(gram));
  for (auto const &f : {k, pow(a, 2), abs(a)}) {
    EXPECT_TRUE(is_positive_semidefinite(f * gram)) << f;
    EXPECT_TRUE(is_positive_semidefinite(gram * f)) << f;
    EXPECT_TRUE(is_symmetric(f * gram)) << f;
    EXPECT_TRUE(is_positive_semidefinite(f * C)) << f;
    EXPECT_FALSE(is_positive_definite(f * C)) << f;
  }
  EXPECT_FALSE(is_positive_semidefinite(a * gram));
  EXPECT_FALSE(is_positive_semidefinite((-k) * gram));
}

// ─── Contradictory space facts are rejected ─────────────────────────

TEST(TensorAlgebraAssumption, SkewContradictsSymmetricFamily) {
  auto S = std::get<0>(make_tensor_variable(std::tuple{"S", 3, 2}));
  S.assumption(Symmetric{});
  EXPECT_THROW(S.assumption(Skew{}), invalid_assumption_error);
  EXPECT_TRUE(is_symmetric(S));
  EXPECT_FALSE(is_skew(S));

  auto V = std::get<0>(make_tensor_variable(std::tuple{"V", 3, 2}));
  V.assumption(VolumetricTag{});
  EXPECT_THROW(V.assumption(Skew{}), invalid_assumption_error);
  EXPECT_THROW(V.assumption(DeviatoricTag{}), invalid_assumption_error);
  EXPECT_TRUE(is_volumetric(V));

  auto D = std::get<0>(make_tensor_variable(std::tuple{"D", 3, 2}));
  D.assumption(DeviatoricTag{});
  EXPECT_THROW(D.assumption(VolumetricTag{}), invalid_assumption_error);

  auto P = std::get<0>(make_tensor_variable(std::tuple{"P", 3, 2}));
  P.assumption(positive_definite{});
  EXPECT_THROW(P.assumption(Skew{}), invalid_assumption_error);
  EXPECT_TRUE(is_symmetric(P));
  EXPECT_FALSE(is_skew(P));
}

TEST(TensorAlgebraAssumption, SymmetricFamilyContradictsSkew) {
  auto W = std::get<0>(make_tensor_variable(std::tuple{"W", 3, 2}));
  W.assumption(Skew{});
  EXPECT_THROW(W.assumption(Symmetric{}), invalid_assumption_error);
  EXPECT_THROW(W.assumption(VolumetricTag{}), invalid_assumption_error);
  EXPECT_THROW(W.assumption(DeviatoricTag{}), invalid_assumption_error);
  EXPECT_TRUE(is_skew(W));
  EXPECT_FALSE(is_symmetric(W));
}

TEST(TensorAlgebraAssumption, RefiningSpaceFactsIsAccepted) {
  auto S = std::get<0>(make_tensor_variable(std::tuple{"S", 3, 2}));
  S.assumption(Symmetric{});
  EXPECT_NO_THROW(S.assumption(VolumetricTag{}));
  EXPECT_TRUE(is_volumetric(S));
  EXPECT_NO_THROW(S.assumption(positive_definite{}));
  EXPECT_TRUE(is_volumetric(S));
  auto Q = std::get<0>(make_tensor_variable(std::tuple{"Q", 3, 2}));
  Q.assumption(Skew{});
  EXPECT_NO_THROW(Q.assumption(orthogonal{}));
}

TEST(TensorAlgebraAssumption, DefinitenessContradictsSkewInBothOrders) {
  auto W = std::get<0>(make_tensor_variable(std::tuple{"W", 3, 2}));
  W.assumption(Skew{});
  EXPECT_THROW(W.assumption(positive_definite{}), invalid_assumption_error);
  EXPECT_THROW(W.assumption(positive_semidefinite{}), invalid_assumption_error);
  EXPECT_TRUE(is_skew(W));
  EXPECT_FALSE(is_positive_definite(W));
  EXPECT_FALSE(is_positive_semidefinite(W));

  auto P = std::get<0>(make_tensor_variable(std::tuple{"P", 3, 2}));
  P.assumption(positive_semidefinite{});
  EXPECT_THROW(P.assumption(Skew{}), invalid_assumption_error);
}

// A determinant uses its tensor: the tensor's facts are fixed from then on.
TEST(TensorAlgebraAssume, DeterminantSealsItsTensor) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  auto d = det(A);
  auto db = det(B);
  EXPECT_FALSE(positivity::read(d).contains(positive{}));
  EXPECT_SEALED(A.assumption(positive_definite{}));
  EXPECT_FALSE(is_positive_definite(A));
  EXPECT_FALSE(is_symmetric(A));
  EXPECT_FALSE(positivity::read(d).contains(positive{}));
  EXPECT_FALSE(positivity::read(d).contains(nonzero{}));
  EXPECT_SEALED(B.assumption(positive_semidefinite{}));
  EXPECT_FALSE(positivity::read(db).contains(nonnegative{}));
}

// A t2s product copied and then scaled keeps none of the source's facts.
TEST(TensorAlgebraAssume, MutatedT2sCopyDropsDerivedFacts) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  A.assumption(positive_definite{});
  B.assumption(positive_definite{});
  auto d = det(A) * det(B);
  ASSERT_TRUE(positivity::read(d).contains(positive{}));
  auto flipped = d * make_expression<tensor_to_scalar_scalar_wrapper>(
                         make_expression<scalar_constant>(-1));
  EXPECT_FALSE(positivity::read(flipped).contains(positive{}));
}

TEST(TensorAlgebraAssume, AnnotatedConstructionLeavesTheEpochAlone) {
  auto [mu] = make_scalar_variable("mu");
  mu.assumption(positive{});
  auto [C, F, Q] = make_tensor_variable(
      std::tuple{"C", 3, 2}, std::tuple{"F", 3, 2}, std::tuple{"Q", 3, 2});
  C.assumption(positive_definite{});
  Q.assumption(orthogonal{});
  auto const before = detail::current_assumption_epoch();
  auto const unchanged = [&] {
    return detail::current_assumption_epoch() == before;
  };

  auto inv_c = inv(C);
  EXPECT_TRUE(unchanged()) << "inv(C)";
  EXPECT_TRUE(is_positive_definite(inv_c));
  auto scaled = mu * C;
  EXPECT_TRUE(unchanged()) << "mu*C";
  EXPECT_TRUE(is_positive_definite(scaled));
  auto doubled = 2 * C;
  EXPECT_TRUE(unchanged()) << "2*C";
  EXPECT_TRUE(is_positive_definite(doubled));
  auto sandwich = trans(F) * C * F;
  EXPECT_TRUE(unchanged()) << "trans(F)*C*F";
  EXPECT_TRUE(is_positive_semidefinite(sandwich));
  auto rotated = trans(Q) * C * Q;
  EXPECT_TRUE(unchanged()) << "trans(Q)*C*Q";
  EXPECT_TRUE(is_positive_definite(rotated));
  [[maybe_unused]] auto det_derivative = diff(det(C), C);
  EXPECT_TRUE(unchanged()) << "diff(det(C), C)";
  auto inv_scaled = inv(mu * C);
  EXPECT_TRUE(unchanged()) << "inv(mu*C)";
  EXPECT_TRUE(is_positive_definite(inv_scaled));
}

TEST(TensorAlgebraAssume, DetStaysPositiveAcrossLaterConstruction) {
  auto [C, F] =
      make_tensor_variable(std::tuple{"C", 3, 2}, std::tuple{"F", 3, 2});
  C.assumption(positive_definite{});
  auto J = det(C);
  ASSERT_TRUE(J.get().assumptions().contains(positive{}));
  [[maybe_unused]] auto inverse = inv(C);
  EXPECT_TRUE(J.get().assumptions().contains(positive{}));
  tensor_to_scalar_limit_visitor v(det(F), {limit_target::point::zero_plus});
  EXPECT_EQ(v.apply(J).dir, limit_result::direction::finite_positive);
}

TEST(TensorAlgebraAssume, SymbolTensorManagerAssignmentMustPreserveFacts) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  A.assumption(positive_definite{});
  auto const before = detail::current_assumption_epoch();
  EXPECT_THROW(A.data()->tensor_algebra_assumptions() =
                   tensor_algebra_assumption_manager{},
               invalid_assumption_error);
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  EXPECT_TRUE(is_positive_definite(A));
  auto asserted = A.get().tensor_algebra_assumptions();
  asserted.insert(orthogonal{});
  EXPECT_NO_THROW(A.data()->tensor_algebra_assumptions() = asserted);
  EXPECT_TRUE(is_positive_definite(A));
  EXPECT_TRUE(is_orthogonal(A));
  EXPECT_NE(detail::current_assumption_epoch(), before);
  auto d = det(A);
  EXPECT_TRUE(positivity::read(d).contains(positive{}));
}

TEST(TensorAlgebraAssumption, OppositeChiralitiesAreRejected) {
  auto [P, R] =
      make_tensor_variable(std::tuple{"P", std::size_t{3}, std::size_t{2}},
                           std::tuple{"R", std::size_t{3}, std::size_t{2}});
  assume_proper_rotation(P);
  EXPECT_THROW(assume_improper_rotation(P), invalid_assumption_error);
  EXPECT_TRUE(is_proper_rotation(P));
  EXPECT_FALSE(is_improper_rotation(P));
  assume_improper_rotation(R);
  EXPECT_THROW(assume_proper_rotation(R), invalid_assumption_error);
  EXPECT_TRUE(is_improper_rotation(R));
  EXPECT_FALSE(is_proper_rotation(R));
}

// No skew tensor has determinant -1: it is singular in 3D, det >= 0 in 2D.
TEST(TensorAlgebraAssumption, SkewImproperRotationIsRejectedInEitherOrder) {
  for (std::size_t dim : {std::size_t{2}, std::size_t{3}}) {
    auto [W, Q] = make_tensor_variable(std::tuple{"W", dim, std::size_t{2}},
                                       std::tuple{"Q", dim, std::size_t{2}});
    W.assumption(Skew{});
    EXPECT_THROW(assume_improper_rotation(W), invalid_assumption_error);
    EXPECT_FALSE(is_improper_rotation(W));
    assume_improper_rotation(Q);
    EXPECT_THROW(Q.assumption(Skew{}), invalid_assumption_error);
    EXPECT_FALSE(is_skew(Q));
    EXPECT_THROW(Q.data()->set_space({Skew{}, AnyTraceTag{}}),
                 invalid_assumption_error);
    EXPECT_FALSE(is_skew(Q));
  }
}

TEST(TensorAlgebraOperatorPropagation, DerivedSignsSurviveRejectedRefinements) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  A.assumption(positive_definite{});
  B.assumption(positive_definite{});
  auto product = det(A) * det(B);
  auto negated = -det(A);
  auto power = pow(det(A), 3);
  ASSERT_TRUE(positivity::read(product).contains(positive{}));
  ASSERT_TRUE(positivity::read(negated).contains(negative{}));
  ASSERT_TRUE(positivity::read(power).contains(positive{}));
  EXPECT_THROW(A.data()->tensor_algebra_assumptions().clear(),
               invalid_assumption_error);
  EXPECT_SEALED(B.assumption(orthogonal{}));
  EXPECT_FALSE(is_orthogonal(B));
  EXPECT_TRUE(positivity::read(product).contains(positive{}));
  EXPECT_TRUE(positivity::read(negated).contains(negative{}));
  EXPECT_TRUE(positivity::read(power).contains(positive{}));
}

} // namespace numsim::tenscas

#endif // TENSORALGEBRAASSUMETEST_H
