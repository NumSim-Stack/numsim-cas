#ifndef TENSORSPACEPROPAGATIONTEST_H
#define TENSORSPACEPROPAGATIONTEST_H

#include "cas_test_helpers.h"
#include <gtest/gtest.h>

#include <random>

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>

namespace numsim::tenscas {

class TensorSpacePropagationTest : public ::testing::Test {
protected:
  static constexpr std::size_t dim = 3;

  using tensor_t = expression_holder<tensor_expression>;
  using t2s_t = expression_holder<tensor_to_scalar_expression>;
  using scalar_t = expression_holder<scalar_expression>;

  TensorSpacePropagationTest() {
    // C is symmetric
    C = std::get<0>(make_tensor_variable(std::tuple{"C", dim, 2}));
    C.assumption(Symmetric{});

    // D is deviatoric
    D = std::get<0>(make_tensor_variable(std::tuple{"D", dim, 2}));
    D.assumption(DeviatoricTag{});

    // W is skew
    W = std::get<0>(make_tensor_variable(std::tuple{"W", dim, 2}));
    W.assumption(Skew{});

    // V is volumetric
    V = std::get<0>(make_tensor_variable(std::tuple{"V", dim, 2}));
    V.assumption(VolumetricTag{});

    // X has no assumption
    X = std::get<0>(make_tensor_variable(std::tuple{"X", dim, 2}));

    I = make_expression<identity_tensor>(dim, std::size_t{2});

    std::tie(_2, _3) = make_scalar_constant(2, 3);
    std::tie(x) = make_scalar_variable("x");
  }

  tensor_t C, D, W, V, X;
  tensor_t I;
  scalar_t _2, _3, x;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Space propagation through scalar_mul
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, SymOfScalarMul) {
  // sym(2*C) → 2*C when C is symmetric
  EXPECT_PRINT(sym(2 * C), "2*C");
}

TEST_F(TensorSpacePropagationTest, SkewOfScalarMul) {
  // skew(2*C) → 0 when C is symmetric
  EXPECT_PRINT(skew(2 * C), "zero_tensor(3,2)");
}

TEST_F(TensorSpacePropagationTest, DevOfScalarMulDeviatoric) {
  // dev(2*D) → 2*D when D is deviatoric
  EXPECT_PRINT(dev(2 * D), "2*D");
}

TEST_F(TensorSpacePropagationTest, VolOfScalarMulDeviatoric) {
  // vol(2*D) → 0 when D is deviatoric
  EXPECT_PRINT(vol(2 * D), "zero_tensor(3,2)");
}

TEST_F(TensorSpacePropagationTest, SymOfScalarMulSymbolicCoeff) {
  // sym(x*C) → x*C when C is symmetric
  EXPECT_PRINT(sym(x * C), "x*C");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Space propagation through a tensor-to-scalar factor
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, TensorToScalarFactorKeepsSpace) {
  auto const g = trace(X);
  EXPECT_TRUE(is_symmetric(C * g));
  EXPECT_TRUE(is_skew(W * g));
  EXPECT_TRUE(is_deviatoric(D * g));
  EXPECT_TRUE(is_volumetric(V * g));
  EXPECT_FALSE(is_symmetric(X * g));
}

TEST_F(TensorSpacePropagationTest, ProjectionsOfTensorToScalarFactor) {
  auto const g = trace(X);
  EXPECT_PRINT(sym(C * g), "tr(X)*C");
  EXPECT_PRINT(skew(C * g), "zero_tensor(3,2)");
  EXPECT_PRINT(dev(D * g), "tr(X)*D");
  EXPECT_PRINT(vol(D * g), "zero_tensor(3,2)");
}

// A factor of unknown sign keeps the symmetry of PD/PSD but not definiteness,
// and orthogonality needs |g| = 1.
TEST_F(TensorSpacePropagationTest, TensorToScalarFactorDropsDefiniteness) {
  auto const g = trace(X);
  auto [P, Q, R] =
      make_tensor_variable(std::tuple{"P", dim, 2}, std::tuple{"Q", dim, 2},
                           std::tuple{"R", dim, 2});
  P.assumption(positive_definite{});
  Q.assumption(positive_semidefinite{});
  R.assumption(orthogonal{});
  EXPECT_TRUE(is_symmetric(P * g));
  EXPECT_FALSE(is_positive_definite(P * g));
  EXPECT_FALSE(is_positive_semidefinite(P * g));
  EXPECT_TRUE(is_symmetric(Q * g));
  EXPECT_FALSE(is_positive_semidefinite(Q * g));
  EXPECT_FALSE(is_orthogonal(R * g));
}

TEST_F(TensorSpacePropagationTest, GramProductWithTensorToScalarFactor) {
  auto const g = trace(C);
  auto const gram = trans(X) * X;
  ASSERT_TRUE(is_symmetric(gram));
  ASSERT_TRUE(is_positive_semidefinite(gram));
  EXPECT_TRUE(is_symmetric(gram * g));
  EXPECT_TRUE(is_symmetric(g * gram));
  EXPECT_FALSE(is_positive_semidefinite(gram * g));
  EXPECT_FALSE(is_positive_semidefinite(x * gram));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Space propagation through negation
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, SymOfNeg) {
  // sym(-C) → -C when C is symmetric
  EXPECT_PRINT(sym(-C), "-C");
}

TEST_F(TensorSpacePropagationTest, SkewOfNeg) {
  // skew(-C) → 0 when C is symmetric
  EXPECT_PRINT(skew(-C), "zero_tensor(3,2)");
}

TEST_F(TensorSpacePropagationTest, DevOfNegDeviatoric) {
  // dev(-D) → -D when D is deviatoric
  EXPECT_PRINT(dev(-D), "-D");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Space propagation through pow
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, SymOfPow) {
  // sym(pow(C,2)) → pow(C,2) when C is symmetric
  EXPECT_PRINT(sym(pow(C, 2)), "pow(C,2)");
}

TEST_F(TensorSpacePropagationTest, SkewOfPow) {
  // skew(pow(C,2)) → 0 when C is symmetric
  EXPECT_PRINT(skew(pow(C, 2)), "zero_tensor(3,2)");
}

TEST_F(TensorSpacePropagationTest, PowSkewDoesNotPropagateSkew) {
  // pow(W,2) should NOT have Skew space — W^2 is symmetric, not skew
  auto p = pow(W, 2);
  EXPECT_FALSE(is_skew(p))
      << "pow(W,2) must not be skew — (W^2)^T = W^T W^T = (-W)(-W) = W^2";
}

TEST_F(TensorSpacePropagationTest, PowDevDoesNotPropagateDeviatoric) {
  // pow(D,2) should NOT have Deviatoric space — tr(D^2) = D:D ≠ 0
  auto p = pow(D, 2);
  EXPECT_FALSE(is_deviatoric(p))
      << "pow(D,2) must not be deviatoric — tr(D^2) ≠ 0 in general";
}

TEST_F(TensorSpacePropagationTest, PowDevDowngradesToSymmetric) {
  // pow(D,2) should be Symmetric — D is symmetric, so D^n is too
  auto p = pow(D, 2);
  EXPECT_TRUE(is_symmetric(p))
      << "pow(D,2) should be symmetric — (D^n)^T = (D^T)^n = D^n";
}

TEST_F(TensorSpacePropagationTest, SymOfPowDev) {
  // sym(pow(D,2)) → pow(D,2) because D^2 is symmetric
  EXPECT_PRINT(sym(pow(D, 2)), "pow(D,2)");
}

TEST_F(TensorSpacePropagationTest, PowVolPropagatesVolumetric) {
  // pow(V,2) stays volumetric: V = (tr(V)/d)*I, V^n = ((tr(V)/d))^n * I
  auto p = pow(V, 2);
  EXPECT_TRUE(is_volumetric(p))
      << "pow(V,2) should be volumetric — V^n is still proportional to I";
}

// ═══════════════════════════════════════════════════════════════════════════════
// Space propagation through inv
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, SymOfInv) {
  // sym(inv(C)) → inv(C) when C is symmetric
  EXPECT_PRINT(sym(inv(C)), "inv(C)");
}

TEST_F(TensorSpacePropagationTest, SkewOfInv) {
  // skew(inv(C)) → 0 when C is symmetric
  EXPECT_PRINT(skew(inv(C)), "zero_tensor(3,2)");
}

TEST_F(TensorSpacePropagationTest, InvDevDoesNotPropagateDeviatoric) {
  // inv(D) should NOT have Deviatoric space — tr(D^{-1}) ≠ 0 in general
  auto i = inv(D);
  EXPECT_FALSE(is_deviatoric(i))
      << "inv(D) must not be deviatoric — tr(D^{-1}) ≠ 0 in general";
}

TEST_F(TensorSpacePropagationTest, InvDevDowngradesToSymmetric) {
  // inv(D) should still be Symmetric — D is symmetric, inv preserves that
  auto i = inv(D);
  EXPECT_TRUE(is_symmetric(i))
      << "inv(D) should be symmetric — (D^{-1})^T = (D^T)^{-1} = D^{-1}";
}

TEST_F(TensorSpacePropagationTest, SymOfInvDev) {
  // sym(inv(D)) → inv(D) because inv(D) is symmetric
  EXPECT_PRINT(sym(inv(D)), "inv(D)");
}

TEST_F(TensorSpacePropagationTest, InvSkewRejectedInOddDim) {
  // dim=3 W is singular (det=0 by det(-A^T) = (-1)^n det(A)); inv must reject.
  EXPECT_THROW({ [[maybe_unused]] auto r = inv(W); }, invalid_expression_error);
}

TEST_F(TensorSpacePropagationTest, InvSkewPreservesSkewInEvenDim) {
  // inv(W) preserves Skew in even dimension: (W^{-1})^T = (W^T)^{-1} = -W^{-1}.
  auto W4 = std::get<0>(
      make_tensor_variable(std::tuple{"W4", std::size_t{4}, std::size_t{2}}));
  W4.assumption(Skew{});
  auto i = inv(W4);
  EXPECT_TRUE(is_skew(i)) << "inv(W4) should be skew — (W^{-1})^T = -W^{-1}";
}

TEST_F(TensorSpacePropagationTest, InvRejectsScaledSkewFactorInTensorMul) {
  // contains_skew_factor must reject tensor_mul whose factor is a scaled skew.
  // On this build tensor_scalar_mul propagates the Skew space annotation, so
  // detection succeeds via the space fast-path; this test additionally locks in
  // the contract for paths where the annotation might be lost (the recursive
  // walk into tensor_mul children is the structural fallback).
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", dim, 2}));
  EXPECT_THROW(
      { [[maybe_unused]] auto r = inv(B * (_2 * W)); },
      invalid_expression_error);
}

TEST_F(TensorSpacePropagationTest, InvRejectsNegatedSkewFactorInTensorMul) {
  // Same contract for tensor_negative as the wrapper child.
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", dim, 2}));
  EXPECT_THROW(
      { [[maybe_unused]] auto r = inv(B * (-W)); }, invalid_expression_error);
}

TEST_F(TensorSpacePropagationTest, InvRejectsMatrixProductsWithSkewFactor) {
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", dim, 2}));
  auto S = skew(X);
  EXPECT_THROW({ [[maybe_unused]] auto r = inv(S); }, invalid_expression_error);
  EXPECT_THROW(
      { [[maybe_unused]] auto r = inv(S * B); }, invalid_expression_error);
  EXPECT_THROW(
      {
        [[maybe_unused]] auto r =
            inv(inner_product(B, sequence{1}, S, sequence{2}));
      },
      invalid_expression_error);
}

TEST_F(TensorSpacePropagationTest, InvAllowsRank4ContractionOfSkew) {
  auto C4 = std::get<0>(make_tensor_variable(std::tuple{"C4", dim, 4}));
  EXPECT_NO_THROW({
    [[maybe_unused]] auto r =
        inv(inner_product(C4, sequence{3, 4}, skew(X), sequence{1, 2}));
  });
  EXPECT_NO_THROW({
    [[maybe_unused]] auto r =
        inv(inner_product(C4, sequence{3, 4}, W, sequence{1, 2}));
  });
}

TEST_F(TensorSpacePropagationTest, SkewProjectorWithOtherIndicesIsNotSkew) {
  auto M = inner_product(P_skew(dim), sequence{1, 3}, X, sequence{1, 2});
  EXPECT_FALSE(is_provably_skew(M));
  EXPECT_NO_THROW({ [[maybe_unused]] auto r = inv(M); });
}

// Numerical check of the classification: C4:skew(A) and P_skew{1,3}:A are
// generically invertible and not skew, while B·skew(A) is singular.
TEST_F(TensorSpacePropagationTest, SkewClassificationMatchesNumerics) {
  auto [A, B, C4] =
      make_tensor_variable(std::tuple{"A", dim, 2}, std::tuple{"B", dim, 2},
                           std::tuple{"C4", dim, 4});
  std::mt19937 rng(7);
  std::normal_distribution<double> dist(0.0, 1.0);
  auto A_ptr = std::make_shared<tensor_data<double, 3, 2>>();
  auto B_ptr = std::make_shared<tensor_data<double, 3, 2>>();
  auto C_ptr = std::make_shared<tensor_data<double, 3, 4>>();
  for (std::size_t i = 0; i < 9; ++i) {
    A_ptr->raw_data()[i] = dist(rng);
    B_ptr->raw_data()[i] = dist(rng);
  }
  for (std::size_t i = 0; i < 81; ++i)
    C_ptr->raw_data()[i] = dist(rng);
  tensor_evaluator<double> ev;
  ev.set(A, A_ptr);
  ev.set(B, B_ptr);
  ev.set(C4, C_ptr);
  auto as_t2 = [&](expression_holder<tensor_expression> const &e) {
    return tmech::tensor<double, 3, 2>(
        static_cast<tensor_data<double, 3, 2> const &>(*ev.apply(e)).data());
  };

  auto CW = inner_product(C4, sequence{3, 4}, skew(A), sequence{1, 2});
  EXPECT_GT(std::abs(tmech::det(as_t2(CW))), 1e-6);
  auto CW_inv = as_t2(inv(CW));
  EXPECT_TRUE(tmech::almost_equal(
      tmech::tensor<double, 3, 2>(as_t2(CW) * CW_inv),
      tmech::tensor<double, 3, 2>(tmech::eye<double, 3, 2>()), 1e-9));

  auto M = as_t2(inner_product(P_skew(dim), sequence{1, 3}, A, sequence{1, 2}));
  EXPECT_GT(tmech::norm(tmech::tensor<double, 3, 2>(M + tmech::trans(M))),
            1e-6);

  auto S = as_t2(skew(A));
  EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>(S + tmech::trans(S))),
            1e-12);
  EXPECT_LT(std::abs(tmech::det(as_t2(B * skew(A)))), 1e-12);
  EXPECT_LT(std::abs(tmech::det(
                as_t2(inner_product(B, sequence{1}, skew(A), sequence{2})))),
            1e-12);
}

TEST_F(TensorSpacePropagationTest, TransMinusSelfIsAnnotatedSkewInEvenDim) {
  // trans(A) - A is skew-symmetric by definition in any dimension. The
  // construction-time annotation must not be gated on odd dim — even-dim
  // callers still need it for skew/projector simplifications.
  auto A4 = std::get<0>(
      make_tensor_variable(std::tuple{"A4", std::size_t{4}, std::size_t{2}}));
  auto expr = trans(A4) - A4;
  EXPECT_TRUE(is_skew(expr))
      << "trans(A) - A must carry the Skew annotation regardless of dim";
}

TEST_F(TensorSpacePropagationTest, TransPlusNegIsAnnotatedSkew) {
  // trans(A) + (-A) is the same expression as trans(A) - A up to spelling;
  // the add operator must mirror the sub operator's annotation so consumers
  // that fast-path on the Skew annotation behave consistently.
  auto A = std::get<0>(make_tensor_variable(std::tuple{"A", dim, 2}));
  auto expr = trans(A) + (-A);
  EXPECT_TRUE(is_skew(expr))
      << "trans(A) + (-A) must carry the Skew annotation";
}

// ═══════════════════════════════════════════════════════════════════════════════
// Space propagation through addition
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, SymOfCPlusC) {
  // sym(C+C) → 2*C when C is symmetric (via T+T→2*T)
  EXPECT_PRINT(sym(C + C), "2*C");
}

TEST_F(TensorSpacePropagationTest, SymOfSymPlusVol) {
  // C+V has join Sym; sym(C+V) → C+V
  auto sum = C + V;
  EXPECT_PRINT(sym(sum), ::testcas::S(sum));
}

TEST_F(TensorSpacePropagationTest, SkewOfSymPlusVol) {
  // C+V has join Sym; skew(C+V) → 0
  EXPECT_PRINT(skew(C + V), "zero_tensor(3,2)");
}

TEST(TensorSpaceJoin, ComparesPermutationPayloads) {
  tensor_space a{Young{{{1, 2}}}, AnyTraceTag{}};
  tensor_space b{Young{{{1}, {2}}}, AnyTraceTag{}};
  EXPECT_FALSE(join_tensor_space(a, b).has_value());

  auto same =
      join_tensor_space(a, tensor_space{Young{{{1, 2}}}, AnyTraceTag{}});
  ASSERT_TRUE(same.has_value());
  ASSERT_TRUE(std::holds_alternative<Young>(same->perm));
  EXPECT_EQ(std::get<Young>(same->perm).blocks,
            (std::vector<std::vector<int>>{{1, 2}}));
}

TEST(TensorSpaceJoin, ComparesTracePayloads) {
  tensor_space a{General{}, PartialTraceTag{{{1, 2}}}};
  tensor_space b{General{}, PartialTraceTag{{{3, 4}}}};
  EXPECT_FALSE(join_tensor_space(a, b).has_value());

  auto same =
      join_tensor_space(a, tensor_space{General{}, PartialTraceTag{{{1, 2}}}});
  ASSERT_TRUE(same.has_value());
  ASSERT_TRUE(std::holds_alternative<PartialTraceTag>(same->trace));
  EXPECT_EQ(std::get<PartialTraceTag>(same->trace).pairs,
            (std::vector<std::pair<int, int>>{{1, 2}}));

  // Symmetric perm with different trace payloads still widens to Symmetric
  auto sym =
      join_tensor_space(tensor_space{Symmetric{}, PartialTraceTag{{{1, 2}}}},
                        tensor_space{Symmetric{}, PartialTraceTag{{{2, 1}}}});
  ASSERT_TRUE(sym.has_value());
  EXPECT_TRUE(std::holds_alternative<Symmetric>(sym->perm));
  EXPECT_TRUE(std::holds_alternative<AnyTraceTag>(sym->trace));
}

TEST_F(TensorSpacePropagationTest, AddOfDifferentYoungSpacesDropsSpace) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", dim, 2}, std::tuple{"B", dim, 2});
  A.data()->set_space({Young{{{1, 2}}}, AnyTraceTag{}});
  B.data()->set_space({Young{{{1}, {2}}}, AnyTraceTag{}});
  EXPECT_FALSE((A + B).get().space().has_value());
}

// ═══════════════════════════════════════════════════════════════════════════════
// No-propagation: expressions without space assumptions stay unaffected
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, NoAssumptionNoEarlyReturn) {
  // sym(X) should NOT simplify when X has no assumption
  auto result = sym(X);
  EXPECT_FALSE(is_same<tensor>(result))
      << "sym(X) should not return X when X has no assumption";
}

// ═══════════════════════════════════════════════════════════════════════════════
// Kronecker delta special cases
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, SymOfI) {
  // sym(I) → I
  EXPECT_PRINT(sym(I), "I");
}

TEST_F(TensorSpacePropagationTest, VolOfI) {
  // vol(I) → I  (because vol(I) = tr(I)/d * I = d/d * I = I)
  EXPECT_PRINT(vol(I), "I");
}

TEST_F(TensorSpacePropagationTest, DevOfI) {
  // dev(I) → 0  (because dev = sym - vol, so dev(I) = I - I = 0)
  EXPECT_PRINT(dev(I), "zero_tensor(3,2)");
}

TEST_F(TensorSpacePropagationTest, SkewOfI) {
  // skew(I) → 0  (I is symmetric, so skew part is zero)
  EXPECT_PRINT(skew(I), "zero_tensor(3,2)");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Inner-product normalization: X:{1,2} P:{1,2} → sym/dev/vol/skew(X)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, ReversedProjSymNormalization) {
  // inner_product(X, {1,2}, P_sym, {1,2}) → sym(X)
  auto result = inner_product(X, sequence{1, 2}, P_sym(dim), sequence{1, 2});
  EXPECT_PRINT(result, ::testcas::S(sym(X)));
}

TEST_F(TensorSpacePropagationTest, ReversedProjDevNormalization) {
  // inner_product(X, {1,2}, P_dev, {1,2}) → dev(X)
  auto result = inner_product(X, sequence{1, 2}, P_devi(dim), sequence{1, 2});
  EXPECT_PRINT(result, ::testcas::S(dev(X)));
}

TEST_F(TensorSpacePropagationTest, ReversedProjVolNormalization) {
  // inner_product(X, {1,2}, P_vol, {1,2}) → vol(X)
  auto result = inner_product(X, sequence{1, 2}, P_vol(dim), sequence{1, 2});
  EXPECT_PRINT(result, ::testcas::S(vol(X)));
}

TEST_F(TensorSpacePropagationTest, ReversedProjSkewNormalization) {
  // inner_product(X, {1,2}, P_skew, {1,2}) → skew(X)
  auto result = inner_product(X, sequence{1, 2}, P_skew(dim), sequence{1, 2});
  EXPECT_PRINT(result, ::testcas::S(skew(X)));
}

TEST_F(TensorSpacePropagationTest, ReversedProjSymOnSymmetric) {
  // inner_product(C, {1,2}, P_sym, {1,2}) → C when C is symmetric
  // (normalized to sym(C), then space check returns C)
  auto result = inner_product(C, sequence{1, 2}, P_sym(dim), sequence{1, 2});
  EXPECT_PRINT(result, "C");
}

TEST_F(TensorSpacePropagationTest, ReversedProjOnKroneckerDelta) {
  // inner_product(I, {1,2}, P_sym, {1,2}) → sym(I) → I
  auto result = inner_product(I, sequence{1, 2}, P_sym(dim), sequence{1, 2});
  EXPECT_PRINT(result, "I");
}

TEST_F(TensorSpacePropagationTest, NormalProjNotAffected) {
  // inner_product(P_sym, {3,4}, X, {1,2}) is the normal form — should stay
  auto result = inner_product(P_sym(dim), sequence{3, 4}, X, sequence{1, 2});
  EXPECT_PRINT(result, "sym(X)");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Differentiation with space assumptions
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, DiffSymmetricSelf) {
  // dC/dC → P_sym when C is symmetric
  auto d = diff(C, C);
  EXPECT_TRUE(is_same<tensor_projector>(d))
      << "Expected tensor_projector, got: " << to_string(d);
  EXPECT_PRINT(d, "P_sym{4}");
}

TEST_F(TensorSpacePropagationTest, DiffDeviatoric) {
  // dD/dD → P_devi when D is deviatoric
  auto d = diff(D, D);
  EXPECT_TRUE(is_same<tensor_projector>(d))
      << "Expected tensor_projector, got: " << to_string(d);
  EXPECT_PRINT(d, "P_dev{4}");
}

TEST_F(TensorSpacePropagationTest, DiffSkew) {
  // dW/dW → P_skew when W is skew
  auto d = diff(W, W);
  EXPECT_TRUE(is_same<tensor_projector>(d))
      << "Expected tensor_projector, got: " << to_string(d);
  EXPECT_PRINT(d, "P_skew{4}");
}

TEST_F(TensorSpacePropagationTest, DiffVolumetric) {
  // dV/dV → P_vol when V is volumetric
  auto d = diff(V, V);
  EXPECT_TRUE(is_same<tensor_projector>(d))
      << "Expected tensor_projector, got: " << to_string(d);
  EXPECT_PRINT(d, "P_vol{4}");
}

TEST_F(TensorSpacePropagationTest, DiffNoAssumptionGivesIdentity) {
  // dX/dX → I{4} when X has no assumption
  auto d = diff(X, X);
  EXPECT_TRUE(is_same<identity_tensor>(d))
      << "Expected identity_tensor, got: " << to_string(d);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Cross-domain differentiation with assumptions (chain rule)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, DiffTraceSymmetric) {
  // d(tr(C))/dC → I when C is symmetric
  // Chain rule: I:{1,2} P_sym:{1,2} → sym(I) → I
  auto d = diff(trace(C), C);
  EXPECT_PRINT(d, "I");
}

TEST_F(TensorSpacePropagationTest, DiffDotSymmetric) {
  // d(C:C)/dC → 2*C when C is symmetric
  auto d = diff(dot(C), C);
  EXPECT_PRINT(d, "2*C");
}

TEST_F(TensorSpacePropagationTest, DiffTraceSquaredSymmetric) {
  // d(tr(C)^2)/dC → 2*tr(C)*I when C is symmetric
  auto trC = trace(C);
  auto d = diff(pow(trC, 2), C);
  auto s = ::testcas::S(d);
  EXPECT_TRUE(s.find("tr") != std::string::npos &&
              s.find("I") != std::string::npos)
      << "Expected 2*tr(C)*I, got: " << s;
}

TEST_F(TensorSpacePropagationTest, DiffScalarMulSymmetric) {
  // d(2*C)/dC → 2*P_sym when C is symmetric
  auto d = diff(_2 * C, C);
  EXPECT_PRINT(d, "2*P_sym{4}");
}

TEST_F(TensorSpacePropagationTest, DiffNegSymmetric) {
  // d(-C)/dC → -P_sym when C is symmetric
  auto d = diff(-C, C);
  EXPECT_PRINT(d, "-P_sym{4}");
}

TEST_F(TensorSpacePropagationTest, DiffAddSymmetric) {
  // d(C+C)/dC → 2*P_sym when C is symmetric
  auto d = diff(C + C, C);
  EXPECT_PRINT(d, "2*P_sym{4}");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Gram forms (#389): trans(X)*X and X*trans(X) are symmetric + PSD for any X
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, GramTransXtimesXIsSymmetricPSD) {
  // trans(X)*X = right Cauchy-Green; symmetric and PSD regardless of X.
  auto g = trans(X) * X;
  EXPECT_TRUE(is_symmetric(g)) << "trans(X)*X must be symmetric";
  EXPECT_TRUE(is_positive_semidefinite(g)) << "trans(X)*X must be PSD";
  EXPECT_FALSE(is_skew(g));
  EXPECT_FALSE(is_positive_definite(g)) << "X invertibility unknown → PSD only";
}

TEST_F(TensorSpacePropagationTest, GramXtimesTransXIsSymmetricPSD) {
  // X*trans(X) = left Cauchy-Green / Finger tensor.
  auto g = X * trans(X);
  EXPECT_TRUE(is_symmetric(g));
  EXPECT_TRUE(is_positive_semidefinite(g));
}

TEST_F(TensorSpacePropagationTest, GramNormalizesUnderSymProjector) {
  // The derived symmetric annotation must let sym() short-circuit.
  EXPECT_PRINT(sym(trans(X) * X), ::testcas::S(trans(X) * X));
}

TEST_F(TensorSpacePropagationTest, OrthogonalTransXtimesXStillFoldsToIdentity) {
  // Safety: for orthogonal Q the trans(Q)*Q -> I fold must still win over the
  // Gram annotation branch (I is stronger than "some symmetric PSD tensor").
  auto Q = std::get<0>(make_tensor_variable(std::tuple{"Q", dim, 2}));
  Q.assumption(orthogonal{});
  EXPECT_TRUE(is_same<identity_tensor>(trans(Q) * Q));
  EXPECT_TRUE(is_same<identity_tensor>(Q * trans(Q)));
}

TEST_F(TensorSpacePropagationTest, DistinctSymmetricProductStaysNonSymmetric) {
  // Safety: A*B of two DISTINCT symmetric tensors is symmetric only if they
  // commute — the Gram rule must not over-generalize to any product.
  auto B = std::get<0>(make_tensor_variable(std::tuple{"B", dim, 2}));
  B.assumption(Symmetric{});
  EXPECT_FALSE(is_symmetric(C * B));
  EXPECT_FALSE(is_positive_semidefinite(C * B));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Symmetric part (#390): trans(X)+X and X+trans(X) are symmetric for any X
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, SymmetricPartXPlusTransXIsSymmetric) {
  // X + trans(X) = 2*sym(X); symmetric in any dimension.
  EXPECT_TRUE(is_symmetric(X + trans(X)));
  EXPECT_TRUE(is_symmetric(trans(X) + X));
  EXPECT_FALSE(is_skew(X + trans(X)));
}

TEST_F(TensorSpacePropagationTest, SymmetricPartDoesNotStealTheSkewSpelling) {
  // Safety: trans(X)-X and trans(X)+(-X) must remain skew — the skew branch
  // is checked before the symmetric-part branch.
  EXPECT_TRUE(is_skew(trans(X) - X));
  EXPECT_TRUE(is_skew(trans(X) + (-X)));
  EXPECT_TRUE(is_skew(X - trans(X)));
}

TEST_F(TensorSpacePropagationTest, GeneralSumStaysUnannotated) {
  // Safety: a generic X+Y (Y not trans(X)) carries no space.
  auto Y = std::get<0>(make_tensor_variable(std::tuple{"Y", dim, 2}));
  EXPECT_FALSE(is_symmetric(X + Y));
  EXPECT_FALSE(is_skew(X + Y));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Quadratic sandwich (#391): trans(A)*S*A is symmetric (PSD if S is PSD),
// with the trace tag dropped because a general A does not preserve trace.
// ═══════════════════════════════════════════════════════════════════════════════

TEST_F(TensorSpacePropagationTest, SandwichSymmetricKernelIsSymmetric) {
  // trans(A)*S*A and A*S*trans(A) are symmetric for any A when S is symmetric.
  EXPECT_TRUE(is_symmetric(trans(X) * C * X));
  EXPECT_TRUE(is_symmetric(X * C * trans(X)));
  EXPECT_FALSE(is_skew(trans(X) * C * X));
}

TEST_F(TensorSpacePropagationTest, SandwichPSDKernelIsPSDNotPD) {
  // trans(A)*P*A is PSD (PD only if A invertible, which is unknown).
  auto P = std::get<0>(make_tensor_variable(std::tuple{"P", dim, 2}));
  P.assumption(positive_definite{});
  auto s = trans(X) * P * X;
  EXPECT_TRUE(is_symmetric(s));
  EXPECT_TRUE(is_positive_semidefinite(s));
  EXPECT_FALSE(is_positive_definite(s)) << "A invertibility unknown → PSD only";
}

TEST_F(TensorSpacePropagationTest, SandwichDropsTraceTagForGeneralOuter) {
  // Safety: trans(A)*D*A is symmetric but NOT deviatoric — a general A does
  // not preserve trace (tr(A^T D A) != 0 in general).
  auto s = trans(X) * D * X;
  EXPECT_TRUE(is_symmetric(s));
  EXPECT_FALSE(is_deviatoric(s));
}

TEST_F(TensorSpacePropagationTest, SandwichNonSymmetricKernelIsUnannotated) {
  // Safety: a non-symmetric kernel yields no symmetric claim.
  auto G = std::get<0>(make_tensor_variable(std::tuple{"G", dim, 2}));
  EXPECT_FALSE(is_symmetric(trans(X) * G * X));
}

TEST_F(TensorSpacePropagationTest, SandwichRequiresTransposePairing) {
  // Safety: A*S*A (no transpose) is not a congruence and stays unannotated.
  EXPECT_FALSE(is_symmetric(X * C * X));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Orthogonal congruence (#392): trans(Q)*X*Q preserves the full space
// (sym/dev/vol) and definiteness, because orthogonal similarity keeps
// eigenvalues and trace.
// ═══════════════════════════════════════════════════════════════════════════════

class OrthoCongruenceFixture : public TensorSpacePropagationTest {
protected:
  tensor_t Q;
  OrthoCongruenceFixture() {
    Q = std::get<0>(make_tensor_variable(std::tuple{"Q", dim, 2}));
    Q.assumption(orthogonal{});
  }
};

TEST_F(OrthoCongruenceFixture, PreservesSymmetric) {
  EXPECT_TRUE(is_symmetric(trans(Q) * C * Q));
}

TEST_F(OrthoCongruenceFixture, PreservesDeviatoric) {
  // trans(Q)*D*Q stays deviatoric: tr(Q^T D Q) = tr(D) = 0.
  auto s = trans(Q) * D * Q;
  EXPECT_TRUE(is_deviatoric(s));
  EXPECT_TRUE(is_symmetric(s));
}

TEST_F(OrthoCongruenceFixture, PreservesVolumetric) {
  EXPECT_TRUE(is_volumetric(trans(Q) * V * Q));
}

TEST_F(OrthoCongruenceFixture, PreservesPositiveDefinite) {
  // Orthogonal similarity preserves eigenvalues → PD stays PD.
  auto P = std::get<0>(make_tensor_variable(std::tuple{"P", dim, 2}));
  P.assumption(positive_definite{});
  auto s = trans(Q) * P * Q;
  EXPECT_TRUE(is_positive_definite(s));
  EXPECT_TRUE(is_symmetric(s));
}

TEST_F(OrthoCongruenceFixture, GeneralOuterDoesNotPreserveTrace) {
  // Contrast with the orthogonal case: a non-orthogonal outer must drop the
  // trace tag and must not claim PD.
  auto P = std::get<0>(make_tensor_variable(std::tuple{"P2", dim, 2}));
  P.assumption(positive_definite{});
  EXPECT_FALSE(is_deviatoric(trans(X) * D * X));
  EXPECT_FALSE(is_positive_definite(trans(X) * P * X));
}

// A rank-2 sandwich around a rank-4 kernel is not a congruence: the kernel's
// tags describe C, not trans(Q)*C*Q.
TEST_F(OrthoCongruenceFixture, RankFourKernelIsNotAnnotated) {
  auto C4 = std::get<0>(make_tensor_variable(std::tuple{"C4", dim, 4}));
  C4.assumption(MinorMajor{});
  auto ortho = trans(Q) * C4 * Q;
  EXPECT_FALSE(is_minor_major(ortho));
  EXPECT_FALSE(is_symmetric(ortho));
  EXPECT_FALSE(is_symmetric(trans(X) * C4 * X));
}

TEST_F(OrthoCongruenceFixture, RankFourKernelInvertsCorrectly) {
  auto C4 = std::get<0>(make_tensor_variable(std::tuple{"C4", dim, 4}));
  C4.assumption(MinorMajor{});

  tmech::tensor<double, 3, 2> I2;
  I2.fill(0.0);
  for (std::size_t i = 0; i < 3; ++i)
    I2(i, i) = 1.0;
  const double c = std::cos(0.7), s = std::sin(0.7);
  tmech::tensor<double, 3, 2> Q_val;
  Q_val.fill(0.0);
  Q_val(0, 0) = c;
  Q_val(0, 1) = -s;
  Q_val(1, 0) = s;
  Q_val(1, 1) = c;
  Q_val(2, 2) = 1.0;
  auto C_val =
      tmech::eval(2.0 * tmech::otimesu(I2, I2) + 3.0 * tmech::otimes(I2, I2));

  auto Q_data = std::make_shared<tensor_data<double, 3, 2>>();
  Q_data->data() = Q_val;
  auto C_data = std::make_shared<tensor_data<double, 3, 4>>();
  C_data->data() = C_val;
  tensor_evaluator<double> ev;
  ev.set(Q, std::static_pointer_cast<tensor_data_base<double>>(Q_data));
  ev.set(C4, std::static_pointer_cast<tensor_data_base<double>>(C_data));

  auto A = trans(Q) * C4 * Q;
  auto identity_check =
      inner_product(inv(A), sequence{3, 4}, A, sequence{1, 2});
  auto result = ev.apply(identity_check);
  ASSERT_NE(result, nullptr);
  auto const &got =
      static_cast<tensor_data<double, 3, 4> const &>(*result).data();
  EXPECT_TRUE(
      tmech::almost_equal(got, tmech::eval(tmech::otimesu(I2, I2)), 1e-9));
}

} // namespace numsim::tenscas

#endif // TENSORSPACEPROPAGATIONTEST_H
