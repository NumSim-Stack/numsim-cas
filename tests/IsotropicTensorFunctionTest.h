#ifndef ISOTROPICTENSORFUNCTIONTEST_H
#define ISOTROPICTENSORFUNCTIONTEST_H

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <tuple>

#include <numsim_cas/core/diff.h>
#include <numsim_cas/core/substitute.h>
#include <numsim_cas/eigen_decomposition.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_diff.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_isotropic_functions.h>
#include <numsim_cas/tensor/tensor_latex_io.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor/visitors/tensor_substitution.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_divided_difference.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

namespace numsim::cas {

namespace isofn_detail {

using T2 = tmech::tensor<double, 3, 2>;

inline std::shared_ptr<tensor_data<double, 3, 2>> data_from(T2 const &t) {
  auto ptr = std::make_shared<tensor_data<double, 3, 2>>();
  auto *dst = ptr->raw_data();
  auto const *src = t.raw_data();
  for (std::size_t i = 0; i < 9; ++i)
    dst[i] = src[i];
  return ptr;
}

template <std::size_t Dim, std::size_t Rank>
auto const &as_t(tensor_data_base<double> const &d) {
  return static_cast<tensor_data<double, Dim, Rank> const &>(d).data();
}

} // namespace isofn_detail

TEST(IsotropicFn, DerivativeOrderRemainsExplicitAndUnboundedSymbolically) {
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto expression = log(A);
  for (std::size_t order = 0; order <= 5; ++order) {
    ASSERT_TRUE(is_same<tensor_isotropic_function>(expression));
    auto const &node = expression.get<tensor_isotropic_function>();
    EXPECT_EQ(node.derivative_order(), order);
    EXPECT_EQ(node.rank(), 2 + 2 * order);
    EXPECT_EQ(node.expr(), A);
    auto rebuilt = substitute(expression, A, B);
    EXPECT_EQ(rebuilt.get<tensor_isotropic_function>().derivative_order(),
              order);
    EXPECT_EQ(rebuilt.get<tensor_isotropic_function>().expr(), B);
    EXPECT_EQ(rebuilt.get().rank(), node.rank());
    EXPECT_EQ(expression, make_expression<tensor_isotropic_function>(
                              A, isotropic_kind::log, order));
    EXPECT_NE(expression, make_expression<tensor_isotropic_function>(
                              A, isotropic_kind::exp, order));
    EXPECT_NE(expression, make_expression<tensor_isotropic_function>(
                              A, isotropic_kind::log, order + 1));
    expression = diff(expression, A);
  }
  EXPECT_EQ(to_string(diff(log(A), A)), "log_derivative<1>(A)");
  EXPECT_NE(to_latex(diff(log(A), A)), to_latex(log(A)));
  EXPECT_THROW(
      std::ignore = make_expression<tensor_isotropic_function>(
          A, isotropic_kind::log, std::numeric_limits<std::size_t>::max()),
      invalid_expression_error);
}

TEST(IsotropicFn, ScalarChainRuleThroughSecondOrder) {
  using namespace isofn_detail;
  auto A = make_expression<tensor>("chain_A", 3, 2);
  auto s = make_expression<scalar>("chain_s");
  auto expression = log(A * s);
  auto first = diff(expression, s);
  auto second = diff(first, s);
  tensor_evaluator<double> ev;
  ev.set(A, data_from(T2{4.0, 0.3, 0.1, 0.3, 3.0, 0.0, 0.1, 0.0, 2.0}));
  ev.set_scalar(s, 2.0);
  auto identity = tmech::eval(tmech::eye<double, 3, 2>());
  EXPECT_TRUE(tmech::almost_equal(as_t<3, 2>(*ev.apply(first)),
                                  tmech::eval(identity * 0.5), 1e-11));
  EXPECT_TRUE(tmech::almost_equal(as_t<3, 2>(*ev.apply(second)),
                                  tmech::eval(identity * -0.25), 1e-11));
}

TEST(IsotropicFn, ExplicitDividedDifferenceTangentRemainsAvailable) {
  using namespace isofn_detail;
  auto A = make_expression<tensor>("explicit_A", 3, 2);
  tensor_evaluator<double> ev;
  ev.set(A, data_from(T2{2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0}));
  for (auto kind :
       {isotropic_kind::log, isotropic_kind::exp, isotropic_kind::sqrt}) {
    auto native = make_expression<tensor_isotropic_function>(A, kind, 1);
    EXPECT_TRUE(tmech::almost_equal(
        as_t<3, 4>(*ev.apply(native)),
        as_t<3, 4>(*ev.apply(isotropic_tangent(A, kind))), 1e-11));
  }
}

// The explicit expansion of the second derivative is NaN at repeated
// eigenvalues; the native order must stay finite and reach f'' there.
TEST(IsotropicFn, NativeSecondDerivativeAtRepeatedEigenvalues) {
  using namespace isofn_detail;
  auto A = make_expression<tensor>("repeated_A", 3, 2);
  tensor_evaluator<double> ev;
  ev.set(A, data_from(T2{2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0}));
  struct Case {
    isotropic_kind kind;
    double second_at_two;
  };
  for (auto const &test :
       {Case{isotropic_kind::log, -0.25},
        Case{isotropic_kind::exp, std::exp(2.0)},
        Case{isotropic_kind::sqrt, -0.25 * std::pow(2.0, -1.5)}}) {
    auto second = make_expression<tensor_isotropic_function>(A, test.kind, 2);
    auto result = ev.apply(second);
    auto const &value = as_t<3, 6>(*result);
    for (std::size_t i = 0; i < 729; ++i)
      ASSERT_TRUE(std::isfinite(value.raw_data()[i]))
          << "kind=" << static_cast<int>(test.kind) << " component " << i;
    EXPECT_NEAR(value(0, 0, 0, 0, 0, 0), test.second_at_two, 1e-11)
        << "kind=" << static_cast<int>(test.kind);
    EXPECT_NEAR(value(1, 1, 1, 1, 1, 1), test.second_at_two, 1e-11)
        << "kind=" << static_cast<int>(test.kind);
  }
}

// ─── Value: diagonal exact ─────────────────────────────────────────────
TEST(IsotropicFn, DiagonalValues) {
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 9.0};
  ev.set(A, data_from(A_val));

  auto s = ev.apply(sqrt(A));
  EXPECT_TRUE(tmech::almost_equal(as_t<3, 2>(*s), T2{2, 0, 0, 0, 1, 0, 0, 0, 3},
                                  1e-10));
  auto l = ev.apply(log(A));
  EXPECT_TRUE(tmech::almost_equal(
      as_t<3, 2>(*l), T2{std::log(4.0), 0, 0, 0, 0, 0, 0, 0, std::log(9.0)},
      1e-10));
  auto e = ev.apply(exp(A));
  EXPECT_TRUE(tmech::almost_equal(
      as_t<3, 2>(*e),
      T2{std::exp(4.0), 0, 0, 0, std::exp(1.0), 0, 0, 0, std::exp(9.0)}, 1e-9));
}

// ─── Value: round-trips (non-diagonal SPD) ─────────────────────────────
TEST(IsotropicFn, RoundTrips) {
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {4.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 2.0};
  ev.set(A, data_from(A_val));

  auto explog = ev.apply(exp(log(A)));
  EXPECT_TRUE(tmech::almost_equal(as_t<3, 2>(*explog), A_val, 1e-9));
  auto S = sqrt(A);
  auto sq = ev.apply(inner_product(S, sequence{2}, S, sequence{1}));
  EXPECT_TRUE(tmech::almost_equal(as_t<3, 2>(*sq), A_val, 1e-9));
}

// ─── Tangent (distinct eigenvalues) matches finite differences ─────────
TEST(IsotropicFn, LogTangentDistinctMatchesFD) {
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {4.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 2.0}; // eigs ~ {2,2.38,4.62}
  T2 H;
  H = {0.1, 0.2, 0.0, 0.2, 0.3, 0.1, 0.0, 0.1, 0.15};

  auto dL = diff(log(A), A);
  ASSERT_TRUE(dL.is_valid());
  EXPECT_EQ(dL.get().rank(), std::size_t{4});

  ev.set(A, data_from(A_val));
  auto D_data = ev.apply(dL);
  auto analytic = tmech::eval(tmech::dcontract(as_t<3, 4>(*D_data), H));

  const double t = 1e-6;
  ev.set(A, data_from(T2{tmech::eval(A_val + t * H)}));
  auto Lp = ev.apply(log(A));
  auto Lp_t = as_t<3, 2>(*Lp);
  ev.set(A, data_from(T2{tmech::eval(A_val - t * H)}));
  auto Lm = ev.apply(log(A));
  auto fd = tmech::eval((Lp_t - as_t<3, 2>(*Lm)) / (2.0 * t));
  EXPECT_TRUE(tmech::almost_equal(analytic, fd, 1e-6));
}

// ─── THE payoff: tangent stays finite & correct at COINCIDENT eigenvalues.
// A = [[3,1,1],[1,3,1],[1,1,3]] has eigenvalues {2, 2, 5} (2 doubled). log(A)
// is smooth, so d log(A)/dA is finite — but the naive 1/(λᵢ−λⱼ) form is nan
// here. Checked against a closed-form built from the invariant spectral
// projectors (λ=5 direction (1,1,1)/√3 ⇒ E₂ = ⅓·ones, P = I − E₂), so the
// reference is independent of the arbitrary eigenvector split in the
// degenerate subspace. A finite-difference reference is unreliable at exact
// degeneracy (log(A±tH) has an ill-conditioned E₀−E₁ component).
TEST(IsotropicFn, LogTangentCoincidentClosedForm) {
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {3.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 3.0};
  T2 H;
  H = {0.1, 0.2, 0.05, 0.2, 0.3, 0.1, 0.05, 0.1, 0.15};

  auto dL = diff(log(A), A);
  ev.set(A, data_from(A_val));
  auto D_data = ev.apply(dL);
  auto analytic = tmech::eval(tmech::dcontract(as_t<3, 4>(*D_data), H));

  // Finite — the whole point of the divided-difference guard.
  for (std::size_t i = 0; i < 9; ++i)
    ASSERT_TRUE(std::isfinite(analytic.raw_data()[i])) << "component " << i;

  // Closed form: 0.5·PHP + dd·(P H E₂ + E₂ H P) + 0.2·E₂ H E₂,
  // with 0.5 = log'(2), 0.2 = log'(5), dd = (log2−log5)/(2−5).
  const double u = 1.0 / 3.0;
  T2 E2{u, u, u, u, u, u, u, u, u};
  T2 I = tmech::eval(tmech::eye<double, 3, 2>());
  T2 P = tmech::eval(I - E2);
  const double dd = (std::log(2.0) - std::log(5.0)) / (2.0 - 5.0);
  auto mm = [&](T2 const &X, T2 const &Y) { return tmech::eval(X * H * Y); };
  auto expected = tmech::eval(0.5 * mm(P, P) + dd * (mm(P, E2) + mm(E2, P)) +
                              0.2 * mm(E2, E2));
  EXPECT_TRUE(tmech::almost_equal(analytic, expected, 1e-10));
}

// ─── Fully coincident: d log(2I)/dA : H = H/2 (closed form) ─────────────
TEST(IsotropicFn, LogTangentFullyCoincident) {
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0}; // 2·I, eigs {2,2,2}
  T2 H;
  H = {0.1, 0.2, 0.05, 0.2, 0.3, 0.1, 0.05, 0.1, 0.15}; // symmetric

  auto dL = diff(log(A), A);
  ev.set(A, data_from(A_val));
  auto D_data = ev.apply(dL);
  auto analytic = tmech::eval(tmech::dcontract(as_t<3, 4>(*D_data), H));
  // log'(2) = 1/2, isotropic ⇒ tangent : H = (1/2) H for symmetric H.
  EXPECT_TRUE(tmech::almost_equal(analytic, tmech::eval(0.5 * H), 1e-10));
}

// ─── Per-pair relative tolerance: distinct SMALL eigenvalues stay distinct
TEST(IsotropicFn, TangentRelativeToleranceDistinctSmall) {
  // A = diag(1e-8, 2e-8, 5). The pair {1e-8, 2e-8} is genuinely distinct but
  // tiny; a global sqrt(eps)·max|λ| tolerance would falsely merge it and use
  // f'(λ)=1e8, while the correct divided difference is ~6.9e7. Diagonal ⇒
  // eigenvectors are the axes (no ill-conditioning), so the (0,1) coefficient
  // is exact and checkable in closed form.
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {1e-8, 0, 0, 0, 2e-8, 0, 0, 0, 5};
  ev.set(A, data_from(A_val));
  T2 H;
  H = {0, 1, 0, 1, 0, 0, 0, 0, 0}; // only the (0,1) symmetric off-diagonal
  auto D_data = ev.apply(diff(log(A), A));
  auto res = tmech::eval(tmech::dcontract(as_t<3, 4>(*D_data), H));

  const double dd01 = (std::log(1e-8) - std::log(2e-8)) / (1e-8 - 2e-8);
  EXPECT_NEAR(res.raw_data()[1], dd01, std::abs(dd01) * 1e-9); // ≈ 6.93e7
  EXPECT_GT(std::abs(res.raw_data()[1] - 1e8), 1e6); // NOT f'(1e-8)=1e8
}

// ─── Minor-symmetry: tangent : H == tangent : sym(H) ───────────────────
TEST(IsotropicFn, TangentMinorSymmetric) {
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {4.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 2.0}; // distinct, SPD
  ev.set(A, data_from(A_val));
  T2 Hns; // non-symmetric
  Hns = {0.1, 0.3, 0.2, 0.0, 0.4, 0.5, 0.6, 0.1, 0.2};

  auto D_data = ev.apply(diff(log(A), A));
  auto const &D = as_t<3, 4>(*D_data);
  auto with_H = tmech::eval(tmech::dcontract(D, Hns));
  auto Hsym = tmech::eval(0.5 * (Hns + tmech::trans(Hns)));
  auto with_Hsym = tmech::eval(tmech::dcontract(D, Hsym));
  EXPECT_TRUE(tmech::almost_equal(with_H, with_Hsym, 1e-12));
}

// ─── Higher-order differentiation: d²(...)/dA² via the dd primitive ────
// g = trace(log(A)) = log det(A), so dg/dA = inv(A) (closed form) and
// d²g/dA² exercises differentiating the divided-difference tangent. That
// the second derivative even builds (no not_implemented) is the point.
TEST(IsotropicFn, SecondDerivativeViaTraceLog) {
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {4.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 2.0}; // distinct, SPD
  T2 H;
  H = {0.1, 0.2, 0.0, 0.2, 0.3, 0.1, 0.0, 0.1, 0.15};

  auto g = trace(log(A)); // t2s scalar
  auto dg = diff(g, A);   // rank-2 tensor
  auto d2g = diff(dg, A); // rank-4 — SECOND derivative via divided diffs
  ASSERT_TRUE(d2g.is_valid());
  EXPECT_EQ(d2g.get().rank(), std::size_t{4});

  // dg/dA == inv(A).
  ev.set(A, data_from(A_val));
  auto dg_data = ev.apply(dg);
  auto inv_num = tmech::eval(tmech::inv(tmech::sym(A_val)));
  EXPECT_TRUE(tmech::almost_equal(as_t<3, 2>(*dg_data), inv_num, 1e-9));

  // d²g/dA² : H  vs  central FD of dg/dA along H.
  auto d2_data = ev.apply(d2g);
  auto analytic = tmech::eval(tmech::dcontract(as_t<3, 4>(*d2_data), H));
  const double t = 1e-6;
  ev.set(A, data_from(T2{tmech::eval(A_val + t * H)}));
  auto dgp_data = ev.apply(dg);
  auto dgp = as_t<3, 2>(*dgp_data);
  ev.set(A, data_from(T2{tmech::eval(A_val - t * H)}));
  auto dgm_data = ev.apply(dg);
  auto fd = tmech::eval((dgp - as_t<3, 2>(*dgm_data)) / (2.0 * t));
  EXPECT_TRUE(tmech::almost_equal(analytic, fd, 1e-6));
}

// ─── Third-order differentiation: d³(trace log A)/dA³ ──────────────────
// The compact native third derivative also composes through trace and the
// generic product rule. Contract with H and compare to central differences
// of the second derivative.
TEST(IsotropicFn, ThirdDerivativeViaTraceLog) {
  using namespace isofn_detail;
  tensor_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {4.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 2.0}; // distinct, SPD
  T2 H;
  H = {0.1, 0.2, 0.0, 0.2, 0.3, 0.1, 0.0, 0.1, 0.15};

  auto g = trace(log(A));  // t2s scalar
  auto dg = diff(g, A);    // rank-2
  auto d2g = diff(dg, A);  // rank-4
  auto d3g = diff(d2g, A); // rank-6 — THIRD derivative via divided diffs
  ASSERT_TRUE(d3g.is_valid());
  EXPECT_EQ(d3g.get().rank(), std::size_t{6});

  // d³g/dA³ : H  vs  central FD of d²g/dA² along H (both rank-4).
  ev.set(A, data_from(A_val));
  auto d3_data = ev.apply(d3g);
  auto analytic = tmech::eval(tmech::dcontract(as_t<3, 6>(*d3_data), H));
  const double t = 1e-5;
  ev.set(A, data_from(T2{tmech::eval(A_val + t * H)}));
  auto d2p = as_t<3, 4>(*ev.apply(d2g));
  ev.set(A, data_from(T2{tmech::eval(A_val - t * H)}));
  auto fd = tmech::eval((d2p - as_t<3, 4>(*ev.apply(d2g))) / (2.0 * t));
  EXPECT_TRUE(tmech::almost_equal(analytic, fd, 1e-5));
}

// ─── The dd primitive at a confluent (triple) point, checked directly ──
// [log; λ,λ,λ] = log''(λ)/2!. At λ=2 that is (−1/4)/2 = −0.125 — the value
// that the third derivative above rides on. Evaluating the node with a
// three-fold repeated index exercises the coincidence collapse for a span of
// length 2 (not just a pair), independently of the tangent assembly.
TEST(IsotropicFn, DividedDifferenceTriplePoint) {
  using namespace isofn_detail;
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  T2 A_val;
  A_val = {2.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 7.0}; // λ₀=2 distinct
  ev.set(A, data_from(A_val));

  // [log; λ₀,λ₀,λ₀] with λ₀=2  ⇒  log''(2)/2 = -1/8.
  auto ddd = make_expression<tensor_to_scalar_divided_difference>(
      A, isotropic_kind::log, std::vector<std::size_t>{0, 0, 0});
  EXPECT_NEAR(ev.apply(ddd), -0.125, 1e-12);

  // [log; λ₀,λ₀] = log'(2) = 1/2 (the diagonal tangent coefficient).
  auto dd2 = make_expression<tensor_to_scalar_divided_difference>(
      A, isotropic_kind::log, std::vector<std::size_t>{0, 0});
  EXPECT_NEAR(ev.apply(dd2), 0.5, 1e-12);
}

// ─── Spectral cache ────────────────────────────────────────────────────
// A slot whose key matches but whose components differ (a hash collision)
// must miss.
TEST(SpectralCache, KeyCollisionIsAMiss) {
  using namespace isofn_detail;
  T2 A_val{2.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 7.0};
  T2 B_val{3.0, 1.0, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 6.0};
  spectral::detail::decomposition_slot<double, 3> slot;
  slot.components = A_val;
  slot.key = spectral::detail::content_hash(A_val);
  slot.valid = true;
  EXPECT_TRUE(slot.hit(slot.key, A_val));
  EXPECT_FALSE(slot.hit(slot.key, B_val));
}

// Divided differences and eigenvalues of two tensors, interleaved through the
// shared single-slot cache, each see their own decomposition.
TEST(SpectralCache, InterleavedTensorsStayCorrect) {
  using namespace isofn_detail;
  tensor_to_scalar_evaluator<double> ev;
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  ev.set(A, data_from(T2{2.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 7.0}));
  ev.set(B, data_from(T2{1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0}));
  auto ddA = make_expression<tensor_to_scalar_divided_difference>(
      A, isotropic_kind::log, std::vector<std::size_t>{0, 2});
  auto ddB = make_expression<tensor_to_scalar_divided_difference>(
      B, isotropic_kind::log, std::vector<std::size_t>{0, 2});
  const double expA = (std::log(7.0) - std::log(2.0)) / 5.0;
  const double expB = (std::log(4.0) - std::log(1.0)) / 3.0;
  EXPECT_NEAR(ev.apply(ddA), expA, 1e-12);
  EXPECT_NEAR(ev.apply(ddB), expB, 1e-12);
  EXPECT_NEAR(ev.apply(eigen_decomposition(A).value(2)), 7.0, 1e-12);
  EXPECT_NEAR(ev.apply(ddB), expB, 1e-12);
  EXPECT_NEAR(ev.apply(ddA), expA, 1e-12);
}

// Integration regressions for the shared numerical runtime. Existing tests
// above independently check the log tangent through third order; these cover
// the CAS-to-tmech boundary and the other scalar-function dispatches.
namespace isofn_detail {

template <std::size_t Dim> void shared_runtime_equivalence() {
  using Matrix = tmech::tensor<double, Dim, 2>;
  auto A = make_expression<tensor>("shared_A", Dim, 2);
  tensor_evaluator<double> ev;
  tensor_to_scalar_evaluator<double> scalar_ev;
  for (double gap : {0.0, 1e-10, 0.75}) {
    Matrix input;
    for (std::size_t i = 0; i < Dim; ++i)
      input(i, i) = 2.0 + (i == 0 ? 0.0 : gap * static_cast<double>(i));
    // Add a skew part: the public spectral contract evaluates sym(A).
    input(0, 1) = 0.125;
    input(1, 0) = -0.125;
    auto data = std::make_shared<tensor_data<double, Dim, 2>>();
    data->data() = input;
    ev.set(A, data);
    scalar_ev.set(A, data);
    auto direct =
        tmech::eigen_decomposition(tmech::sym(input)).decompose_ascending();
    auto const &cached = spectral::cached_decompose(input);
    for (std::size_t i = 0; i < Dim; ++i) {
      EXPECT_DOUBLE_EQ(cached.eigenvalues[i], direct.eigenvalues[i]);
      EXPECT_TRUE(tmech::almost_equal(
          tmech::eval(
              tmech::otimes(cached.eigenvectors[i], cached.eigenvectors[i])),
          tmech::eval(
              tmech::otimes(direct.eigenvectors[i], direct.eigenvectors[i])),
          1e-13));
    }
    for (auto kind :
         {isotropic_kind::log, isotropic_kind::exp, isotropic_kind::sqrt}) {
      auto expression = kind == isotropic_kind::log   ? log(A)
                        : kind == isotropic_kind::exp ? exp(A)
                                                      : sqrt(A);
      iso_detail::with_numerical_function(kind, [&](auto function) {
        Matrix expected;
        for (std::size_t i = 0; i < Dim; ++i)
          expected +=
              tmech::isotropic_scalar_derivative(function,
                                                 direct.eigenvalues[i], 0) *
              tmech::otimes(direct.eigenvectors[i], direct.eigenvectors[i]);
        EXPECT_TRUE(tmech::almost_equal(as_t<Dim, 2>(*ev.apply(expression)),
                                        expected, 1e-12));
        // A repeated index and an unsorted index list exercise the symbolic
        // node's eigenpair ordering without changing its stored indices.
        std::vector<std::size_t> indices{Dim - 1, 0, 0, 1};
        std::vector<double> points;
        for (auto index : indices)
          points.push_back(direct.eigenvalues[index]);
        auto dd = make_expression<tensor_to_scalar_divided_difference>(A, kind,
                                                                       indices);
        EXPECT_DOUBLE_EQ(scalar_ev.apply(dd),
                         tmech::confluent_divided_difference(function, points));
        auto fifth = make_expression<tensor_to_scalar_divided_difference>(
            A, kind, std::vector<std::size_t>(6, 0));
        EXPECT_DOUBLE_EQ(
            scalar_ev.apply(fifth),
            tmech::confluent_derivative(function, direct.eigenvalues[0], 5));
      });
    }
  }
}
} // namespace isofn_detail

TEST(IsotropicFn, SharedRuntimeEquivalence2D) {
  isofn_detail::shared_runtime_equivalence<2>();
}

TEST(IsotropicFn, SharedRuntimeEquivalence3D) {
  isofn_detail::shared_runtime_equivalence<3>();
}

// The previous pinned tmech normalized the 2D diagonal spectrum without
// restoring its scale. This pins the corrected shared-runtime behavior to an
// independent analytic reference, rather than only comparing two adapters.
TEST(IsotropicFn, TwoDimensionalScaledIdentityHasCorrectSpectrumAndLog) {
  using Matrix = tmech::tensor<double, 2, 2>;
  auto A = make_expression<tensor>("two_I", 2, 2);
  auto data = std::make_shared<tensor_data<double, 2, 2>>();
  data->data() = Matrix{2.0, 0.0, 0.0, 2.0};
  tensor_to_scalar_evaluator<double> scalar_ev;
  scalar_ev.set(A, data);
  EXPECT_DOUBLE_EQ(scalar_ev.apply(eigen_decomposition(A).value(0)), 2.0);
  EXPECT_DOUBLE_EQ(scalar_ev.apply(eigen_decomposition(A).value(1)), 2.0);
  tensor_evaluator<double> ev;
  ev.set(A, data);
  Matrix expected{std::log(2.0), 0.0, 0.0, std::log(2.0)};
  EXPECT_TRUE(tmech::almost_equal(isofn_detail::as_t<2, 2>(*ev.apply(log(A))),
                                  expected, 1e-13));
}

TEST(IsotropicFn, ExpAndSqrtTangentsAcrossSpectralMultiplicities) {
  using namespace isofn_detail;
  auto A = make_expression<tensor>("fd_A", 3, 2);
  tensor_evaluator<double> ev;
  T2 H{0.1, 0.2, 0.05, 0.2, 0.3, 0.1, 0.05, 0.1, 0.15};
  for (double gap : {0.0, 1e-10, 0.75}) {
    T2 input{2.0, 0, 0, 0, 2.0 + gap, 0, 0, 0, 2.0 + 2.0 * gap};
    for (auto kind : {isotropic_kind::exp, isotropic_kind::sqrt}) {
      auto expression = kind == isotropic_kind::exp ? exp(A) : sqrt(A);
      auto derivative = diff(expression, A);
      ASSERT_TRUE(derivative.is_valid());
      ev.set(A, data_from(input));
      auto analytic =
          tmech::eval(tmech::dcontract(as_t<3, 4>(*ev.apply(derivative)), H));
      double const step = 1e-5;
      ev.set(A, data_from(T2{tmech::eval(input + step * H)}));
      T2 plus = as_t<3, 2>(*ev.apply(expression));
      ev.set(A, data_from(T2{tmech::eval(input - step * H)}));
      T2 minus = as_t<3, 2>(*ev.apply(expression));
      auto finite_difference = tmech::eval((plus - minus) / (2.0 * step));
      EXPECT_TRUE(tmech::almost_equal(analytic, finite_difference, 1e-5))
          << "gap=" << gap << " kind=" << static_cast<int>(kind);
    }
  }
}

// Closed-form checks independently constrain dispatch, derivative order and the
// factorial normalization at a confluent point, including higher orders.
TEST(IsotropicFn, ScalarFunctionDispatchMatchesClosedForms) {
  struct Case {
    isotropic_kind kind;
    double value, first, second, fifth;
  };
  for (auto const &test :
       {Case{isotropic_kind::log, std::log(4.0), 0.25, -0.0625, 24.0 / 1024.0},
        Case{isotropic_kind::exp, std::exp(4.0), std::exp(4.0), std::exp(4.0),
             std::exp(4.0)},
        Case{isotropic_kind::sqrt, 2.0, 0.25, -1.0 / 32.0, 105.0 / 16384.0}}) {
    EXPECT_DOUBLE_EQ(iso_detail::apply_f(test.kind, 4.0), test.value);
    EXPECT_DOUBLE_EQ(iso_detail::apply_fderiv(test.kind, 4.0, 1), test.first);
    EXPECT_DOUBLE_EQ(iso_detail::apply_fderiv(test.kind, 4.0, 2), test.second);
    EXPECT_DOUBLE_EQ(iso_detail::apply_fderiv(test.kind, 4.0, 5), test.fifth);
    EXPECT_DOUBLE_EQ(
        iso_detail::confluent_dd(test.kind, std::vector<double>(6, 4.0)),
        test.fifth / 120.0);
  }
  EXPECT_TRUE(std::isnan(iso_detail::apply_f(isotropic_kind::log, -1.0)));
  EXPECT_TRUE(std::isnan(iso_detail::apply_f(isotropic_kind::sqrt, -1.0)));
  EXPECT_THROW(iso_detail::apply_f(static_cast<isotropic_kind>(99), 4.0),
               evaluation_error);
}

// tmech's native derivatives are noexcept and return NaN for a nonfinite
// input, so the CAS evaluator must reject it before calling them.
TEST(IsotropicFn, NativeNumericalErrorsUseCasEvaluationError) {
  auto A = make_expression<tensor>("nonfinite_A", 2, 2);
  auto data = std::make_shared<tensor_data<double, 2, 2>>();
  data->data() = tmech::tensor<double, 2, 2>{
      std::numeric_limits<double>::infinity(), 0.0, 0.0, 2.0};
  tensor_evaluator<double> ev;
  ev.set(A, data);
  auto expression = diff(log(A), A);
  for (std::size_t order = 1; order <= 3; ++order) {
    EXPECT_THROW(std::ignore = ev.apply(expression), evaluation_error)
        << "order=" << order;
    expression = diff(expression, A);
  }
}

// The 3D eigensolver drops a NaN off-diagonal and returns the finite spectrum
// {1, 2, 3}, so the evaluator must check the input, not the eigenvalues.
TEST(IsotropicFn, NativeDerivativeRejectsNanOffDiagonal3D) {
  using namespace isofn_detail;
  double const nan = std::numeric_limits<double>::quiet_NaN();
  auto A = make_expression<tensor>("nan_offdiag_A", 3, 2);
  tensor_evaluator<double> ev;
  ev.set(A, data_from(T2{1.0, nan, 0.0, nan, 2.0, 0.0, 0.0, 0.0, 3.0}));
  auto expression = diff(log(A), A);
  for (std::size_t order = 1; order <= 3; ++order) {
    EXPECT_THROW(std::ignore = ev.apply(expression), evaluation_error)
        << "order=" << order;
    expression = diff(expression, A);
  }
}

TEST(IsotropicFn, InvalidSharedDividedDifferenceUsesCasEvaluationError) {
  EXPECT_THROW(iso_detail::confluent_dd<double>(isotropic_kind::log, {}),
               evaluation_error);
  for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(iso_detail::confluent_dd(isotropic_kind::log,
                                          std::vector<double>{invalid}),
                 evaluation_error);
    EXPECT_THROW(
        iso_detail::confluent_dd(isotropic_kind::sqrt,
                                 std::vector<double>{2.0, invalid, 3.0}),
        evaluation_error);
  }
}

TEST(SpectralCache, InPlaceInputChangesInvalidateSharedDecomposition) {
  using namespace isofn_detail;
  T2 input{2.0, 0, 0, 0, 3.0, 0, 0, 0, 5.0};
  auto first = spectral::cached_decompose(input);
  input(0, 0) = 7.0;
  auto changed = spectral::cached_decompose(input);
  EXPECT_DOUBLE_EQ(first.eigenvalues[0], 2.0);
  EXPECT_DOUBLE_EQ(changed.eigenvalues[0], 3.0);
  EXPECT_DOUBLE_EQ(changed.eigenvalues[2], 7.0);
  T2 reconstructed;
  for (std::size_t i = 0; i < 3; ++i)
    reconstructed +=
        changed.eigenvalues[i] *
        tmech::otimes(changed.eigenvectors[i], changed.eigenvectors[i]);
  EXPECT_TRUE(tmech::almost_equal(reconstructed, input, 1e-12));
  // Restoring the original contents must not retain the changed spectrum.
  input(0, 0) = 2.0;
  auto restored = spectral::cached_decompose(input);
  for (std::size_t i = 0; i < 3; ++i)
    EXPECT_DOUBLE_EQ(restored.eigenvalues[i], first.eigenvalues[i]);
}

// ─── Printing ──────────────────────────────────────────────────────────
TEST(IsotropicFn, Printing) {
  auto A = make_expression<tensor>("A", 3, 2);
  EXPECT_EQ(to_string(log(A)), "log(A)");
  EXPECT_EQ(to_string(exp(A)), "exp(A)");
  EXPECT_EQ(to_string(sqrt(A)), "sqrt(A)");
}

} // namespace numsim::cas

#endif // ISOTROPICTENSORFUNCTIONTEST_H
