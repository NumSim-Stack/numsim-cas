#ifndef PROJECTEDPRODUCTDIFFTEST_H
#define PROJECTEDPRODUCTDIFFTEST_H

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

namespace numsim::tenscas {

namespace projected_product_test {

using tensor_t = expression_holder<tensor_expression>;
using t2s_t = expression_holder<tensor_to_scalar_expression>;

// The projections and tensor-to-scalar functions the products are built from.
inline std::vector<std::pair<std::string, std::function<tensor_t(tensor_t)>>>
projections() {
  return {{"A", [](tensor_t a) { return a; }},
          {"sym", [](tensor_t a) { return sym(a); }},
          {"skew", [](tensor_t a) { return skew(a); }},
          {"dev", [](tensor_t a) { return dev(a); }},
          {"vol", [](tensor_t a) { return vol(a); }},
          {"trans", [](tensor_t a) { return trans(a); }}};
}

inline std::vector<std::pair<std::string, std::function<t2s_t(tensor_t)>>>
functions() {
  return {{"det", [](tensor_t a) { return det(a); }},
          {"trace", [](tensor_t a) { return trace(a); }},
          {"norm", [](tensor_t a) { return norm(a); }}};
}

// A non-symmetric point with nonzero symmetric, skew, deviatoric and
// volumetric parts, away from the kink of norm.
template <std::size_t Dim> tmech::tensor<double, Dim, 2> point();
template <> inline tmech::tensor<double, 2, 2> point<2>() {
  return {1.3, 0.4, -0.7, 2.1};
}
template <> inline tmech::tensor<double, 3, 2> point<3>() {
  return {1.3, 0.4, -0.7, 0.2, 2.1, 0.5, 0.9, -0.3, 1.7};
}

// diff(e, A) at the point against a central difference of e; an empty
// string if they agree, otherwise what went wrong. For a skew variable the
// point and the perturbations are projected onto the skew tensors. `nonzero`
// tells whether the central difference has an entry other than 0.
template <std::size_t Dim>
std::string check_derivative(t2s_t const &e, tensor_t const &A,
                             bool skew_variable = false,
                             bool *nonzero = nullptr) {
  auto const project = [skew_variable](tmech::tensor<double, Dim, 2> const &x) {
    return skew_variable ? tmech::tensor<double, Dim, 2>(tmech::skew(x)) : x;
  };
  auto const at = project(point<Dim>());
  auto data = std::make_shared<tensor_data<double, Dim, 2>>(at);
  try {
    auto const d = diff(e, A);
    tensor_evaluator<double> ev;
    ev.set(A, data);
    auto const symbolic = ev.apply(d);
    tensor_to_scalar_evaluator<double> t2s;
    t2s.set(A, data);
    auto const numeric = tmech::num_diff_central(
        [&](auto const &x) {
          data->data() = project(x);
          return t2s.apply(e);
        },
        at);
    auto const &s =
        static_cast<tensor_data<double, Dim, 2> const &>(*symbolic).data();
    double err = 0;
    for (std::size_t i = 0; i < Dim * Dim; ++i) {
      double const scale = std::max(1.0, std::abs(numeric.raw_data()[i]));
      err = std::max(err,
                     std::abs(s.raw_data()[i] - numeric.raw_data()[i]) / scale);
    }
    if (nonzero)
      *nonzero = std::any_of(numeric.raw_data(), numeric.raw_data() + Dim * Dim,
                             [](double v) { return std::abs(v) > 1e-6; });
    if (!(err < 1e-6))
      return "derivative differs from the central difference by " +
             std::to_string(err);
    return {};
  } catch (std::exception const &ex) {
    return std::string("throws: ") + ex.what();
  }
}

// Random products of two or three factors f(P(A)), from a fixed seed. The
// raw mt19937 sequence is portable; std distributions are not, hence `%`.
template <std::size_t Dim> void check_random_products(std::size_t count) {
  auto const A = make_expression<tensor>("A", Dim, 2);
  auto const P = projections();
  auto const F = functions();
  std::mt19937 gen(634);
  // products with a factor det(skew(A)), which is singular in odd dimensions,
  // and products whose derivative is not 0
  std::size_t singular = 0;
  std::size_t nonzero = 0;
  for (std::size_t n = 0; n < count; ++n) {
    std::size_t const factors = 2 + gen() % 2;
    t2s_t e;
    std::string name;
    for (std::size_t k = 0; k < factors; ++k) {
      auto const &[pn, p] = P[gen() % P.size()];
      auto const &[fn, f] = F[gen() % F.size()];
      auto factor = f(p(A));
      e = e.is_valid() ? e * factor : factor;
      name += (k ? " * " : "") + fn + "(" + pn + "(A))";
      singular += Dim % 2 != 0 && fn == "det" && pn == "skew" ? 1 : 0;
    }
    bool has_value = false;
    auto const failure = check_derivative<Dim>(e, A, false, &has_value);
    EXPECT_TRUE(failure.empty())
        << "dim " << Dim << ": " << name << ": " << failure;
    nonzero += has_value ? 1 : 0;
  }
  // the sample covers the singular class (odd dimensions) and is not
  // dominated by derivatives that are 0
  if constexpr (Dim % 2 != 0) {
    EXPECT_GT(singular, 0u);
  }
  EXPECT_GT(nonzero, count / 2);
}

} // namespace projected_product_test

// det(skew(A)) is 0 in 3D, so the derivative of det(skew(A)) * B is 0. It
// used to throw: the derivative of det built inv(trans(skew(A))), which the
// inv factory rejects as singular.
TEST(ProjectedProductDiff, DeterminantOfSkewTimesTensorHasZeroDerivative) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const e = det(skew(A)) * B;
  expression_holder<tensor_expression> d;
  ASSERT_NO_THROW(d = diff(e, A));
  ASSERT_EQ(d.get().rank(), 4u);

  auto const at = projected_product_test::point<3>();
  auto A_data = std::make_shared<tensor_data<double, 3, 2>>(at);
  auto B_data =
      std::make_shared<tensor_data<double, 3, 2>>(tmech::tensor<double, 3, 2>{
          0.5, -1.2, 0.3, 2.0, 0.1, -0.4, 0.7, 0.6, 1.1});
  tensor_evaluator<double> ev;
  ev.set(A, A_data);
  ev.set(B, B_data);
  auto const symbolic = ev.apply(d);
  auto const numeric = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(
      [&](auto const &x) {
        A_data->data() = x;
        auto const value = ev.apply(e);
        return tmech::tensor<double, 3, 2>(
            static_cast<tensor_data<double, 3, 2> const &>(*value).data());
      },
      at);
  auto const &s =
      static_cast<tensor_data<double, 3, 4> const &>(*symbolic).data();
  for (std::size_t i = 0; i < 81; ++i) {
    EXPECT_EQ(s.raw_data()[i], 0.0) << "entry " << i;
    EXPECT_NEAR(numeric.raw_data()[i], 0.0, 1e-8) << "entry " << i;
  }
}

// det of a singular operand differentiates to 0, also with respect to a
// scalar. det folds these operands to 0 when it is built; a det node that
// bypasses the factory still meets the visitors' check. In 2D
// det(skew(A)) = a^2 keeps its derivative.
TEST(ProjectedProductDiff, DeterminantOfASkewFactorHasZeroDerivative) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto W = make_expression<tensor>("W", 3, 2);
  W.assumption(Skew{});
  auto const x = make_expression<scalar>("x");
  for (auto e : {det(sym(A) * skew(A)) * norm(A), det(-skew(A)) * trace(A),
                 det(trans(A) - A)}) {
    SCOPED_TRACE(to_string(e));
    EXPECT_EQ(projected_product_test::check_derivative<3>(e, A), "");
  }
  EXPECT_EQ(
      projected_product_test::check_derivative<3>(det(W) * norm(W), W, true),
      "");

  // unfolded det nodes: the derivative guard, tensor and scalar argument
  // the node itself: inner_product() builds this contraction as a product
  auto ip = make_expression<inner_product_wrapper>(sym(A), sequence{2}, skew(A),
                                                   sequence{1});
  ASSERT_TRUE(is_same<inner_product_wrapper>(ip)) << to_string(ip);
  for (auto operand : {skew(A), ip}) {
    expression_holder<tensor_to_scalar_expression> raw =
        make_expression<tensor_det>(operand);
    SCOPED_TRACE(to_string(raw));
    ASSERT_TRUE(is_same<tensor_det>(raw));
    EXPECT_EQ(projected_product_test::check_derivative<3>(raw * norm(A), A),
              "");
  }
  expression_holder<tensor_to_scalar_expression> raw_x =
      make_expression<tensor_det>(skew(A + x * B));
  expression_holder<tensor_to_scalar_expression> ds;
  ASSERT_NO_THROW(ds = diff(raw_x, x));
  auto data = std::make_shared<tensor_data<double, 3, 2>>(
      projected_product_test::point<3>());
  tensor_to_scalar_evaluator<double> ev;
  ev.set(A, data);
  ev.set(B, data);
  ev.set_scalar(x, 0.5);
  EXPECT_EQ(ev.apply(ds), 0.0) << to_string(ds);

  auto const A2 = make_expression<tensor>("A", 2, 2);
  EXPECT_EQ(projected_product_test::check_derivative<2>(det(skew(A2)), A2), "");
}

// det of a provably singular operand folds to 0 in odd dimensions, by the
// predicate inv rejects with. The fold reads the facts present when det is
// built; a symbol takes no new fact once it is an operand (seal on first use).
TEST(ProjectedProductDiff, DeterminantOfASkewFactorFoldsToZero) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto W = make_expression<tensor>("W", 3, 2);
  W.assumption(Skew{});
  auto const zero = make_expression<tensor_to_scalar_zero>();
  // the node itself: inner_product() builds this contraction as a product
  auto ip = make_expression<inner_product_wrapper>(sym(A), sequence{2}, skew(A),
                                                   sequence{1});
  ASSERT_TRUE(is_same<inner_product_wrapper>(ip)) << to_string(ip);
  auto const ipW = inner_product(B, sequence{2}, W, sequence{1});
  auto const ip_product =
      inner_product(sym(A), sequence{2}, skew(A), sequence{1});
  for (auto e : {skew(A), trans(A) - A, trans(A) + (-A), skew(A) + skew(B), ip,
                 ip_product, trans(ip), W, -W, trans(W), ipW}) {
    SCOPED_TRACE(to_string(e));
    EXPECT_TRUE(is_provably_singular(e));
    EXPECT_EQ(det(e), zero);
  }
  EXPECT_FALSE(is_same<tensor_to_scalar_zero>(det(skew(A) + B)));

  // assumed before det is built: folds; a fact after use is rejected
  auto V = make_expression<tensor>("V", 3, 2);
  [[maybe_unused]] auto const before = det(V);
  EXPECT_TRUE(is_same<tensor_det>(before));
  EXPECT_THROW(V.assumption(Skew{}), invalid_assumption_error);

  auto const A2 = make_expression<tensor>("A", 2, 2);
  auto W2 = make_expression<tensor>("W", 2, 2);
  W2.assumption(Skew{});
  for (auto e : {skew(A2), W2}) {
    SCOPED_TRACE(to_string(e));
    EXPECT_FALSE(is_provably_singular(e));
    EXPECT_TRUE(is_same<tensor_det>(det(e)));
  }
}

// The transpose of a provably singular operand is provably singular too, so
// inv rejects it as it rejects the operand itself.
TEST(ProjectedProductDiff, TransposeOfASkewFactorIsProvablySingular) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const ip = inner_product(B, sequence{2}, skew(A), sequence{1});
  for (auto e : {B * skew(A), ip}) {
    SCOPED_TRACE(to_string(e));
    EXPECT_TRUE(is_provably_singular(trans(e)));
    EXPECT_THROW([[maybe_unused]] auto i = inv(trans(e)),
                 invalid_expression_error);
  }
  EXPECT_FALSE(is_provably_singular(trans(B)));
  auto const B2 = make_expression<tensor>("B", 2, 2);
  auto const A2 = make_expression<tensor>("A", 2, 2);
  EXPECT_FALSE(is_provably_singular(trans(B2 * skew(A2))));
}

// Property: diff of random products of tensor-to-scalar functions of
// projected tensors does not throw and agrees with a central difference.
TEST(ProjectedProductDiff, RandomProductsAgreeWithCentralDifferences) {
  projected_product_test::check_random_products<2>(60);
  projected_product_test::check_random_products<3>(60);
}

} // namespace numsim::tenscas

#endif // PROJECTEDPRODUCTDIFFTEST_H
