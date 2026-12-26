#ifndef TENSORTOSCALARPRODUCTFORMTEST_H
#define TENSORTOSCALARPRODUCTFORMTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/data/tensor_data.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <ranges>
#include <string>

namespace numsim::cas {

namespace product_form_test {
using T = expression_holder<tensor_to_scalar_expression>;
using S = expression_holder<scalar_expression>;
using traits = domain_traits<tensor_to_scalar_expression>;
using rule = detail::rule_of<detail::wrapped_scalar_product, traits>;
inline auto c(auto v) { return make_scalar_constant(v); }
inline T w(S s) {
  return make_expression<tensor_to_scalar_scalar_wrapper>(std::move(s));
}

// The wrapped scalar factors of a product node.
inline long wrapped_factors(T const &e) {
  auto const &factors = e.template get<tensor_to_scalar_mul>().symbol_map();
  return std::ranges::count_if(factors | std::views::values, [](T const &f) {
    return is_same<tensor_to_scalar_scalar_wrapper>(f);
  });
}

// e at x, y and A = diag(a, 1, 1).
inline double value(T const &e, expression_holder<tensor_expression> const &A,
                    S const &x, double xv, S const &y, double yv, double a) {
  tmech::tensor<double, 3, 2> m;
  m(0, 0) = a;
  m(1, 1) = 1;
  m(2, 2) = 1;
  tensor_to_scalar_evaluator<double> ev;
  ev.set(A, std::make_shared<tensor_data<double, 3, 2>>(m));
  ev.set_scalar(x, xv);
  ev.set_scalar(y, yv);
  return ev.apply(e);
}
} // namespace product_form_test

// The rule of the wrapped scalars of a product: two join as scalars, the
// number, the sign and the sign of a sum go to the product, and without
// another factor the product is one wrapped scalar.
TEST(TensorToScalarProductForm, WrappedScalarProductRule) {
  using namespace product_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  EXPECT_NE(rule::classify(w(x)), nullptr);
  EXPECT_EQ(rule::classify(traits::make_constant(scalar_number{2})), nullptr);
  EXPECT_EQ(rule::classify(trace(A)), nullptr);
  EXPECT_TRUE(rule::set_aside(w(x)).has_value());
  EXPECT_FALSE(rule::set_aside(trace(A)).has_value());

  auto const joined = rule::match(w(x), w(y));
  ASSERT_TRUE(joined.has_value());
  EXPECT_EQ(joined->result, w(x * y));
  EXPECT_FALSE(rule::match(w(x), trace(A)).has_value());

  // parts: the number, the sign and the sign of a flipped sum
  auto const parts = rule::parts(w(c(-3) * x));
  ASSERT_EQ(parts.size(), 2u);
  EXPECT_EQ(parts[0], traits::make_constant(scalar_number{-3}));
  EXPECT_EQ(parts[1], w(x));
  EXPECT_EQ(rule::parts(w(x * y)).size(), 1u);
  bool const first_flips =
      detail::flipped_sum<domain_traits<scalar_expression>>(x - y).has_value();
  auto const flipped = first_flips ? x - y : y - x;
  auto const sum_parts = rule::parts(w(flipped));
  ASSERT_EQ(sum_parts.size(), 2u);
  EXPECT_EQ(sum_parts[0], traits::make_constant(scalar_number{-1}));
  EXPECT_EQ(sum_parts[1], w(-flipped));

  // whole: the numbers and the wrapped scalar as one, unless a number is 0
  auto const whole = rule::whole({scalar_number{2}}, w(x));
  ASSERT_TRUE(whole.has_value());
  EXPECT_EQ(*whole, w(c(2) * x));
  EXPECT_EQ(rule::whole({scalar_number{1}}, w(x)), w(x));
  EXPECT_FALSE(rule::whole({scalar_number{0.0}}, w(x)).has_value());
}

// A product holds one wrapped scalar without number or sign, however its
// operands are grouped, and wrapped scalars alone are one wrapped scalar.
TEST(TensorToScalarProductForm, OneWrappedScalarPerProduct) {
  using namespace product_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  auto const p = (x * t) * (y * d);
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(p));
  EXPECT_EQ(wrapped_factors(p), 1);
  EXPECT_EQ(p, w(x * y) * (t * d));
  EXPECT_EQ(p, (t * w(x)) * (d * w(y)));
  EXPECT_EQ(p, ((w(y) * t) * d) * w(x));
  EXPECT_EQ(to_string(p), to_string(w(x * y) * (t * d)));

  EXPECT_EQ(w(x) * w(y), w(x * y));
  EXPECT_EQ(traits::make_constant(scalar_number{2}) * w(x), w(c(2) * x));

  // the number and the sign of the scalar are the product's
  auto const scaled = w(c(-2) * x) * t;
  ASSERT_TRUE(is_same<tensor_to_scalar_negative>(scaled));
  auto const &body = scaled.get<tensor_to_scalar_negative>().expr();
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(body));
  EXPECT_EQ(body.get<tensor_to_scalar_mul>().coeff(),
            traits::make_constant(scalar_number{2}));
  EXPECT_TRUE(body.get<tensor_to_scalar_mul>().symbol_map().contains(w(x)));
  EXPECT_EQ(scaled, -(c(2) * (x * t)));
  // a wrapped sum gives its sign as a sum factor does
  EXPECT_EQ(w(x - y) * t, -(w(y - x) * t));
  EXPECT_NE(is_same<tensor_to_scalar_negative>(w(x - y) * t),
            is_same<tensor_to_scalar_negative>(w(y - x) * t));
}

// A wrapped scalar meets the one of a product whose factors are taken over
// whole: the two join, neither is dropped as a repeated factor.
TEST(TensorToScalarProductForm, WrappedScalarOfAnAdoptedProductJoins) {
  using namespace product_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  auto const twice = x * (x * t);
  EXPECT_EQ(twice, pow(x, 2) * t);
  EXPECT_EQ(twice, (x * t) * x);
  EXPECT_EQ(twice, w(x) * (w(x) * t));
  EXPECT_EQ(to_string(twice), "pow(x,2)*tr(A)");
  EXPECT_EQ((x * t) * (x * d), pow(x, 2) * (t * d));
  // the joined scalar meets a stored one of its own form
  EXPECT_EQ(x * (x * (pow(x, 2) * t)), pow(x, 4) * t);
  EXPECT_EQ((pow(x, 2) * t) * (x * (x * d)), pow(x, 4) * (t * d));
  for (double const xv : {-1.5, 0.0, 0.75, 3.0})
    for (double const a : {0.5, 2.0}) {
      double const tr = a + 2;
      EXPECT_DOUBLE_EQ(value(twice, A, x, xv, y, 1, a), xv * xv * tr);
      EXPECT_DOUBLE_EQ(value((x * t) * (x * d), A, x, xv, y, 1, a),
                       xv * xv * tr * a);
    }
}

// A zero the product computes keeps its factors in this domain: the product
// is not a number where a factor is not finite. A scalar product drops them.
TEST(TensorToScalarProductForm, ComputedZeroKeepsItsFactors) {
  using namespace product_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  double const inf = std::numeric_limits<double>::infinity();
  static_assert(normal_form_traits<traits>::keeps_zero_product);
  static_assert(!normal_form_traits<
                domain_traits<scalar_expression>>::keeps_zero_product);

  auto const underflow = (c(1e-200) * x * t) * (c(1e-200) * y);
  EXPECT_FALSE(is_same<tensor_to_scalar_zero>(underflow));
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(underflow));
  EXPECT_EQ(underflow.get<tensor_to_scalar_mul>().size(), 2u);
  EXPECT_EQ(value(underflow, A, x, 2, y, 3, 1), 0.0);
  EXPECT_TRUE(std::isnan(value(underflow, A, x, inf, y, 3, 1)));
  // wrapped scalars alone multiply as scalars, which drop the factors
  EXPECT_EQ(traits::try_numeric(w(c(1e-200) * x) * w(c(1e-200) * y)),
            scalar_number{0.0});

  // an operand 0 next to a number that is not finite
  auto const zero = traits::make_constant(scalar_number{0});
  EXPECT_TRUE(std::isnan(value(zero * (c(inf) * t), A, x, 1, y, 1, 1)));
  EXPECT_TRUE(
      std::isnan(value((w(c(inf) * x) * w(y)) * zero, A, x, 1, y, 1, 1)));
  // an operand 0 next to finite factors is 0
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(zero * (x * t)));

  auto const scalar_underflow = (c(1e-200) * x) * (c(1e-200) * y);
  EXPECT_EQ(domain_traits<scalar_expression>::try_numeric(scalar_underflow),
            scalar_number{0.0});
}

// A factor next to the wrapped scalar of a product is appended in place.
TEST(TensorToScalarProductForm, PlainFactorIsAppendedNextToAWrappedScalar) {
  using namespace product_form_test;
  auto [x] = make_scalar_variable("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto p = x * trace(A);
  auto const *node = &p.get<tensor_to_scalar_mul>();
  p *= det(A);
  EXPECT_EQ(&p.get<tensor_to_scalar_mul>(), node);
  EXPECT_EQ(p.get<tensor_to_scalar_mul>().size(), 3u);
  // a second wrapped scalar joins the first
  p *= w(x);
  EXPECT_EQ(p, pow(x, 2) * trace(A) * det(A));
  EXPECT_EQ(wrapped_factors(p), 1);
}

} // namespace numsim::cas

#endif // TENSORTOSCALARPRODUCTFORMTEST_H
