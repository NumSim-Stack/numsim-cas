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

// A zero the product computes keeps the factors that may not be dropped, as
// a scalar product does: the product has no value where they have none.
TEST(TensorToScalarProductForm, ComputedZeroKeepsTheFactorsThatMayNotDrop) {
  using namespace product_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  double const inf = std::numeric_limits<double>::infinity();

  auto const underflow = (c(1e-200) * x * t) * (c(1e-200) * y);
  EXPECT_EQ(traits::try_numeric(underflow), scalar_number{0.0});
  auto const kept = (c(1e-200) * x * log(t)) * (c(1e-200) * y);
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(kept));
  EXPECT_EQ(to_string(kept), "0.0*log(tr(A))");
  EXPECT_EQ(value(kept, A, x, 2, y, 3, 1), 0.0);
  EXPECT_TRUE(std::isnan(value(kept, A, x, 2, y, 3, -4)));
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
  EXPECT_EQ(to_string((c(1e-200) * x * log(x)) * (c(1e-200) * y)),
            "0.0*log(x)");
}

// A number that does not fold is kept as a factor; kept twice it is squared,
// which is a wrapped scalar. No factor is lost on the way.
TEST(TensorToScalarProductForm, NumbersKeptTwiceLoseNoFactor) {
  using namespace product_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  double const inf = std::numeric_limits<double>::infinity();
  auto const number = [](double v) { return traits::make_constant(v); };
  auto const at = [&](T const &e) { return value(e, A, x, 1, y, 1, 0.5); };

  EXPECT_EQ(at(number(inf) * (number(inf) * t)), inf);
  EXPECT_TRUE(
      std::isnan(at(number(std::nan("")) * (number(std::nan("")) * t))));
  EXPECT_EQ(at((number(inf) * t) * (number(inf) * d)), inf);
  EXPECT_EQ(at((number(-inf) * t) * (number(inf) * d)), -inf);
  EXPECT_EQ(at((number(1e300) * number(1e300)) * number(1e300)), inf);
  EXPECT_EQ(at(number(1e300) * (number(1e300) * (number(1e300) * t))), inf);
  EXPECT_EQ(at(number(1e300) * (number(-1e300) * (number(1e300) * t))), -inf);
  EXPECT_NE(number(inf) * (number(inf) * t), t);
  EXPECT_NE((number(inf) * t) * (number(inf) * d), t * d);
  EXPECT_NE(number(1e300) * (number(1e300) * (number(1e300) * t)),
            number(1e300) * t);
}

// A kept number is a factor of the product, whichever operand brought it.
TEST(TensorToScalarProductForm, KeptNumberIsAFactorInEveryGrouping) {
  using namespace product_form_test;
  auto [x] = make_scalar_variable("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  double const inf = std::numeric_limits<double>::infinity();
  auto const number = [](double v) { return traits::make_constant(v); };
  auto const a = number(inf) * (x * t);
  auto const b = (number(inf) * w(x)) * t;
  EXPECT_EQ(a, b);
  EXPECT_EQ(a, w(c(inf) * x) * t);
  EXPECT_EQ(a, (number(inf) * t) * x);
  EXPECT_EQ(to_string(a), to_string(b));
  EXPECT_EQ(number(1e300) * (number(1e300) * (x * t)),
            w(c(1e300) * c(1e300) * x) * t);
}

// A number met more than once folds into the one coefficient of the
// product, whichever domain meets it.
TEST(TensorToScalarProductForm, PowerOfAKeptNumberIsAFactorInEveryGrouping) {
  using namespace product_form_test;
  auto [x] = make_scalar_variable("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  double const inf = std::numeric_limits<double>::infinity();
  auto const number = [](double v) { return traits::make_constant(v); };
  auto const twice = (number(-inf) * w(x)) * (number(-inf) * t);
  EXPECT_EQ(twice, w(c(-inf) * c(-inf) * x) * t);
  EXPECT_EQ(twice, number(-inf) * (number(-inf) * (x * t)));
  EXPECT_EQ(to_string(twice), to_string(w(c(-inf) * c(-inf) * x) * t));
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(twice));
  EXPECT_EQ(twice.get<tensor_to_scalar_mul>().size(), 2u);
  EXPECT_EQ(wrapped_factors(twice), 1);
  for (double const v : {inf, 1e300}) {
    auto const thrice = number(v) * (number(v) * (number(v) * (x * t)));
    EXPECT_EQ(thrice, w(c(v) * c(v) * c(v) * x) * t) << v;
    EXPECT_EQ(thrice, ((number(v) * w(x)) * number(v)) * (number(v) * t)) << v;
    EXPECT_EQ(thrice, (w(c(v) * c(v) * x) * t) * number(v)) << v;
    EXPECT_EQ(thrice, (number(v) * t) * w(c(v) * c(v) * x)) << v;
  }
}

// A factor whose base keeps its powers apart is counted: n of it are
// pow(f,n) as written, however the product is grouped.
TEST(TensorToScalarProductForm, RepeatedApartFactorsAreOnePower) {
  using namespace product_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  auto const p = pow(traits::make_constant(scalar_number{-2}), t);
  auto const q = pow(w(x), norm(A));
  for (auto const &f : {p, q}) {
    auto const power = [&](int k) -> T {
      return make_expression<tensor_to_scalar_pow>(
          f, traits::make_constant(scalar_number{k}));
    };
    EXPECT_EQ(f * f, power(2));
    EXPECT_EQ((f * f) * f, power(3));
    EXPECT_EQ(f * (f * f), power(3));
    EXPECT_EQ(((f * f) * f) * f, power(4));
    EXPECT_EQ((f * f) * (f * f), power(4));
    EXPECT_EQ(f * (f * (f * f)), power(4));
    EXPECT_EQ(power(3) * f, power(4));
    EXPECT_EQ(f * power(3), power(4));
    EXPECT_EQ((((f * f) * f) * f) * f, power(5));
    EXPECT_EQ((f * f) * ((f * f) * f), power(5));
    EXPECT_EQ(power(2) * power(3), power(5));
    EXPECT_EQ(f * power(4), power(5));
    // next to other factors
    auto const mixed = ((f * d) * f) * (t * f);
    ASSERT_TRUE(is_same<tensor_to_scalar_mul>(mixed));
    EXPECT_EQ(mixed.get<tensor_to_scalar_mul>().size(), 3u);
    EXPECT_EQ(mixed, (d * t) * power(3));
    EXPECT_EQ(mixed, (f * (f * (d * f))) * t);
    EXPECT_EQ(to_string(mixed), to_string((d * t) * power(3)));
  }
  // tr = 3: ((-2)^3)^4
  EXPECT_DOUBLE_EQ(value(((p * p) * p) * p, A, x, 1, y, 1, 1.0), 4096.0);
  // a negative count does not meet the factor, as before
  auto const reciprocal = p * pow(p, traits::make_constant(scalar_number{-1}));
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(reciprocal));
  EXPECT_EQ(reciprocal.get<tensor_to_scalar_mul>().size(), 2u);
}

// The powers of a number and of a wrapped scalar stay apart: merged, the
// product would have a value where a factor has none.
TEST(TensorToScalarProductForm, PowersOfANumberOrAWrappedScalarStayApart) {
  using namespace product_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  auto const n = norm(A);
  auto const minus_two = traits::make_constant(scalar_number{-2});
  auto const p = pow(minus_two, t) * pow(minus_two, d);
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(p));
  EXPECT_EQ(p.get<tensor_to_scalar_mul>().size(), 2u);
  // tr = 2.5 and det = 0.5: neither power is real, their merge would be -8
  EXPECT_TRUE(std::isnan(value(p, A, x, 1, y, 1, 0.5)));
  // an equal factor is squared: tr = 3
  EXPECT_DOUBLE_EQ(
      value(pow(minus_two, t) * pow(minus_two, t), A, x, 1, y, 1, 1.0), 64.0);

  // the wrapped scalar of a product does not meet a power of itself
  auto const left = (x * d) * pow(w(x), n);
  auto const right = x * (pow(w(x), n) * d);
  EXPECT_EQ(left, right);
  EXPECT_EQ(left, (pow(w(x), n) * x) * d);
  EXPECT_EQ(to_string(left), to_string(right));
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(left));
  EXPECT_EQ(left.get<tensor_to_scalar_mul>().size(), 3u);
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
