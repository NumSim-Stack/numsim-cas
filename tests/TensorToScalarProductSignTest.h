#ifndef TENSORTOSCALARPRODUCTSIGNTEST_H
#define TENSORTOSCALARPRODUCTSIGNTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/tensor/data/tensor_data.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace numsim::cas {

namespace product_sign_test {
using T = expression_holder<tensor_to_scalar_expression>;
inline auto c(auto v) { return make_scalar_constant(v); }
} // namespace product_sign_test

// A factor of -1 is a negation, and the sign of a product is outside it
// whichever operand carries it, as in the scalar product.
TEST(TensorToScalarProductSign, SignIsOutsideTheProduct) {
  using product_sign_test::c;
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  EXPECT_EQ(c(-1) * t, -t);
  EXPECT_EQ(t * c(-1), -t);
  EXPECT_EQ(to_string(c(-1) * t), "-tr(A)");
  EXPECT_EQ((-d) * t, t * (-d));
  EXPECT_EQ(t * (-d), -(d * t));
  EXPECT_EQ(to_string(t * (-d)), to_string(-(d * t)));
  EXPECT_EQ((-d) * (-t), d * t);
  EXPECT_EQ(c(-2) * t, -(c(2) * t));
  EXPECT_EQ((c(-2) * t) * d, -(c(2) * (t * d)));
  EXPECT_EQ(t * (d * c(-1)), -(t * d));
  EXPECT_TRUE(is_same<tensor_to_scalar_negative>(t * (c(-3) * d)));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(c(-1) * t + t));
}

// The number of a wrapped scalar product is the coefficient of the product,
// and only its symbolic rest is wrapped.
TEST(TensorToScalarProductSign, WrappedNumbersAreTheCoefficient) {
  using product_sign_test::c;
  auto [x] = make_scalar_variable("x");
  auto C = make_expression<tensor>("C", 3, 2);
  auto const t = trace(C);
  EXPECT_EQ(x * t * c(2), c(2) * x * t);
  EXPECT_EQ(c(2) * x * t, x * (c(2) * t));
  EXPECT_EQ((x * c(2)) * t, t * (c(2) * x));
  EXPECT_EQ((-x) * t, -(x * t));
  EXPECT_EQ((c(-2) * x) * t, -(c(2) * (x * t)));
  EXPECT_EQ((c(0.5) * x) * t, x * t * c(0.5));
  EXPECT_EQ(to_string(c(2) * x * t), to_string(x * t * c(2)));
  EXPECT_EQ(to_string((-x) * t), to_string(-(x * t)));
}

// A product left with wrapped scalars alone is one wrapped scalar, the form
// the scalar product has.
TEST(TensorToScalarProductSign, ScalarFactorsAloneAreOneScalar) {
  using product_sign_test::c;
  auto [x] = make_scalar_variable("x");
  auto P = make_expression<tensor>("P", 3, 2);
  P.assumption(positive_definite{});
  auto const d = det(P);
  auto const product = (c(2) * x * d) * pow(d, -1);
  EXPECT_EQ(product,
            domain_traits<tensor_to_scalar_expression>::from_scalar(c(2) * x));
  EXPECT_EQ((c(-2) * x * d) * pow(d, -1),
            domain_traits<tensor_to_scalar_expression>::from_scalar(c(-2) * x));
}

// Each rewrite keeps the value and where it is defined: at 0, at +-inf and at
// NaN the result is what the operands give in plain double arithmetic.
TEST(TensorToScalarProductSign, RewritesKeepValueAndDomain) {
  using product_sign_test::c;
  using product_sign_test::T;
  auto [x] = make_scalar_variable("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  struct value_case {
    std::string name;
    T built;
    std::function<double(double, double, double)> input;
  };
  std::vector<value_case> const cases{
      {"-1*tr", c(-1) * t, [](double, double tv, double) { return -tv; }},
      {"tr*-1.0", t * c(-1.0), [](double, double tv, double) { return -tv; }},
      {"tr*(-det)", t * (-d),
       [](double, double tv, double dv) { return tv * -dv; }},
      {"(-det)*(-tr)", (-d) * (-t),
       [](double, double tv, double dv) { return -dv * -tv; }},
      {"(-x)*tr", (-x) * t,
       [](double xv, double tv, double) { return -xv * tv; }},
      {"(2x)*tr", (c(2) * x) * t,
       [](double xv, double tv, double) { return 2 * xv * tv; }},
      {"(-2x)*tr*det", (c(-2) * x) * t * d,
       [](double xv, double tv, double dv) { return -2 * xv * tv * dv; }},
      {"x*tr*-0.5", x * t * c(-0.5),
       [](double xv, double tv, double) { return xv * tv * -0.5; }},
      {"(x*tr)*(-3x)", (x * t) * (c(-3) * x),
       [](double xv, double tv, double) { return xv * tv * -3 * xv; }},
  };
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  for (auto const &cs : cases)
    for (double const xv : {-2.0, 0.0, 0.5, inf, -inf, nan})
      for (double const a : {-2.0, 0.0, 1.5, inf, -inf, nan}) {
        tmech::tensor<double, 3, 2> m;
        m(0, 0) = a;
        m(1, 1) = 1;
        m(2, 2) = 1;
        auto const data = std::make_shared<tensor_data<double, 3, 2>>(m);
        auto const eval = [&](T const &e) {
          tensor_to_scalar_evaluator<double> ev;
          ev.set(A, data);
          ev.set_scalar(x, xv);
          return ev.apply(e);
        };
        double const want = cs.input(xv, eval(t), eval(d));
        double const got = eval(cs.built);
        if (std::isnan(want))
          EXPECT_TRUE(std::isnan(got)) << cs.name << " at " << xv << ", " << a;
        else if (std::isinf(want))
          EXPECT_EQ(got, want) << cs.name << " at " << xv << ", " << a;
        else
          EXPECT_NEAR(got, want, 1e-12) << cs.name << " at " << xv << ", " << a;
      }
}

// The rules that leave the tensor factors, checked as above: the collapse to
// one wrapped scalar, a coefficient that underflows to 0 (it stays, so the
// product is still NaN at x = inf), and a wrapped scalar that holds a number
// again after two combine, w(sqrt(2)*x)^2 = 2*w(x^2).
TEST(TensorToScalarProductSign, CollapseAndCoefficientKeepValueAndDomain) {
  using product_sign_test::c;
  using product_sign_test::T;
  auto [x, y] = make_scalar_variable("x", "y");
  auto P = make_expression<tensor>("P", 3, 2);
  P.assumption(positive_definite{});
  auto const d = det(P);
  auto const root2x = pow(c(2), make_scalar_constant(scalar_number{1, 2})) * x;
  auto const underflow = (c(1e-200) * x * d) * (c(1e-200) * y * pow(d, -1));
  EXPECT_FALSE(is_same<tensor_to_scalar_zero>(underflow));
  EXPECT_EQ((root2x * d) * root2x, c(2) * pow(x, 2) * d);
  struct value_case {
    std::string name;
    T built;
    std::function<double(double, double, double)> input;
  };
  std::vector<value_case> const cases{
      {"(2x*det)/det", (c(2) * x * d) * pow(d, -1),
       [](double xv, double, double dv) { return 2 * xv * (dv / dv); }},
      {"underflow", underflow,
       [](double xv, double yv, double dv) {
         return (1e-200 * 1e-200) * xv * yv * (dv / dv);
       }},
      {"w(sqrt(2)x)^2*det", (root2x * d) * root2x,
       [](double xv, double, double dv) {
         return std::sqrt(2.0) * xv * dv * std::sqrt(2.0) * xv;
       }},
  };
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  for (auto const &cs : cases)
    for (double const xv : {-2.0, 0.0, 0.5, inf, -inf, nan})
      for (double const yv : {-2.0, 0.0, inf, nan})
        for (double const a : {0.5, 1.5}) {
          tmech::tensor<double, 3, 2> m;
          m(0, 0) = a;
          m(1, 1) = 1;
          m(2, 2) = 1;
          auto const data = std::make_shared<tensor_data<double, 3, 2>>(m);
          auto const eval = [&](T const &e) {
            tensor_to_scalar_evaluator<double> ev;
            ev.set(P, data);
            ev.set_scalar(x, xv);
            ev.set_scalar(y, yv);
            return ev.apply(e);
          };
          double const want = cs.input(xv, yv, eval(d));
          double const got = eval(cs.built);
          auto const where = cs.name + " at " + std::to_string(xv) + ", " +
                             std::to_string(yv) + ", " + std::to_string(a);
          if (std::isnan(want))
            EXPECT_TRUE(std::isnan(got)) << where;
          else if (std::isinf(want))
            EXPECT_EQ(got, want) << where;
          else
            EXPECT_NEAR(got, want, 1e-12 * std::max(1.0, std::abs(want)))
                << where;
        }
}

// A tensor-to-scalar constant over a negated invariant, raised to a power:
// the sign rules leave it without a sign and set no contradicting tag.
TEST(TensorToScalarProductSign, PowerOfConstantOverNegatedTraceHasNoSign) {
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto F = make_expression<tensor>("F", 3, 2);
  auto e = pow(pow(trace(I) / 10, 10) / -trace(F), trace(F));
  auto const &a = e.get().assumptions();
  EXPECT_FALSE(a.contains(positive{}) && a.contains(negative{}));
}

// A rule that would give a node both signs throws in every build type and
// leaves the node's tags as they were.
TEST(TensorToScalarProductSign, ContradictingRuleThrows) {
  auto I = make_expression<identity_tensor>(std::size_t{3}, std::size_t{2});
  auto p = pow(trace(I) / 10, 10);
  ASSERT_TRUE(p.get().assumptions().contains(positive{}));
  EXPECT_THROW(positivity::mark_negative(p), internal_error);
  EXPECT_THROW(positivity::mark_nonpositive(p), internal_error);
  EXPECT_FALSE(p.get().assumptions().contains(negative{}));
  EXPECT_FALSE(p.get().assumptions().contains(nonpositive{}));
}

} // namespace numsim::cas

#endif // TENSORTOSCALARPRODUCTSIGNTEST_H
