#ifndef TENSORTOSCALARPOWEROFPRODUCTTEST_H
#define TENSORTOSCALARPOWEROFPRODUCTTEST_H

#include "cas_test_helpers.h"
#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/data/tensor_data.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace numsim::cas {

namespace power_of_product_test {
using T = expression_holder<tensor_to_scalar_expression>;
using S = expression_holder<scalar_expression>;
using traits = domain_traits<tensor_to_scalar_expression>;
inline T c(scalar_number const &v) { return traits::make_constant(v); }

// e at x and A = diag(a, 1, 1): tr(A) = a + 2, det(A) = a.
inline double value(T const &e, expression_holder<tensor_expression> const &A,
                    S const &x, double xv, double a) {
  tmech::tensor<double, 3, 2> m;
  m(0, 0) = a;
  m(1, 1) = 1;
  m(2, 2) = 1;
  tensor_to_scalar_evaluator<double> ev;
  ev.set(A, std::make_shared<tensor_data<double, 3, 2>>(m));
  ev.set_scalar(x, xv);
  return ev.apply(e);
}

inline void expect_same_value(double got, double want, std::string const &at) {
  if (std::isnan(want))
    EXPECT_TRUE(std::isnan(got)) << at << ": " << got;
  else if (std::isinf(want))
    EXPECT_EQ(got, want) << at;
  else
    EXPECT_NEAR(got, want, 1e-9 * std::abs(want)) << at;
}
} // namespace power_of_product_test

// An integer power of a product is the product of the factor powers, the
// form the product has when it is spelled so.
TEST(TensorToScalarPowerOfProduct, IntegerPowerDistributes) {
  using namespace power_of_product_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  T const tr = trace(A), dt = det(A), nm = norm(A);
  T const wx = traits::from_scalar(x);
  EXPECT_EQ(pow(tr * dt, 2), pow(tr, 2) * pow(dt, 2));
  EXPECT_EQ(pow(tr * dt, 3), pow(tr, 3) * pow(dt, 3));
  EXPECT_EQ(pow(-(tr * dt), 3), -(pow(tr, 3) * pow(dt, 3)));
  EXPECT_EQ(pow(wx * tr, -1), pow(wx, -1) * pow(tr, -1));
  EXPECT_EQ(pow(2 * tr * dt, -1), c({1, 2}) * pow(tr, -1) * pow(dt, -1));
  EXPECT_EQ(pow(tr / wx, 2), pow(tr, 2) * pow(wx, -2));
  EXPECT_EQ(pow(tr / 2, 2), c({1, 4}) * pow(tr, 2));
  // A reciprocal of a scaled operand, in both spellings.
  EXPECT_EQ(wx / (tr / 2), 2 * wx * pow(tr, -1));
  EXPECT_EQ(wx / (c({1, 2}) * tr), 2 * wx * pow(tr, -1));
  EXPECT_EQ((wx * tr) / (wx * dt), wx * pow(wx, -1) * tr * pow(dt, -1));
  // The reciprocal of a reciprocal stays: it is undefined at zero.
  EXPECT_EQ((3 / tr) / (2 / nm),
            c({3, 2}) * pow(tr, -1) * pow(pow(nm, -1), -1));
}

// A fractional power distributes only over factors known positive.
TEST(TensorToScalarPowerOfProduct, FractionalPowerNeedsPositiveFactors) {
  using namespace power_of_product_test;
  auto A = make_expression<tensor>("A", 3, 2);
  T const tr = trace(A), dt = det(A);
  auto const root = pow(tr * dt, c({1, 2}));
  ASSERT_TRUE(is_same<tensor_to_scalar_sqrt>(root));
  EXPECT_EQ(root.template get<tensor_to_scalar_sqrt>().expr(), tr * dt);
  auto const third = pow(tr * dt, c({1, 3}));
  ASSERT_TRUE(is_same<tensor_to_scalar_pow>(third));
  EXPECT_EQ(third.template get<tensor_to_scalar_pow>().expr_lhs(), tr * dt);
  EXPECT_EQ(pow(2 * exp(tr), c({1, 2})),
            pow(c(2), c({1, 2})) * pow(exp(tr), c({1, 2})));
}

// The powers of a number and of a wrapped scalar, which a product keeps
// apart, stay apart in a power of the product.
TEST(TensorToScalarPowerOfProduct, PowersKeptApartStayApart) {
  using namespace power_of_product_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  T const tr = trace(A), dt = det(A), nm = norm(A);
  T const wx = traits::from_scalar(x);
  auto const p = pow(c(-2), tr) * pow(c(-2), dt);
  auto const squared = pow(p, 2);
  EXPECT_EQ(squared, pow(pow(c(-2), tr), 2) * pow(pow(c(-2), dt), 2));
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(squared));
  EXPECT_EQ(squared.template get<tensor_to_scalar_mul>().size(), 2u);
  // tr = 2.5 and det = 0.5: neither power is real, merged they would be 64
  EXPECT_TRUE(std::isnan(value(squared, A, x, 1, 0.5)));

  // the power of a product and the product written out are one tree
  auto const f = pow(c(-2), tr), g = pow(wx, nm);
  EXPECT_EQ(pow(f * g, 3), f * f * f * g * g * g);
  EXPECT_EQ(pow(f * g, 2), (f * g) * (f * g));
  EXPECT_EQ(pow(f * dt, 3), f * dt * f * dt * f * dt);
  // a count is an exact integer, whatever the kind of the outer exponent
  EXPECT_EQ(pow(f * f * dt, c(2.0)), pow(f * f, c(2.0)) * pow(dt, c(2.0)));

  auto const q = (wx * dt) * pow(wx, nm);
  auto const cubed = pow(q, 3);
  EXPECT_EQ(cubed, pow(wx, 3) * pow(dt, 3) * pow(pow(wx, nm), 3));
  ASSERT_TRUE(is_same<tensor_to_scalar_mul>(cubed));
  EXPECT_EQ(cubed.template get<tensor_to_scalar_mul>().size(), 3u);
  // x = -1.3: pow(x, norm) is not real, x^3 * x^(3*norm) merged would be
  for (double a : {1.5, -3.0})
    expect_same_value(value(cubed, A, x, -1.3, a),
                      std::pow(value(q, A, x, -1.3, a), 3), "x = -1.3");
}

// A double coefficient in range distributes as an exact one does, also where
// its power does not fold.
TEST(TensorToScalarPowerOfProduct, DoubleCoefficientInRangeDistributes) {
  using namespace power_of_product_test;
  using st = domain_traits<scalar_expression>;
  auto p = make_expression<scalar>("p");
  auto x = make_expression<scalar>("x");
  p.assumption(positive{});
  auto const k = [](scalar_number const &v) { return st::make_constant(v); };
  auto A = make_expression<tensor>("A", 3, 2);
  T const e = exp(trace(A));
  for (double coeff : {2.5, 0.5, 4.0})
    for (scalar_number n :
         {scalar_number{1, 2}, scalar_number{0.3}, scalar_number{-1, 2},
          scalar_number{3, 2}, scalar_number{2}, scalar_number{-1}}) {
      EXPECT_EQ(pow(k(coeff) * p, k(n)), pow(k(coeff), k(n)) * pow(p, k(n)))
          << coeff << " ^ " << to_string(k(n));
      EXPECT_EQ(pow(c(coeff) * e, c(n)), pow(c(coeff), c(n)) * pow(e, c(n)))
          << coeff << " ^ " << to_string(k(n));
    }
  EXPECT_EQ(pow(k(2.5) * p, k({1, 2})), sqrt(k(2.5)) * sqrt(p));
  EXPECT_EQ(pow(k(2.5) * p * exp(x), k({3, 2})), pow(k(2.5), k({3, 2})) *
                                                     pow(p, k({3, 2})) *
                                                     pow(exp(x), k({3, 2})));
}

// One normal form and one print for a quotient of quotients in both domains.
TEST(TensorToScalarPowerOfProduct, QuotientOfQuotientsPrintsAsTheScalarOne) {
  auto [a, b] = make_scalar_variable("a", "b");
  auto Y = make_expression<tensor>("Y", 3, 2);
  EXPECT_PRINT((3 / trace(Y)) / (2 / norm(Y)), "(3/2)/(pow(norm(Y),-1)*tr(Y))");
  EXPECT_PRINT((3 / a) / (2 / b), "(3/2)/(pow(b,-1)*a)");
}

// The value of pow(product, n) is the power of the value of the product, at
// a zero and at a negative factor too, for integer and fractional n.
TEST(TensorToScalarPowerOfProduct, ValueIsThePowerOfTheProduct) {
  using namespace power_of_product_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  T const tr = trace(A), dt = det(A), nm = norm(A);
  T const wx = traits::from_scalar(x);
  std::vector<T> const products{tr * dt,      wx * tr,
                                2 * tr * dt,  tr / wx,
                                -(tr * dt),   tr * dt * nm,
                                tr * exp(dt), pow(tr, 2) * dt,
                                tr / dt,      (3 / tr) / (2 / nm)};
  for (scalar_number n :
       {scalar_number{2}, scalar_number{-1}, scalar_number{-2},
        scalar_number{1, 2}, scalar_number{-1, 2}, scalar_number{3}})
    for (auto const &p : products)
      for (double a : {1.5, 0.0, -3.0, -2.0})
        for (double xv : {0.7, -1.3}) {
          double const base = value(p, A, x, xv, a);
          double const exponent = value(c(n), A, x, xv, a);
          expect_same_value(
              value(pow(p, c(n)), A, x, xv, a), std::pow(base, exponent),
              to_string(pow(p, c(n))) + " at a = " + std::to_string(a) +
                  ", x = " + std::to_string(xv));
        }
}

// The power of the coefficient folds as C computes it, whatever its range,
// so the power of a product is the written product of its copies; only a
// non-finite exponent keeps the power whole. Both domains.
TEST(TensorToScalarPowerOfProduct, NumberOutOfRangeFoldsAsC) {
  using namespace power_of_product_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  T const tr = trace(A);
  double const inf = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(is_same<tensor_to_scalar_pow>(pow(2 * exp(tr), c(inf))));
  for (auto const &[e, written, form] :
       {std::tuple{pow(c(1e-200) * tr, 2), (c(1e-200) * tr) * (c(1e-200) * tr),
                   "0.0*pow(tr(A),2)"},
        std::tuple{pow(c(1e200) * tr, 2), (c(1e200) * tr) * (c(1e200) * tr),
                   "inf*pow(tr(A),2)"},
        std::tuple{pow(c(1e200) * tr, -2),
                   pow(c(1e200) * tr, -1) * pow(c(1e200) * tr, -1),
                   "0.0/pow(tr(A),2)"},
        std::tuple{pow(c(1e-160) * tr, 2), (c(1e-160) * tr) * (c(1e-160) * tr),
                   "1e-320*pow(tr(A),2)"}}) {
    EXPECT_EQ(e, written) << to_string(e);
    EXPECT_EQ(to_string(e), form);
  }
  EXPECT_EQ(to_string(pow(c(0.125) * tr, 400)), "0.0*pow(tr(A),400)");

  using st = domain_traits<scalar_expression>;
  auto const s = [](double v) { return st::make_constant(v); };
  for (auto const &[e, written, form] :
       {std::tuple{pow(s(1e-200) * x, 2), (s(1e-200) * x) * (s(1e-200) * x),
                   "0.0"},
        std::tuple{pow(s(1e200) * x, 2), (s(1e200) * x) * (s(1e200) * x),
                   "inf*pow(x,2)"},
        std::tuple{pow(s(1e-160) * x, 2), (s(1e-160) * x) * (s(1e-160) * x),
                   "1e-320*pow(x,2)"}}) {
    EXPECT_EQ(e, written) << to_string(e);
    EXPECT_EQ(to_string(e), form);
  }
  EXPECT_EQ(to_string(pow(s(0.125) * x, 400)), "0.0");
  // Exact numbers have no range: the power distributes exactly.
  EXPECT_EQ(pow(st::make_constant(scalar_number{1, 2}) * x, 2000),
            pow(st::make_constant(scalar_number{1, 2}), 2000) * pow(x, 2000));
  EXPECT_EQ(pow(2 * x, 400), pow(st::make_constant(2), 400) * pow(x, 400));
}

} // namespace numsim::cas

#endif // TENSORTOSCALARPOWEROFPRODUCTTEST_H
