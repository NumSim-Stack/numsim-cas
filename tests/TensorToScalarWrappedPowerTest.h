#ifndef TENSORTOSCALARWRAPPEDPOWERTEST_H
#define TENSORTOSCALARWRAPPEDPOWERTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/visitors/scalar_evaluator.h"
#include "numsim_tenscas/tensor/data/tensor_data.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace numsim::tenscas {

namespace wrapped_power_test {
using T = expression_holder<tensor_to_scalar_expression>;
using S = expression_holder<scalar_expression>;
inline auto c(auto v) { return make_scalar_constant(v); }
inline auto half() { return make_scalar_constant(scalar_number{1, 2}); }
inline T w(S const &s) {
  return domain_traits<tensor_to_scalar_expression>::from_scalar(s);
}
} // namespace wrapped_power_test

// A power of numbers or wrapped scalars is the wrapped scalar power, the
// tree the scalar spelling gives.
TEST(TensorToScalarWrappedPower, IsOneWrappedScalar) {
  using namespace wrapped_power_test;
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ(pow(w(x), w(y)), w(pow(x, y)));
  EXPECT_EQ(pow(w(x), w(c(-1))), w(pow(x, -1)));
  EXPECT_EQ(pow(w(x), -1), w(pow(x, -1)));
  EXPECT_EQ(pow(w(c(2)), w(x)), w(pow(c(2), x)));
  EXPECT_EQ(pow(w(x + y), w(c(2))), w(pow(x + y, 2)));
  EXPECT_EQ(pow(w(pow(x, 2)), w(half())), w(pow(pow(x, 2), half())));
  EXPECT_TRUE(is_same<tensor_to_scalar_scalar_wrapper>(pow(w(x), w(y))));
  EXPECT_FALSE(is_same<tensor_to_scalar_pow>(pow(w(c(2)), w(c(-1)))));
  EXPECT_EQ(pow(w(c(2)), w(c(-1))), w(c(1) / c(2)));
  EXPECT_EQ(w(c(1)) / w(c(2)), w(c(1) / c(2)));
  EXPECT_EQ(to_string(w(c(1)) / w(c(2))), "1/2");
  EXPECT_EQ(pow(w(c(2)), w(half())), w(pow(c(2), half())));
}

// A numeric divisor joins the coefficient of the product, whichever operand
// brings it.
TEST(TensorToScalarWrappedPower, NumericDivisorFoldsIntoTheCoefficient) {
  using namespace wrapped_power_test;
  auto [x] = make_scalar_variable("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  EXPECT_EQ((c(2) * t) / c(2), t);
  EXPECT_EQ(c(2) * (t / c(2)), t);
  EXPECT_EQ((t / c(2)) * c(2), t);
  EXPECT_EQ(t / c(2), half() * t);
  EXPECT_EQ(to_string(t / c(2)), "(1/2)*tr(A)");
  EXPECT_EQ((c(6) * t) / c(4), make_scalar_constant(scalar_number{3, 2}) * t);
  EXPECT_EQ(t / c(0.5), t * pow(c(0.5), -1));
  EXPECT_EQ(to_string(t / c(0.5)), "2.0*tr(A)");
  auto const sum = t + det(A);
  EXPECT_EQ((c(2) * sum) / c(2), sum);
  EXPECT_EQ(c(2) * (sum / c(2)), sum);
  EXPECT_EQ((sum / c(2)) * c(2), sum);
  EXPECT_EQ((c(2) * (x * t)) / c(2), x * t);
}

// A symbolic divisor is a factor of the wrapped scalar of the product, so
// the order of the divisions does not matter.
TEST(TensorToScalarWrappedPower, ScalarDivisorJoinsTheWrappedScalar) {
  using namespace wrapped_power_test;
  auto [x, n, u] = make_scalar_variable("x", "n", "u");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto const t = trace(A);
  EXPECT_EQ(t / x, t * pow(x, -1));
  EXPECT_EQ(t / x, pow(x, -1) * t);
  EXPECT_EQ((x * t) / x, x * (pow(x, -1) * t));
  EXPECT_FALSE((x * t) / x == t);
  EXPECT_EQ(n / norm(B) / cos(u), n / cos(u) / norm(B));
  EXPECT_EQ(n / norm(B) / cos(u), (n / cos(u)) * pow(norm(B), -1));
  EXPECT_EQ(t * sqrt(w(c(2))) * sqrt(w(c(3))), t * (sqrt(c(2)) * sqrt(c(3))));
  EXPECT_EQ(sqrt(w(c(2))) * sqrt(w(c(3))), w(sqrt(c(2)) * sqrt(c(3))));
}

// A quotient by a number or a scalar divides and multiplies to one tree
// whichever way the division is spelled.
TEST(TensorToScalarWrappedPower, QuotientOperandsHaveOneForm) {
  using namespace wrapped_power_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  std::vector<T> const divisors{w(x),   w(c(2)), w(c(0.5)), w(x * y),
                                det(A), t / x,   t / c(2)};
  for (auto const &a : {t / c(2), t / x, x * t / y})
    for (auto const &b : divisors) {
      SCOPED_TRACE(to_string(a) + " over " + to_string(b));
      auto const quotient = a / b;
      EXPECT_EQ(quotient, a * pow(b, -1));
      EXPECT_EQ(quotient, pow(b, -1) * a);
      EXPECT_EQ(quotient, a * (w(c(1)) / b));
      EXPECT_EQ(to_string(quotient), to_string(pow(b, -1) * a));
    }
}

// The reciprocal factors of the wrapped scalar print in a denominator, as
// in a scalar product.
TEST(TensorToScalarWrappedPower, ReciprocalScalarFactorsPrintInTheDenominator) {
  using namespace wrapped_power_test;
  auto [x, y, n, u] = make_scalar_variable("x", "y", "n", "u");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto const t = trace(A);
  EXPECT_EQ(to_string(t / x), "tr(A)/x");
  EXPECT_EQ(to_string(t * pow(x, -1)), "tr(A)/x");
  EXPECT_EQ(to_string(t / x / y), "tr(A)/(x*y)");
  EXPECT_EQ(to_string(t / pow(x, 2)), "tr(A)/pow(x,2)");
  EXPECT_EQ(to_string(t / sqrt(x)), "tr(A)/sqrt(x)");
  EXPECT_EQ(to_string(y * t / x), "y*tr(A)/x");
  EXPECT_EQ(to_string(c(2) * t / x), "2*tr(A)/x");
  EXPECT_EQ(to_string((x * t) / x), "x*tr(A)/x");
  EXPECT_EQ(to_string(t / c(0)), "tr(A)/0");
  EXPECT_EQ(to_string(t / x / det(A)), "tr(A)/x/det(A)");
  EXPECT_EQ(to_string(n / norm(B) / cos(u)), "n/cos(u)/norm(B)");
  EXPECT_EQ(to_string(c(1) / x / t), "1/x/tr(A)");
  EXPECT_EQ(to_string(t / (x + y)), "tr(A)/(x+y)");
  EXPECT_EQ(to_string(-(t / x)), "-(tr(A)/x)");
  EXPECT_EQ(to_string(t / x + det(A)), "tr(A)/x+det(A)");
}

// The wrapped power has the value of the t2s power node at the edges of the
// domain: a zero base, a negative base and non-finite operands.
TEST(TensorToScalarWrappedPower, ValueIsThePowerNodeValue) {
  using namespace wrapped_power_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  tmech::tensor<double, 3, 2> m;
  m(0, 0) = 1.5;
  m(1, 1) = 1;
  m(2, 2) = 1;
  auto const data = std::make_shared<tensor_data<double, 3, 2>>(m);
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  struct value_case {
    T base, exponent;
    S scalar;
  };
  std::vector<value_case> const cases{
      {w(x), w(y), pow(x, y)},
      {w(x), w(c(-1)), pow(x, -1)},
      {w(x), w(c(-2)), pow(x, -2)},
      {w(x), w(half()), pow(x, half())},
      {w(x), w(-half()), pow(x, -half())},
      {w(pow(x, 2)), w(half()), pow(pow(x, 2), half())},
      {w(c(2)), w(y), pow(c(2), y)},
      {w(c(-2)), w(y), pow(c(-2), y)},
      {w(c(0)), w(y), pow(c(0), y)},
      {w(x * y), w(c(-1)), pow(x * y, -1)},
  };
  auto const same = [](double a, double b) {
    return (std::isnan(a) && std::isnan(b)) || a == b ||
           std::abs(a - b) <= 1e-12 * std::abs(b);
  };
  for (auto const &cs : cases) {
    auto const built = pow(cs.base, cs.exponent);
    EXPECT_EQ(built, w(cs.scalar));
    auto const node =
        make_expression<tensor_to_scalar_pow>(cs.base, cs.exponent);
    for (double const xv : {-2.0, -0.5, 0.0, 0.5, 3.0, inf, -inf, nan})
      for (double const yv : {-2.0, -0.5, 0.0, 0.5, 3.0, inf, -inf, nan}) {
        SCOPED_TRACE(to_string(built) + " at x=" + std::to_string(xv) +
                     " y=" + std::to_string(yv));
        tensor_to_scalar_evaluator<double> ev;
        ev.set(A, data);
        ev.set_scalar(x, xv);
        ev.set_scalar(y, yv);
        scalar_evaluator<double> sev;
        sev.set(x, xv);
        sev.set(y, yv);
        double const node_value = ev.apply(node);
        EXPECT_TRUE(same(ev.apply(built), node_value))
            << ev.apply(built) << " != " << node_value;
        EXPECT_TRUE(same(sev.apply(cs.scalar), node_value))
            << sev.apply(cs.scalar) << " != " << node_value;
        // next to a t2s factor the value is the product's
        EXPECT_TRUE(same(ev.apply(t * built), 3.5 * node_value))
            << ev.apply(t * built) << " != " << 3.5 * node_value;
      }
  }
}

} // namespace numsim::tenscas

#endif // TENSORTOSCALARWRAPPEDPOWERTEST_H
