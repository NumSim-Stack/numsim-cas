#ifndef POWPRODUCTINVERSETEST_H
#define POWPRODUCTINVERSETEST_H

#include "cas_test_helpers.h"
#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"

#include <cmath>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/visitors/scalar_evaluator.h>
#include <optional>
#include <variant>

namespace numsim::cas {

namespace {

expression_holder<scalar_expression> exact_number(std::int64_t num,
                                                  std::int64_t den = 1) {
  return make_scalar_constant(scalar_number{num, den});
}

// The double a number expression holds; a negative number is -(constant).
std::optional<double>
number_value(expression_holder<scalar_expression> const &e) {
  if (is_same<scalar_negative>(e)) {
    auto const v = number_value(e.template get<scalar_negative>().expr());
    return v ? std::optional<double>{-*v} : std::nullopt;
  }
  auto const n = get_scalar_number(e);
  if (!n || !std::holds_alternative<double>(n->raw()))
    return std::nullopt;
  return std::get<double>(n->raw());
}

} // namespace

// An integer power of a product meets its factors in a product: x/(c*x) = 1/c.
TEST(PowProductInverse, ScalarSymbolCancels) {
  auto [J, c] = make_scalar_variable("J", "c");
  auto const minus_one = exact_number(-1);
  EXPECT_EQ(J * pow(c * J, minus_one), pow(c, minus_one));
  EXPECT_EQ(J * pow(c * J, minus_one), get_scalar_one() / c);
  EXPECT_EQ(pow(c * J, minus_one) * J, pow(c, minus_one));
  EXPECT_EQ(J / (c * J), get_scalar_one() / c);
  EXPECT_EQ(pow(c * J, minus_one) * J * c, get_scalar_one());
  EXPECT_EQ(c * (J * pow(c * J, minus_one)), get_scalar_one());
  EXPECT_EQ((c * J) / J, c);
  EXPECT_EQ((c * J) * pow(J, minus_one), c);
}

TEST(PowProductInverse, ScalarNumberCancels) {
  auto [J] = make_scalar_variable("J");
  EXPECT_EQ(J * pow(exact_number(2) * J, exact_number(-1)), exact_number(1, 2));
  EXPECT_EQ(J / (exact_number(3) * J), exact_number(1, 3));
  EXPECT_EQ((exact_number(3) * J) / J, exact_number(3));
}

// A double coefficient stays a double; the symbol leaves the expression.
TEST(PowProductInverse, ScalarDoubleCancels) {
  auto [J] = make_scalar_variable("J");
  auto const c = make_scalar_constant(1.504);
  auto const q = J / (c * J);
  auto const qn = number_value(q);
  ASSERT_TRUE(qn.has_value()) << S(q);
  EXPECT_NEAR(*qn, 1.0 / 1.504, 1e-15);

  auto const e = make_scalar_constant(468512) -
                 make_scalar_constant(1084242) * J / (c * J);
  auto const en = number_value(e);
  ASSERT_TRUE(en.has_value()) << S(e);
  EXPECT_NEAR(*en, 468512.0 - 1084242.0 / 1.504, 1e-8);
}

TEST(PowProductInverse, NestedProductsCancel) {
  auto [x, y, z, c] = make_scalar_variable("x", "y", "z", "c");
  auto const minus_one = exact_number(-1);
  EXPECT_EQ((x * y) * pow(c * x * y, minus_one), pow(c, minus_one));
  EXPECT_EQ(x * pow(c * (x * y), minus_one), pow(c * y, minus_one));
  EXPECT_EQ((x * y * z) / (c * x * y), z / c);
  EXPECT_EQ(x * x * pow(c * x, exact_number(-2)), pow(c, exact_number(-2)));
  EXPECT_EQ(pow(c * x, exact_number(-2)) * x * x * c * c, get_scalar_one());
  EXPECT_EQ(pow(pow(c * x, exact_number(2)), minus_one) * x * x,
            pow(c, exact_number(-2)));
}

// A rational power of a product may not distribute over signed factors.
TEST(PowProductInverse, RationalPowerOfSignedProductStays) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const half = exact_number(1, 2);
  auto const minus_half = exact_number(-1, 2);
  EXPECT_NE(pow(x, half) * pow(x * y, minus_half), pow(y, minus_half));
  EXPECT_PRINT(pow(x * y, minus_half), "pow(x*y,-1/2)");
}

TEST(PowProductInverse, RationalPowerOfPositiveProductCancels) {
  auto [x, y] = make_scalar_variable("x", "y");
  x.assumption(positive{});
  y.assumption(positive{});
  auto const minus_half = exact_number(-1, 2);
  EXPECT_EQ(pow(x, exact_number(1, 2)) * pow(x * y, minus_half),
            pow(y, minus_half));
}

// Expressions without a cancelling factor print as before.
TEST(PowProductInverse, UnrelatedExpressionsPrintUnchanged) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  EXPECT_PRINT(x / y, "x/y");
  EXPECT_PRINT(x * y / z, "x*y/z");
  EXPECT_PRINT(pow(x, exact_number(-1)), "pow(x,-1)");
  EXPECT_PRINT(pow(x * y, exact_number(1, 2)), "pow(x*y,1/2)");
  EXPECT_PRINT(z / (x + y), "z/(x+y)");
  EXPECT_PRINT(pow(x + y, exact_number(-2)) * x, "x/pow(x+y,2)");
  EXPECT_PRINT(pow(x * y, exact_number(-1)), "pow(x*y,-1)");
  EXPECT_PRINT(z / pow(x * y, exact_number(2)), "z/pow(x*y,2)");
  EXPECT_PRINT(z * pow(x * y, exact_number(-1)), "z/(x*y)");
}

} // namespace numsim::cas

#endif // POWPRODUCTINVERSETEST_H
