#ifndef NUMBERKINDTEST_H
#define NUMBERKINDTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"
#include <string>
#include <tuple>

namespace numsim::cas {

namespace {

using scalar_holder = expression_holder<scalar_expression>;

// "int", "double", "rational" for a constant; "" for anything else.
std::string number_kind(scalar_holder const &expr) {
  if (!is_same<scalar_constant>(expr))
    return "";
  switch (expr.get<scalar_constant>().value().raw().index()) {
  case 0:
    return "int";
  case 1:
    return "double";
  case 3:
    return "rational";
  default:
    return "complex";
  }
}

std::string coefficient_kind(scalar_holder const &expr) {
  return is_same<scalar_mul>(expr) ? number_kind(expr.get<scalar_mul>().coeff())
                                   : "";
}

std::string exponent_kind(scalar_holder const &expr) {
  return is_same<scalar_pow>(expr)
             ? number_kind(expr.get<scalar_pow>().expr_rhs())
             : "";
}

} // namespace

// Simplifications by value: exact, whatever the kind of the number.
TEST(NumberKind, NeutralNumbersAreDroppedWhateverTheirKind) {
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(c(1.0) * x, x);
  EXPECT_EQ(x * c(1.0), x);
  EXPECT_EQ(x + c(0.0), x);
  EXPECT_EQ(pow(x, c(1.0)), x);
  EXPECT_TRUE(is_same<scalar_zero>(c(0.0) * x));
  EXPECT_EQ(c(0.5) * x + c(0.5) * x, x);
  EXPECT_TRUE(is_same<scalar_zero>(x - x));
}

TEST(NumberKind, ArithmeticPromotesTheKind) {
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(coefficient_kind(x + x), "int");
  EXPECT_EQ(coefficient_kind(c(2.0) * x + x), "double");
  EXPECT_EQ(coefficient_kind(x + c(2.0) * x), "double");
  EXPECT_EQ(exponent_kind(x * x), "int");
  EXPECT_EQ(exponent_kind(pow(x, c(2.0)) * x), "double");
  EXPECT_EQ(number_kind(c(2) * c(3)), "int");
  EXPECT_EQ(number_kind(c(2.0) * c(3)), "double");
  EXPECT_EQ(number_kind(c(2) / c(4)), "rational");
}

// Like terms meet across kinds: the structural hash leaves out coefficients.
TEST(NumberKind, LikeTermsMergeAcrossKinds) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const sum = c(2) * x + c(2.0) * x;
  ASSERT_TRUE(is_same<scalar_mul>(sum));
  EXPECT_EQ(coefficient_kind(sum), "double");
  EXPECT_EQ(sum.get<scalar_mul>().coeff().get<scalar_constant>().value(), 4);
  EXPECT_TRUE(is_same<scalar_zero>(c(2) * x - c(2.0) * x));
  EXPECT_TRUE(is_same<scalar_zero>(c(2.0) * x * y - c(2) * x * y));
}

TEST(NumberKind, TensorNeutralNumbersAreDroppedWhateverTheirKind) {
  auto [X] =
      make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(c(1.0) * X, X);
  EXPECT_EQ(pow(X, c(1.0)), X);
  EXPECT_TRUE(is_same<tensor_zero>(c(0.0) * X));
  EXPECT_TRUE(is_same<tensor_zero>(c(2) * X - c(2.0) * X));
}

TEST(NumberKind, ExactNumbersAndDoublesAreDifferentConstants) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_NE(c(2), c(2.0));
  EXPECT_NE(c(rational_t{1, 2}), c(0.5));
  EXPECT_EQ(c(rational_t{4, 2}), c(2));
  EXPECT_EQ(c(0.0), c(-0.0));
  EXPECT_NE(c(2).get().hash_value(), c(2.0).get().hash_value());
  EXPECT_EQ(c(0.0).get().hash_value(), c(-0.0).get().hash_value());
  // the order of constants is strict and agrees with ==
  auto const node = [&](auto v) {
    return c(v).template get<scalar_constant>();
  };
  EXPECT_TRUE(node(2) < node(2.0));
  EXPECT_FALSE(node(2.0) < node(2));
  EXPECT_TRUE(node(2.0) < node(3));
  EXPECT_FALSE(node(2) < node(2));
}

TEST(NumberKind, ExpressionsDifferingInTheKindOfANumberDiffer) {
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_NE(c(2) * x, c(2.0) * x);
  EXPECT_NE(x + c(2), x + c(2.0));
  EXPECT_NE(pow(x, c(2)), pow(x, c(2.0)));
  EXPECT_NE(std::hash<scalar_holder>{}(c(2) * x),
            std::hash<scalar_holder>{}(c(2.0) * x));
  auto const rest = sin(c(2) * x) - sin(c(2.0) * x);
  EXPECT_FALSE(is_same<scalar_zero>(rest));
  EXPECT_EQ(sin(c(2) * x) - sin(c(2) * x), get_scalar_zero());
}

} // namespace numsim::cas

#endif // NUMBERKINDTEST_H
