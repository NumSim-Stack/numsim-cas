#ifndef NUMBERKINDTEST_H
#define NUMBERKINDTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"
#include <cmath>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace numsim::cas {

namespace {

using scalar_holder = expression_holder<scalar_expression>;

// "int", "double", "rational" for a constant, with a leading "-" for a
// negated one; "" for anything else.
std::string number_kind(scalar_holder const &expr) {
  if (is_same<scalar_negative>(expr)) {
    auto const inner = number_kind(expr.get<scalar_negative>().expr());
    return inner.empty() ? "" : "-" + inner;
  }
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

// One exactness rule on every path: only exact 0, 1 and -1 are singletons.
TEST(NumberKind, OnlyExactNumbersBecomeSingletons) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(number_kind(c(1.0)), "double");
  EXPECT_EQ(number_kind(c(0.0)), "double");
  EXPECT_EQ(number_kind(c(0.5) + c(0.5)), "double");
  EXPECT_EQ(number_kind(c(0.5) - c(0.5)), "double");
  EXPECT_EQ(number_kind(c(2.0) * c(0.5)), "double");
  EXPECT_EQ((c(1) + c(0.5)) + c(0.5), c(1) + (c(0.5) + c(0.5)));
  EXPECT_TRUE(is_same<scalar_zero>(c(scalar_number{0})));
  EXPECT_TRUE(is_same<scalar_one>(c(rational_t{2, 2})));
  EXPECT_EQ(c(scalar_number{-2}), c(-2));
  auto const half =
      domain_traits<tensor_to_scalar_expression>::make_constant(0.5);
  EXPECT_TRUE(is_same<tensor_to_scalar_scalar_wrapper>(half + half));
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(
      domain_traits<tensor_to_scalar_expression>::make_constant(1)));
}

TEST(NumberKind, NegativeNumbersHaveOneForm) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(pow(c(-1), c(2)) * pow(c(-1), c(-1)), c(-1));
  EXPECT_TRUE(is_same<scalar_one>(c(-1) * pow(c(-1), c(3))));
  EXPECT_EQ(pow(c(-2), c(3)), c(-8));
  EXPECT_EQ(c(scalar_number{-1, 2}), -c(rational_t{1, 2}));
}

TEST(NumberKind, PowerWithANumberFoldsLikeWithAConstant) {
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(pow(c(2), -1), pow(c(2), c(-1)));
  EXPECT_TRUE(is_same<scalar_one>(pow(c(1), -1)));
  EXPECT_EQ(x * pow(c(1), -1), x);
  EXPECT_EQ(pow(x, 0), get_scalar_one());
}

TEST(NumberKind, WholeDoubleExponentFoldsLikeAnIntegerExponent) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  struct row {
    scalar_holder base, exp;
    std::string kind;
    scalar_holder value;
  };
  // The result is a double whenever either operand is one; a negative double
  // is a negation.
  std::vector<row> const rows{
      {c(2.0), c(-1.0), "double", c(0.5)},
      {c(2.0), c(-1), "double", c(0.5)},
      {c(2), c(-1.0), "double", c(0.5)},
      {c(2), c(3.0), "double", c(8.0)},
      {c(-2), c(3.0), "-double", c(-8.0)},
      {c(-2.0), c(2.0), "double", c(4.0)},
      {c(rational_t{1, 2}), c(-2.0), "double", c(4.0)},
      {c(5), c(0.0), "double", c(1.0)},
      {c(0), c(2.0), "double", c(0.0)},
      {c(0.0), c(0.0), "double", c(1.0)},
      {c(0), c(0.0), "double", c(1.0)},
      {c(2), c(1.0), "double", c(2.0)},
      {c(1), c(3.0), "double", c(1.0)},
      {c(1.0), c(3), "double", c(1.0)},
      {c(2), c(1000.0), "double", c(std::ldexp(1.0, 1000))},
      {c(-2), c(63.0), "-double", c(-9223372036854775808.0)},
      {c(-1), c(9223372036854774784.0), "double", c(1.0)},
      {c(rational_t{-1, 2}), c(-3.0), "-double", c(-8.0)},
      {c(rational_t{1, 10}), c(-3.0), "double", c(1000.0)},
      {c(rational_t{1, 10}), c(3.0), "double", c(0.001)},
      {c(2), c(-1), "rational", c(rational_t{1, 2})},
  };
  for (auto const &r : rows) {
    auto const p = pow(r.base, r.exp);
    EXPECT_EQ(number_kind(p), r.kind);
    EXPECT_EQ(p, r.value);
  }
}

TEST(NumberKind, OtherDoubleExponentsAreLeftAlone) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(2), c(0.5))));
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(2.0), c(-1.5))));
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(0.0), c(-1.0))));
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(2), c(1e30))));
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(2), c(-9223372036854775808.0))));
  EXPECT_TRUE(is_same<scalar_pow>(
      pow(c(2), c(std::numeric_limits<double>::infinity()))));
  EXPECT_EQ(exponent_kind(pow(c(2), c(0.5))), "double");
}

TEST(NumberKind, ACoefficientFoldingToOneIsDropped) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(c(2) * (c(rational_t{1, 2}) * x), x);
  EXPECT_EQ((c(rational_t{1, 2}) * x) * c(2), x);
  EXPECT_EQ(c(2) * (c(rational_t{-1, 2}) * x), -x);
  EXPECT_EQ(c(2) * (c(rational_t{1, 2}) * x * y), x * y);
  EXPECT_EQ((c(rational_t{1, 2}) * x * y) * c(2), x * y);
  EXPECT_EQ(c(0.5) * (c(2) * x), c(1.0) * x);
  auto [X] =
      make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}});
  auto const tr = trace(X);
  EXPECT_EQ(c(2) * (c(rational_t{1, 2}) * tr), tr);
  EXPECT_EQ((c(rational_t{1, 2}) * tr) * c(2), tr);
}

} // namespace numsim::cas

#endif // NUMBERKINDTEST_H
