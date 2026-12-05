#ifndef VALUEHASHTEST_H
#define VALUEHASHTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"
#include <functional>
#include <tuple>
#include <unordered_set>

namespace numsim::cas {

namespace {

template <typename Holder> std::size_t value_hash_of(Holder const &expr) {
  return std::hash<Holder>{}(expr);
}

// Coefficient variants: like terms under hash_value(), told apart by the value
// hash.
template <typename Holder>
void expect_coefficient_variants(Holder const &lhs, Holder const &rhs) {
  EXPECT_NE(lhs, rhs);
  EXPECT_EQ(lhs.get().hash_value(), rhs.get().hash_value());
  EXPECT_NE(value_hash_of(lhs), value_hash_of(rhs));
}

template <typename Holder>
void expect_equal_values(Holder const &lhs, Holder const &rhs) {
  ASSERT_EQ(lhs, rhs);
  EXPECT_EQ(value_hash_of(lhs), value_hash_of(rhs));
}

} // namespace

TEST(ValueHash, ScalarCoefficientsAreHashed) {
  auto [x, y] = make_scalar_variable("x", "y");
  expect_coefficient_variants(sin(0.3 * x), sin(0.7 * x));
  expect_coefficient_variants(x + 0.5, x + 2.5);
  expect_coefficient_variants(2 * x * y, 3 * x * y);
  expect_coefficient_variants(exp(2 * x) + y, exp(3 * x) + y);
  EXPECT_NE(value_hash_of(pow(x, 0.3)), value_hash_of(pow(x, 0.7)));
}

TEST(ValueHash, TensorCoefficientsAreHashed) {
  auto [X, Y] =
      make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}},
                           std::tuple{"Y", std::size_t{3}, std::size_t{2}});
  expect_coefficient_variants(2 * X, 3 * X);
  expect_coefficient_variants(pow(X, 2), pow(X, 3));
  expect_coefficient_variants(X + 2 * Y, X + 3 * Y);
  expect_coefficient_variants(trans(2 * X), trans(3 * X));
}

TEST(ValueHash, TensorToScalarCoefficientsAreHashed) {
  auto [X] =
      make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}});
  expect_coefficient_variants(2 * trace(X), 3 * trace(X));
  expect_coefficient_variants(trace(X) + 2, trace(X) + 3);
  EXPECT_NE(value_hash_of(trace(X) * det(X) * 2),
            value_hash_of(trace(X) * det(X) * 3));
}

TEST(ValueHash, EqualExpressionsHashEqual) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  expect_equal_values(x + y + z, z + y + x);
  expect_equal_values(2 * x * y, y * x * 2);
  expect_equal_values(sin(2 * x) + y, y + sin(x * 2));
  expect_equal_values(make_scalar_constant(2) * x,
                      make_scalar_constant(2.0) * x);
  expect_equal_values(x + make_scalar_constant(3) * y,
                      make_scalar_constant(3.0) * y + x);
}

TEST(ValueHash, FollowsAnInPlaceChangeOfTheCoefficient) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const original = 2 * x * y;
  auto changed =
      make_expression<scalar_mul>(original.template get<scalar_mul>());
  EXPECT_EQ(value_hash_of(changed), value_hash_of(original));
  changed.template get<scalar_mul>().set_coeff(make_scalar_constant(3));
  EXPECT_EQ(value_hash_of(changed), value_hash_of(3 * x * y));
  EXPECT_NE(value_hash_of(changed), value_hash_of(original));
}

// A subexpression shared by several terms is hashed once per call; hashing
// each occurrence would take 2^40 steps here.
TEST(ValueHash, SharedSubexpressionsAreHashedOnce) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const build = [&] {
    auto e = x + y;
    for (int k = 0; k < 40; ++k) {
      e = e * y * 2 + e * z * 3 + (k + 1);
    }
    return e;
  };
  auto const a = build();
  EXPECT_EQ(value_hash_of(a), value_hash_of(build()));
  EXPECT_NE(value_hash_of(a), value_hash_of(a + 1));
}

TEST(ValueHash, HashSetsKeepCoefficientVariantsApart) {
  auto [x] = make_scalar_variable("x");
  std::unordered_set<expression_holder<scalar_expression>> set{
      sin(0.3 * x),
      sin(0.7 * x),
      x + 0.5,
      x + 2.5,
      make_scalar_constant(2) * x,
      make_scalar_constant(2.0) * x};
  EXPECT_EQ(set.size(), 5u);
  EXPECT_TRUE(set.contains(sin(0.7 * x)));
  EXPECT_FALSE(set.contains(sin(0.5 * x)));
}

TEST(ValueHash, InvalidExpressionThrows) {
  expression_holder<scalar_expression> empty;
  EXPECT_THROW(value_hash_of(empty), invalid_expression_error);
}

} // namespace numsim::cas

#endif // VALUEHASHTEST_H
