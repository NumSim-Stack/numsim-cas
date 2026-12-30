#ifndef TENSORLIKETERMSTEST_H
#define TENSORLIKETERMSTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"
#include <tuple>

namespace numsim::tenscas {

namespace {

auto like_terms_tensors() {
  return make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}},
                              std::tuple{"Y", std::size_t{3}, std::size_t{2}},
                              std::tuple{"A", std::size_t{3}, std::size_t{2}});
}

} // namespace

// A negated term merges with a scaled like term, as in the scalar domain.
TEST(TensorLikeTerms, SubtractionMergesScaledLikeTerms) {
  auto [X, Y, A] = like_terms_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(c(2) * X - c(3) * X, -X);
  EXPECT_EQ(X - c(2) * X, -X);
  EXPECT_EQ(c(3) * X - X, c(2) * X);
  EXPECT_EQ(c(2) * X - c(5) * X, -(c(3) * X));
  EXPECT_TRUE(is_same<tensor_zero>(c(2) * X - c(2) * X));
}

TEST(TensorLikeTerms, NegationsMergeWithScaledLikeTerms) {
  auto [X, Y, A] = like_terms_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(-(c(2) * X) + c(3) * X, X);
  EXPECT_EQ(c(3) * X + -(c(2) * X), X);
  EXPECT_EQ(c(2) * X + c(-3) * X, -X);
  EXPECT_EQ(-(c(2) * X) + -(c(3) * X), -(c(5) * X));
  EXPECT_TRUE(is_same<tensor_zero>(-(c(2) * X) + c(2) * X));
}

TEST(TensorLikeTerms, SumsMergeScaledLikeTerms) {
  auto [X, Y, A] = like_terms_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ((c(2) * X + Y) - c(3) * X, Y - X);
  EXPECT_EQ((A + c(2) * X) + -(c(3) * X), A - X);
  EXPECT_EQ((A + Y + c(2) * X) - c(2) * X, A + Y);
  EXPECT_EQ((A - c(2) * X) + c(5) * X, A + c(3) * X);
}

// Merges that worked before stay as they were.
TEST(TensorLikeTerms, ExistingMergesAreUnchanged) {
  auto [X, Y, A] = like_terms_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(X - (-(c(2) * X)), c(3) * X);
  EXPECT_EQ(c(2) * X - (-(c(3) * X)), c(5) * X);
  EXPECT_EQ(c(2) * X + c(3) * X, c(5) * X);
  EXPECT_EQ(X + X, c(2) * X);
  EXPECT_TRUE(is_same<tensor_zero>(X - X));
  EXPECT_TRUE(is_same<tensor_zero>(X + (-X)));
  EXPECT_EQ(X + Y - Y, X);
}

// Like terms with the same coefficient add their coefficients too; the pair
// is not doubled as a whole, which nested 2*(2*X).
TEST(TensorLikeTerms, EqualCoefficientsAdd) {
  auto [X, Y, A] = like_terms_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto [a] = make_scalar_variable("a");
  EXPECT_EQ(c(2) * X + c(2) * X, c(4) * X);
  EXPECT_EQ(c(0.5) * X + c(0.5) * X, c(1.0) * X);
  EXPECT_EQ((c(1) / c(2)) * X + (c(1) / c(2)) * X, X);
  EXPECT_EQ(a * X + a * X, (c(2) * a) * X);
  EXPECT_EQ((c(2) * X + Y) + c(2) * X, c(4) * X + Y);
  EXPECT_EQ(c(2) * X + (c(2) * X + Y), c(4) * X + Y);
  EXPECT_EQ(-(c(2) * X) - c(2) * X, -(c(4) * X));
  EXPECT_EQ(c(2) * trans(X) + c(2) * trans(X), c(4) * trans(X));
  EXPECT_TRUE(is_same<tensor_zero>((c(2) * X + c(2) * X) - c(4) * X));
}

} // namespace numsim::tenscas

#endif // TENSORLIKETERMSTEST_H
