#ifndef NEGATEDLIKETERMSTEST_H
#define NEGATEDLIKETERMSTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"
#include <tuple>

namespace numsim::tenscas {

// A negated term merges with a scaled like term (#468, cause 2).
TEST(NegatedLikeTerms, ScalarPairsMerge) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(-x + c(2) * x, x);
  EXPECT_EQ(-(c(2) * x) + c(3) * x, x);
  EXPECT_EQ(c(2) * x + -(c(3) * x), -x);
  EXPECT_EQ(-x + -(c(2) * x), -(c(3) * x));
  EXPECT_EQ(-(c(2) * x * y) + c(5) * x * y, c(3) * x * y);
  EXPECT_TRUE(is_same<scalar_zero>(-(c(2) * x) + c(2) * x));
}

TEST(NegatedLikeTerms, ScalarSumsMerge) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ((c(2) * x + y) - (c(3) * x + y), -x);
  EXPECT_EQ((c(2) * x + y) - c(3) * x, y - x);
  EXPECT_EQ((c(2) * x + y) - (c(3) * x + z), y - z - x);
  EXPECT_EQ((y - c(2) * x) - c(3) * x, y - c(5) * x);
  EXPECT_EQ((y - c(2) * x) + c(5) * x, y + c(3) * x);
  EXPECT_EQ((c(2) * x * y + z) - c(3) * x * y, z - x * y);
}

TEST(NegatedLikeTerms, TensorToScalarMerges) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const t = trace(A);
  EXPECT_EQ(-(c(2) * t) + c(3) * t, t);
  EXPECT_EQ((c(2) * t + det(A)) - (c(3) * t + det(A)), -t);
  EXPECT_EQ((c(2) * t + det(A)) - c(3) * t, det(A) - t);
}

// Merges that worked before stay as they were.
TEST(NegatedLikeTerms, ExistingMergesAreUnchanged) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(x + x, c(2) * x);
  EXPECT_EQ(c(2) * x + c(3) * x, c(5) * x);
  EXPECT_EQ(c(2) * x - c(3) * x, -x);
  EXPECT_TRUE(is_same<scalar_zero>(x - x));
  EXPECT_TRUE(is_same<scalar_zero>(-x + x));
  EXPECT_TRUE(is_same<scalar_zero>((x + y) - (x + y)));
  EXPECT_EQ((x + y) + x, c(2) * x + y);
}

} // namespace numsim::tenscas

#endif // NEGATEDLIKETERMSTEST_H
