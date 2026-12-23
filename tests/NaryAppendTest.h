#ifndef NARY_APPEND_TEST_H
#define NARY_APPEND_TEST_H

#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>

namespace numsim::cas {

// s += t and std::move(s) + t edit the node of s when no other handle holds
// it; any other handle keeps its value (#611).
TEST(NaryAppend, UnsharedSumIsExtendedInPlace) {
  auto [x, y, z, w] = make_scalar_variable("ap_x", "ap_y", "ap_z", "ap_w");
  auto s = x + y;
  auto const *node = s.data().get();
  s += z;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, x + y + z);
  auto moved = std::move(s) + w;
  EXPECT_EQ(moved.data().get(), node);
  EXPECT_EQ(moved, x + y + z + w);
  moved += make_scalar_constant(3);
  EXPECT_EQ(moved.data().get(), node);
  EXPECT_EQ(moved, x + y + z + w + 3);
}

TEST(NaryAppend, SharedSumIsCopied) {
  auto [x, y, z] = make_scalar_variable("sh_x", "sh_y", "sh_z");
  auto s = x + y;
  auto const other = s;
  s += z;
  EXPECT_NE(s.data().get(), other.data().get());
  EXPECT_EQ(other, x + y);
  EXPECT_EQ(s, x + y + z);
  auto const sum = s + x;
  EXPECT_EQ(s, x + y + z);
  EXPECT_EQ(sum, 2 * x + y + z);
}

// A node that was an operand keeps its structure even after the parent is
// gone, so the append copies it instead of throwing.
TEST(NaryAppend, FormerOperandIsCopied) {
  auto [x, y, z] = make_scalar_variable("fo_x", "fo_y", "fo_z");
  auto s = x + y;
  auto p = x * y;
  { [[maybe_unused]] auto const parent = sin(s) + cos(p); }
  ASSERT_TRUE(s.get().seal().closed());
  auto const *sum_node = s.data().get();
  auto const *product_node = p.data().get();
  EXPECT_NO_THROW(s += z);
  EXPECT_NO_THROW(p *= z);
  EXPECT_NE(s.data().get(), sum_node);
  EXPECT_NE(p.data().get(), product_node);
  EXPECT_EQ(s, x + y + z);
  EXPECT_EQ(p, x * y * z);
}

TEST(NaryAppend, UnsharedProductTakesAPlainFactorInPlace) {
  auto [x, y, z] = make_scalar_variable("pp_x", "pp_y", "pp_z");
  auto p = 2 * x * y;
  auto const *node = p.data().get();
  p *= z;
  EXPECT_EQ(p.data().get(), node);
  EXPECT_EQ(p, 2 * x * y * z);
  EXPECT_EQ(p.get<scalar_mul>().coeff(), make_scalar_constant(2));
  auto const other = p;
  p *= sin(x);
  EXPECT_EQ(other, 2 * x * y * z);
  EXPECT_EQ(p, 2 * x * y * z * sin(x));
}

// Factors that merge still take the normal-form path.
TEST(NaryAppend, MergingFactorsKeepTheNormalForm) {
  auto [x, y] = make_scalar_variable("mf_x", "mf_y");
  auto p = x * y;
  p *= x;
  EXPECT_EQ(p, pow(x, 2) * y);
  p *= y;
  EXPECT_EQ(p, pow(x, 2) * pow(y, 2));
  auto q = x * y;
  q *= -x;
  EXPECT_EQ(q, -(pow(x, 2) * y));
  auto r = x * y;
  r *= make_scalar_constant(3);
  EXPECT_EQ(r, 3 * x * y);
}

// A fact inferred before an in-place append does not survive it.
TEST(NaryAppend, InPlaceAppendDropsInferredFacts) {
  auto [x, y] = make_scalar_variable("if_x", "if_y", positive{});
  auto [z] = make_scalar_variable("if_z", negative{});
  auto s = x + y;
  auto p = x * y;
  ASSERT_TRUE(is_positive(s));
  ASSERT_TRUE(is_positive(p));
  auto const *sum_node = s.data().get();
  auto const *product_node = p.data().get();
  s += z;
  p *= z;
  ASSERT_EQ(s.data().get(), sum_node);
  ASSERT_EQ(p.data().get(), product_node);
  EXPECT_FALSE(is_positive(s));
  EXPECT_FALSE(is_positive(p));
  EXPECT_TRUE(is_negative(p));
  EXPECT_EQ(s.get().hash_value(), (x + y + z).get().hash_value());
  EXPECT_EQ(p.get().hash_value(), (x * y * z).get().hash_value());
}

// The product rule differentiates each factor once and skips factors that
// do not depend on the variable.
TEST(NaryAppend, ProductRuleMatchesTheExpandedForm) {
  auto [x, y, z] = make_scalar_variable("pr_x", "pr_y", "pr_z");
  EXPECT_EQ(diff(x * y * z, x), y * z);
  EXPECT_EQ(diff(3 * x * y, x), 3 * y);
  EXPECT_EQ(diff(x * y, x), y);
  EXPECT_EQ(diff(x * sin(x) * y, x), y * sin(x) + x * y * cos(x));
  EXPECT_EQ(diff(y * z, x), get_scalar_zero());
}

} // namespace numsim::cas

#endif // NARY_APPEND_TEST_H
