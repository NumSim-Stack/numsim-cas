#ifndef SUMFORMTEST_H
#define SUMFORMTEST_H

#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>

#include <utility>
#include <vector>

namespace numsim::cas {

// sin(x)^2 + cos(x)^2 is a rule on the terms of a sum, so the two meet
// wherever they stand in the operands.
TEST(SumForm, PythagoreanPairMeetsInALongerSum) {
  auto [x, y, z] = make_scalar_variable("sf_x", "sf_y", "sf_z");
  auto const s2 = pow(sin(x), 2);
  auto const c2 = pow(cos(x), 2);
  auto const expected = 1 + y + z;
  EXPECT_EQ((s2 + y) + (c2 + z), expected);
  EXPECT_EQ((c2 + z) + (s2 + y), expected);
  EXPECT_EQ((s2 + y + z) + c2, expected);
  EXPECT_EQ(s2 + (y + z + c2), expected);
  EXPECT_EQ((s2 + y) - (-c2 - z), expected);
  EXPECT_EQ((2 * s2 + c2 + y + z) - s2, expected);
  EXPECT_EQ((3 + s2) + (c2 - 4), get_scalar_zero());
  EXPECT_EQ((y - s2) - c2, y - 1);
  EXPECT_EQ(-s2 - c2, make_scalar_constant(-1));
  // only a pair of one sign is one: a scaled term or one negated term stays
  EXPECT_EQ((2 * s2 + y) + c2, 2 * s2 + c2 + y);
  EXPECT_EQ((y - s2) + c2, y - s2 + c2);
  EXPECT_EQ((s2 + y) + pow(cos(y), 2), s2 + y + pow(cos(y), 2));
}

// A negated or scaled term is appended to the node of an unshared sum, as a
// bare one is.
TEST(SumForm, NegatedAndScaledTermsAreAppendedInPlace) {
  auto [x, y, z, w] = make_scalar_variable("sn_x", "sn_y", "sn_z", "sn_w");
  auto s = x + y;
  auto const *node = s.data().get();
  s += -z;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, x + y - z);
  s += -2 * w;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, x + y - z - 2 * w);
  s = std::move(s) - x;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, y - z - 2 * w);
  s += 2 * w;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, y - z);
  auto const other = s;
  s += -x;
  EXPECT_EQ(other, y - z);
  EXPECT_EQ(s, y - z - x);
}

// A sum is the same whether its terms come one by one, in reverse, as two
// halves or flipped and subtracted.
TEST(SumForm, SumIsRebuiltFromItsTerms) {
  auto [x, y, z] = make_scalar_variable("sr_x", "sr_y", "sr_z");
  std::vector<expression_holder<scalar_expression>> const sums{
      x + y,
      2 * x - y + 3,
      x - 2 * y * z - z,
      make_scalar_constant(0.5) + sin(x) - 3 * pow(y, 2) + x * y,
      2 * (x + y) + z - x,
      1 + pow(sin(x), 2) + pow(cos(y), 2) - exp(z)};
  for (auto const &sum : sums) {
    ASSERT_TRUE(is_same<scalar_add>(sum)) << to_string(sum);
    auto const &node = sum.get<scalar_add>();
    std::vector<expression_holder<scalar_expression>> terms;
    if (node.coeff().is_valid())
      terms.push_back(node.coeff());
    for (auto const &[key, term] : node.symbol_map())
      terms.push_back(term);
    expression_holder<scalar_expression> forward, backward, first, second;
    expression_holder<scalar_expression> flipped = get_scalar_zero();
    for (std::size_t i = 0; i < terms.size(); ++i) {
      forward += terms[i];
      backward += terms[terms.size() - 1 - i];
      (i % 2 ? first : second) += terms[i];
      flipped = flipped - terms[i];
    }
    EXPECT_EQ(forward, sum) << to_string(sum);
    EXPECT_EQ(backward, sum) << to_string(sum);
    EXPECT_EQ(first + second, sum) << to_string(sum);
    EXPECT_EQ(get_scalar_zero() - flipped, sum) << to_string(sum);
    EXPECT_EQ(sum - sum, get_scalar_zero());
    EXPECT_EQ(sum + (-sum), get_scalar_zero());
  }
}

// Like terms whose coefficients overflow when added are still one term: the
// sum of the two is kept as written and is its coefficient.
TEST(SumForm, LikeTermsJoinWhenTheirCoefficientsOverflow) {
  auto [x, y, z] = make_scalar_variable("so_x", "so_y", "so_z");
  auto const a = make_scalar_constant(1e308);
  auto const b = make_scalar_constant(1.5e308);
  auto const scaled = [](expression_holder<scalar_expression> coeff,
                         expression_holder<scalar_expression> const &core) {
    auto term = make_expression<scalar_mul>();
    term.get<scalar_mul>().push_back(core);
    term.get<scalar_mul>().set_coeff(std::move(coeff));
    return term;
  };
  auto const joined = scaled(a + b, x);
  EXPECT_EQ(to_string(joined), "(1e+308+1.5e+308)*so_x");
  EXPECT_EQ(a * x + b * x, joined);
  EXPECT_EQ(b * x + a * x, joined);
  EXPECT_EQ(x * a + x * b, joined);
  EXPECT_EQ(a * x - (-(b * x)), joined);
  EXPECT_EQ(a * x - (-b) * x, joined);
  EXPECT_EQ(-(a * x) - b * x, -joined);
  EXPECT_EQ(-(b * x) - a * x, -joined);
  EXPECT_EQ(to_string(-(a * x) - b * x), "-(1e+308+1.5e+308)*so_x");

  auto const twice = scaled(a + a, x);
  EXPECT_EQ(to_string(twice), "(1e+308+1e+308)*so_x");
  EXPECT_EQ(a * x + a * x, twice);
  EXPECT_EQ(-(a * x) - a * x, -twice);

  // in a longer sum, and for a product as the like term
  for (auto const &sum : {(a * x + y) + (b * x + z), (b * x + z) + (a * x + y),
                          y + a * x + z + b * x, (y + a * x) - (-z - b * x)}) {
    ASSERT_TRUE(is_same<scalar_add>(sum)) << to_string(sum);
    EXPECT_EQ(sum.get<scalar_add>().size(), 3u) << to_string(sum);
    EXPECT_EQ(sum, joined + y + z) << to_string(sum);
  }
  EXPECT_EQ((a * x + y) + a * x, twice + y);
  EXPECT_EQ(to_string(a * x * y + b * x * y), "(1e+308+1.5e+308)*so_x*so_y");
  EXPECT_EQ(a * x * y + y * x * b, b * y * x + x * y * a);

  // coefficients of opposite signs fold
  EXPECT_EQ(a * x - b * x, make_scalar_constant(-5e307) * x);
}

} // namespace numsim::cas

#endif // SUMFORMTEST_H
