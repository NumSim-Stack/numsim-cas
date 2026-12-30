#ifndef TENSORSUMFORMTEST_H
#define TENSORSUMFORMTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>

namespace numsim::tenscas {

namespace tensor_sum_form_test {
using X = expression_holder<tensor_expression>;

// Every order and both bracketings of the sum of three terms.
inline std::vector<X> sums_of(std::array<X, 3> const &terms) {
  std::vector<X> sums;
  std::array order{0, 1, 2};
  do {
    auto const &a = terms[order[0]], &b = terms[order[1]], &c = terms[order[2]];
    sums.push_back((a + b) + c);
    sums.push_back(a + (b + c));
  } while (std::ranges::next_permutation(order).found);
  return sums;
}
} // namespace tensor_sum_form_test

// A projector pair joins wherever its two terms stand in a sum.
TEST(TensorSumForm, ProjectorPairJoinsInALongerSum) {
  using namespace tensor_sum_form_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  for (auto s : sums_of({vol(A), dev(A), B}))
    EXPECT_EQ(s, sym(A) + B) << to_string(s);
  for (auto s : sums_of({sym(A), skew(A), B}))
    EXPECT_EQ(s, A + B) << to_string(s);
  // what a pair gives is a term of the sum: it joins a like term
  for (auto s : sums_of({sym(A), skew(A), A}))
    EXPECT_EQ(s, 2 * A) << to_string(s);
  // and it is the partner of a third projector
  for (auto s : sums_of({vol(A), dev(A), skew(A)}))
    EXPECT_EQ(s, A) << to_string(s);
}

TEST(TensorSumForm, NegatedProjectorPairJoins) {
  using namespace tensor_sum_form_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  EXPECT_EQ(B - vol(A) - dev(A), B - sym(A));
  EXPECT_EQ((B - sym(A)) - skew(A), B - A);
  EXPECT_EQ(-vol(A) - dev(A), -sym(A));
  // a term and a negated one are no pair
  EXPECT_EQ(to_string(B + vol(A) - dev(A)), to_string((B - dev(A)) + vol(A)));
  EXPECT_EQ((B + vol(A) - dev(A)).get<tensor_add>().size(), 3u);
}

// Projectors on different arguments, scaled ones and the same projector twice
// are no pair.
TEST(TensorSumForm, OnlyAPairOfOneArgumentJoins) {
  using namespace tensor_sum_form_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  EXPECT_EQ((vol(A) + dev(B)).get<tensor_add>().size(), 2u);
  EXPECT_EQ((2 * vol(A) + dev(A)).get<tensor_add>().size(), 2u);
  EXPECT_EQ(dev(A) + B + dev(A), 2 * dev(A) + B);
}

// Like terms join under a scalar coefficient of any form, in any order.
TEST(TensorSumForm, LikeTermsJoinUnderScalarCoefficients) {
  using namespace tensor_sum_form_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  for (auto s : sums_of({x * A, B, y * A}))
    EXPECT_EQ(s, (x + y) * A + B) << to_string(s);
  for (auto s : sums_of({x * A, B, -(x * A)}))
    EXPECT_EQ(s, B) << to_string(s);
  for (auto s : sums_of({A, -(2 * A), A}))
    EXPECT_TRUE(is_same<tensor_zero>(s)) << to_string(s);
  EXPECT_EQ((A + B) - (x * A + B), A - x * A);
}

// The sign of a negated term stays outside the joined coefficient, also for
// a coefficient that is no real number: every order has one form.
TEST(TensorSumForm, NegatedTermsWithNaNCoefficientsHaveOneForm) {
  using namespace tensor_sum_form_test;
  auto [y] = make_scalar_variable("y");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const nan =
      make_scalar_constant(std::numeric_limits<double>::quiet_NaN());
  auto const text = [](X e) { return to_string(e); };
  for (auto const &terms : {std::array<X, 3>{-(nan * A), -(y * A), B},
                            std::array<X, 3>{nan * A, y * A, B},
                            std::array<X, 3>{nan * A, -(y * A), B},
                            std::array<X, 3>{-(nan * A), y * A, B},
                            std::array<X, 3>{-(nan * A), -(y * A), -A}}) {
    auto const sums = sums_of(terms);
    for (auto const &s : sums)
      EXPECT_EQ(text(s), text(sums.front()));
  }
  EXPECT_EQ(text(-(nan * A) - y * A), "nan*zero_tensor(3,2)");
  EXPECT_EQ(text(-(-(nan * A) - y * A)), text(nan * A + y * A));
  EXPECT_EQ(text(-(nan * A) - y * A), text(-(nan * A + y * A)));
}

// A sum that no other handle holds takes a term in place; a shared one is
// copied and keeps its value.
TEST(TensorSumForm, AppendEditsAnUnsharedSumInPlace) {
  using namespace tensor_sum_form_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  auto const D = make_expression<tensor>("D", 3, 2);
  auto s = A + B;
  auto const *node = s.data().get();
  s += C;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, A + (B + C));
  auto const kept = s;
  s += D;
  EXPECT_NE(s.data().get(), kept.data().get());
  EXPECT_EQ(kept, A + B + C);
  EXPECT_EQ(s, A + B + C + D);
  s = std::move(s) - D;
  EXPECT_EQ(s, kept);
}

} // namespace numsim::tenscas

#endif // TENSORSUMFORMTEST_H
