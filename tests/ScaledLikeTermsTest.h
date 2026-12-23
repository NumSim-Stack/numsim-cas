#ifndef SCALEDLIKETERMSTEST_H
#define SCALEDLIKETERMSTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <tuple>
#include <vector>

namespace numsim::cas {

// A term merges with its scaled form when two sums meet, whichever sum
// holds which (#468, cause 1).
TEST(ScaledLikeTerms, ScalarSumsMerge) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ((x + y) + (c(2) * x + y), c(3) * x + c(2) * y);
  EXPECT_EQ((c(2) * x + y) + (x + z), c(3) * x + y + z);
  EXPECT_EQ((x + y) + (c(2) * x + z), c(3) * x + y + z);
  EXPECT_EQ((sin(x) + y) + (c(2) * sin(x) + z), c(3) * sin(x) + y + z);
  EXPECT_EQ((x + y) + (c(2) * x - y), c(3) * x);
  EXPECT_EQ((c(2) * x + y) + (c(-2) * x + z), y + z);
  // a negation meets its scaled form too: -x and -(2*x)
  EXPECT_EQ((y - x) + (z - c(2) * x), y + z - c(3) * x);
  EXPECT_EQ((y - c(2) * x) + (x + z), y + z - x);
}

// The cases of #603: bare x and 2*x in two different sums.
TEST(ScaledLikeTerms, SumsWithBareAndScaledTerms) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const expected{c(3) * x + z - y};
  EXPECT_EQ((x + z) + (c(2) * x - y), expected);
  EXPECT_EQ((x + z) - (y - c(2) * x), expected);
  EXPECT_EQ((x - y) + (c(2) * x + z), expected);
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const t = trace(A);
  EXPECT_EQ((t + det(A)) + (c(2) * t - norm(A)), c(3) * t + det(A) - norm(A));
}

TEST(ScaledLikeTerms, TensorToScalarSumsMerge) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const t = trace(A);
  EXPECT_EQ((t + det(A)) + (c(2) * t + norm(A)), c(3) * t + det(A) + norm(A));
  EXPECT_EQ((c(2) * t + det(A)) + (t + det(A)), c(3) * t + c(2) * det(A));
}

// A tensor scaled by a symbol hashes apart from the tensor, as c*T does in
// the n-ary domains; a tensor scaled by a number does not.
TEST(ScaledLikeTerms, TensorSumsMerge) {
  auto [A, B, C] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}},
                           std::tuple{"C", std::size_t{3}, std::size_t{2}});
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ((A + B) + (x * A + C), (x + c(1)) * A + B + C);
  EXPECT_EQ((x * A + B) + (A + C), (x + c(1)) * A + B + C);
  EXPECT_EQ((x * A + B) + A, (x + c(1)) * A + B);
  EXPECT_EQ((x * A + B) + (y * A + C), (x + y) * A + B + C);
  EXPECT_EQ((A + B) + (c(2) * A + C), c(3) * A + B + C);
}

// A copy of an index shares its entries; each side sees only its own
// changes, before and after it takes a private copy.
TEST(LikeTermIndex, CopiesSeeOnlyTheirOwnChanges) {
  using index_t = like_term_index<scalar_visitable_t>;
  using E = expression_holder<scalar_expression>;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = make_scalar_constant(2);
  auto const finds = [](index_t const &index, E const &term) {
    auto const *found = index.find(index_t::key_of(term));
    return found != nullptr && *found == term;
  };
  E const two_x{c * x}, minus_y{-y};
  index_t a;
  a.insert(x); // a bare term is not indexed
  EXPECT_TRUE(a.empty());
  a.insert(two_x);
  a.insert(minus_y);
  EXPECT_TRUE(finds(a, two_x));
  EXPECT_EQ(a.find(index_t::key_of(x)), a.find(index_t::key_of(two_x)));
  EXPECT_TRUE(finds(a, minus_y));
  EXPECT_EQ(a.find(index_t::key_of(y)), nullptr);

  index_t b{a};
  a.erase(minus_y);
  b.erase(two_x);
  std::vector<E> more;
  for (int i = 0; i < 40; ++i) {
    more.push_back(c * make_expression<scalar>("z" + std::to_string(i)));
    b.insert(more.back());
  }
  EXPECT_TRUE(finds(a, two_x));
  EXPECT_FALSE(finds(a, minus_y));
  EXPECT_FALSE(finds(a, more.front()));
  EXPECT_FALSE(finds(b, two_x));
  EXPECT_TRUE(finds(b, minus_y));
  for (auto const &term : more)
    EXPECT_TRUE(finds(b, term));
  b.clear();
  EXPECT_TRUE(b.empty());
  EXPECT_TRUE(finds(a, two_x));
}

// Merging two sums looks each term up in O(log n), so the cost of a merge
// grows like n log n; a scan of the other sum per term would grow like n^2.
TEST(ScaledLikeTerms, MergeCostGrowsLikeNLogN) {
  auto const c = make_scalar_constant(2);
  auto const seconds_to_merge = [&](std::size_t n) {
    auto bare{make_expression<scalar_add>()};
    auto scaled{make_expression<scalar_add>()};
    for (std::size_t i = 0; i < n; ++i) {
      auto v{make_expression<scalar>("v" + std::to_string(i))};
      scaled.get<scalar_add>().push_back(c * v);
      bare.get<scalar_add>().push_back(std::move(v));
    }
    double best = 1e300;
    for (int rep = 0; rep < 3; ++rep) {
      auto const start{std::chrono::steady_clock::now()};
      auto const sum{bare + scaled};
      std::chrono::duration<double> const took{
          std::chrono::steady_clock::now() - start};
      best = std::min(best, took.count());
      EXPECT_EQ(sum.get<scalar_add>().size(), n);
    }
    return best;
  };
  double const small = seconds_to_merge(1000);
  double const large = seconds_to_merge(8000);
  EXPECT_LT(large, 24 * small)
      << "1000 terms: " << small << " s, 8000 terms: " << large << " s";
}

} // namespace numsim::cas

#endif // SCALEDLIKETERMSTEST_H
