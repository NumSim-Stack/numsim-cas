#ifndef SCALEDLIKETERMSTEST_H
#define SCALEDLIKETERMSTEST_H

#include "cas_test_helpers.h"
#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <tuple>
#include <vector>

namespace numsim::cas {

// A term merges with its scaled form when two sums meet, whichever sum
// holds which.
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

// A bare x and 2*x in two different sums.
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

// A sum subtracted from a term or a sum, and a term added to a sum holding
// its scaled form.
TEST(ScaledLikeTerms, SubtractedSumsMerge) {
  auto [x, p] = make_scalar_variable("x", "p");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_PRINT((x - p) - c(2) * x, "-p-x");
  EXPECT_PRINT(x - (p - p / c(-2)), "-(3/2)*p+x");
  EXPECT_PRINT(x * (c(1) / c(3)) - (-x), "(4/3)*x");
  EXPECT_PRINT((c(2) * x - p) - x, "-p+x");
  EXPECT_PRINT(x - (p + c(2) * x), "-p-x");
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  EXPECT_PRINT(x * A - (B + A), "-(1-x)*A-B");
  EXPECT_PRINT(A - (B + x * A), "(1-x)*A-B");
  EXPECT_PRINT((A - B) - x * A, "(1-x)*A-B");
  EXPECT_PRINT(A * pow(p, -1) - (skew(A) + (A + B)),
               "-B-(1-pow(p,-1))*sym(A)-(2-pow(p,-1))*skew(A)");
  EXPECT_PRINT(B + (B * x + A), "A+(1+x)*B");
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

// Merging into a sum keeps its index in step: the term merged away is gone
// from the index too, so the next lookup finds the merged term.
TEST(LikeTermIndex, MergeOrInsertKeepsTheIndexInStep) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto sum{make_expression<scalar_add>()};
  auto &add{sum.get<scalar_add>()};
  add.push_back(c(2) * x);
  add.push_back(y);
  add.merge_or_insert(x);
  add.merge_or_insert(x);
  EXPECT_EQ(add.size(), 2u);
  EXPECT_EQ(sum, c(4) * x + y);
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

// Merging two sums looks each term up in O(log n); a scan of the other sum
// per term would make merging like terms grow like n^2. Each merge is timed
// against a merge of unrelated terms of the same size, so load cancels.
TEST(ScaledLikeTerms, MergeCostGrowsLikeNLogN) {
  auto const c = make_scalar_constant(2);
  auto const sum_of = [](std::size_t n, auto &&term) {
    auto sum{make_expression<scalar_add>()};
    for (std::size_t i = 0; i < n; ++i)
      sum.get<scalar_add>().push_back(term(i));
    return sum;
  };
  auto const symbol = [](char const *name, std::size_t i) {
    return make_expression<scalar>(name + std::to_string(i));
  };
  auto const seconds = [](auto const &lhs, auto const &rhs) {
    double best = 1e300;
    for (int rep = 0; rep < 3; ++rep) {
      auto const start{std::chrono::steady_clock::now()};
      auto const sum{lhs + rhs};
      std::chrono::duration<double> const took{
          std::chrono::steady_clock::now() - start};
      best = std::min(best, took.count());
    }
    return best;
  };
  auto const relative_cost = [&](std::size_t n) {
    auto const bare = sum_of(n, [&](std::size_t i) { return symbol("v", i); });
    auto const scaled =
        sum_of(n, [&](std::size_t i) { return c * symbol("v", i); });
    auto const other = sum_of(n, [&](std::size_t i) { return symbol("w", i); });
    EXPECT_EQ((bare + scaled).get<scalar_add>().size(), n);
    return seconds(bare, scaled) / seconds(bare, other);
  };
  double const small = relative_cost(1000);
  double const large = relative_cost(16000);
  EXPECT_LT(large, 4 * small)
      << "like terms against unrelated ones, 1000: " << small
      << ", 16000: " << large;
}

} // namespace numsim::cas

#endif // SCALEDLIKETERMSTEST_H
