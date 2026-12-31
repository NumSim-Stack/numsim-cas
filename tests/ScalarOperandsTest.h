#ifndef SCALAROPERANDSTEST_H
#define SCALAROPERANDSTEST_H

#include <gtest/gtest.h>
#include <set>
#include <thread>
#include <vector>

#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_operands.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>

#include "ScalarProgramHelpers.h"

namespace numsim::tenscas {

TEST(ScalarOperands, OfEachKindOfNode) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  using v = std::vector<expression_holder<scalar_expression>>;
  EXPECT_TRUE(operands(x).empty());
  EXPECT_TRUE(operands(make_scalar_constant(2)).empty());
  EXPECT_EQ(operands(sin(x)), (v{x}));
  EXPECT_EQ(operands(pow(x, y)), (v{x, y}));
  EXPECT_EQ(operands(max(x, y)), (v{x, y}));
  auto c = lt(x, y);
  EXPECT_EQ(operands(if_then_else(c, x, y)), (v{c, x, y}));
  // A sum lists its coefficient first, then its terms.
  const auto sum = operands(x + y + 3);
  ASSERT_EQ(sum.size(), 3u);
  EXPECT_EQ(sum[0], make_scalar_constant(3));
  EXPECT_EQ(operands(x * y).size(), 2u);
}

TEST(ScalarOperands, RebuildingFromItsOwnOperandsGivesTheSameExpression) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto z = make_expression<scalar>("z");
  for (unsigned seed = 1; seed <= 300; ++seed) {
    program_test::generator gen(seed, {x, y, z});
    const auto e = gen(4);
    std::vector<expression_holder<scalar_expression>> stack{e};
    while (!stack.empty()) {
      auto node = stack.back();
      stack.pop_back();
      const auto ops = operands(node);
      if (!ops.empty()) {
        EXPECT_EQ(with_operands(node, ops), node)
            << to_string(node) << " (seed " << seed << ")";
      }
      stack.insert(stack.end(), ops.begin(), ops.end());
    }
  }
}

TEST(ScalarOperands, ReplacingAnOperandSimplifies) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  using v = std::vector<expression_holder<scalar_expression>>;
  EXPECT_EQ(with_operands(sin(x), v{y}), sin(y));
  EXPECT_EQ(with_operands(pow(x, y), v{x, make_scalar_constant(1)}), x);
  EXPECT_EQ(with_operands(x + y, v{x, x}), 2 * x);
  EXPECT_EQ(with_operands(x * y, v{x, y, make_scalar_constant(3)}), 3 * x * y);
}

TEST(ScalarOperands, WrongCounts) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  using v = std::vector<expression_holder<scalar_expression>>;
  EXPECT_THROW((void)with_operands(sin(x), v{x, y}), invalid_expression_error);
  EXPECT_THROW((void)with_operands(pow(x, y), v{x}), invalid_expression_error);
  EXPECT_THROW((void)with_operands(x + y, v{}), invalid_expression_error);
  EXPECT_EQ(with_operands(x, v{}), x);
  EXPECT_THROW((void)with_operands(x, v{y}), invalid_expression_error);
}

TEST(ScalarOperands, InvalidOperandThrows) {
  auto [x, y] = make_scalar_variable("x", "y");
  using expr_t = expression_holder<scalar_expression>;
  using v = std::vector<expr_t>;
  EXPECT_THROW((void)with_operands(sin(x), v{expr_t{}}),
               invalid_expression_error);
  EXPECT_THROW((void)with_operands(pow(x, y), v{x, expr_t{}}),
               invalid_expression_error);
  EXPECT_THROW((void)with_operands(x + y, v{x, expr_t{}}),
               invalid_expression_error);
}

namespace deep_copy_test {
using expr_t = expression_holder<scalar_expression>;

// The nodes of `e`, except the global zero and one.
inline std::set<scalar_expression const *> nodes(expr_t const &e) {
  std::set<scalar_expression const *> out;
  std::vector<expr_t> stack{e};
  while (!stack.empty()) {
    auto n{stack.back()};
    stack.pop_back();
    if (n != get_scalar_zero() && n != get_scalar_one())
      out.insert(&n.get());
    for (auto const &op : operands(n))
      stack.push_back(op);
  }
  return out;
}
} // namespace deep_copy_test

TEST(ScalarDeepCopy, IsEqualAndSharesNoNode) {
  auto [x, y] = make_scalar_variable("x", "y");
  std::vector<deep_copy_test::expr_t> cases{
      x, make_scalar_constant(2.5), 2.5 * x * pow(sin(y), 3) + exp(-x) + 1.5,
      if_then_else(lt(x, y), max(x, tanh(y)), sqrt(abs(x)) - log(y)),
      make_expression<scalar_named_expression>("f", cosh(x) / y)};
  for (auto const &e : cases) {
    auto c{deep_copy(e)};
    EXPECT_EQ(c, e);
    EXPECT_EQ(c.get().hash_value(), e.get().hash_value());
    EXPECT_EQ(to_string(c), to_string(e));
    auto const a{deep_copy_test::nodes(e)};
    for (auto const *n : deep_copy_test::nodes(c))
      EXPECT_FALSE(a.contains(n)) << to_string(e);
  }
}

// A subexpression that occurs several times is copied once: the copy has as
// many nodes as the original, where one copy per occurrence would be 2^30.
TEST(ScalarDeepCopy, KeepsSharedSubexpressionsShared) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto e{x + y};
  for (int k = 0; k < 30; ++k)
    e = sin(e) * cos(e) + (k + 1);
  auto const distinct_nodes = [](deep_copy_test::expr_t const &root) {
    std::set<scalar_expression const *> seen;
    std::vector<deep_copy_test::expr_t> stack{root};
    while (!stack.empty()) {
      auto n{stack.back()};
      stack.pop_back();
      if (!seen.insert(&n.get()).second)
        continue;
      for (auto const &op : operands(n))
        stack.push_back(op);
    }
    return seen;
  };
  auto const c{deep_copy(e)};
  auto const original{distinct_nodes(e)};
  auto const copied{distinct_nodes(c)};
  EXPECT_EQ(copied.size(), original.size());
  EXPECT_EQ(c.get().hash_value(), e.get().hash_value());
  for (auto const *n : copied) {
    if (n != &get_scalar_zero().get() && n != &get_scalar_one().get()) {
      EXPECT_FALSE(original.contains(n));
    }
  }
}

TEST(ScalarDeepCopy, KeepsAssumptions) {
  auto x = make_expression<scalar>("x");
  x.assumption(positive{});
  auto c{deep_copy(sqrt(x) + x)};
  for (auto const &op : operands(c)) {
    if (is_same<scalar>(op)) {
      EXPECT_TRUE(is_positive(op));
    }
  }
}

// Each thread hashes its own copy of a shared, not yet hashed expression;
// run under ThreadSanitizer this shows the copies share no hash cache.
TEST(ScalarDeepCopy, CopiesCanBeHashedConcurrently) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto e{x};
  for (int i = 0; i < 100; ++i)
    e = make_expression<scalar_sin>(e * y);
  std::vector<std::size_t> seen(4);
  std::vector<deep_copy_test::expr_t> copies;
  for (std::size_t t = 0; t < seen.size(); ++t)
    copies.push_back(deep_copy(e));
  std::vector<std::thread> threads;
  for (std::size_t t = 0; t < seen.size(); ++t)
    threads.emplace_back([&, t] { seen[t] = copies[t].get().hash_value(); });
  for (auto &th : threads)
    th.join();
  for (auto h : seen)
    EXPECT_EQ(h, e.get().hash_value());
}

} // namespace numsim::tenscas

#endif // SCALAROPERANDSTEST_H
