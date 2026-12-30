#ifndef TENSORPRODUCTBRACKETTEST_H
#define TENSORPRODUCTBRACKETTEST_H

#include <gtest/gtest.h>

#include <cstddef>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/tensor_latex_io.h>
#include <numsim_tenscas/tensor/visitors/tensor_printer.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_latex_io.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_printer.h>

namespace numsim::tenscas {

namespace product_bracket_test {

using tensor_t = expression_holder<tensor_expression>;
using t2s_t = expression_holder<tensor_to_scalar_expression>;

inline std::string text(tensor_t const &e) {
  std::stringstream ss;
  tensor_printer<std::stringstream> p(ss);
  p.apply(e);
  return ss.str();
}

inline std::string text(t2s_t const &e) {
  std::stringstream ss;
  tensor_to_scalar_printer<std::stringstream> p(ss);
  p.apply(e);
  return ss.str();
}

inline std::string latex(tensor_t const &e) { return to_latex(e); }
inline std::string latex(t2s_t const &e) { return to_latex(e); }

// Every product of ops[lo..hi] in every bracketing whose products are all
// single contractions of operands of rank sum >= 3.
inline std::vector<tensor_t> bracketings(std::vector<tensor_t> const &ops,
                                         std::size_t lo, std::size_t hi) {
  if (lo == hi)
    return {ops[lo]};
  std::vector<tensor_t> out;
  for (std::size_t m = lo; m < hi; ++m)
    for (auto const &l : bracketings(ops, lo, m))
      for (auto const &r : bracketings(ops, m + 1, hi))
        if (l.get().rank() + r.get().rank() >= 3)
          out.push_back(l * r);
  return out;
}

// Two expressions of the pool print alike only if they are ==.
template <typename Holder, typename Print>
void expect_print_determines_form(std::vector<Holder> const &pool,
                                  Print print) {
  std::map<std::string, Holder> seen;
  for (auto const &e : pool) {
    auto const [it, inserted] = seen.emplace(print(e), e);
    if (!inserted) {
      EXPECT_TRUE(it->second == e) << "two forms print " << it->first;
    }
  }
}

// Random products of 3 to 5 operands of rank 1 to 4 in all bracketings. Mode
// 1 scales operands by 2, -1 or tr(G); mode 2 repeats symbols.
template <std::size_t Dim> void check_random_bracketings(int mode) {
  std::mt19937 rng(770u + 7u * Dim + static_cast<unsigned>(mode));
  std::uniform_int_distribution<int> count_dist(3, 5), rank_dist(1, 4),
      scale_dist(0, 3), coin(0, 1);
  // One symbol per name, the name carrying the rank.
  std::vector<std::vector<tensor_t>> symbols(5);
  for (std::size_t r = 1; r <= 4; ++r)
    for (std::size_t i = 0; i < 5; ++i)
      symbols[r].push_back(make_expression<tensor>(
          std::string(1, "?aATF"[r]) + std::to_string(i + 1), Dim, r));
  auto const G = make_expression<tensor>("G", Dim, 2);
  auto const x = make_expression<scalar>("x");

  std::vector<tensor_t> tensors;
  std::vector<t2s_t> scalars;
  for (int seq = 0; seq < 40; ++seq) {
    std::size_t const n = static_cast<std::size_t>(count_dist(rng));
    std::vector<std::size_t> ranks(n);
    long total{};
    do {
      total = 0;
      for (auto &r : ranks) {
        r = static_cast<std::size_t>(rank_dist(rng));
        total += static_cast<long>(r);
      }
      total -= 2 * static_cast<long>(n - 1);
    } while (total < 1 || total > 4);
    std::vector<tensor_t> ops;
    for (std::size_t i = 0; i < n; ++i) {
      auto const &pool = symbols[ranks[i]];
      tensor_t op = pool[mode == 2 && coin(rng) ? 0 : i];
      if (mode == 1) {
        switch (scale_dist(rng)) {
        case 1:
          op = 2 * op;
          break;
        case 2:
          op = -op;
          break;
        case 3:
          op = trace(G) * op;
          break;
        default:
          break;
        }
      }
      ops.push_back(op);
    }
    for (auto const &e : bracketings(ops, 0, n - 1)) {
      tensors.push_back(e);
      tensors.push_back(x * e);
      if (e.get().rank() == 2) {
        scalars.push_back(trace(e));
        scalars.push_back(dot_product(G, sequence{1, 2}, e, sequence{1, 2}));
      }
    }
  }
  ASSERT_GT(tensors.size(), 200u);
  expect_print_determines_form(tensors, [](auto const &e) { return text(e); });
  expect_print_determines_form(tensors, [](auto const &e) { return latex(e); });
  expect_print_determines_form(scalars, [](auto const &e) { return text(e); });
  expect_print_determines_form(scalars, [](auto const &e) { return latex(e); });
}

} // namespace product_bracket_test

TEST(TensorProductBracket, NestedFactorIsBracketed) {
  using namespace product_bracket_test;
  auto const P = make_expression<tensor>("P", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  auto const b = make_expression<tensor>("b", 3, 1);
  auto const F = make_expression<tensor>("F", 3, 4);
  auto const T = make_expression<tensor>("T", 3, 3);
  auto const x = make_expression<scalar>("x");
  tensor_t const right = P * (b * C);
  tensor_t const left = (P * b) * C;
  EXPECT_FALSE(right == left);
  EXPECT_EQ(text(right), "P*(b*C)");
  EXPECT_EQ(text(left), "P*b*C");
  EXPECT_EQ(text(P * ((b * F) * C)), "P*(b*F)*C");
  EXPECT_EQ(latex(right), latex(P) + " \\cdot \\left(" + latex(b) + " \\cdot " +
                              latex(C) + "\\right)");
  // The nesting shows inside a call and behind a scalar too.
  tensor_t const square = P * (b * T);
  EXPECT_EQ(text(trace(square)), "tr(P*(b*T))");
  EXPECT_EQ(text(x * square), "x*P*(b*T)");
  EXPECT_EQ(text(dot_product(C, sequence{1, 2}, square, sequence{1, 2})),
            "C:(P*(b*T))");
  // A product that re-associates prints flat.
  EXPECT_EQ(text(P * (C * b)), "P*C*b");
}

TEST(TensorProductBracket, DoubleContractionFactorIsBracketed) {
  using namespace product_bracket_test;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const F = make_expression<tensor>("F", 3, 4);
  tensor_t const ddot = inner_product(F, sequence{3, 4}, B, sequence{1, 2});
  EXPECT_EQ(text(ddot), "F:B");
  EXPECT_EQ(text(A * ddot), "A*(F:B)");
  EXPECT_EQ(text(ddot * A), "(F:B)*A");
  EXPECT_EQ(text(inner_product(F, sequence{3, 4}, A * B, sequence{1, 2})),
            "F:(A*B)");
}

TEST(TensorProductBracket, PrintDeterminesFormForRandomBracketings) {
  using namespace product_bracket_test;
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    check_random_bracketings<2>(mode);
    check_random_bracketings<3>(mode);
  }
}

} // namespace numsim::tenscas

#endif // TENSORPRODUCTBRACKETTEST_H
