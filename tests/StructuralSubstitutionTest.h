#ifndef STRUCTURALSUBSTITUTIONTEST_H
#define STRUCTURALSUBSTITUTIONTEST_H

#include "cas_test_helpers.h"
#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <numsim_cas/core/substitute.h>
#include <numsim_cas/scalar/scalar_operands.h>
#include <numsim_cas/scalar/visitors/scalar_evaluator.h>
#include <numsim_cas/scalar/visitors/scalar_substitution.h>
#include <numsim_cas/tensor/visitors/tensor_substitution.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

namespace numsim::cas {
namespace {

template <class Base>
void expect_substituted(substitution_result<Base> const &result,
                        expression_holder<Base> const &expected,
                        std::size_t count) {
  EXPECT_TRUE(result.expr == expected) << "expected " << testcas::S(expected)
                                       << ", got " << testcas::S(result.expr);
  EXPECT_EQ(result.count, count) << testcas::S(result.expr);
}

} // namespace

// The four cases of the issue: a whole node, a sub-product, a sub-sum and a
// power of the pattern.
TEST(StructuralSubstitution, IssueCases) {
  auto [x, y, n] = make_scalar_variable("x", "y", "n");
  expect_substituted(substitute_counted(x * y, x * y, n), n, 1);
  expect_substituted(substitute_counted(x * y * n, x * y, n), pow(n, 2), 1);
  expect_substituted(substitute_counted(x + y + n, x + y, n), 2 * n, 1);
  expect_substituted(substitute_counted(pow(x, 4), pow(x, 2), y), pow(y, 2), 1);

  // the plain entry gives the same expressions
  EXPECT_TRUE(substitute(x * y * n, x * y, n) == pow(n, 2));
  EXPECT_TRUE(substitute(x + y + n, x + y, n) == 2 * n);
  EXPECT_TRUE(substitute(pow(x, 4), pow(x, 2), y) == pow(y, 2));
}

TEST(StructuralSubstitution, ExactMatchKeepsWholeNodeBehaviour) {
  auto [x, y, n] = make_scalar_variable("x", "y", "n");
  expect_substituted(substitute_counted(x * y, x * y, n, exact_match), n, 1);
  expect_substituted(substitute_counted(x * y * n, x * y, n, exact_match),
                     x * y * n, 0);
  expect_substituted(substitute_counted(x + y + n, x + y, n, exact_match),
                     x + y + n, 0);
  EXPECT_TRUE(substitute(pow(x, 4), pow(x, 2), y, exact_match) == pow(x, 4));
}

TEST(StructuralSubstitution, CountReportsPatternThatDidNotApply) {
  auto [x, y, z, n] = make_scalar_variable("x", "y", "z", "n");
  expect_substituted(substitute_counted(x + 2 * y, x + y, n), x + 2 * y, 0);
  expect_substituted(substitute_counted(x * z, x * y, n), x * z, 0);
  // one count per occurrence
  expect_substituted(substitute_counted(sin(x * y * z) + cos(x * y), x * y, n),
                     sin(n * z) + cos(n), 2);
}

TEST(StructuralSubstitution, SumCoefficientsDivideOut) {
  auto [x, y, z, n] = make_scalar_variable("x", "y", "z", "n");
  expect_substituted(substitute_counted(2 * x + 2 * y + z, x + y, n), 2 * n + z,
                     1);
  expect_substituted(substitute_counted(z - x - y, x + y, n), z - n, 1);
  expect_substituted(substitute_counted(x - y + z, x - y, n), n + z, 1);
  // the constant is one more term
  expect_substituted(substitute_counted(2 * x + 2 + z, x + 1, n), 2 * n + z, 1);
  expect_substituted(substitute_counted(x + 2 + z, x + 1, n), x + 2 + z, 0);
}

TEST(StructuralSubstitution, ProductTakesWholeCopies) {
  auto [x, y, z, n] = make_scalar_variable("x", "y", "z", "n");
  expect_substituted(substitute_counted(pow(x, 3) * pow(y, 2), x * y, n),
                     pow(n, 2) * x, 1);
  expect_substituted(substitute_counted(pow(x, 2) * pow(y, 2) * z, x * y, n),
                     pow(n, 2) * z, 1);
  // the numeric coefficient divides out
  expect_substituted(substitute_counted(6 * x * y * z, 2 * x * y, n), 3 * n * z,
                     1);
  // 1/(x*y) is pow(x*y, -1)
  expect_substituted(substitute_counted(z / (x * y), x * y, n), z / n, 1);
}

TEST(StructuralSubstitution, PowerTakesWholeCopies) {
  auto [x, y] = make_scalar_variable("x", "y");
  expect_substituted(substitute_counted(pow(x, 6), pow(x, 2), y), pow(y, 3), 1);
  expect_substituted(substitute_counted(pow(x, 5), pow(x, 2), y), pow(y, 2) * x,
                     1);
  expect_substituted(substitute_counted(pow(x, -4), pow(x, 2), y), pow(y, -2),
                     1);
  expect_substituted(substitute_counted(pow(x, 3), pow(x, 4), y), pow(x, 3), 0);
}

// A match must not change where the expression is defined.
TEST(StructuralSubstitution, MatchKeepsTheDomain) {
  auto [x, y] = make_scalar_variable("x", "y");
  // x^4 is defined at x = 0, pow(pow(x,-2), -2) is not
  expect_substituted(substitute_counted(pow(x, 4), pow(x, -2), y), pow(x, 4),
                     0);
  // x^3 is defined for x < 0, pow(pow(x,3/2), 2) is not
  auto const three_halves = make_scalar_constant(scalar_number{3, 2});
  expect_substituted(substitute_counted(pow(x, 3), pow(x, three_halves), y),
                     pow(x, 3), 0);
  // unless x is known nonnegative
  auto [p] = make_scalar_variable("p", positive{});
  expect_substituted(substitute_counted(pow(p, 3), pow(p, three_halves), y),
                     pow(y, 2), 1);
}

TEST(StructuralSubstitution, InexactCoefficientsAreNotDivided) {
  auto [x, y, n] = make_scalar_variable("x", "y", "n");
  auto const half = make_scalar_constant(0.5);
  auto const e = half * x + half * y;
  expect_substituted(substitute_counted(e, x + y, n), e, 0);
}

TEST(StructuralSubstitution, TensorToScalarInvariants) {
  auto [C] =
      make_tensor_variable(std::tuple{"C", std::size_t{3}, std::size_t{2}});
  auto [s] = make_scalar_variable("s");
  auto const n = make_expression<tensor_to_scalar_scalar_wrapper>(s);
  auto const I1 = trace(C);
  auto const J = det(C);
  expect_substituted(substitute_counted(I1 * J * norm(C), I1 * J, n),
                     n * norm(C), 1);
  expect_substituted(substitute_counted(pow(J, 4) + I1, pow(J, 2), n),
                     pow(n, 2) + I1, 1);
  expect_substituted(substitute_counted(I1 + J + norm(C), I1 + J, n),
                     n + norm(C), 1);
}

TEST(StructuralSubstitution, TensorSumsAndPowers) {
  auto [A, B, C, D] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}},
                           std::tuple{"C", std::size_t{3}, std::size_t{2}},
                           std::tuple{"D", std::size_t{3}, std::size_t{2}});
  expect_substituted(substitute_counted(A + B + C, A + B, D), D + C, 1);
  expect_substituted(substitute_counted(2 * A + 2 * B + C, A + B, D), 2 * D + C,
                     1);
  expect_substituted(substitute_counted(C - A - B, A + B, D), C - D, 1);
  expect_substituted(substitute_counted(pow(A, 4), pow(A, 2), D), pow(D, 2), 1);
  // no n-ary tensor product to hold a remainder
  expect_substituted(substitute_counted(pow(A, 5), pow(A, 2), D), pow(A, 5), 0);
}

// The guarded folds of #446: an assumption-carrying symbol still needs a
// replacement that carries the assumption, whatever the strategy.
TEST(StructuralSubstitution, AssumptionGuardStillApplies) {
  auto [S, G, X] =
      make_tensor_variable(std::tuple{"S", std::size_t{3}, std::size_t{2}},
                           std::tuple{"G", std::size_t{3}, std::size_t{2}},
                           std::tuple{"X", std::size_t{3}, std::size_t{2}});
  S.assumption(Symmetric{});
  EXPECT_THROW((void)substitute(skew(S), S, G), invalid_expression_error);
  EXPECT_THROW((void)substitute(skew(S), S, G, exact_match),
               invalid_expression_error);
  EXPECT_THROW((void)substitute_counted(skew(S), S, G),
               invalid_expression_error);
  EXPECT_THROW((void)substitute_counted(sym(S) + X, S, G),
               invalid_expression_error);
  EXPECT_EQ(testcas::S(substitute_counted(skew(S), S, sym(X)).expr), "0{2}");

  auto [x, y] = make_scalar_variable("x", "y");
  auto [p] = make_scalar_variable("p", positive{});
  EXPECT_THROW((void)substitute_counted(sqrt(pow(p, 2)) * x, p, y),
               invalid_expression_error);
}

// substitute(substitute(e, p, t), t, p) == e for a sub-multiset p of an n-ary
// node of a random e, and the substituted expression keeps the value.
TEST(StructuralSubstitution, RoundTripOfRandomSubMultisets) {
  using holder_t = expression_holder<scalar_expression>;
  auto [a, b, c, d, t] = make_scalar_variable("a", "b", "c", "d", "t");
  std::vector<holder_t> const symbols{a, b, c, d};
  std::mt19937 rng{613};
  auto pick = [&](int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
  };

  std::function<holder_t(int)> draw = [&](int depth) -> holder_t {
    int const kind = depth == 0 ? pick(0, 1) : pick(0, 7);
    switch (kind) {
    case 0:
    case 1:
      return symbols[std::size_t(pick(0, 3))];
    case 2:
    case 3: {
      holder_t sum;
      for (int i = pick(2, 4); i > 0; --i)
        sum += make_scalar_constant(pick(1, 3)) * draw(depth - 1);
      return sum + make_scalar_constant(pick(0, 2));
    }
    case 4:
    case 5: {
      holder_t product = make_scalar_constant(pick(1, 3));
      for (int i = pick(2, 3); i > 0; --i)
        product *= draw(depth - 1);
      return product;
    }
    case 6:
      return pow(draw(depth - 1), pick(2, 3));
    default:
      return sin(draw(depth - 1));
    }
  };

  std::function<void(holder_t const &, std::vector<holder_t> &)> nary_nodes =
      [&](holder_t const &e, std::vector<holder_t> &out) {
        if (is_same<scalar_add>(e) || is_same<scalar_mul>(e))
          out.push_back(e);
        for (auto const &op : operands(e))
          nary_nodes(op, out);
      };

  int checked = 0, not_fixed = 0;
  for (int i = 0; i < 400; ++i) {
    auto const e = draw(3);
    // the round trip rebuilds e, so e has to be a fixed point of its own
    // reconstruction (#609)
    if (!(substitute(e, t, t, exact_match) == e)) {
      ++not_fixed;
      continue;
    }
    std::vector<holder_t> nodes;
    nary_nodes(e, nodes);
    if (nodes.empty())
      continue;
    auto const &node = nodes[std::size_t(pick(0, int(nodes.size()) - 1))];
    auto elements = operands(node);
    std::shuffle(elements.begin(), elements.end(), rng);
    elements.resize(std::size_t(pick(2, int(elements.size()))));
    holder_t p;
    for (auto const &el : elements) {
      if (is_same<scalar_add>(node))
        p += el;
      else
        p *= el;
    }
    if (!is_same<scalar_add>(p) && !is_same<scalar_mul>(p))
      continue;

    auto const forward = substitute_counted(e, p, t);
    EXPECT_GE(forward.count, 1u) << testcas::S(e) << " / " << testcas::S(p);
    auto const back = substitute(forward.expr, t, p);
    EXPECT_TRUE(back == e) << testcas::S(e) << " / " << testcas::S(p) << " -> "
                           << testcas::S(forward.expr) << " -> "
                           << testcas::S(back);

    scalar_evaluator<double> ev;
    ev.set(a, 0.7);
    ev.set(b, 1.3);
    ev.set(c, -0.4);
    ev.set(d, 0.9);
    ev.set(t, ev.apply(p));
    double const expected = ev.apply(e);
    double const got = ev.apply(forward.expr);
    EXPECT_NEAR(got, expected, 1e-9 * (1.0 + std::abs(expected)))
        << testcas::S(e) << " / " << testcas::S(p) << " -> "
        << testcas::S(forward.expr);
    ++checked;
  }
  RecordProperty("checked", checked);
  RecordProperty("not_fixed_point", not_fixed);
  EXPECT_GT(checked, 200) << not_fixed << " inputs not a fixed point";
}

} // namespace numsim::cas

#endif // STRUCTURALSUBSTITUTIONTEST_H
