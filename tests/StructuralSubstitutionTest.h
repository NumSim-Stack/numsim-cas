#ifndef STRUCTURALSUBSTITUTIONTEST_H
#define STRUCTURALSUBSTITUTIONTEST_H

#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <numsim_tenscas/core/substitute.h>
#include <numsim_tenscas/scalar/scalar_operands.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/scalar/visitors/scalar_substitution.h>
#include <numsim_tenscas/tensor/visitors/tensor_substitution.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

namespace numsim::tenscas {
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
  // unless x is known nonnegative; the replacement carries the pattern's facts
  auto [p] = make_scalar_variable("p", positive{});
  auto [w] = make_scalar_variable("w", positive{});
  expect_substituted(substitute_counted(pow(p, 3), pow(p, three_halves), w),
                     pow(w, 2), 1);
  EXPECT_THROW((void)substitute_counted(pow(p, 3), pow(p, three_halves), y),
               invalid_expression_error);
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
  EXPECT_EQ(testcas::S(substitute_counted(skew(S), S, sym(X)).expr),
            "zero_tensor(3,2)");

  auto [x, y] = make_scalar_variable("x", "y");
  auto [p] = make_scalar_variable("p", positive{});
  EXPECT_THROW((void)substitute_counted(sqrt(pow(p, 2)) * x, p, y),
               invalid_expression_error);
}

// A compound pattern is held to the inferred facts that rest on assertions,
// as a symbol is to its asserted ones: a fold may have read them.
TEST(StructuralSubstitution, CompoundPatternGuard) {
  auto [p] = make_scalar_variable("p", positive{});
  auto [q] = make_scalar_variable("q", positive{});
  auto [s] = make_scalar_variable("s", positive{});
  auto [t, x, y] = make_scalar_variable("t", "x", "y");
  auto const e = sqrt(pow(p * q, 2));
  ASSERT_TRUE(e == p * q) << testcas::S(e);
  EXPECT_THROW((void)substitute(e, p * q, t), invalid_expression_error);
  EXPECT_THROW((void)substitute(e, p * q, t, exact_match),
               invalid_expression_error);
  EXPECT_THROW((void)substitute_counted(e + x, p * q, t),
               invalid_expression_error);
  EXPECT_THROW((void)substitute(e, p * q, -s), invalid_expression_error);
  expect_substituted(substitute_counted(e, p * q, s), s, 1);
  expect_substituted(substitute_counted(e, p * q, s * x * x + 1), s * x * x + 1,
                     1);
  // a pattern without facts, and one whose facts are only `real`
  expect_substituted(substitute_counted(x * y * p, x * y, t), t * p, 1);
  expect_substituted(substitute_counted(x * p + q, x * p, t), t + q, 1);

  auto [S, T, G, X] =
      make_tensor_variable(std::tuple{"S", std::size_t{3}, std::size_t{2}},
                           std::tuple{"T", std::size_t{3}, std::size_t{2}},
                           std::tuple{"G", std::size_t{3}, std::size_t{2}},
                           std::tuple{"X", std::size_t{3}, std::size_t{2}});
  S.assumption(Symmetric{});
  T.assumption(Symmetric{});
  ASSERT_TRUE(is_same<tensor_zero>(skew(S + T))) << testcas::S(skew(S + T));
  EXPECT_THROW((void)substitute(sym(S + T) + G, S + T, G),
               invalid_expression_error);
  expect_substituted(substitute_counted(sym(S + T) + G, S + T, sym(X)),
                     sym(X) + G, 1);
  // sym(S*X) is symmetric by structure, so G need not be
  expect_substituted(substitute_counted(sym(S * X) + X, sym(S * X), G), G + X,
                     1);

  auto [C] =
      make_tensor_variable(std::tuple{"C", std::size_t{3}, std::size_t{2}});
  C.assumption(positive_definite{});
  auto const J = sqrt(pow(det(C), 2));
  ASSERT_TRUE(J == det(C)) << testcas::S(J);
  EXPECT_THROW((void)substitute(J, det(C), trace(X)), invalid_expression_error);
  EXPECT_THROW(
      (void)substitute(J, det(C),
                       make_expression<tensor_to_scalar_scalar_wrapper>(t)),
      invalid_expression_error);
  auto const ws = make_expression<tensor_to_scalar_scalar_wrapper>(s);
  expect_substituted(substitute_counted(J, det(C), ws), ws, 1);

  // norm(dev(S)) >= 0 holds without the assertion on S, so it is not required
  auto const nd = norm(dev(S));
  auto const wt = make_expression<tensor_to_scalar_scalar_wrapper>(t);
  expect_substituted(substitute_counted(nd + trace(X), nd, wt), wt + trace(X),
                     1);
}

// Exactly the facts that rest on assertions are required, and none when the
// pattern holds no assumed symbol: a fold on facts of structure alone is a
// known limit (docs/cross-domain.md).
TEST(StructuralSubstitution, CompoundPatternRequiresAssertedFactsOnly) {
  auto [p] = make_scalar_variable("p", positive{});
  auto [s] = make_scalar_variable("s", positive{});
  auto [u] = make_scalar_variable("u", nonnegative{});
  auto [t, x] = make_scalar_variable("t", "x");
  // pow(x,2) + p is positive only through p
  auto const pattern = pow(x, 2) + p;
  try {
    [[maybe_unused]] auto const r = substitute(sin(pattern), pattern, u);
    ADD_FAILURE() << "a nonnegative replacement was accepted";
  } catch (invalid_expression_error const &err) {
    EXPECT_NE(std::string(err.what()).find("'positive'"), std::string::npos)
        << err.what();
  }
  expect_substituted(substitute_counted(sin(pattern), pattern, s), sin(s), 1);

  expect_substituted(substitute_counted(abs(pow(x, 2)), pow(x, 2), t), t, 1);
  expect_substituted(substitute_counted(pow(x, 2) + p, pow(x, 2), t), t + p, 1);
}

// The numeric coefficient of a pattern divides out of a product node only; a
// lone factor is not a product, so x is left alone by the pattern 2*x.
TEST(StructuralSubstitution, PatternCoefficientDividesOutOfProductsOnly) {
  auto [x, y, t] = make_scalar_variable("x", "y", "t");
  auto const half = make_scalar_constant(scalar_number{1, 2});
  auto const three_halves = make_scalar_constant(scalar_number{3, 2});
  expect_substituted(substitute_counted(3 * x, 2 * x, t), three_halves * t, 1);
  expect_substituted(substitute_counted(x * y, 2 * x, t), half * t * y, 1);
  expect_substituted(substitute_counted(x, 2 * x, t), x, 0);
}

// Nothing is divided, so an inexact coefficient stays as it is.
TEST(StructuralSubstitution, InexactProductCoefficientIsKept) {
  auto [x, y, z, t] = make_scalar_variable("x", "y", "z", "t");
  auto const half = make_scalar_constant(0.5);
  expect_substituted(substitute_counted(half * x * y * z, x * y, t),
                     half * t * z, 1);

  auto [C, D] =
      make_tensor_variable(std::tuple{"C", std::size_t{3}, std::size_t{2}},
                           std::tuple{"D", std::size_t{3}, std::size_t{2}});
  auto const n = trace(D);
  auto const t2s_half = make_expression<tensor_to_scalar_scalar_wrapper>(half);
  auto const I1 = trace(C);
  auto const J = det(C);
  expect_substituted(substitute_counted(t2s_half * I1 * J * norm(C), I1 * J, n),
                     t2s_half * n * norm(C), 1);
}

TEST(StructuralSubstitution, NegatedProductPattern) {
  auto [x, y, z, t] = make_scalar_variable("x", "y", "z", "t");
  expect_substituted(substitute_counted(-x * y * z, -(x * y), t), t * z, 1);
  expect_substituted(substitute_counted(x * y * z, -(x * y), t), -t * z, 1);
}

// A site matched with k != 1 comes back as k times the pattern, which is the
// flat sum: the round trip gives e back.
TEST(StructuralSubstitution, ScaledSiteComesBackDistributed) {
  auto [x, y, z, t] = make_scalar_variable("x", "y", "z", "t");
  auto const e = 2 * x + 2 * y + z;
  auto const forward = substitute_counted(e, x + y, t);
  expect_substituted(forward, 2 * t + z, 1);
  auto const back = substitute(forward.expr, t, x + y);
  EXPECT_TRUE(back == 2 * (x + y) + z) << testcas::S(back);
  EXPECT_TRUE(back == e) << testcas::S(back);
}

// A strategy of the caller's goes through the same assumption check.
TEST(StructuralSubstitution, CallerStrategy) {
  using traits = domain_traits<scalar_expression>;
  auto [x, y, n] = make_scalar_variable("x", "y", "n");
  power_match<traits> const powers_only;
  expect_substituted(
      substitute_counted(pow(x, 4) + x * y * n, pow(x, 2), y, powers_only),
      pow(y, 2) + x * y * n, 1);
  EXPECT_TRUE(substitute(x * y * n, x * y, n, powers_only) == x * y * n);

  auto [S, G] =
      make_tensor_variable(std::tuple{"S", std::size_t{3}, std::size_t{2}},
                           std::tuple{"G", std::size_t{3}, std::size_t{2}});
  S.assumption(Symmetric{});
  auto const &tensor_exact =
      exact_match_strategy<domain_traits<tensor_expression>>();
  EXPECT_THROW((void)substitute(skew(S), S, G, tensor_exact),
               invalid_expression_error);
  EXPECT_THROW((void)substitute_counted(skew(S), S, G, tensor_exact),
               invalid_expression_error);
}

// For a random e and a random sub-multiset p of one of its n-ary nodes:
// substitute(e, p, t) keeps the value of e with t = p, and where the drawn
// site is the only one (count 1, k = 1) the round trip
// substitute(substitute(e, p, t), t, p) gives e back. Derived patterns (terms
// halved, exponents cut down or negated) reach k != 1, remainders and the
// refusal rules; for them only the value is checked.
TEST(StructuralSubstitution, RoundTripOfRandomSubMultisets) {
  using holder_t = expression_holder<scalar_expression>;
  using traits = domain_traits<scalar_expression>;
  auto [a, b, c, d, t] = make_scalar_variable("a", "b", "c", "d", "t");
  auto [q] = make_scalar_variable("q", positive{});
  std::vector<holder_t> const symbols{a, b, c, d, q};
  // A pattern holding q needs a replacement that carries its facts; the
  // weakest one that does keeps the way back open.
  auto [t_pos] = make_scalar_variable("t_pos", positive{});
  auto [t_neg] = make_scalar_variable("t_neg", negative{});
  auto [t_nonneg] = make_scalar_variable("t_nonneg", nonnegative{});
  auto [t_nonpos] = make_scalar_variable("t_nonpos", nonpositive{});
  std::vector<holder_t> const replacements{t, t_nonneg, t_nonpos, t_pos, t_neg};
  // mt19937's output is fixed by the standard; the distributions are not
  std::mt19937 rng{613};
  auto pick = [&](int lo, int hi) {
    return lo + int(rng() % unsigned(hi - lo + 1));
  };
  auto number = [](std::int64_t num, std::int64_t den = 1) {
    return make_scalar_constant(scalar_number{num, den});
  };

  std::function<holder_t(int)> draw = [&](int depth) -> holder_t {
    switch (depth == 0 ? pick(0, 1) : pick(0, 8)) {
    case 0:
    case 1:
      return symbols[std::size_t(pick(0, 4))];
    case 2:
    case 3: {
      holder_t sum;
      for (int i = pick(2, 4); i > 0; --i) {
        int const k = pick(-3, 3);
        sum += number(k == 0 ? 1 : k) * draw(depth - 1);
      }
      return sum + number(pick(-2, 2));
    }
    case 4:
    case 5: {
      int const k = pick(-3, 3);
      holder_t product = k == 0 ? number(1, 2) : number(k);
      for (int i = pick(2, 3); i > 0; --i)
        product *= draw(depth - 1);
      return product;
    }
    case 6: {
      // one draw after the other: argument order is unspecified
      static constexpr int exponents[] = {-2, -1, 2, 3};
      int const exponent = exponents[pick(0, 3)];
      auto const base = draw(depth - 1);
      return pow(base, exponent);
    }
    case 7:
      return pow(q, number(pick(0, 1) == 0 ? 3 : 5, 2));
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

  // a factor b^m with m cut down to sign(e)*1 or negated
  auto derived_factor = [&](holder_t const &f) -> holder_t {
    if (!is_same<scalar_pow>(f))
      return f;
    auto const &pw = f.get<scalar_pow>();
    auto const e = traits::try_numeric(pw.expr_rhs());
    if (!e || !is_exact(*e))
      return f;
    if (pick(0, 1) == 0)
      return pow(pw.expr_lhs(), make_scalar_constant(-*e));
    return numeric_less(*e, scalar_number{0}) ? pow(pw.expr_lhs(), -1)
                                              : pw.expr_lhs();
  };

  std::vector<std::vector<double>> const points{{0.7, 1.3, -0.4, 0.9, 1.1},
                                                {-1.2, 0.6, 1.7, -0.8, 0.5},
                                                {1.5, -0.9, 0.3, 1.4, 2.0}};

  int checked = 0, round_trips = 0, derived = 0, values = 0, not_fixed = 0,
      guarded = 0;
  for (int i = 0; i < 600; ++i) {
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
    bool const sum = is_same<scalar_add>(node);
    auto elements = operands(node);
    for (std::size_t j = elements.size() - 1; j > 0; --j)
      std::swap(elements[j], elements[std::size_t(pick(0, int(j)))]);
    elements.resize(std::size_t(pick(2, int(elements.size()))));
    bool const unit_site = pick(0, 2) != 0;
    holder_t p;
    for (auto const &el : elements) {
      if (sum)
        p += unit_site ? el : number(1, 2) * el;
      else
        p *= unit_site ? el : derived_factor(el);
    }
    if (!is_same<scalar_add>(p) && !is_same<scalar_mul>(p))
      continue;
    ++checked;
    derived += unit_site ? 0 : 1;

    // only a pattern holding q can be refused for t
    holder_t r = t;
    substitution_result<scalar_expression> forward;
    if (!contains_expression(p, q)) {
      forward = substitute_counted(e, p, t);
    } else {
      r = holder_t{};
      for (auto const &candidate : replacements) {
        try {
          forward = substitute_counted(e, p, candidate);
          r = candidate;
          break;
        } catch (invalid_expression_error const &) {
        }
      }
      ASSERT_TRUE(r.is_valid()) << testcas::S(p);
      guarded += r == t ? 0 : 1;
    }
    if (unit_site) {
      EXPECT_GE(forward.count, 1u) << testcas::S(e) << " / " << testcas::S(p);
    }
    if (unit_site && forward.count == 1) {
      auto const back = substitute(forward.expr, r, p);
      EXPECT_TRUE(back == e)
          << testcas::S(e) << " / " << testcas::S(p) << " -> "
          << testcas::S(forward.expr) << " -> " << testcas::S(back);
      ++round_trips;
    }

    for (auto const &pt : points) {
      scalar_evaluator<double> ev;
      for (std::size_t j = 0; j < symbols.size(); ++j)
        ev.set(symbols[j], pt[j]);
      double const tv = ev.apply(p);
      double const expected = ev.apply(e);
      if (!std::isfinite(tv) || !std::isfinite(expected))
        continue;
      ev.set(r, tv);
      double const got = ev.apply(forward.expr);
      EXPECT_NEAR(got, expected, 1e-7 * (1.0 + std::abs(expected)))
          << testcas::S(e) << " / " << testcas::S(p) << " -> "
          << testcas::S(forward.expr);
      ++values;
    }
  }
  RecordProperty("checked", checked);
  RecordProperty("derived_patterns", derived);
  RecordProperty("structural_round_trips", round_trips);
  RecordProperty("value_checks", values);
  RecordProperty("not_fixed_point", not_fixed);
  RecordProperty("guarded_patterns", guarded);
  EXPECT_GT(checked, 200) << not_fixed << " inputs not a fixed point";
  EXPECT_GT(round_trips, 100);
  EXPECT_GT(guarded, 0);
}

} // namespace numsim::tenscas

#endif // STRUCTURALSUBSTITUTIONTEST_H
