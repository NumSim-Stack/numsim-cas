#ifndef NEGATEDSUMTEST_H
#define NEGATEDSUMTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <numeric>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace numsim::cas {
namespace negated_sum_test {

// A sum is never stored as -(sum) inside another sum: its terms are flipped
// and inserted, so they collect with the terms already there.
template <typename Add, typename Neg, typename E>
bool holds_negated_sum(E const &e) {
  if (!is_same<Add>(e))
    return false;
  for (auto const &[key, child] : e.template get<Add>().symbol_map())
    if (is_same<Neg>(child) && is_same<Add>(child.template get<Neg>().expr()))
      return true;
  return false;
}

// Every order of the terms, spelled as t - (rest), t + (-(rest)) and
// -(rest) + t, must give the left fold of the list, structurally. The lead
// term t is positive: -t - s keeps its -(t+s) form. Like terms in a list
// are both scaled: bare x against c*x across two sums is #603.
template <typename E>
void expect_all_orders_equal(std::vector<std::pair<int, E>> const &terms) {
  auto const signed_term = [](int sign, E const &t) {
    return sign < 0 ? -t : t;
  };
  auto const fold = [&](auto first, auto last, int flip) {
    E acc{signed_term(first->first * flip, first->second)};
    for (auto it = std::next(first); it != last; ++it)
      acc = acc + signed_term(it->first * flip, it->second);
    return acc;
  };
  E const expected{fold(terms.begin(), terms.end(), 1)};
  std::vector<std::size_t> idx(terms.size());
  std::iota(idx.begin(), idx.end(), std::size_t{0});
  do {
    if (terms[idx.front()].first < 0)
      continue;
    std::vector<std::pair<int, E>> p;
    for (auto i : idx)
      p.push_back(terms[i]);
    E const lead{p.front().second};
    E const rest{fold(std::next(p.begin()), p.end(), -1)};
    EXPECT_EQ(lead - rest, expected) << lead << " - (" << rest << ")";
    EXPECT_EQ(lead + (-rest), expected) << lead << " + -(" << rest << ")";
    EXPECT_EQ((-rest) + lead, expected) << "-(" << rest << ") + " << lead;
  } while (std::next_permutation(idx.begin(), idx.end()));
}

} // namespace negated_sum_test

TEST(NegatedSum, ScalarSubtractedSumIsDistributed) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const e{x - (y + z)};
  EXPECT_FALSE(
      (negated_sum_test::holds_negated_sum<scalar_add, scalar_negative>(e)));
  EXPECT_EQ(e, (x - y) - z);
  EXPECT_EQ(x - (x - c(3.0)), c(3.0));
  EXPECT_EQ(x - (y - c(2) * x), c(3) * x - y);
  EXPECT_EQ(x * y - (y + z), (x * y - y) - z);
  EXPECT_TRUE(is_same<scalar_zero>(x - (x + y) + y));
}

TEST(NegatedSum, ScalarAddedNegatedSumIsDistributed) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(x + (-(y + z)), x - (y + z));
  EXPECT_EQ((-(y + z)) + x, x - (y + z));
  EXPECT_EQ(c(2) + (-(y + z)), c(2) - (y + z));
  EXPECT_EQ((-(y + z)) + c(2), c(2) - (y + z));
  EXPECT_EQ(x + (-(x - y)), y);
  EXPECT_FALSE(
      (negated_sum_test::holds_negated_sum<scalar_add, scalar_negative>(
          x + (-(y + z)))));
}

// A like term of the whole sum still merges with it rather than being split.
TEST(NegatedSum, ScalarLikeTermOfTheSumStillMerges) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(c(2) * (x + y) - (x + y), x + y);
}

// A negated sum on its own, or a negated sum minus something, is flat.
TEST(NegatedSum, StandaloneNegationIsFlat) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  EXPECT_TRUE(is_same<scalar_add>(-(y + z)));
  EXPECT_TRUE(is_same<scalar_add>(-x - (y + z)));
  EXPECT_EQ(-x - (y + z), -(x + y + z));
}

TEST(NegatedSum, ScalarConstructionOrders) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  using E = expression_holder<scalar_expression>;
  negated_sum_test::expect_all_orders_equal<E>(
      {{1, c(2) * x}, {-1, y}, {1, c(3) * x}, {1, z}});
  negated_sum_test::expect_all_orders_equal<E>(
      {{1, x}, {-1, x * y}, {-1, c(3)}, {1, c(2) * x * y}});
}

TEST(NegatedSum, TensorSubtractedSumIsDistributed) {
  auto [A, B, C] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}},
                           std::tuple{"C", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const e{A - (B + C)};
  EXPECT_FALSE(
      (negated_sum_test::holds_negated_sum<tensor_add, tensor_negative>(e)));
  EXPECT_EQ(e, (A - B) - C);
  EXPECT_EQ(A - (B - c(2) * A), c(3) * A - B);
  EXPECT_EQ(A - (A - B), B);
  EXPECT_EQ((A + B) + (-(C + A)), B - C);
  EXPECT_EQ((A + B) + (-(C + A)), (A + B) - (C + A));
  EXPECT_EQ(A + (-(B + C)), A - (B + C));
  EXPECT_EQ((-(B + C)) + A, A - (B + C));
}

// A symbolic coefficient collects once the stored like term is found; until
// then the sum is still flat and equal to the plain sum of its terms.
TEST(NegatedSum, TensorSymbolicCoefficientIsFlat) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  auto [x] = make_scalar_variable("x");
  auto const e{A - (B - x * A)};
  EXPECT_FALSE(
      (negated_sum_test::holds_negated_sum<tensor_add, tensor_negative>(e)));
  EXPECT_EQ(e, A + (x * A - B));
}

TEST(NegatedSum, TensorConstructionOrders) {
  auto [A, B, C] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}},
                           std::tuple{"C", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  using E = expression_holder<tensor_expression>;
  negated_sum_test::expect_all_orders_equal<E>(
      {{1, A}, {-1, B}, {1, c(2) * A}, {1, C}});
}

// Negating a sum keeps its space: -S, stored flat, is symmetric when S is, so
// the projections of either sign of S simplify as they do for S itself.
TEST(NegatedSum, TensorPulledSignKeepsSpace) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  using E = expression_holder<tensor_expression>;
  auto const zero = [](E const &e) { return is_same<tensor_zero>(e); };
  bool flat{true};
  for (E const &s : {vol(A) - sym(B), sym(B) - vol(A)}) {
    for (E const &e : {s, E{-s}}) {
      flat = flat && !is_same<tensor_negative>(e);
      EXPECT_TRUE(is_symmetric(e)) << e;
      EXPECT_EQ(sym(e), e) << e;
      EXPECT_TRUE(zero(skew(e))) << e;
    }
  }
  EXPECT_TRUE(flat);
  EXPECT_EQ(sym(vol(A) - sym(B)), vol(A) - sym(B));

  flat = true;
  for (E const &s : {vol(A) - vol(B), vol(B) - vol(A)}) {
    for (E const &e : {s, E{-s}}) {
      flat = flat && !is_same<tensor_negative>(e);
      EXPECT_TRUE(is_volumetric(e)) << e;
      EXPECT_EQ(vol(e), e) << e;
      EXPECT_EQ(sym(e), e) << e;
      EXPECT_TRUE(zero(dev(e))) << e;
      EXPECT_TRUE(zero(skew(e))) << e;
    }
  }
  EXPECT_TRUE(flat);

  flat = true;
  for (E const &s : {dev(A) - dev(B), dev(B) - dev(A)}) {
    for (E const &e : {s, E{-s}}) {
      flat = flat && !is_same<tensor_negative>(e);
      EXPECT_TRUE(is_deviatoric(e)) << e;
      EXPECT_EQ(dev(e), e) << e;
      EXPECT_EQ(sym(e), e) << e;
      EXPECT_TRUE(zero(vol(e))) << e;
      EXPECT_TRUE(zero(skew(e))) << e;
    }
  }
  EXPECT_TRUE(flat);

  flat = true;
  for (E const &s : {skew(A) - skew(B), skew(B) - skew(A)}) {
    for (E const &e : {s, E{-s}}) {
      flat = flat && !is_same<tensor_negative>(e);
      EXPECT_TRUE(is_skew(e)) << e;
      EXPECT_EQ(skew(e), e) << e;
      EXPECT_TRUE(zero(sym(e))) << e;
    }
  }
  EXPECT_TRUE(flat);

  // trans(A) - A is skew by its annotation, not by the spaces of its terms
  flat = true;
  for (E const &s : {trans(A) - A, A - trans(A)}) {
    for (E const &e : {s, E{-s}}) {
      flat = flat && !is_same<tensor_negative>(e);
      EXPECT_TRUE(is_skew(e)) << e;
      EXPECT_EQ(skew(e), e) << e;
      EXPECT_TRUE(zero(sym(e))) << e;
    }
  }
  EXPECT_TRUE(flat);
}

TEST(NegatedSum, TensorToScalarSubtractedSumIsDistributed) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const t{trace(A)};
  auto const d{det(A)};
  auto const n{norm(A)};
  auto const e{t - (d + n)};
  EXPECT_FALSE(
      (negated_sum_test::holds_negated_sum<tensor_to_scalar_add,
                                           tensor_to_scalar_negative>(e)));
  EXPECT_EQ(e, (t - d) - n);
  EXPECT_EQ(t - (d - c(2) * t), c(3) * t - d);
  EXPECT_EQ(t - (t - d), d);
  EXPECT_EQ(t + (-(d + n)), t - (d + n));
  EXPECT_EQ((-(d + n)) + t, t - (d + n));
}

TEST(NegatedSum, TensorToScalarConstructionOrders) {
  auto [A] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  using E = expression_holder<tensor_to_scalar_expression>;
  negated_sum_test::expect_all_orders_equal<E>(
      {{1, c(2) * trace(A)}, {-1, det(A)}, {1, c(3) * trace(A)}, {1, norm(A)}});
}

// A sum and its negation have one form each, however they are spelled, in the
// scalar and the tensor-to-scalar domain: the sign rule of a sum picks S or
// -S, so -(2*x-y) and y-2*x are one expression.
TEST(NegatedSum, ScalarAndTensorToScalarSignRule) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const two = make_scalar_constant(2);
  EXPECT_EQ(-(two * x - y), y - two * x);
  EXPECT_EQ(-(x - y), y - x);
  EXPECT_EQ(-(x - y) + x, y);
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const d = det(A);
  EXPECT_EQ(-(two * t - d), d - two * t);
  EXPECT_EQ(-(t - d), d - t);
  // a wrapped negative w(-s) is a negated term
  EXPECT_EQ(-(x - t), t - x);
  EXPECT_EQ(-(x + y - t), t - x - y);
  EXPECT_EQ(-(x - y) + t, t - (x - y));
  EXPECT_EQ(-(t - (x - y)), (x - y) - t);
  // a number counts as a term and leads
  EXPECT_EQ(-(two + x - y), make_scalar_constant(-2) - x + y);
  EXPECT_FALSE(is_same<scalar_negative>(two - x));
}

// An operator that moves a sign out of its operand sees S and -S as
// opposites: f(S) + f(-S) is 0.
TEST(NegatedSum, ScalarSignOutOfOperators) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const two = make_scalar_constant(2);
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  using S = expression_holder<scalar_expression>;
  using T = expression_holder<tensor_to_scalar_expression>;
  for (S const &s : {x - y, y - x, two * x - y, y - two * x - z, x + y - z,
                     two - x, x - two}) {
    EXPECT_TRUE(is_same<scalar_zero>(two * s + two * (-s)));
    EXPECT_TRUE(is_same<scalar_zero>(z * s + z * (-s)));
    EXPECT_TRUE(is_same<scalar_zero>(s * x * y + (-s) * x * y));
    T const w = s + t - t;
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(w + (-s + t - t)));
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(s * t + (-s) * t));
  }
  for (T const &s : {t - det(A), det(A) - t, two * t - det(A) - x}) {
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(two * s + two * (-s)));
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(x * s + x * (-s)));
  }
}

// The tie-break of the sign rule reads each node of a shared subexpression
// once: the terms of e*y*2 - e*z*3 share e, whose tree doubles at every step.
// Counted, not timed: K=14 fails fast where an unshared walk would read about
// 2^14 nodes, and K=40 guards against the hang.
TEST(NegatedSum, TieOverSharedSubexpressionsIsLinear) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const two = make_scalar_constant(2);
  auto const three = make_scalar_constant(3);
  for (std::size_t const K : {std::size_t{14}, std::size_t{40}}) {
    auto e = x + y;
    for (std::size_t k = 0; k < K; ++k)
      e = e * y * two - e * z * three;
    auto const before = detail::structural_degree_visits();
    [[maybe_unused]] auto const f = sin(e);
    auto const visits = detail::structural_degree_visits() - before;
    EXPECT_GT(visits, 0u) << "K=" << K;
    ASSERT_LE(visits, 16 * K * K) << visits << " degree reads at K=" << K;
  }
}

// Sums are stored flat, so building one never reads the term order, however
// its signs alternate; the sign of the sum, read for an odd function, costs
// one key per term.
TEST(NegatedSum, SignOfAlternatingSumIsLinear) {
  auto const work = [](auto const &term, auto const &odd, std::size_t n) {
    auto const before = detail::structural_degree_visits();
    auto s = term("a", 0);
    s += -term("b", 0);
    for (std::size_t i = 1; i < n; ++i) {
      s += term("a", i);
      s += -term("b", i);
    }
    EXPECT_EQ(detail::structural_degree_visits(), before);
    [[maybe_unused]] auto const f = odd(s);
    return detail::structural_degree_visits() - before;
  };
  auto const scalar_term = [](char const *p, std::size_t i) {
    return make_expression<scalar>(p + std::to_string(i));
  };
  auto const t2s_term = [](char const *p, std::size_t i) {
    return trace(make_expression<tensor>(p + std::to_string(i), 3, 2));
  };
  auto const odd = [](auto const &s) { return asinh(s); };
  for (std::size_t const n : {std::size_t{100}, std::size_t{400}}) {
    auto const scalar_visits = work(scalar_term, odd, n);
    EXPECT_GT(scalar_visits, 0u);
    EXPECT_LE(scalar_visits, 4 * n);
    auto const t2s_visits = work(t2s_term, odd, n);
    EXPECT_GT(t2s_visits, 0u);
    EXPECT_LE(t2s_visits, 8 * n);
  }
}

// Distributing is linear in the size of the sum: a long sum and a deep chain
// of nested subtractions stay flat, one child per term.
TEST(NegatedSum, LargeSumsStayLinear) {
  using E = expression_holder<scalar_expression>;
  std::vector<E> v;
  for (int i = 0; i < 400; ++i)
    v.push_back(std::get<0>(make_scalar_variable("v" + std::to_string(i))));
  auto [x] = make_scalar_variable("x");
  E sum{v[0]};
  for (std::size_t i = 1; i < v.size(); ++i)
    sum = sum + v[i];
  auto const start{std::chrono::steady_clock::now()};
  auto const e{x - sum};
  ASSERT_TRUE(is_same<scalar_add>(e));
  EXPECT_EQ(e.get<scalar_add>().size(), v.size() + 1);
  EXPECT_TRUE(is_same<scalar_zero>(e - x + sum));

  // v0 - (v1 - (v2 - (... - v199)))
  E chain{v[199]};
  for (int i = 198; i >= 0; --i)
    chain = v[i] - chain;
  ASSERT_TRUE(is_same<scalar_add>(chain));
  EXPECT_EQ(chain.get<scalar_add>().size(), std::size_t{200});
  EXPECT_FALSE((
      negated_sum_test::holds_negated_sum<scalar_add, scalar_negative>(chain)));
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds{10});
}

// Functions of a tensor that drop or flip the sign of a negated operand read a
// sum by the same rule: norm, dot and det of B-A are those of -(A-B).
TEST(NegatedSum, TensorFunctionsOfASumTakeItsSign) {
  auto [A, B, C] = make_tensor_variable(
      std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2}, std::tuple{"C", 3, 2});
  auto [P, Q] =
      make_tensor_variable(std::tuple{"P", 2, 2}, std::tuple{"Q", 2, 2});
  auto const T1 = A - B, T2 = B - A;
  auto const T3 = A - B - C, T4 = -A + B + C;
  EXPECT_EQ(norm(T2), norm(T1));
  EXPECT_EQ(norm(T4), norm(T3));
  EXPECT_EQ(dot(T2), dot(T1));
  EXPECT_EQ(dot(T4), dot(T3));
  EXPECT_EQ(det(T2), -det(T1));
  EXPECT_EQ(det(T4), -det(T3));
  EXPECT_EQ(det(Q - P), det(P - Q));
  EXPECT_EQ(otimes(T2, C), -otimes(T1, C));
  EXPECT_EQ(otimes(C, T2), -otimes(C, T1));
  EXPECT_EQ(otimes(T2, T2), otimes(T1, T1));
  EXPECT_EQ(otimes(-A, C), -otimes(A, C));
  EXPECT_EQ(otimes(-A, -C), otimes(A, C));
  EXPECT_EQ(otimesu(T2, C), -otimesu(T1, C));
  EXPECT_EQ(otimesl(C, -A), -otimesl(C, A));
  EXPECT_EQ(otimes(T2, sequence{1, 2}, C, sequence{3, 4}),
            -otimes(T1, sequence{1, 2}, C, sequence{3, 4}));
}

// A wrapped scalar sum in a tensor-to-scalar sum is signed as the scalar sum
// is, so W and -W read as opposites where a sign is taken out.
TEST(NegatedSum, WrappedScalarSumIsSignedAsTheScalarSum) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto [A, B, C] = make_tensor_variable(
      std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2}, std::tuple{"C", 3, 2});
  using G = expression_holder<tensor_to_scalar_expression>;
  G const W = trace(A) - norm(B) + (x + y);
  G const W2 = trace(A) + (x - y);
  for (G const &w : {W, W2}) {
    EXPECT_EQ(w, -(-w));
    EXPECT_EQ(asinh(-w), -asinh(w)) << w;
    EXPECT_EQ(pow(-w, 2), pow(w, 2)) << w;
    EXPECT_EQ(w * (-w), -pow(w, 2)) << w;
    EXPECT_EQ((-w) * A, -(w * A)) << w;
    EXPECT_EQ((-w) * norm(C), -(w * norm(C))) << w;
  }
}

// No construction stores -(S) for a sum S, in any domain: each path that
// negates a sum goes through unary minus, which flips the terms.
TEST(NegatedSum, NoPathStoresANegatedSum) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto [A, B, C] = make_tensor_variable(
      std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2}, std::tuple{"C", 3, 2});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const negated_sum = [](auto const &e, auto add, auto neg) {
    using Add = typename decltype(add)::type;
    using Neg = typename decltype(neg)::type;
    return (is_same<Neg>(e) && is_same<Add>(e.template get<Neg>().expr())) ||
           negated_sum_test::holds_negated_sum<Add, Neg>(e);
  };
  using SA = std::type_identity<scalar_add>;
  using SN = std::type_identity<scalar_negative>;
  using TA = std::type_identity<tensor_add>;
  using TN = std::type_identity<tensor_negative>;
  using GA = std::type_identity<tensor_to_scalar_add>;
  using GN = std::type_identity<tensor_to_scalar_negative>;
  auto const S = x + y;
  for (auto const &e :
       {(-x) - S, c(2) * S - c(3) * S, S - c(2) * S, c(2) * S + c(-3) * S,
        -S * c(1), S * c(-1), S / c(-1), c(0) - S, c(-1) * S, x - c(2) * x,
        z - (z * c(2) + S)}) {
    EXPECT_FALSE(negated_sum(e, SA{}, SN{})) << e;
  }
  EXPECT_EQ(c(2) * S - c(3) * S, -x - y);
  auto const T = A + B;
  for (auto const &e :
       {(-A) - T, c(2) * T - c(3) * T, T - c(2) * T, x * T - (c(1) + x) * T,
        T * c(-1), c(-1) * T, sym(-T), trans(-T), A - c(2) * A}) {
    EXPECT_FALSE(negated_sum(e, TA{}, TN{})) << e;
  }
  EXPECT_EQ(c(2) * T - c(3) * T, -A - B);
  auto const G = trace(A) + norm(B);
  for (auto const &e : {(-trace(A)) - (trace(B) + norm(C)), c(2) * G - c(3) * G,
                        G - c(2) * G, G * c(-1), c(-1) * G, G / c(-1), c(0) - G,
                        -(S * trace(A)), trace(A) - c(2) * trace(A)}) {
    EXPECT_FALSE(negated_sum(e, GA{}, GN{})) << e;
  }
  EXPECT_EQ(c(2) * G - c(3) * G, -trace(A) - norm(B));
}

// The sign of a sum factor flips it into a fresh node equal to the other
// factor; ordering the two reads each subtree they share once. Counted:
// without that, (x3-e)*(e-x3) for this nest doubles its comparisons per level.
TEST(NegatedSum, FlippedSumFactorComparesSharedNodesOnce) {
  auto [x1, x2, x3] = make_scalar_variable("x1", "x2", "x3");
  for (std::size_t const K : {std::size_t{8}, std::size_t{40}}) {
    expression_holder<scalar_expression> e = x1;
    for (std::size_t k = 0; k < K; ++k)
      e = sin(e) * cos(e) + x2;
    auto const a = x3 - e;
    auto const b = e - x3;
    auto const before = detail::comparison_count();
    auto const p = a * b;
    auto const work = detail::comparison_count() - before;
    EXPECT_EQ(p, -pow(b, 2)) << "K=" << K;
    ASSERT_LE(work, 400u) << work << " comparisons at K=" << K;
  }
}

} // namespace numsim::cas

#endif // NEGATEDSUMTEST_H
