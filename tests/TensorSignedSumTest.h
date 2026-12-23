#ifndef TENSORSIGNEDSUMTEST_H
#define TENSORSIGNEDSUMTEST_H

#include "cas_test_helpers.h"
#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/tensor/visitors/tensor_evaluator.h"
#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <ranges>
#include <string>
#include <tuple>
#include <vector>

namespace numsim::cas {

namespace {

using signed_sum_holder = expression_holder<tensor_expression>;

auto signed_sum_tensors() {
  return make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                              std::tuple{"B", std::size_t{3}, std::size_t{2}});
}

// c*T built as a node, with T as it comes: the operators would move a sign
// of T out, so this is the only way to get c*(-T).
signed_sum_holder raw_scaled(int c, signed_sum_holder const &t) {
  return make_expression<tensor_scalar_mul>(make_scalar_constant(c), t);
}

// k*T in the form the operators give it: T, -T, k*T or -(|k|*T).
signed_sum_holder canonical_term(int k, signed_sum_holder const &t) {
  if (k == 1)
    return t;
  if (k == -1)
    return -t;
  if (k < 0)
    return -(make_scalar_constant(-k) * t);
  return make_scalar_constant(k) * t;
}

// A random sum of signed, scaled operands over A and B, with the integer
// coefficient each tensor must end up with. Draws are portable (mt19937 is
// fully specified; no distributions).
class signed_sum_generator {
public:
  signed_sum_generator(std::uint32_t seed, signed_sum_holder A,
                       signed_sum_holder B, bool raw_operands)
      : m_rng{seed}, m_cores{std::move(A), std::move(B)},
        m_raw_operands{raw_operands} {}

  struct sum {
    signed_sum_holder expr;
    std::array<int, 2> coeff{};
    std::string recipe;
  };

  sum next() { return build(2 + static_cast<int>(draw(5))); }

private:
  std::size_t draw(std::size_t n) {
    return static_cast<std::size_t>(m_rng() % n);
  }

  sum operand() {
    static constexpr std::array<int, 4> factors{2, 3, -2, -3};
    auto const i = draw(2);
    auto const &t = m_cores[i];
    std::string const name = i == 0 ? "A" : "B";
    auto const k = factors[draw(factors.size())];
    auto const ck = make_scalar_constant(k);
    sum s;
    switch (draw(m_raw_operands ? 8 : 7)) {
    case 0:
      s = {t, {}, name};
      s.coeff[i] = 1;
      return s;
    case 1:
      s = {-t, {}, "-" + name};
      s.coeff[i] = -1;
      return s;
    case 2:
      s = {ck * t, {}, std::to_string(k) + "*" + name};
      break;
    case 3:
      s = {t * ck, {}, name + "*" + std::to_string(k)};
      break;
    case 4:
      s = {-(ck * t), {}, "-(" + std::to_string(k) + "*" + name + ")"};
      s.coeff[i] = -k;
      return s;
    case 5:
      s = {ck * (-t), {}, std::to_string(k) + "*(-" + name + ")"};
      s.coeff[i] = -k;
      return s;
    case 6:
      s = {(-t) * ck, {}, "(-" + name + ")*" + std::to_string(k)};
      s.coeff[i] = -k;
      return s;
    default:
      s = {raw_scaled(k, -t),
           {},
           "raw(" + std::to_string(k) + ",-" + name + ")"};
      s.coeff[i] = -k;
      return s;
    }
    s.coeff[i] = k;
    return s;
  }

  // n operands under a random bracketing, each inner node + or -.
  sum build(int n) {
    if (n == 1)
      return operand();
    int const left =
        1 + static_cast<int>(draw(static_cast<std::size_t>(n - 1)));
    auto a = build(left);
    auto b = build(n - left);
    bool const minus = draw(2) == 1;
    sum s;
    s.expr = minus ? a.expr - b.expr : a.expr + b.expr;
    for (std::size_t i = 0; i < 2; ++i)
      s.coeff[i] = a.coeff[i] + (minus ? -b.coeff[i] : b.coeff[i]);
    s.recipe = "(" + a.recipe + (minus ? " - " : " + ") + b.recipe + ")";
    return s;
  }

  std::mt19937 m_rng;
  std::array<signed_sum_holder, 2> m_cores;
  bool m_raw_operands;
};

signed_sum_holder expected_sum(std::array<int, 2> const &coeff,
                               signed_sum_holder const &A,
                               signed_sum_holder const &B) {
  signed_sum_holder result = make_expression<tensor_zero>(3, 2);
  if (coeff[0] != 0)
    result = canonical_term(coeff[0], A);
  if (coeff[1] != 0)
    result = result + canonical_term(coeff[1], B);
  return result;
}

// How often A and B occur as the core of a term of e: c*T, -T and nested
// forms of them count as T.
std::array<int, 2> core_counts(signed_sum_holder const &e,
                               signed_sum_holder const &A,
                               signed_sum_holder const &B) {
  std::array<int, 2> counts{};
  auto count = [&](auto const &self, signed_sum_holder const &t) -> void {
    if (is_same<tensor_add>(t)) {
      for (auto const &child :
           t.get<tensor_add>().symbol_map() | std::views::values)
        self(self, child);
    } else if (is_same<tensor_negative>(t)) {
      self(self, t.get<tensor_negative>().expr());
    } else if (is_same<tensor_scalar_mul>(t)) {
      self(self, t.get<tensor_scalar_mul>().expr_rhs());
    } else {
      if (t == A)
        ++counts[0];
      if (t == B)
        ++counts[1];
    }
  };
  count(count, e);
  return counts;
}

// Values of tensor expressions over A and B at one fixed point.
class signed_sum_values {
public:
  signed_sum_values(signed_sum_holder const &A, signed_sum_holder const &B) {
    set(A, 1.0);
    set(B, -2.5);
  }

  bool agree(signed_sum_holder const &got, signed_sum_holder const &want) {
    auto const g = m_eval.apply(got);
    auto const w = m_eval.apply(want);
    for (std::size_t k = 0; k < 9; ++k) {
      double const a = g->raw_data()[k], b = w->raw_data()[k];
      if (std::abs(a - b) > 1e-12 * (1 + std::abs(b)))
        return false;
    }
    return true;
  }

private:
  void set(signed_sum_holder const &t, double offset) {
    auto data = std::make_shared<tensor_data<double, 3, 2>>();
    for (std::size_t k = 0; k < 9; ++k)
      data->raw_data()[k] = offset + 0.25 * static_cast<double>(k * k);
    m_eval.set(t, data);
  }

  tensor_evaluator<double> m_eval;
};

} // namespace

// (-B)*3 is -(3*B), and the sum folds the coefficients.
TEST(TensorSignedSum, NegatedTensorTimesNumberFromASum) {
  auto [A, B] = signed_sum_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const expected = A + c(2) * B;
  EXPECT_EQ((A - B) - (-B) * c(3), expected);
  EXPECT_EQ((A - B) - c(3) * (-B), expected);
  EXPECT_EQ((A - B) + B * c(3), expected);
  EXPECT_PRINT((A - B) - (-B) * c(3), "A+2*B");
}

// A node 3*(-B), the form (-B)*3 had when the case was found, meets -B: the
// negated like term folds into one term instead of being split and
// re-inserted without end.
TEST(TensorSignedSum, ScaledNegationMeetsNegatedLikeTerm) {
  auto [A, B] = signed_sum_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const three_neg_B = raw_scaled(3, -B);
  EXPECT_EQ((A - B) - three_neg_B, A + c(2) * B);
  EXPECT_EQ((-B) - three_neg_B, c(2) * B);
  EXPECT_EQ((-B) + three_neg_B, -(c(4) * B));
  EXPECT_EQ(B + three_neg_B, -(c(2) * B));
  EXPECT_EQ(-(c(2) * B) - three_neg_B, B);
}

// Random sums of T, -T, k*T, T*k, -(k*T), k*(-T) and (-T)*k under random
// bracketing and signs: each is built, collects its like terms (every tensor
// appears in one term at most) and has the value its coefficients give.
TEST(TensorSignedSum, RandomSignedSumsCollectTheirLikeTerms) {
  auto [A, B] = signed_sum_tensors();
  signed_sum_values values{A, B};
  signed_sum_generator generator{633, A, B, false};
  int failures = 0;
  for (int i = 0; i < 2000; ++i) {
    auto const s = generator.next();
    auto const counts = core_counts(s.expr, A, B);
    bool const collected = counts[0] <= 1 && counts[1] <= 1;
    bool const zero =
        s.coeff[0] != 0 || s.coeff[1] != 0 || is_same<tensor_zero>(s.expr);
    bool const value = values.agree(s.expr, expected_sum(s.coeff, A, B));
    if (!(collected && zero && value) && ++failures <= 5)
      ADD_FAILURE() << s.recipe << " gives " << ::testcas::S(s.expr);
  }
  EXPECT_EQ(failures, 0);
}

// The same sums have one normal form: each is == to the sum its integer
// coefficients give, built term by term.
TEST(TensorSignedSum, RandomSignedSumsHaveOneForm) {
  auto [A, B] = signed_sum_tensors();
  signed_sum_generator generator{677, A, B, false};
  int failures = 0;
  for (int i = 0; i < 2000; ++i) {
    auto const s = generator.next();
    auto const expected = expected_sum(s.coeff, A, B);
    if (!(s.expr == expected) && ++failures <= 5)
      ADD_FAILURE() << s.recipe << " gives " << ::testcas::S(s.expr)
                    << ", expected " << ::testcas::S(expected);
  }
  EXPECT_EQ(failures, 0);
}

// A negated sum and its terms negated one by one are one expression.
TEST(TensorSignedSum, NegatedSumHasOneForm) {
  auto [A, B] = signed_sum_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(-(c(2) * A - B), B - c(2) * A);
  EXPECT_EQ(-B - c(2) * A, -(c(2) * A + B));
  EXPECT_EQ(-(A - B), B - A);
  EXPECT_EQ(-(B - c(2) * A), c(2) * A - B);
  EXPECT_EQ(-(-A - B), A + B);
  EXPECT_EQ(c(-1) * (A - B), B - A);
  EXPECT_EQ(-(A + B), -A - B);
  EXPECT_TRUE(is_same<tensor_negative>(-(A + B)));
  EXPECT_EQ((A - B) - c(2) * A, -(A + B));
}

// Both forms of -(A - B) agree entry by entry at 0, +-inf and NaN.
TEST(TensorSignedSum, NegatedSumKeepsTheValueAtSpecialEntries) {
  auto [A, B] = signed_sum_tensors();
  double const inf = std::numeric_limits<double>::infinity();
  double const nan = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 9> const a{0.0, inf, -inf, nan, 0.0, inf, 1.0, -inf, nan};
  std::array<double, 9> const b{0.0, 0.0, 0.0, 0.0, inf, inf, -inf, -inf, 2.0};
  tensor_evaluator<double> ev;
  for (auto const &[t, v] : {std::pair{A, a}, std::pair{B, b}}) {
    auto data = std::make_shared<tensor_data<double, 3, 2>>();
    for (std::size_t k = 0; k < 9; ++k)
      data->raw_data()[k] = v[k];
    ev.set(t, data);
  }
  auto const neg = ev.apply(-(A - B));
  auto const flat = ev.apply(B - A);
  for (std::size_t k = 0; k < 9; ++k) {
    double const want = -(a[k] - b[k]);
    for (double const got : {neg->raw_data()[k], flat->raw_data()[k]}) {
      if (std::isnan(want))
        EXPECT_TRUE(std::isnan(got)) << "entry " << k;
      else
        EXPECT_EQ(got, want) << "entry " << k;
    }
  }
}

// The same with c*(-T) nodes among the operands, which the operators never
// build: every sum is built and has the value its coefficients give.
TEST(TensorSignedSum, RandomSumsWithScaledNegationNodesKeepTheValue) {
  auto [A, B] = signed_sum_tensors();
  signed_sum_values values{A, B};
  signed_sum_generator generator{6330, A, B, true};
  int failures = 0;
  for (int i = 0; i < 1000; ++i) {
    auto const s = generator.next();
    if (!values.agree(s.expr, expected_sum(s.coeff, A, B)) && ++failures <= 5)
      ADD_FAILURE() << s.recipe << " gives " << ::testcas::S(s.expr);
  }
  EXPECT_EQ(failures, 0);
}

} // namespace numsim::cas

#endif // TENSORSIGNEDSUMTEST_H
