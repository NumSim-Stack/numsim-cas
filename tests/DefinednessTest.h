#ifndef DEFINEDNESSTEST_H
#define DEFINEDNESSTEST_H

#include "numsim_cas/core/simplifier/rule_facts.h"
#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace numsim::cas {

namespace {

using definedness_holder = expression_holder<scalar_expression>;
using t2s_definedness_holder = expression_holder<tensor_to_scalar_expression>;

// Points on both sides of zero and of the unit interval, and zero itself.
constexpr std::array definedness_grid{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0};

// Checks the facts a rule declares against the two sides of its rewrite as
// plain double functions. Where the facts admit a point the sides agree; a
// rule without facts never gains a point; a rule with facts gains one where
// they fail, so the declaration is neither too weak nor vacuous.
template <typename Facts>
void expect_facts_match(std::string const &rule,
                        std::function<double(double)> const &input,
                        std::function<double(double)> const &result) {
  bool gains_excluded_point = false;
  for (double const v : definedness_grid) {
    double const in = input(v);
    double const out = result(v);
    bool const gains = std::isnan(in) && !std::isnan(out);
    if (Facts::none) {
      EXPECT_FALSE(gains) << rule << " at " << v;
    } else if (Facts::admit(scalar_number{v})) {
      ASSERT_FALSE(std::isnan(in)) << rule << " at " << v;
      EXPECT_NEAR(in, out, 1e-12) << rule << " at " << v;
    } else {
      gains_excluded_point = gains_excluded_point || gains;
    }
    if (!std::isnan(in)) {
      EXPECT_NEAR(in, out, 1e-12) << rule << " at " << v;
    }
  }
  EXPECT_EQ(gains_excluded_point, !Facts::none) << rule;
}

// Zero division gives NaN here, as the evaluator does for pow(0, -1).
double reciprocal(double v) { return v == 0.0 ? std::nan("") : 1.0 / v; }

double identity(double v) { return v; }

} // namespace

// Each rule's declared facts are exactly what its rewrite needs on the grid.
TEST(Definedness, DeclaredFactsMatchTheNumbers) {
  expect_facts_match<scalar_rules::exp_of_log::facts>(
      "exp(log x)", [](double v) { return std::exp(std::log(v)); }, identity);
  expect_facts_match<scalar_rules::log_of_exp::facts>(
      "log(exp x)", [](double v) { return std::log(std::exp(v)); }, identity);
  expect_facts_match<scalar_rules::sin_of_asin::facts>(
      "sin(asin x)", [](double v) { return std::sin(std::asin(v)); }, identity);
  expect_facts_match<scalar_rules::cos_of_acos::facts>(
      "cos(acos x)", [](double v) { return std::cos(std::acos(v)); }, identity);
  expect_facts_match<scalar_rules::tan_of_atan::facts>(
      "tan(atan x)", [](double v) { return std::tan(std::atan(v)); }, identity);
  expect_facts_match<t2s_rules::exp_of_log::facts>(
      "t2s exp(log x)", [](double v) { return std::exp(std::log(v)); },
      identity);
  expect_facts_match<t2s_rules::log_of_exp::facts>(
      "t2s log(exp x)", [](double v) { return std::log(std::exp(v)); },
      identity);
  expect_facts_match<detail::compose_negative_powers::facts>(
      "pow(pow(x,-1),-1)", [](double v) { return reciprocal(reciprocal(v)); },
      identity);
  expect_facts_match<detail::merge_negative_power::facts>(
      "x/x", [](double v) { return v * reciprocal(v); },
      [](double) { return 1.0; });
  expect_facts_match<detail::merge_negative_power::facts>(
      "x^2/x", [](double v) { return v * v * reciprocal(v); }, identity);
}

// Without the fact the inverse pairs keep their form; with it they fold.
TEST(Definedness, ScalarInversePairsNeedTheirFact) {
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  EXPECT_EQ(to_string(exp(log(x))), "exp(log(x))");
  EXPECT_EQ(exp(log(p)), p);
  EXPECT_EQ(log(exp(x)), x);
  EXPECT_EQ(tan(atan(x)), x);
  EXPECT_EQ(to_string(sin(asin(x))), "sin(asin(x))");
  EXPECT_EQ(to_string(cos(acos(x))), "cos(acos(x))");
  // No bound fact exists, so a positive symbol does not fold either.
  EXPECT_EQ(to_string(sin(asin(p))), "sin(asin(p))");
  EXPECT_EQ(to_string(cos(acos(p))), "cos(acos(p))");
  // A number carries its own facts.
  auto const half = make_scalar_constant(scalar_number{1, 2});
  auto const two = make_scalar_constant(2);
  EXPECT_EQ(sin(asin(half)), half);
  EXPECT_EQ(cos(acos(half)), half);
  EXPECT_EQ(exp(log(two)), two);
  EXPECT_EQ(to_string(sin(asin(two))), "sin(asin(2))");
  EXPECT_EQ(to_string(exp(log(-two))), "exp(log(-2))");
}

// The tensor-to-scalar pairs follow the same facts as the scalar ones.
TEST(Definedness, TensorToScalarInversePairsNeedTheirFact) {
  auto const X = make_expression<tensor>("X", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  assume_positive_definite(C);
  t2s_definedness_holder const tr = trace(X);
  t2s_definedness_holder const d = det(C);
  EXPECT_EQ(to_string(exp(log(tr))), "exp(log(tr(X)))");
  EXPECT_EQ(exp(log(d)), d);
  EXPECT_EQ(log(exp(tr)), tr);
}

// (x^a)^n with a < 0 and n < 0 is undefined at x = 0, x^(a*n) is not.
TEST(Definedness, NegativePowersComposeOverANonzeroBase) {
  auto [x, p, nz, q] = make_scalar_variable("x", "p", "nz", "q");
  p.assumption(positive{});
  nz.assumption(nonzero{});
  q.assumption(nonnegative{});
  EXPECT_EQ(to_string(pow(pow(x, -1), -1)), "pow(pow(x,-1),-1)");
  EXPECT_EQ(to_string(pow(pow(x, -2), -3)), "pow(pow(x,-2),-3)");
  EXPECT_EQ(pow(pow(nz, -1), -1), nz);
  EXPECT_EQ(pow(pow(p, -1), -1), p);
  EXPECT_EQ(pow(pow(nz, -2), -3), pow(nz, 6));
  // One exponent >= 0: both sides are undefined at zero, or both defined.
  EXPECT_EQ(pow(pow(x, -2), 3), pow(x, -6));
  EXPECT_EQ(pow(pow(x, 2), -3), pow(x, -6));
  EXPECT_EQ(pow(pow(x, 2), 3), pow(x, 6));
  // A nonnegative base may still be zero.
  auto const half = make_scalar_constant(scalar_number{1, 2});
  EXPECT_NE(pow(pow(q, -half), -2), q);
  EXPECT_EQ(pow(pow(p, -half), -2), p);

  scalar_evaluator<double> ev;
  ev.set(x, 0.0);
  EXPECT_TRUE(std::isnan(ev.apply(pow(pow(x, -1), -1))) ||
              std::isinf(ev.apply(pow(x, -1))));
  ev.set(x, -1.5);
  EXPECT_NEAR(ev.apply(pow(pow(x, -1), -1)), -1.5, 1e-14);
}

// Powers of one base cancel a negative exponent only over a nonzero base.
TEST(Definedness, ProductsKeepThePoleOfABaseThatMayBeZero) {
  auto [x, y, p, nz, q] = make_scalar_variable("x", "y", "p", "nz", "q");
  p.assumption(positive{});
  nz.assumption(nonzero{});
  q.assumption(nonnegative{});
  EXPECT_EQ(to_string(x / x), "x/x");
  EXPECT_EQ(nz / nz, get_scalar_one());
  EXPECT_EQ(p / p, get_scalar_one());
  EXPECT_EQ(to_string(q / q), "q/q");
  EXPECT_EQ(to_string(pow(x, 2) / x), "pow(x,2)/x");
  EXPECT_EQ(pow(nz, 2) / nz, nz);
  // A negative sum has no point to gain: both sides are undefined at zero.
  EXPECT_EQ(x / pow(x, 3), pow(x, -2));
  // Nothing negative: the powers add as before.
  EXPECT_EQ(x * pow(x, 2), pow(x, 3));
  // Every way to reach a group gives one form.
  EXPECT_EQ(pow(x, 3) * pow(x, -2), pow(x, 2) / x);
  EXPECT_EQ((pow(x, 5) * pow(x, -2)) * pow(x, -1), pow(x, 3) / x);
  EXPECT_EQ(pow(x, 5) * (pow(x, -2) * pow(x, -1)), pow(x, 3) / x);
  EXPECT_EQ((x / x) * (x / x), x / x);
  EXPECT_EQ((x / x) * x, pow(x, 2) / x);
  EXPECT_EQ((pow(x, 2) / x) / x, x / x);
  EXPECT_EQ(pow(pow(x, 2) / x, 2), pow(x, 3) / x);
  // A symbolic exponent joins the power next to the pole.
  EXPECT_EQ(pow(x, y) * pow(x, 2) * pow(x, -1), pow(x, y + 2) / x);
  EXPECT_EQ(pow(x, 2) * pow(x, -1) * pow(x, y), pow(x, y + 2) / x);
  EXPECT_EQ(pow(nz, y) * pow(nz, 2) * pow(nz, -1), pow(nz, y + 1));
  // A root keeps its own restriction next to the pole.
  auto const half = make_scalar_constant(scalar_number{1, 2});
  EXPECT_EQ(pow(q, half) * pow(q, -half), q / q);
  EXPECT_EQ(pow(p, half) * pow(p, -half), get_scalar_one());

  for (double const v : definedness_grid) {
    scalar_evaluator<double> ev;
    ev.set(x, v);
    for (auto const &[kept, reference] :
         std::vector<std::pair<definedness_holder, double>>{
             {x / x, 1.0}, {pow(x, 2) / x, v}, {pow(x, 3) * pow(x, -2), v}}) {
      double const got = ev.apply(kept);
      if (v == 0.0) {
        EXPECT_FALSE(std::isfinite(got)) << to_string(kept);
      } else {
        EXPECT_NEAR(got, reference, 1e-12) << to_string(kept) << " at " << v;
      }
    }
  }
}

// Tensor-to-scalar products take the same rule and the same facts.
TEST(Definedness, TensorToScalarProductsFollowTheSameRule) {
  auto const X = make_expression<tensor>("X", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  assume_positive_definite(C);
  t2s_definedness_holder const tr = trace(X);
  t2s_definedness_holder const d = det(C);
  EXPECT_EQ(to_string(tr / tr), "tr(X)/tr(X)");
  EXPECT_EQ(to_string(pow(tr, 2) * pow(tr, -1)), "pow(tr(X),2)/tr(X)");
  EXPECT_EQ(to_string(d / d), "1");
  EXPECT_EQ(pow(d, 2) * pow(d, -1), d);
  EXPECT_EQ(to_string(pow(pow(tr, -1), -1)), "pow(pow(tr(X),-1),-1)");
  EXPECT_EQ(pow(pow(d, -1), -1), d);
}

// A fold that drops its operand needs the operand defined everywhere:
// sqrt(x) is undefined for x < 0, so its sign decides nothing.
TEST(Definedness, SignFoldsNeedADefinedOperand) {
  auto [x, q] = make_scalar_variable("x", "q");
  q.assumption(nonnegative{});
  EXPECT_TRUE(is_same<scalar_ge>(heaviside(sqrt(x))));
  EXPECT_EQ(to_string(heaviside(sqrt(x))),
            to_string(ge(sqrt(x), get_scalar_zero())));
  EXPECT_EQ(heaviside(sqrt(q)), get_scalar_one());
  EXPECT_EQ(heaviside(exp(x)), get_scalar_one());
  EXPECT_TRUE(is_same<scalar_sign>(sign(exp(sqrt(x)))));
  EXPECT_EQ(sign(exp(sqrt(q))), get_scalar_one());
  EXPECT_EQ(sign(exp(x)), get_scalar_one());
  EXPECT_TRUE(is_same<scalar_ge>(ge(log(x), log(x))));
  EXPECT_EQ(ge(x, x), get_scalar_one());

  // abs(sqrt(x)) → sqrt(x) keeps the operand, and with it the domain.
  EXPECT_EQ(abs(sqrt(x)), sqrt(x));
  scalar_evaluator<double> ev;
  ev.set(x, -1.0);
  EXPECT_TRUE(std::isnan(ev.apply(abs(sqrt(x)))));
  ev.set(x, 4.0);
  EXPECT_NEAR(ev.apply(abs(sqrt(x))), 2.0, 1e-14);
  EXPECT_NEAR(ev.apply(heaviside(sqrt(x))), 1.0, 1e-14);
}

// inv(inv(A)) is undefined for a singular A, so it needs an invertible A.
TEST(Definedness, TensorInverseOfInverseNeedsAnInvertibleOperand) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  auto const R = make_expression<tensor>("R", 3, 2);
  assume_positive_definite(C);
  assume_orthogonal(R);
  EXPECT_NE(inv(inv(A)), A);
  EXPECT_EQ(to_string(inv(inv(A))), "inv(inv(A))");
  EXPECT_EQ(inv(inv(C)), C);
  EXPECT_EQ(inv(inv(R)), R);
  // inv(A) has an inverse wherever it is defined.
  EXPECT_EQ(inv(inv(inv(A))), inv(A));
}

} // namespace numsim::cas

#endif // DEFINEDNESSTEST_H
