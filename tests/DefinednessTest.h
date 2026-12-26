#ifndef DEFINEDNESSTEST_H
#define DEFINEDNESSTEST_H

#include "numsim_cas/core/simplifier/rule_facts.h"
#include "numsim_cas/core/simplifier/simplifier_product.h"
#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/visitors/tensor_evaluator.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <array>
#include <atomic>
#include <cmath>
#include <concepts>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace numsim::cas {

namespace {

using definedness_holder = expression_holder<scalar_expression>;
using t2s_definedness_holder = expression_holder<tensor_to_scalar_expression>;

// Points on both sides of zero and of the unit interval, and zero itself.
constexpr std::array definedness_grid{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0};

// One guarded rewrite on the grid: where its facts hold for the guarded
// operand at x = v, and both sides of the rewrite as plain double functions.
struct rewrite_case {
  std::string rule;
  bool no_facts;
  std::function<bool(double)> admitted;
  std::function<double(double)> input;
  std::function<double(double)> result;
  // The value at x = v of the input as the CAS builds it.
  std::function<double(double)> built;
  // Whether the evaluator gives no finite value where the input has none.
  bool undefined_reaches_evaluator;
};

// A rule whose facts are all facts of a number.
template <typename Rule>
rewrite_case number_rule(std::string rule, std::function<double(double)> input,
                         std::function<double(double)> result,
                         std::function<double(double)> built,
                         bool undefined_reaches_evaluator = true) {
  return {std::move(rule),
          Rule::facts::none,
          [](double v) { return Rule::facts::admit(scalar_number{v}); },
          std::move(input),
          std::move(result),
          std::move(built),
          undefined_reaches_evaluator};
}

// Where the facts admit a point the sides agree; a rule without facts never
// gains a point; a rule with facts gains one where they fail, so the
// declaration is neither too weak nor vacuous. The CAS-built input has the
// values of the plain input function.
void expect_facts_match(rewrite_case const &c) {
  bool gains_excluded_point = false;
  for (double const v : definedness_grid) {
    double const in = c.input(v);
    double const out = c.result(v);
    bool const gains = std::isnan(in) && !std::isnan(out);
    if (c.no_facts) {
      EXPECT_FALSE(gains) << c.rule << " at " << v;
    } else if (c.admitted(v)) {
      ASSERT_FALSE(std::isnan(in)) << c.rule << " at " << v;
    } else {
      gains_excluded_point = gains_excluded_point || gains;
    }
    double const built = c.built(v);
    if (!std::isnan(in)) {
      EXPECT_NEAR(in, out, 1e-12) << c.rule << " at " << v;
      EXPECT_NEAR(built, in, 1e-12) << c.rule << " built, at " << v;
    } else if (c.undefined_reaches_evaluator) {
      EXPECT_FALSE(std::isfinite(built)) << c.rule << " built, at " << v;
    }
  }
  EXPECT_EQ(gains_excluded_point, !c.no_facts) << c.rule;
}

// Zero division gives NaN here.
double reciprocal(double v) { return v == 0.0 ? std::nan("") : 1.0 / v; }

double identity(double v) { return v; }

} // namespace

// Each rule's declared facts are exactly what its rewrite needs on the grid.
TEST(Definedness, DeclaredFactsMatchTheNumbers) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  auto [x] = make_scalar_variable("x");
  // The value of a scalar expression over x.
  auto const at = [x](definedness_holder const &e) {
    return [x, e](double v) {
      scalar_evaluator<double> ev;
      ev.set(x, v);
      return ev.apply(e);
    };
  };
  // The value of a tensor-to-scalar expression over X, where tr(X) = v.
  auto const X = make_expression<tensor>("X", 3, 2);
  t2s_definedness_holder const tr = trace(X);
  auto const at_trace = [X](t2s_definedness_holder const &e) {
    return [X, e](double v) {
      auto const data = std::make_shared<tensor_data<double, 3, 2>>();
      for (std::size_t i = 0; i < 9; ++i)
        data->raw_data()[i] = i == 0 ? v : 0.0;
      tensor_to_scalar_evaluator<double> ev;
      ev.set(X, data);
      return ev.apply(e);
    };
  };
  auto const one = [](double) { return 1.0; };
  auto const exp_log = [](double v) { return std::exp(std::log(v)); };
  auto const log_exp = [](double v) { return std::log(std::exp(v)); };
  // sqrt(x) is the undefined operand of the rules that drop their operand.
  auto const root_defined = [](double v) { return v >= 0.0; };
  auto const one_over_root = [](double v) {
    return v < 0.0 ? std::nan("") : 1.0;
  };
  static_assert(
      std::same_as<scalar_rules::sign_of_positive::facts,
                   detail::needs<detail::fact_positive, detail::fact_defined>>);
  static_assert(
      std::same_as<scalar_rules::sign_of_negative::facts,
                   detail::needs<detail::fact_negative, detail::fact_defined>>);
  static_assert(std::same_as<detail::comparison_fold<detail::ge_op>::facts,
                             detail::needs<detail::fact_defined>>);

  for (auto const &c : std::vector<rewrite_case>{
           number_rule<scalar_rules::exp_of_log>("exp(log x)", exp_log,
                                                 identity, at(exp(log(x)))),
           number_rule<scalar_rules::log_of_exp>("log(exp x)", log_exp,
                                                 identity, at(log(exp(x)))),
           number_rule<scalar_rules::sin_of_asin>(
               "sin(asin x)", [](double v) { return std::sin(std::asin(v)); },
               identity, at(sin(asin(x)))),
           number_rule<scalar_rules::cos_of_acos>(
               "cos(acos x)", [](double v) { return std::cos(std::acos(v)); },
               identity, at(cos(acos(x)))),
           number_rule<scalar_rules::tan_of_atan>(
               "tan(atan x)", [](double v) { return std::tan(std::atan(v)); },
               identity, at(tan(atan(x)))),
           number_rule<t2s_rules::exp_of_log>("t2s exp(log x)", exp_log,
                                              identity, at_trace(exp(log(tr)))),
           number_rule<t2s_rules::log_of_exp>("t2s log(exp x)", log_exp,
                                              identity, at_trace(log(exp(tr)))),
           // The evaluators give pow(pow(0,-1),-1) = pow(inf,-1) = 0.
           number_rule<detail::compose_negative_powers<st>>(
               "pow(pow(x,-1),-1)",
               [](double v) { return reciprocal(reciprocal(v)); }, identity,
               at(pow(pow(x, -1), -1)), false),
           number_rule<detail::compose_negative_powers<t2st>>(
               "t2s pow(pow(x,-1),-1)",
               [](double v) { return reciprocal(reciprocal(v)); }, identity,
               at_trace(pow(pow(tr, -1), -1)), false),
           number_rule<detail::merge_negative_power<st>>(
               "x/x", [](double v) { return v * reciprocal(v); }, one,
               at(x / x)),
           number_rule<detail::merge_negative_power<st>>(
               "x^2/x", [](double v) { return v * v * reciprocal(v); },
               identity, at(pow(x, 2) / x)),
           number_rule<detail::merge_negative_power<t2st>>(
               "t2s x/x", [](double v) { return v * reciprocal(v); }, one,
               at_trace(tr / tr)),
           {"sign(exp(sqrt x))", false, root_defined, one_over_root, one,
            at(sign(exp(sqrt(x)))), true},
           {"sign(-exp(sqrt x))", false, root_defined,
            [](double v) { return v < 0.0 ? std::nan("") : -1.0; },
            [](double) { return -1.0; }, at(sign(-exp(sqrt(x)))), true},
           {"heaviside(sqrt x)", false, root_defined, one_over_root, one,
            at(heaviside(sqrt(x))), true},
       })
    expect_facts_match(c);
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
  // A nonnegative outer exponent may be zero, where pow(x,-n) is defined at
  // x = 0 and the input is not; a positive one may not.
  auto [n0, n1] = make_scalar_variable("n0", "n1");
  n0.assumption(nonnegative{}, integer{});
  n1.assumption(positive{}, integer{});
  EXPECT_TRUE(
      is_same<scalar_pow>(pow(pow(x, -1), n0).get<scalar_pow>().expr_lhs()));
  EXPECT_EQ(pow(pow(x, -1), n1).get<scalar_pow>().expr_lhs(), x);
  // A nonnegative base may still be zero.
  auto const half = make_scalar_constant(scalar_number{1, 2});
  EXPECT_NE(pow(pow(q, -half), -2), q);
  EXPECT_EQ(pow(pow(p, -half), -2), p);

  // The kept form holds the pole in its structure. The evaluator computes
  // pow(0,-1) as inf and pow(inf,-1) as 0, so its value at 0 is 0.
  scalar_evaluator<double> ev;
  ev.set(x, 0.0);
  EXPECT_TRUE(std::isinf(ev.apply(pow(x, -1))));
  EXPECT_EQ(ev.apply(pow(pow(x, -1), -1)), 0.0);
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

// A merge that drops its base needs the base defined. exp(log(x)) is positive
// wherever it has a value, but it has none at x <= 0, where x/x-style merges
// would give 1.
TEST(Definedness, DroppingMergesNeedADefinedBase) {
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const e = exp(log(x));
  EXPECT_NE(e / e, get_scalar_one());
  EXPECT_EQ(to_string(e / e), "exp(log(x))*exp(-log(x))");
  EXPECT_NE(cosh(log(x)) / cosh(log(x)), get_scalar_one());
  EXPECT_NE(exp(sqrt(x)) / exp(sqrt(x)), get_scalar_one());
  // A merge that keeps the base keeps its domain: only a cancelling one
  // needs the base defined.
  auto const c = cosh(sqrt(x));
  EXPECT_EQ(pow(c, 2) / c, c);
  EXPECT_EQ(c / pow(c, 3), pow(c, -2));
  EXPECT_EQ(pow(pow(c, -1), -1), c);
  EXPECT_EQ(pow(pow(c, -2), -3), pow(c, 6));
  // Over a defined base the merges are unchanged.
  EXPECT_EQ(exp(log(p)) / exp(log(p)), get_scalar_one());
  EXPECT_EQ(exp(x) / exp(x), get_scalar_one());
  EXPECT_EQ(cosh(x) / cosh(x), get_scalar_one());
  EXPECT_EQ(hypot1(x) / hypot1(x), get_scalar_one());
  EXPECT_EQ(pow(cosh(x), 2) / cosh(x), cosh(x));
  EXPECT_EQ(exp(x) * exp(p), exp(x + p));
  // Exponentials merge unless like terms of two undefined arguments combine:
  // a defined argument cancels no undefined term.
  auto [y] = make_scalar_variable("y");
  auto const r = sqrt(x);
  EXPECT_EQ(exp(r) * exp(y), exp(y + r));
  EXPECT_EQ(exp(r + y) * exp(-y), exp(r));
  EXPECT_EQ(exp(r) * exp(log(x)), exp(r + log(x)));
  EXPECT_EQ(to_string(exp(r) * exp(-r)), "exp(sqrt(x))*exp(-sqrt(x))");
  EXPECT_EQ(to_string(exp(r + y) * exp(-r)), "exp(y+sqrt(x))*exp(-sqrt(x))");
  // Like terms that combine without cancelling keep every term.
  EXPECT_EQ(exp(2 * r) * exp(-r), exp(r));
  EXPECT_EQ(exp(r) * exp(r + y), exp(2 * r + y));
  // A defined term may cancel.
  EXPECT_EQ(exp(r + y) * exp(r - y), exp(2 * r));
  // Every order of the factors gives one form.
  for (auto const &[f, g, h, expected] :
       std::vector<std::array<definedness_holder, 4>>{
           {exp(r), exp(y), exp(-y), exp(r)},
           {exp(r), exp(log(x)), exp(y), exp(r + log(x) + y)},
           {exp(r), exp(2 * y), exp(-y), exp(r + y)},
           {exp(2 * r), exp(-r), exp(y), exp(r + y)},
           {exp(r), exp(r + y), exp(log(x)), exp(2 * r + y + log(x))},
           {exp(r + y), exp(r - y), exp(log(x)), exp(2 * r + log(x))}}) {
    EXPECT_EQ((f * g) * h, expected);
    EXPECT_EQ((g * h) * f, expected);
    EXPECT_EQ((h * f) * g, expected);
    EXPECT_EQ(f * (h * g), expected);
  }

  auto const at = [x](definedness_holder const &f) {
    return [x, f](double v) {
      scalar_evaluator<double> ev;
      ev.set(x, v);
      return ev.apply(f);
    };
  };
  auto const one = [](double) { return 1.0; };
  auto const root_defined = [](double v) { return v >= 0.0; };
  for (auto const &c : std::vector<rewrite_case>{
           {"exp(sqrt x)/exp(sqrt x)", false, root_defined,
            [](double v) { return std::exp(std::sqrt(v) - std::sqrt(v)); }, one,
            at(exp(sqrt(x)) / exp(sqrt(x))), true},
           {"cosh(sqrt x)/cosh(sqrt x)", false, root_defined,
            [](double v) {
              return std::cosh(std::sqrt(v)) / std::cosh(std::sqrt(v));
            },
            one, at(cosh(sqrt(x)) / cosh(sqrt(x))), true},
       })
    expect_facts_match(c);
  static_assert(std::same_as<detail::cancel_negative_power<
                                 domain_traits<scalar_expression>>::facts,
                             detail::needs<detail::fact_defined>>);
  static_assert(
      std::same_as<
          detail::merge_exponentials<domain_traits<scalar_expression>>::facts,
          detail::needs<detail::fact_defined>>);
}

// f(g)/f(g) cancels for a tensor-to-scalar g where f(g) is nonzero by the
// range of f and defined; exponentials merge as scalar ones do.
TEST(Definedness, TensorToScalarRangesCancelOverADefinedArgument) {
  auto const X = make_expression<tensor>("X", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  assume_positive_definite(C);
  t2s_definedness_holder const tr = trace(X);
  t2s_definedness_holder const d = det(C);
  EXPECT_EQ(to_string(exp(tr) / exp(tr)), "1");
  EXPECT_EQ(to_string(cosh(tr) / cosh(tr)), "1");
  EXPECT_EQ(to_string(hypot1(tr) / hypot1(tr)), "1");
  EXPECT_EQ(to_string(exp(d) / exp(d)), "1");
  EXPECT_EQ(to_string(sqrt(d) / sqrt(d)), "1");
  EXPECT_EQ(to_string(sinh(d) / sinh(d)), "1");
  EXPECT_EQ(to_string(tanh(d) / tanh(d)), "1");
  EXPECT_EQ(to_string(asinh(d) / asinh(d)), "1");
  EXPECT_EQ(exp(tr) * exp(d), exp(tr + d));
  EXPECT_EQ(exp(d) * exp(tr), exp(tr + d));
  EXPECT_EQ(exp(tr) * (exp(d) * exp(-tr)), exp(d));
  // As for scalars: a merge that keeps the base, or exponentials of which
  // one argument is defined, merge over an undefined argument too.
  auto const c = cosh(sqrt(tr));
  EXPECT_EQ(pow(c, 2) / c, c);
  EXPECT_EQ(pow(pow(c, -1), -1), c);
  EXPECT_EQ(exp(sqrt(tr)) * exp(d), exp(sqrt(tr) + d));
  EXPECT_EQ(exp(sqrt(tr) + d) * exp(-d), exp(sqrt(tr)));
  EXPECT_EQ((exp(d) * exp(sqrt(tr))) * exp(-d), exp(sqrt(tr)));
  EXPECT_EQ((exp(-d) * exp(d)) * exp(sqrt(tr)), exp(sqrt(tr)));
  EXPECT_NE(to_string(exp(sqrt(tr)) * exp(-sqrt(tr))), "1");
  auto const q = sqrt(tr);
  EXPECT_EQ(exp(q + q) * exp(-q), exp(q));
  EXPECT_EQ(exp(q) * exp(q + d), exp(q + q + d));
  EXPECT_EQ(exp(q + tr) * exp(q - tr), exp(q + q));
  for (auto const &[f, g, h, expected] :
       std::vector<std::array<t2s_definedness_holder, 4>>{
           {exp(q), exp(log(tr)), exp(d), exp(q + log(tr) + d)},
           {exp(q + q), exp(-q), exp(d), exp(q + d)},
           {exp(q + tr), exp(q - tr), exp(log(tr)), exp(q + q + log(tr))}}) {
    EXPECT_EQ((f * g) * h, expected);
    EXPECT_EQ((g * h) * f, expected);
    EXPECT_EQ((h * f) * g, expected);
    EXPECT_EQ(f * (h * g), expected);
  }
  // An argument that may be undefined, or a value that may be zero, keeps
  // the quotient.
  auto const g = exp(log(tr));
  EXPECT_NE(to_string(g / g), "1");
  EXPECT_NE(to_string(cosh(log(tr)) / cosh(log(tr))), "1");
  EXPECT_NE(to_string(exp(sqrt(tr)) / exp(sqrt(tr))), "1");
  EXPECT_NE(to_string(sqrt(tr) / sqrt(tr)), "1");

  // tr(X) = v on X = diag(v, 0, 0).
  auto const at_trace = [X](t2s_definedness_holder const &f, double v) {
    auto const data = std::make_shared<tensor_data<double, 3, 2>>();
    for (std::size_t i = 0; i < 9; ++i)
      data->raw_data()[i] = i == 0 ? v : 0.0;
    tensor_to_scalar_evaluator<double> ev;
    ev.set(X, data);
    return ev.apply(f);
  };
  for (double const v : definedness_grid) {
    for (auto const &kept : {g / g, cosh(log(tr)) / cosh(log(tr))}) {
      double const got = at_trace(kept, v);
      if (v <= 0.0)
        EXPECT_FALSE(std::isfinite(got)) << to_string(kept) << " at " << v;
      else
        EXPECT_NEAR(got, 1.0, 1e-12) << to_string(kept) << " at " << v;
    }
  }
}

// A tensor product that would cancel a base needs the base defined.
static_assert(std::same_as<tensor_rules::cancel_negative_power::facts,
                           detail::needs<detail::fact_defined>>);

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

  // On an invertible A = v*I the kept form has the value v.
  static_assert(std::same_as<tensor_rules::inv_of_inv::facts,
                             detail::needs<detail::fact_invertible>>);
  auto const data = std::make_shared<tensor_data<double, 3, 2>>();
  for (double const v : definedness_grid) {
    for (std::size_t i = 0; i < 9; ++i)
      data->raw_data()[i] = i % 4 == 0 ? v : 0.0;
    tensor_evaluator<double> ev;
    ev.set(A, data);
    // At the singular A = 0 the kept form has no value either.
    if (v == 0.0) {
      auto const value = ev.apply(inv(inv(A)));
      for (std::size_t i = 0; i < 9; ++i)
        EXPECT_TRUE(std::isnan(value->raw_data()[i])) << "entry " << i;
      continue;
    }
    EXPECT_NEAR(ev.apply(inv(inv(A)))->raw_data()[0], v, 1e-12) << "at " << v;
  }
}

// Tensor powers follow the scalar rule, with invertible in place of nonzero.
TEST(Definedness, TensorPowersNeedAnInvertibleBase) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  assume_positive_definite(C);
  auto const I = make_expression<identity_tensor>(3, 2);
  EXPECT_TRUE(is_same<tensor_pow>(pow(pow(A, -1), -1)));
  EXPECT_NE(pow(pow(A, -1), -1), A);
  EXPECT_EQ(pow(pow(C, -1), -1), C);
  EXPECT_EQ(pow(pow(C, -2), -3), pow(C, 6));
  // One exponent >= 0: both sides are undefined for a singular A.
  EXPECT_EQ(pow(pow(A, -2), 3), pow(A, -6));
  EXPECT_EQ(pow(pow(A, 2), -3), pow(A, -6));
  EXPECT_EQ(pow(pow(A, 2), 3), pow(A, 6));

  EXPECT_TRUE(is_same<tensor_mul>(A * pow(A, -1)));
  EXPECT_TRUE(is_same<tensor_mul>(pow(A, -1) * A));
  EXPECT_TRUE(is_same<tensor_mul>(pow(A, 2) * pow(A, -1)));
  EXPECT_EQ(C * pow(C, -1), I);
  EXPECT_EQ(pow(C, -1) * C, I);
  EXPECT_EQ(pow(C, 2) * pow(C, -1), C);
  // A negative sum keeps the pole, and nothing negative adds as before.
  EXPECT_EQ(A * pow(A, -2), pow(A, -1));
  EXPECT_EQ(pow(A, -1) * pow(A, -1), pow(A, -2));
  EXPECT_EQ(A * pow(A, 2), pow(A, 3));
}

// A projection that annihilates its operand's space, and det of a provably
// singular tensor, drop the operand: they fold only an operand that is defined.
TEST(Definedness, AnnihilatingFoldsNeedADefinedOperand) {
  using tt = domain_traits<tensor_expression>;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const S = make_expression<tensor>("S", 3, 2);
  assume_symmetric(S);
  static_assert(std::same_as<tensor_rules::drops_operand::facts,
                             detail::needs<detail::fact_defined>>);
  EXPECT_TRUE(tt::defined(exp(S)));
  EXPECT_FALSE(tt::defined(log(S)));
  EXPECT_FALSE(tt::defined(sqrt(S)));

  EXPECT_TRUE(is_same<tensor_zero>(skew(S)));
  EXPECT_TRUE(is_same<tensor_zero>(skew(exp(S))));
  EXPECT_TRUE(is_same<tensor_zero>(vol(dev(A))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(log(S))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(sqrt(S))));
  EXPECT_FALSE(is_same<tensor_zero>(vol(dev(log(S)))));
  EXPECT_FALSE(is_same<tensor_zero>(dev(vol(sqrt(S)))));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(det(skew(A))));
  EXPECT_FALSE(is_same<tensor_to_scalar_zero>(det(skew(log(S)))));

  // At S = diag(-1, 2, 3) log(S) has no value, and neither has the kept form.
  auto const data = std::make_shared<tensor_data<double, 3, 2>>();
  for (std::size_t i = 0; i < 9; ++i)
    data->raw_data()[i] = 0.0;
  data->raw_data()[0] = -1.0;
  data->raw_data()[4] = 2.0;
  data->raw_data()[8] = 3.0;
  tensor_evaluator<double> ev;
  ev.set(S, data);
  auto const value = ev.apply(skew(log(S)));
  for (std::size_t i = 0; i < 9; ++i)
    EXPECT_TRUE(std::isnan(value->raw_data()[i])) << "entry " << i;
}

// skew(inv(X)) folds to 0 for a symmetric X, invertible or not; a
// non-symmetric X keeps the form. The other annihilating folds still need a
// defined operand.
TEST(Definedness, SkewOfTheInverseOfASymmetricTensorIsZero) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  auto const D = make_expression<tensor>("D", 3, 2);
  auto const V = make_expression<tensor>("V", 3, 2);
  assume_symmetric(C);
  assume_deviatoric(D);
  assume_volumetric(V);
  using tt = domain_traits<tensor_expression>;
  ASSERT_FALSE(tt::invertible(C));
  ASSERT_FALSE(tt::defined(inv(C)));

  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(C))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(D))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(inv(C)))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(C + D))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(-inv(C))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(2 * inv(C))));

  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(A))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C + A))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C) + inv(A))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C) * A)));

  // Only skew of an inverse: the rule asks nothing of the other folds.
  EXPECT_FALSE(is_same<tensor_zero>(skew(log(C))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C) + log(C))));
  EXPECT_FALSE(is_same<tensor_zero>(dev(inv(V))));
}

// Every domain asks one walk; a node it does not follow is not defined.
TEST(Definedness, EveryDomainAnswersWhetherAnExpressionIsDefined) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  using tt = domain_traits<tensor_expression>;
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  assume_positive_definite(C);

  EXPECT_TRUE(st::defined(x * exp(x) + sin(x)));
  EXPECT_TRUE(st::defined(log(p) + pow(p, 0.5)));
  EXPECT_FALSE(st::defined(x + log(x)));
  EXPECT_FALSE(st::defined(pow(x, -1)));

  t2s_definedness_holder const tr = trace(A);
  EXPECT_TRUE(t2st::defined(tr + det(A) * norm(B) + dot(A)));
  EXPECT_TRUE(t2st::defined(
      exp(tr) + make_expression<tensor_to_scalar_scalar_wrapper>(x)));
  EXPECT_FALSE(t2st::defined(sqrt(tr)));
  EXPECT_FALSE(t2st::defined(
      tr + make_expression<tensor_to_scalar_scalar_wrapper>(log(x))));
  EXPECT_FALSE(t2st::defined(trace(inv(A))));

  EXPECT_TRUE(tt::defined(A + A * B + x * B + tr * A));
  EXPECT_TRUE(tt::defined(pow(A, 2)));
  EXPECT_TRUE(tt::defined(inv(C) + pow(C, -1)));
  EXPECT_FALSE(tt::defined(inv(A)));
  EXPECT_FALSE(tt::defined(pow(A, -1)));
  EXPECT_FALSE(tt::defined(B + sqrt(x) * A));
}

// An inf or NaN number has no value, so neither has an expression holding
// one, in any domain: inf*x is NaN at x = 0, and a fold that drops it is kept.
TEST(Definedness, NonFiniteNumbersAreNotDefined) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  using tt = domain_traits<tensor_expression>;
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const A = make_expression<tensor>("A", 3, 2);
  t2s_definedness_holder const tr = trace(A);
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();

  for (double const k : {inf, -inf, nan}) {
    auto const K = make_scalar_constant(k);
    auto const kx = K * x;
    std::string const at = "k = " + std::to_string(k);
    EXPECT_FALSE(st::defined(K)) << at;
    EXPECT_FALSE(st::defined(kx)) << at;
    EXPECT_FALSE(st::defined(exp(kx) + p)) << at;
    EXPECT_FALSE(t2st::defined(K * tr)) << at;
    EXPECT_FALSE(t2st::defined(trace(K * A))) << at;
    EXPECT_FALSE(tt::defined(K * A)) << at;
    EXPECT_FALSE(tt::defined(A + tr * (K * A))) << at;

    EXPECT_TRUE(is_same<scalar_ge>(ge(kx, kx))) << at;
    EXPECT_TRUE(is_same<scalar_le>(le(kx, kx))) << at;
    EXPECT_TRUE(is_same<scalar_eq>(eq(kx, kx))) << at;
    EXPECT_TRUE(is_same<scalar_gt>(gt(kx, kx))) << at;
    EXPECT_TRUE(is_same<scalar_lt>(lt(kx, kx))) << at;
    EXPECT_TRUE(is_same<scalar_ne>(ne(kx, kx))) << at;
    EXPECT_TRUE(is_same<scalar_ge>(heaviside(exp(kx)))) << at;
    EXPECT_TRUE(is_same<scalar_sign>(sign(exp(kx)))) << at;
    EXPECT_FALSE(st::try_numeric(sign(p + K))) << at;
  }

  // A NaN number compared with another number is not folded either.
  auto const bare_nan = make_scalar_constant(nan);
  EXPECT_TRUE(is_same<scalar_ge>(ge(bare_nan, get_scalar_one())));
  EXPECT_TRUE(is_same<scalar_ge>(ge(get_scalar_one(), bare_nan)));

  // Finite numbers still are defined, and the same folds still happen.
  auto const big = make_scalar_constant(1e308);
  EXPECT_TRUE(st::defined(big * x));
  EXPECT_TRUE(t2st::defined(big * tr));
  EXPECT_TRUE(tt::defined(big * A));
  EXPECT_EQ(ge(big * x, big * x), get_scalar_one());
  EXPECT_EQ(sign(exp(big * x)), get_scalar_one());

  // The kept forms have the values of the comparison at each point.
  auto const ix = make_scalar_constant(inf) * x;
  auto const nx = make_scalar_constant(nan) * x;
  scalar_evaluator<double> ev;
  for (double const v : definedness_grid) {
    ev.set(x, v);
    double const ge_inf = ev.apply(ge(ix, ix));
    double const sign_inf = ev.apply(sign(exp(ix)));
    if (v == 0.0) {
      EXPECT_TRUE(std::isnan(ge_inf));
      EXPECT_TRUE(std::isnan(sign_inf));
    } else {
      EXPECT_EQ(ge_inf, 1.0) << "at " << v;
      EXPECT_EQ(sign_inf, v < 0.0 ? 0.0 : 1.0) << "at " << v;
    }
    EXPECT_TRUE(std::isnan(ev.apply(ge(nx, nx)))) << "at " << v;
    EXPECT_TRUE(std::isnan(ev.apply(sign(exp(nx))))) << "at " << v;
  }

  // inf*tr(A), tr(inf*A) and inf*A have no value at A = 0.
  auto const data = std::make_shared<tensor_data<double, 3, 2>>();
  auto const K = make_scalar_constant(inf);
  for (double const v : definedness_grid) {
    for (std::size_t i = 0; i < 9; ++i)
      data->raw_data()[i] = i % 4 == 0 ? v : 0.0;
    tensor_to_scalar_evaluator<double> t2s_ev;
    t2s_ev.set(A, data);
    tensor_evaluator<double> tensor_ev;
    tensor_ev.set(A, data);
    double const scaled = t2s_ev.apply(K * tr);
    double const traced = t2s_ev.apply(trace(K * A));
    double const entry = tensor_ev.apply(K * A)->raw_data()[0];
    if (v == 0.0) {
      EXPECT_TRUE(std::isnan(scaled));
      EXPECT_TRUE(std::isnan(traced));
      EXPECT_TRUE(std::isnan(entry));
    } else {
      EXPECT_EQ(scaled, v * inf) << "at " << v;
      EXPECT_EQ(traced, v * inf) << "at " << v;
      EXPECT_EQ(entry, v * inf) << "at " << v;
    }
  }
}

// The answer is kept on the node, dropped by an edit and not copied.
TEST(Definedness, NodesKeepTheirAnswerUntilAnEdit) {
  using st = domain_traits<scalar_expression>;
  auto [x, y] = make_scalar_variable("x", "y");
  auto sum = make_expression<scalar_add>();
  sum.get<scalar_add>().push_back(x);
  EXPECT_FALSE(sum.get().cached_definedness());
  EXPECT_TRUE(st::defined(sum));
  EXPECT_EQ(sum.get().cached_definedness(), std::optional<bool>{true});
  auto const copy =
      make_expression<scalar_add>(std::as_const(sum).get<scalar_add>());
  EXPECT_EQ(copy, sum);
  EXPECT_FALSE(copy.get().cached_definedness());

  sum.get<scalar_add>().push_back(sqrt(y));
  EXPECT_FALSE(sum.get().cached_definedness());
  EXPECT_FALSE(st::defined(sum));
  EXPECT_EQ(sum.get().cached_definedness(), std::optional<bool>{false});
}

// Threads that share operands, each with its own copy of the root, fill the
// cache at once and all read one answer.
TEST(Definedness, ConcurrentQueriesShareOneAnswer) {
  using st = domain_traits<scalar_expression>;
  using tt = domain_traits<tensor_expression>;
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const A = make_expression<tensor>("A", 3, 2);
  definedness_holder defined_sum = exp(x) + log(p) * sin(x) + pow(p, -1);
  definedness_holder partial_sum = exp(x) + sqrt(x) * sin(x);
  for (int i = 0; i < 6; ++i) {
    defined_sum = exp(defined_sum) * p + sin(defined_sum);
    partial_sum = exp(partial_sum) * p + sin(partial_sum);
  }
  auto const tensor_sum = A + trace(A) * pow(A, 2) + x * A;
  // Hashes are cached lazily and not for threads: fill them first.
  [[maybe_unused]] auto const hashes = defined_sum.get().hash_value() +
                                       partial_sum.get().hash_value() +
                                       tensor_sum.get().hash_value();
  std::atomic<unsigned> failures{0};
  std::vector<std::thread> readers;
  for (int i = 0; i < 4; ++i)
    readers.emplace_back([&] {
      auto const own = make_expression<scalar_add>(
          std::as_const(defined_sum).get<scalar_add>());
      for (int j = 0; j < 200; ++j)
        if (!st::defined(own) || !st::defined(defined_sum) ||
            st::defined(partial_sum) || !tt::defined(tensor_sum))
          failures.fetch_add(1, std::memory_order_relaxed);
      if (own != defined_sum)
        failures.fetch_add(1, std::memory_order_relaxed);
    });
  for (auto &reader : readers)
    reader.join();
  EXPECT_EQ(failures.load(), 0u);
}

} // namespace numsim::cas

#endif // DEFINEDNESSTEST_H
