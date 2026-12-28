#ifndef DEFINEDNESSTEST_H
#define DEFINEDNESSTEST_H

#include "numsim_cas/core/holds_nonfinite.h"
#include "numsim_cas/core/simplifier/rule_facts.h"
#include "numsim_cas/core/simplifier/simplifier_product.h"
#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/visitors/tensor_evaluator.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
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
  auto [x, y] = make_scalar_variable("x", "y");
  // The value of a scalar expression over x.
  auto const at = [x](definedness_holder const &e) {
    return [x, e](double v) {
      scalar_evaluator<double> ev;
      ev.set(x, v);
      return ev.apply(e);
    };
  };
  // The same with y = 1.
  auto const at_y = [x, y](definedness_holder const &e) {
    return [x, y, e](double v) {
      scalar_evaluator<double> ev;
      ev.set(x, v);
      ev.set(y, 1.0);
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
           // x^y * x^-y at y = 1.
           number_rule<detail::merge_signed_power<st>>(
               "x^y*x^-y", [](double v) { return v * reciprocal(v); }, one,
               at_y(pow(x, y) * pow(x, -y))),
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
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});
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
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});
  t2s_definedness_holder const tr = trace(X);
  t2s_definedness_holder const d = det(C);
  EXPECT_EQ(to_string(tr / tr), "tr(X)/tr(X)");
  EXPECT_EQ(to_string(pow(tr, 2) * pow(tr, -1)), "pow(tr(X),2)/tr(X)");
  EXPECT_EQ(to_string(d / d), "1");
  EXPECT_EQ(pow(d, 2) * pow(d, -1), d);
  EXPECT_EQ(to_string(pow(pow(tr, -1), -1)), "pow(pow(tr(X),-1),-1)");
  EXPECT_EQ(pow(pow(d, -1), -1), d);
}

// The forms that every order and bracketing of three factors gives.
template <typename Holder> std::size_t forms_of_three(std::array<Holder, 3> f) {
  std::vector<Holder> forms;
  std::array<std::size_t, 3> idx{0, 1, 2};
  do {
    auto const &a = f[idx[0]], &b = f[idx[1]], &c = f[idx[2]];
    for (auto const &e : {Holder{(a * b) * c}, Holder{a * (b * c)}})
      if (std::ranges::find(forms, e) == forms.end())
        forms.push_back(e);
  } while (std::ranges::next_permutation(idx).found);
  return forms.size();
}

// A symbolic exponent that may be negative merges with other powers of its
// base only where the base is nonzero: x^y * x^-y is undefined at x = 0 for
// y != 0, where 1 is not.
TEST(Definedness, SymbolicExponentsMergeOverANonzeroBase) {
  auto [x, y, z, w, nz, p, q, r, s] =
      make_scalar_variable("x", "y", "z", "w", "nz", "p", "q", "r", "s");
  s.assumption(nonnegative{});
  nz.assumption(nonzero{});
  p.assumption(positive{});
  q.assumption(nonnegative{});
  r.assumption(nonnegative{});
  auto const two = make_scalar_constant(2);
  auto const half = make_scalar_constant(scalar_number{1, 2});
  EXPECT_EQ(to_string(pow(x, y) * pow(x, z)), "pow(x,y)*pow(x,z)");
  EXPECT_EQ(to_string(pow(x, y) * pow(x, -y)), "pow(x,y)*pow(x,-y)");
  EXPECT_EQ(to_string(pow(x, y) * pow(x, two)), "pow(x,y)*pow(x,2)");
  EXPECT_EQ(to_string(x * pow(x, y)), "x*pow(x,y)");
  auto const zero = make_scalar_constant(0);
  EXPECT_EQ(to_string(pow(zero, y) * pow(zero, -y)), "pow(0,y)*pow(0,-y)");
  // Over a nonzero base of unknown sign one exponent joins an integer one;
  // two that are not known integers stay apart.
  EXPECT_EQ(to_string(pow(nz, y) * pow(nz, z)), "pow(nz,y)*pow(nz,z)");
  EXPECT_EQ(to_string(pow(nz, y) * pow(nz, -y)), "pow(nz,y)*pow(nz,-y)");
  EXPECT_EQ(pow(nz, y) * pow(nz, two), pow(nz, y + two));
  EXPECT_EQ(pow(p, y) * pow(p, -y), get_scalar_one());
  EXPECT_EQ(pow(p, y) * pow(p, z), pow(p, y + z));
  EXPECT_EQ(pow(two, y) * pow(two, -y), get_scalar_one());
  // Nonnegative exponents merge, and so do exponents of one sign.
  EXPECT_EQ(pow(s, q) * pow(s, r), pow(s, q + r));
  EXPECT_EQ(pow(x, q) * pow(x, two), pow(x, q + two));
  EXPECT_EQ(pow(s, y) * pow(s, y), pow(s, 2 * y));
  EXPECT_EQ(pow(s, 2 * y) * pow(s, y), pow(s, 3 * y));
  EXPECT_EQ(pow(s, -y) * pow(s, -y), pow(s, -(2 * y)));
  // Over a base of unknown sign the same powers stay as they are.
  EXPECT_EQ(to_string(pow(x, q) * pow(x, r)), "pow(x,q)*pow(x,r)");
  EXPECT_EQ(pow(x, y) * pow(x, y), pow(pow(x, y), 2));
  EXPECT_EQ(to_string(pow(x, 2 * y) * pow(x, y)), "pow(x,y)*pow(x,2*y)");
  EXPECT_EQ(pow(x, -y) * pow(x, -y), pow(pow(x, -y), 2));
  EXPECT_EQ(to_string(pow(x, y) * pow(x, q)), "pow(x,q)*pow(x,y)");
  // A numeric exponent < 0 keeps the pole, so the rest merges.
  EXPECT_EQ(pow(s, y) * pow(s, z) * pow(s, -1), pow(s, y + z) / s);

  // Every order and bracketing of three factors gives one form.
  for (auto const &base : {x, nz}) {
    std::vector<definedness_holder> const pool{
        pow(base, y),     pow(base, z),   pow(base, w),        pow(base, -y),
        pow(base, 2 * y), pow(base, two), pow(base, y + half), pow(base, q)};
    for (std::size_t a = 0; a < pool.size(); ++a)
      for (std::size_t b = a + 1; b < pool.size(); ++b)
        for (std::size_t c = b + 1; c < pool.size(); ++c) {
          // Over a nonzero base y+1/2 and -y sum to a number, which joins
          // the other numbers in one order only.
          auto const holds = [&](std::size_t i) {
            return a == i || b == i || c == i;
          };
          if (base == nz && holds(3) && holds(6))
            continue;
          EXPECT_EQ(
              forms_of_three<definedness_holder>({pool[a], pool[b], pool[c]}),
              1u)
              << to_string(pool[a] * pool[b] * pool[c]);
        }
  }

  // At x = 0 a kept product is undefined where its factors are; elsewhere
  // it has their value.
  std::vector<std::vector<definedness_holder>> const products{
      {pow(x, y), pow(x, -y)},
      {pow(x, y), pow(x, z)},
      {pow(x, y), pow(x, two)},
      {x, pow(x, y)},
      {pow(x, y), pow(x, q)}};
  for (auto const &factors : products) {
    auto const built = factors[0] * factors[1];
    for (double const v : definedness_grid)
      for (double const yv : {-1.0, -0.5, 0.5, 2.0}) {
        scalar_evaluator<double> ev;
        ev.set(x, v);
        ev.set(y, yv);
        ev.set(z, -yv / 2);
        ev.set(q, 1.5);
        double const reference = ev.apply(factors[0]) * ev.apply(factors[1]);
        double const got = ev.apply(built);
        if (std::isfinite(reference)) {
          EXPECT_NEAR(got, reference, 1e-12)
              << to_string(built) << " at " << v << ", y = " << yv;
        } else if (v == 0.0) {
          EXPECT_FALSE(std::isfinite(got))
              << to_string(built) << " at y = " << yv;
        }
      }
  }
}

// A merged sum is stored expanded (y-1 twice is -2+2*y) and still meets the
// exponents of its sign class: -2+2*y is 2*(-1+y), negative where -1+y is.
TEST(Definedness, MergedSymbolicSumsKeepTheirSignClass) {
  auto [x, y, a, b] = make_scalar_variable("x", "y", "a", "b");
  x.assumption(nonnegative{});
  auto const one = make_scalar_constant(1);
  auto const two = make_scalar_constant(2);
  definedness_holder const u = pow(x, y - one);
  definedness_holder const v = pow(x, a + b);
  definedness_holder const w = pow(x, one + y);
  definedness_holder const w2 = pow(x, two + two * y);
  for (auto const &f : std::vector<std::array<definedness_holder, 3>>{
           {u, u, u}, {v, v, v}, {w, w2, w}, {w2, w, w2}}) {
    EXPECT_EQ(forms_of_three<definedness_holder>(f), 1u)
        << to_string(f[0] * f[1] * f[2]);
    EXPECT_TRUE(is_same<scalar_pow>(f[0] * f[1] * f[2]))
        << to_string(f[0] * f[1] * f[2]);
  }
  EXPECT_EQ(u * u * u, u * (u * u));
  EXPECT_EQ(u * u * u * u, (u * u) * (u * u));
  EXPECT_TRUE(is_same<scalar_pow>(u * u * u * u));
  EXPECT_TRUE(is_same<scalar_pow>(w * w2));
  EXPECT_EQ(w * w2, w2 * w);
  // Opposite signs stay apart.
  EXPECT_FALSE(is_same<scalar_pow>(u * pow(x, one - y)));
}

// Tensor-to-scalar products follow the same rule.
TEST(Definedness, TensorToScalarSymbolicExponentsMergeOverANonzeroBase) {
  auto [y, z] = make_scalar_variable("y", "z");
  auto const X = make_expression<tensor>("X", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});
  t2s_definedness_holder const tr = trace(X);
  t2s_definedness_holder const d = det(C);
  t2s_definedness_holder const ty = trace(make_expression<tensor>("Y", 3, 2));
  EXPECT_EQ(to_string(pow(tr, y) * pow(tr, z)), "pow(tr(X),y)*pow(tr(X),z)");
  EXPECT_EQ(to_string(pow(tr, y) * pow(tr, -y)), "pow(tr(X),y)*pow(tr(X),-y)");
  EXPECT_EQ(to_string(pow(tr, ty) * pow(tr, -ty)),
            "pow(tr(X),tr(Y))*pow(tr(X),-tr(Y))");
  EXPECT_EQ(to_string(pow(d, y) * pow(d, -y)), "1");
  EXPECT_EQ(pow(d, y) * pow(d, z), pow(d, y + z));
  EXPECT_EQ(forms_of_three<t2s_definedness_holder>(
                {pow(tr, y), pow(tr, z), pow(tr, -y)}),
            1u);
}

// A merge that drops its base needs the base defined. exp(log(x)) is positive
// wherever it has a value, but it has none at x <= 0, where x/x-style merges
// would give 1.
TEST(Definedness, DroppingMergesNeedADefinedBase) {
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const e = exp(log(x));
  EXPECT_NE(e / e, get_scalar_one());
  EXPECT_EQ(to_string(e / e), "exp(0*log(x))");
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
  // Exponentials always merge: the sum keeps a cancelled term that may have
  // no value.
  auto [y] = make_scalar_variable("y");
  auto const r = sqrt(x);
  EXPECT_EQ(exp(r) * exp(y), exp(y + r));
  EXPECT_EQ(exp(r + y) * exp(-y), exp(r));
  EXPECT_EQ(exp(r) * exp(log(x)), exp(r + log(x)));
  EXPECT_EQ(to_string(exp(r) * exp(-r)), "exp(0*sqrt(x))");
  EXPECT_EQ(to_string(exp(r + y) * exp(-r)), "exp(y+0*sqrt(x))");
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
}

// f(g)/f(g) cancels for a tensor-to-scalar g where f(g) is nonzero by the
// range of f and defined; exponentials merge as scalar ones do.
TEST(Definedness, TensorToScalarRangesCancelOverADefinedArgument) {
  auto const X = make_expression<tensor>("X", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});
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
  auto C = make_expression<tensor>("C", 3, 2);
  auto R = make_expression<tensor>("R", 3, 2);
  C.assumption(positive_definite{});
  R.assumption(orthogonal{});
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
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});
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
  auto S = make_expression<tensor>("S", 3, 2);
  S.assumption(Symmetric{});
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

// skew(inv(X)) folds to 0 for a symmetric, defined X, invertible or not; a
// non-symmetric or undefined X keeps the form. The other annihilating folds
// still need a defined operand.
TEST(Definedness, SkewOfTheInverseOfASymmetricTensorIsZero) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  auto D = make_expression<tensor>("D", 3, 2);
  auto V = make_expression<tensor>("V", 3, 2);
  C.assumption(Symmetric{});
  D.assumption(DeviatoricTag{});
  V.assumption(VolumetricTag{});
  using tt = domain_traits<tensor_expression>;
  ASSERT_FALSE(tt::invertible(C));
  ASSERT_FALSE(tt::defined(inv(C)));

  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(C))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(D))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(C + D))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(exp(C)))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(-inv(C))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(2 * inv(C))));

  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(A))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C + A))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C) + inv(A))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C) * A)));

  // X symmetric but not known defined: log(C), sqrt(C) of a C not known
  // positive definite, or inv(C) of a C not known invertible.
  ASSERT_TRUE(is_symmetric(log(C)));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(log(C)))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(sqrt(C)))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(-inv(log(C)))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(2 * inv(log(C)))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(log(C) + D))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(inv(C)))));

  // An X holding a kept inf, such as 1e300*1e300, keeps the form.
  auto const big = make_scalar_constant(1e300) * make_scalar_constant(1e300);
  ASSERT_TRUE(detail::holds_nonfinite(inv(C + big * D)));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C + big * D))));

  // Only skew of an inverse: the rule asks nothing of the other folds.
  EXPECT_FALSE(is_same<tensor_zero>(skew(log(C))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(C) + log(C))));
  EXPECT_FALSE(is_same<tensor_zero>(dev(inv(V))));
}

// A diagonal tensor with the given entries.
inline std::shared_ptr<tensor_data<double, 3, 2>>
diagonal_data(double a, double b, double c) {
  auto data = std::make_shared<tensor_data<double, 3, 2>>();
  for (std::size_t i = 0; i < 9; ++i)
    data->raw_data()[i] = 0.0;
  data->raw_data()[0] = a;
  data->raw_data()[4] = b;
  data->raw_data()[8] = c;
  return data;
}

// The kept forms have no value where log(S), sqrt(S) have none: at
// S = diag(-1, 2, 3) the diagonal is NaN (vol keeps a zero off-diagonal).
TEST(Definedness, KeptAnnihilatingFoldsHaveNoValueOutsideTheDomain) {
  auto S = make_expression<tensor>("S", 3, 2);
  S.assumption(Symmetric{});
  tensor_evaluator<double> ev;
  ev.set(S, diagonal_data(-1.0, 2.0, 3.0));
  for (auto e : std::vector{skew(sqrt(S)), vol(dev(log(S))), skew(inv(log(S))),
                            skew(log(S))}) {
    ASSERT_FALSE(is_same<tensor_zero>(e)) << to_string(e);
    auto const value = ev.apply(e);
    for (std::size_t i : {0, 4, 8})
      EXPECT_TRUE(std::isnan(value->raw_data()[i]))
          << to_string(e) << " entry " << i;
  }
  auto const d = det(skew(log(S)));
  ASSERT_FALSE(is_same<tensor_to_scalar_zero>(d));
  tensor_to_scalar_evaluator<double> tev;
  tev.set(S, diagonal_data(-1.0, 2.0, 3.0));
  EXPECT_TRUE(std::isnan(tev.apply(d)));
}

// log(C) and sqrt(C) of a positive definite C are defined, so the folds that
// drop them apply again (the Hencky strain log(C) is symmetric).
TEST(Definedness, LogAndSqrtOfAPositiveDefiniteTensorAreDefined) {
  using tt = domain_traits<tensor_expression>;
  auto C = make_expression<tensor>("C", 3, 2);
  auto S = make_expression<tensor>("S", 3, 2);
  C.assumption(positive_definite{});
  S.assumption(Symmetric{});
  EXPECT_TRUE(tt::defined(log(C)));
  EXPECT_TRUE(tt::defined(sqrt(C)));
  EXPECT_TRUE(tt::defined(exp(S)));
  EXPECT_FALSE(tt::defined(log(S)));
  EXPECT_FALSE(tt::defined(sqrt(S)));
  EXPECT_FALSE(tt::defined(log(log(C))));

  EXPECT_TRUE(is_same<tensor_zero>(skew(log(C))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(sqrt(C))));
  EXPECT_TRUE(is_same<tensor_zero>(skew(inv(log(C)))));
  EXPECT_TRUE(is_same<tensor_zero>(vol(dev(log(C)))));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(det(skew(log(C)))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(log(S))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(inv(log(S)))));
}

// A piecewise node is defined where its condition and both branches are, in
// every domain.
TEST(Definedness, PiecewiseNodesFollowTheirOperands) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  using tt = domain_traits<tensor_expression>;
  auto const [x, y] = make_scalar_variable("x", "y");
  auto S = make_expression<tensor>("S", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  S.assumption(Symmetric{});
  C.assumption(Symmetric{});
  auto const tr = trace(S);

  EXPECT_TRUE(st::defined(if_then_else(gt(x, y), x, y)));
  EXPECT_FALSE(st::defined(if_then_else(gt(x, y), log(x), y)));
  EXPECT_FALSE(st::defined(if_then_else(log(x), x, y)));
  EXPECT_TRUE(t2st::defined(if_then_else(tr, tr, det(S))));
  EXPECT_FALSE(t2st::defined(if_then_else(tr, log(tr), det(S))));
  EXPECT_TRUE(tt::defined(if_then_else(x, S, C)));
  EXPECT_TRUE(tt::defined(if_then_else(tr, S, C)));
  EXPECT_FALSE(tt::defined(if_then_else(x, log(S), C)));
  EXPECT_FALSE(tt::defined(if_then_else(log(x), S, C)));

  EXPECT_TRUE(is_same<tensor_zero>(skew(if_then_else(x, S, C))));
  EXPECT_FALSE(is_same<tensor_zero>(skew(if_then_else(x, log(S), C))));
  // E_i(S) has no unique value where eigenvalues of S coincide: not followed.
  EXPECT_FALSE(tt::defined(make_expression<tensor_eigenprojection>(S, 0)));
}

// det(u⊗v) -> 0 drops u and v, so they must be defined.
TEST(Definedness, DetOfAnOuterProductNeedsDefinedFactors) {
  auto const [x] = make_scalar_variable("x");
  auto const u = make_expression<tensor>("u", 3, 1);
  auto const v = make_expression<tensor>("v", 3, 1);
  auto S = make_expression<tensor>("S", 3, 2);
  S.assumption(Symmetric{});
  using seq = sequence;
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(det(otimes(u, v))));
  EXPECT_FALSE(is_same<tensor_to_scalar_zero>(det(otimes(log(x) * u, v))));
  EXPECT_FALSE(is_same<tensor_to_scalar_zero>(
      det(otimes(inner_product(log(S), seq{2}, u, seq{1}), v))));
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
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});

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

// A fold that drops an operand asks one rule in every domain, and the rule
// needs the operand defined.
TEST(Definedness, ADropNeedsADefinedOperand) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  using tt = domain_traits<tensor_expression>;
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const A = make_expression<tensor>("A", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});
  t2s_definedness_holder const tr = trace(A);
  constexpr double inf = std::numeric_limits<double>::infinity();

  EXPECT_FALSE(detail::drop_operand_rule<st>::facts::none);
  auto const permits = []<typename Traits>(
                           typename Traits::expr_holder_t const &e) {
    return detail::rule_permits<detail::drop_operand_rule<Traits>, Traits>(e);
  };
  EXPECT_TRUE(permits.operator()<st>(x * exp(x)));
  EXPECT_TRUE(permits.operator()<st>(log(p)));
  EXPECT_TRUE(permits.operator()<st>(make_scalar_constant(2)));
  EXPECT_FALSE(permits.operator()<st>(log(x)));
  EXPECT_FALSE(permits.operator()<st>(pow(x, -1)));
  EXPECT_FALSE(permits.operator()<st>(make_scalar_constant(inf)));
  EXPECT_TRUE(permits.operator()<t2st>(tr));
  EXPECT_FALSE(permits.operator()<t2st>(sqrt(tr)));
  EXPECT_TRUE(permits.operator()<tt>(A));
  EXPECT_TRUE(permits.operator()<tt>(inv(C)));
  EXPECT_FALSE(permits.operator()<tt>(inv(A)));
}

// may_drop refuses an operand that holds an inf or NaN number or is not
// defined everywhere, in every domain.
TEST(Definedness, MayDropNeedsADefinedOperandInEveryDomain) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  using tt = domain_traits<tensor_expression>;
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const A = make_expression<tensor>("A", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});
  t2s_definedness_holder const tr = trace(A);
  constexpr double inf = std::numeric_limits<double>::infinity();
  auto const n = sqrt(make_scalar_constant(-2));
  auto const big = make_scalar_constant(1e300) * make_scalar_constant(1e300);

  for (auto const &e : {x, log(p), x * exp(x)})
    EXPECT_TRUE(detail::may_drop<st>(e)) << to_string(e);
  for (auto const &e : {log(x), pow(x, -1), tan(x), x + log(x), n, n * x, big,
                        make_scalar_constant(inf) * x})
    EXPECT_FALSE(detail::may_drop<st>(e)) << to_string(e);

  EXPECT_TRUE(detail::may_drop<t2st>(tr));
  EXPECT_FALSE(detail::may_drop<t2st>(sqrt(tr)));
  EXPECT_FALSE(detail::may_drop<t2st>(n * tr));

  EXPECT_TRUE(detail::may_drop<tt>(inv(C)));
  EXPECT_FALSE(detail::may_drop<tt>(inv(A)));
  EXPECT_FALSE(detail::may_drop<tt>(n * A));
}

// The zero of a dropping fold is the number, of its kind, when the operand
// may be dropped, and the product 0*e as the operators keep it when not.
TEST(Definedness, AKeptZeroKeepsTheOperandThatMayNotBeDropped) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const A = make_expression<tensor>("A", 3, 2);
  t2s_definedness_holder const tr = trace(A);
  auto const zero = st::zero();
  auto const zero_double = make_scalar_constant(0.0);
  auto const n = sqrt(make_scalar_constant(-2));

  EXPECT_TRUE(is_same<scalar_zero>(detail::kept_zero<st>(zero, x)));
  auto const dropped_double = detail::kept_zero<st>(zero_double, x);
  ASSERT_TRUE(st::try_numeric(dropped_double));
  EXPECT_FALSE(is_exact(*st::try_numeric(dropped_double)));
  EXPECT_EQ(*st::try_numeric(dropped_double), scalar_number{0});

  auto const kept = detail::kept_zero<st>(zero, n);
  EXPECT_TRUE(is_same<scalar_mul>(kept));
  EXPECT_EQ(kept, zero * n);
  EXPECT_EQ(kept, n * zero);
  EXPECT_EQ(to_string(kept), "0*sqrt(-2)");
  EXPECT_EQ(detail::kept_zero<st>(zero_double, n), zero_double * n);
  EXPECT_NE(detail::kept_zero<st>(zero_double, n), kept);

  EXPECT_TRUE(is_same<scalar_zero>(detail::kept_zero<st>(zero, log(p))));
  auto const kept_log = detail::kept_zero<st>(zero, log(x));
  EXPECT_TRUE(is_same<scalar_mul>(kept_log));
  EXPECT_EQ(to_string(kept_log), "0*log(x)");
  EXPECT_EQ(to_string(detail::kept_zero<st>(zero, pow(x, -1))), "0/x");

  auto const t2s_zero = t2st::zero();
  auto const tn = t2st::from_scalar(n) * tr;
  EXPECT_TRUE(
      is_same<tensor_to_scalar_zero>(detail::kept_zero<t2st>(t2s_zero, tr)));
  // tr(A) goes; the zero of a wrapped scalar is the wrapped scalar 0*n
  EXPECT_TRUE(is_same<tensor_to_scalar_scalar_wrapper>(
      detail::kept_zero<t2st>(t2s_zero, tn)));
  EXPECT_EQ(detail::kept_zero<t2st>(t2s_zero, tn), t2s_zero * tn);
}

// The one of a dropping fold is 1, and 1 + 0*e when e may not be dropped.
TEST(Definedness, AOneKeepsTheOperandThatMayNotBeDropped) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  auto const x = make_expression<scalar>("x");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const n = sqrt(make_scalar_constant(-2));

  EXPECT_TRUE(is_same<scalar_one>(detail::one_keeping<st>(x)));
  EXPECT_EQ(to_string(detail::one_keeping<st>(log(x))), "1+0*log(x)");
  auto const kept = detail::one_keeping<st>(n);
  EXPECT_EQ(kept, st::one() + st::zero() * n);
  EXPECT_EQ(to_string(kept), "1+0*sqrt(-2)");
  scalar_evaluator<double> ev;
  EXPECT_TRUE(std::isnan(ev.apply(kept)));

  EXPECT_TRUE(is_same<tensor_to_scalar_one>(
      detail::one_keeping<t2st>(t2s_definedness_holder{trace(A)})));
  // the one has the kind of the zero
  auto const double_zero = make_scalar_constant(0.0);
  EXPECT_EQ(detail::one_keeping<st>(x, double_zero), make_scalar_constant(1.0));
  EXPECT_EQ(detail::one_keeping<st>(log(x), double_zero),
            make_scalar_constant(1.0) + double_zero * log(x));
}

// pow(e,0) and pow(1,e) drop e: 1 for a defined e, else 1 plus the kept zero,
// with no value where e has none; one form for both spellings.
TEST(Definedness, PowersKeepTheOperandThatMayNotBeDropped) {
  using st = domain_traits<scalar_expression>;
  using t2st = domain_traits<tensor_to_scalar_expression>;
  auto const [x, y] = make_scalar_variable("x", "y");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const zero = make_scalar_constant(0);
  auto const one = make_scalar_constant(1);
  auto const double_zero = make_scalar_constant(0.0);

  EXPECT_TRUE(is_same<scalar_one>(pow(x, zero)));
  EXPECT_TRUE(is_same<scalar_one>(pow(one, x)));
  EXPECT_EQ(pow(x, double_zero), make_scalar_constant(1.0));
  EXPECT_EQ(to_string(pow(log(x), zero)), "1+0*log(x)");
  EXPECT_EQ(to_string(pow(one / x, zero)), "1+0/x");
  EXPECT_EQ(pow(log(x), zero), pow(one, log(x)));
  EXPECT_EQ(pow(log(x), zero) - one, zero * log(x));
  EXPECT_EQ(pow(log(x), double_zero),
            make_scalar_constant(1.0) + double_zero * log(x));
  EXPECT_EQ(pow(log(x), y - y), pow(log(x), zero));
  scalar_evaluator<double> ev;
  ev.set(x, -1.0);
  EXPECT_TRUE(std::isnan(ev.apply(pow(log(x), zero))));
  EXPECT_TRUE(std::isnan(ev.apply(pow(one, log(x)))));
  ev.set(x, 2.0);
  EXPECT_EQ(ev.apply(pow(log(x), zero)), 1.0);

  t2s_definedness_holder const t = trace(A);
  t2s_definedness_holder const t2s_zero = t2st::zero();
  t2s_definedness_holder const t2s_one = t2st::one();
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(pow(t, t2s_zero)));
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(pow(t2s_one, t)));
  EXPECT_EQ(to_string(pow(log(t), t2s_zero)), "1+0*log(tr(A))");
  EXPECT_EQ(pow(log(t), t2s_zero), pow(t2s_one, log(t)));
  EXPECT_EQ(pow(log(t), t2st::from_scalar(zero)), pow(log(t), t2s_zero));
  EXPECT_EQ(pow(log(t), t2st::from_scalar(double_zero)),
            t2st::from_scalar(make_scalar_constant(1.0)) +
                t2st::from_scalar(double_zero) * log(t));
  EXPECT_FALSE(st::defined(pow(log(x), zero)));
  EXPECT_FALSE(t2st::defined(pow(log(t), t2s_zero)));

  EXPECT_TRUE(is_same<identity_tensor>(pow(A, zero)));
  auto kept = pow(inv(A), zero);
  EXPECT_FALSE(is_same<identity_tensor>(kept)) << to_string(kept);
  EXPECT_EQ(kept, make_expression<identity_tensor>(3, 2) + zero * inv(A));
  EXPECT_FALSE(domain_traits<tensor_expression>::defined(kept));
  // no other rule drops the base first: a power of a power, the zero tensor
  auto const I = make_expression<identity_tensor>(3, 2);
  auto const m1 = make_scalar_constant(-1);
  auto const m2 = make_scalar_constant(-2);
  for (auto base : {pow(A, m1), pow(A, m2)}) {
    EXPECT_EQ(pow(base, zero), I + zero * base) << to_string(base);
    EXPECT_EQ(pow(base, y - y), I + zero * base) << to_string(base);
  }
  // a power of a symbolic exponent stays a node, which keeps it (#576)
  EXPECT_TRUE(is_same<tensor_pow>(pow(pow(A, y), zero)));
  EXPECT_TRUE(is_same<identity_tensor>(pow(A - A, zero)));
}

// A product or power of a sum takes its kept zeros out, so they are terms of
// the sum in every grouping: P*y is y+0*log(x) for P = pow(log(x),0).
TEST(Definedness, AKeptOneHasOneFormInProductsAndPowers) {
  auto const [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const zero = make_scalar_constant(0);
  auto const one = make_scalar_constant(1);
  auto const two = make_scalar_constant(2);
  auto const L = log(x);
  auto const P = pow(L, zero);
  auto const Z = zero * L;

  EXPECT_EQ(P * L, L);
  EXPECT_EQ(L * P, L);
  EXPECT_EQ(P * y, y + Z);
  EXPECT_EQ(to_string(P * y), "y+0*log(x)");
  EXPECT_EQ(P * y - y, Z);
  EXPECT_EQ(P * P, P);
  EXPECT_EQ(pow(P, two), P);
  EXPECT_EQ(pow(P, make_scalar_constant(-1)), P);
  EXPECT_EQ(y / P, y + Z);
  EXPECT_EQ(two * P, P + P);
  EXPECT_EQ((P * y) * z, P * (y * z));
  EXPECT_EQ((y + Z) * z, y * z + Z);
  EXPECT_EQ(pow(y + Z, two), pow(y, two) + Z);
  EXPECT_EQ((y + Z) * (y + Z), pow(y + Z, two));
  EXPECT_EQ(pow(one, L) * y, P * y);
  // beside a zero, the product is the kept zero
  auto const pole = zero * pow(x, make_scalar_constant(-2));
  EXPECT_EQ(pow(one, pow(y, x)) * pole,
            (pow(one, pow(y, x)) * zero) * pow(x, make_scalar_constant(-2)));

  using t2st = domain_traits<tensor_to_scalar_expression>;
  t2s_definedness_holder const t = trace(A);
  auto const Pt = pow(log(t), t2st::zero());
  auto const Zt = t2st::zero() * log(t);
  EXPECT_EQ(Pt * t, t + Zt);
  EXPECT_EQ(Pt * log(t), log(t));
  EXPECT_EQ(Pt * t - t, Zt);
  EXPECT_EQ(Pt * Pt, Pt);
  EXPECT_EQ(pow(Pt, t2st::make_constant(scalar_number{2})), Pt);
  EXPECT_EQ((Pt * t) * det(A), Pt * (t * det(A)));
  // a sum of only kept zeros has no value to a negative power: it stays one
  auto const m1 = make_scalar_constant(-1);
  EXPECT_TRUE(is_same<scalar_pow>(pow(zero / y + Z, m1)));
  EXPECT_TRUE(is_same<tensor_to_scalar_pow>(
      pow(t2st::from_scalar(zero / y) + Zt,
          t2st::make_constant(scalar_number{-1}))));
}

// A sum holding kept zeros times a tensor T is r*T plus the kept zeros in the
// shape of T, built by the one kept-zero builder, so every grouping gives one
// form: (0/y+tr(B))*(A/x) is ((0/y+tr(B))/x)*A.
TEST(Definedness, AKeptZeroOfASumTimesATensorHasOneForm) {
  using tensor_t = expression_holder<tensor_expression>;
  auto const [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const zero = make_scalar_constant(0);
  auto const xi = pow(x, make_scalar_constant(-1));
  auto const zy = zero / y;
  auto const t = trace(B);
  auto const s = zy + t;
  // a, b of a scalar or tensor-to-scalar kind and a tensor c in every order
  auto const three = [](auto const &a, auto const &b, tensor_t const &c) {
    return std::vector<tensor_t>{
        a * (b * c), (a * b) * c, (b * a) * c, b * (a * c), (a * c) * b,
        (c * a) * b, a * (c * b), c * (a * b), (c * b) * a, b * (c * a)};
  };
  // a with the tensors c, d, which keep their order
  auto const two = [](auto const &a, tensor_t const &c, tensor_t const &d) {
    return std::vector<tensor_t>{a * (c * d), (a * c) * d, c * (a * d),
                                 (c * a) * d, c * (d * a), (c * d) * a};
  };
  auto const one_form = [](std::vector<tensor_t> const &forms) {
    for (auto const &e : forms)
      EXPECT_EQ(e, forms.front())
          << to_string(e) << " against " << to_string(forms.front());
  };
  auto const pair = three(s, xi, A);
  one_form(pair);
  EXPECT_EQ(to_string(pair.front()), "zero_tensor(3,2)/y+tr(B)*A/x");
  one_form(three(s, xi, inv(A)));
  one_form(three(zy + z, xi, A));
  one_form(three(make_scalar_constant(0.0) / y + t, xi, A));
  one_form(three(s, det(A), A));
  one_form(three(s, s, A));
  one_form(three(s, zero, A));
  one_form(three(s, zero, inv(A)));
  // several kept zeros, and a sum that is only kept zeros
  auto const several = zy + zero * log(trace(A)) + t;
  one_form(three(several, xi, A));
  EXPECT_EQ(several * A, t * A + zero * (log(trace(A)) * A) + zy * A);
  auto const only_zeros = [&](auto const &only) {
    one_form(three(only, xi, A));
    one_form(three(only, log(z), A));
    one_form(two(only, A, B));
  };
  only_zeros(zy + zero * log(x));
  only_zeros(zy + zero * log(trace(A)));
  EXPECT_EQ(to_string((zy + zero * log(x)) * (xi * A)),
            "zero_tensor(3,2)/x+zero_tensor(3,2)/y+log(x)*zero_tensor(3,2)");
  // the products of tensors and the powers multiply the kept zeros out too
  one_form(two(s, A, B));
  one_form(two(s, A, inv(B)));
  one_form(two(xi, s * A, B));
  auto const sA = s * A;
  one_form({inner_product(sA, sequence{1, 2}, B, sequence{1, 2}),
            s * inner_product(A, sequence{1, 2}, B, sequence{1, 2})});
  one_form({otimes(sA, B), s * otimes(A, B), otimes(A, s * B)});
  one_form({pow(sA, 2), sA * sA, s * (s * (A * A)), (s * s) * pow(A, 2)});
  // a zero times the sum is one kept zero of the factors of all its terms
  EXPECT_EQ(zero * (s * (xi * A)), ((zero * s) * xi) * A);
  EXPECT_EQ(to_string(zero * (s * (xi * A))), "zero_tensor(3,2)/(x*y)");
  // the zero keeps only the operands that stay: B and A*B go, inv(A) stays
  auto const C = make_expression<tensor>("C", 3, 2);
  auto const S = B + zero * inv(A);
  auto const zAS = two(zero, A, S);
  one_form(zAS);
  EXPECT_EQ(zAS.front(), zero * inv(A));
  auto const zSC = two(zero, S, C);
  one_form(zSC);
  EXPECT_EQ(zSC.front(), zero * inv(A));
  auto const zxS = three(zero, xi, S);
  one_form(zxS);
  EXPECT_EQ(zxS.front(), (zero / x) * inv(A));
  // where two terms keep operands, the zero takes the factors of the rest and
  // the kept zeros stay: no kept zero holds a sum
  auto const zt = make_expression<tensor_zero>(3, 2);
  auto const S3 = zt / y + B + zero * inv(A) + zero * inv(C);
  EXPECT_EQ(zero * S3, zt / y + zero * inv(A) + zero * inv(C));
  one_form(three(zero, xi, S3));
  one_form(three(zero, det(C), S3));
  EXPECT_EQ(xi * (zero * S3), zt / x + zero * S3);
  auto const K = make_expression<tensor>("K", 3, 4);
  EXPECT_EQ(inner_product(K, sequence{1, 2}, S3, sequence{1, 2}),
            zt / y + inner_product(K, sequence{1, 2}, B, sequence{1, 2}) +
                zero * inv(A) + zero * inv(C));
  EXPECT_EQ(zero * inner_product(K, sequence{1, 2}, S3, sequence{1, 2}),
            zero * S3);
  auto const SS = otimes(S3, S3);
  EXPECT_EQ(to_string(SS).find("0*("), std::string::npos) << to_string(SS);
  EXPECT_EQ(to_string(zero * SS).find("0*("), std::string::npos)
      << to_string(zero * SS);
  EXPECT_EQ(zero * SS, SS - otimes(B, B));
  // the kept zero keeps y
  tensor_evaluator<double> ev;
  ev.set(A, diagonal_data(1.0, 2.0, 3.0));
  ev.set(B, diagonal_data(1.0, 1.0, 2.0));
  ev.set(C, diagonal_data(1.0, 2.0, 2.0));
  ev.set_scalar(x, 2.0);
  ev.set_scalar(y, 0.0);
  EXPECT_TRUE(std::isnan(ev.apply(pair.front())->raw_data()[0]));
  EXPECT_TRUE(std::isnan(ev.apply(zero * S3)->raw_data()[0]));
  ev.set_scalar(y, 1.0);
  EXPECT_EQ(ev.apply(pair.front())->raw_data()[0], 2.0);
  EXPECT_EQ(ev.apply(zero * S3)->raw_data()[0], 0.0);
  ev.set(A, diagonal_data(1.0, 0.0, 3.0));
  EXPECT_TRUE(std::isnan(ev.apply(zAS.front())->raw_data()[0]));
  EXPECT_TRUE(std::isnan(ev.apply(zero * S3)->raw_data()[0]));
}

// A substitution rebuilds products, powers and transposes through their
// builders, so it gives the form of direct construction; a kept zero is its
// own transpose.
TEST(Definedness, ASubstitutionGivesTheDirectFormOfAKeptZero) {
  auto const y = make_expression<scalar>("y");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const C = make_expression<tensor>("C", 3, 2);
  auto const D = make_expression<tensor>("D", 3, 2);
  auto const zero = make_scalar_constant(0);
  auto const zt = make_expression<tensor_zero>(3, 2);
  auto const SD = B + zero * inv(D);
  auto const SC = B + zero * inv(C);
  auto const SZ = zt / y + B;
  EXPECT_EQ(substitute(otimes(A, C), A, SD), otimes(SD, C));
  EXPECT_EQ(substitute(inner_product(A, sequence{1}, C, sequence{1}), A, SD),
            inner_product(SD, sequence{1}, C, sequence{1}));
  EXPECT_EQ(
      substitute(inner_product(A, sequence{1, 2}, C, sequence{1, 2}), A, SC),
      inner_product(SC, sequence{1, 2}, C, sequence{1, 2}));
  EXPECT_EQ(substitute(trace(C) * A, C, SC), trace(SC) * A);
  EXPECT_EQ(substitute(pow(A, 2), A, SZ), pow(SZ, 2));
  EXPECT_EQ(substitute(pow(A, 2), A, zt), zt);
  EXPECT_EQ(trans(SD) * C, inner_product(SD, sequence{1}, C, sequence{1}));
  EXPECT_EQ(trans(zero * inv(D)), zero * inv(D));
  EXPECT_EQ(trans(SD), trans(B) + zero * inv(D));
}

// if_then_else(c,a,a) is a only for a condition that may be dropped: where c
// has no value, neither has the node.
TEST(Definedness, PiecewiseWithEqualBranchesKeepsItsCondition) {
  auto const [x, y] = make_scalar_variable("x", "y");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);

  EXPECT_EQ(if_then_else(gt(x, y), y, y), y);
  EXPECT_TRUE(is_same<scalar_if_then_else>(if_then_else(log(x), y, y)));
  EXPECT_EQ(if_then_else(t, t, t), t);
  EXPECT_TRUE(
      is_same<tensor_to_scalar_if_then_else>(if_then_else(log(t), t, t)));
  EXPECT_EQ(if_then_else(x, A, A), A);
  EXPECT_TRUE(is_same<tensor_if_then_else_scalar>(if_then_else(log(x), A, A)));
  EXPECT_EQ(if_then_else(t, A, A), A);
  EXPECT_TRUE(is_same<tensor_if_then_else_t2s>(if_then_else(log(t), A, A)));
}

// A product whose number is zero keeps the factors that are not defined
// everywhere, each as what carries its domain, and no sign; every spelling
// gives one form, which has no value where a kept factor has none.
TEST(Definedness, AZeroProductKeepsTheFactorsThatMayNotBeDropped) {
  auto [x, y, p, g] = make_scalar_variable("x", "y", "p", "g");
  p.assumption(positive{});
  g.assumption(nonzero{});
  auto const zero = make_scalar_constant(0);
  auto const e = log(x);
  auto const third = make_scalar_constant(rational_t{1, 3});
  // each form, and a point where it has no value
  struct row {
    definedness_holder built;
    std::string print;
    double undefined_at;
  };
  double const nan = std::nan("");
  std::vector<row> const kept{
      {zero * e, "0*log(x)", -1},
      {e * zero, "0*log(x)", -1},
      {zero * (e * y), "0*log(x)", -1},
      {(zero * y) * e, "0*log(x)", -1},
      {(zero * x) * e, "0*log(x)", -1},
      {-(zero * e), "0*log(x)", -1},
      {make_scalar_constant(2) * (zero * e), "0*log(x)", -1},
      {(-e) * zero, "0*log(x)", -1},
      {make_scalar_constant(0.0) * e, "0.0*log(x)", -1},
      {zero * pow(e, 2), "0*pow(log(x),2)", -1},
      {zero * tan(x), "0*tan(x)", nan},
      {zero / e, "0/log(x)", 1},
      {zero / x, "0/x", 0},
      {zero / zero, "0/0", nan},
      {zero * pow(x, make_scalar_constant(rational_t{4, 3})), "0*pow(x,1/3)",
       -1},
      {(zero * x) * pow(x, third), "0*pow(x,1/3)", -1},
      {zero * (x * pow(x, third)), "0*pow(x,1/3)", -1},
      {zero * sqrt(x) * sqrt(x), "0*sqrt(x)", -1},
      {zero * pow(x, 3) / x, "0/x", 0},
      {zero * pow(x, -2), "0/x", 0},
      {(zero * x) * pow(x, -2), "0/x", 0},
      {(zero * pow(x, -2)) * x, "0/x", 0},
  };
  scalar_evaluator<double> ev;
  ev.set(y, 3.0);
  for (auto const &[built, print, undefined_at] : kept) {
    EXPECT_EQ(to_string(built), print);
    EXPECT_FALSE(is_same<scalar_zero>(built)) << print;
    if (!std::isnan(undefined_at)) {
      ev.set(x, undefined_at);
      EXPECT_FALSE(std::isfinite(ev.apply(built))) << print;
      ev.set(x, 2.0);
      EXPECT_EQ(ev.apply(built), 0.0) << print;
    }
  }
  EXPECT_EQ(zero * e, e * zero);
  EXPECT_EQ(zero / x, zero * pow(x, -1));
  EXPECT_NE(zero * e, zero);
  EXPECT_FALSE(is_nonzero(zero * e));
  EXPECT_FALSE(is_positive(zero * e));
  EXPECT_FALSE(is_negative(zero * e));
  // defined operands still drop
  for (auto const &e2 :
       {zero * x, zero * log(p), zero / g, zero / p, zero * exp(x) * sin(y),
        zero / make_scalar_constant(2)})
    EXPECT_TRUE(is_same<scalar_zero>(e2)) << to_string(e2);
}

// A sum keeps a cancelled term that may have no value as the kept zero of
// the product, and drops it where the term is defined.
TEST(Definedness, ACancelledTermKeepsItsDomain) {
  auto [x, y, z, p] = make_scalar_variable("x", "y", "z", "p");
  p.assumption(positive{});
  auto const e = log(x);
  EXPECT_EQ(to_string(e - e), "0*log(x)");
  EXPECT_EQ(e - e, make_scalar_constant(0) * e);
  EXPECT_EQ(to_string((e + y) - e), "y+0*log(x)");
  EXPECT_EQ(to_string(1 / x - 1 / x), "0/x");
  EXPECT_EQ(to_string(x * e - e * x), "0*log(x)");
  EXPECT_TRUE(is_same<scalar_zero>(log(p) - log(p)));
  EXPECT_TRUE(is_same<scalar_zero>(x * y - y * x));
  // a sum factor beside a zero keeps the carriers of its terms
  EXPECT_EQ(to_string(make_scalar_constant(0) * (x + y * log(z))), "0*log(z)");
  EXPECT_EQ(make_scalar_constant(0) * (x + y * log(z)),
            make_scalar_constant(0) * (y + x * log(z)));
  // a sum factor holding inf or NaN stays whole
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  for (auto const &e : {make_scalar_constant(0) * (log(z) + inf),
                        make_scalar_constant(0) * (x + inf * log(z)),
                        make_scalar_constant(0) * x * (log(z) + inf)}) {
    EXPECT_NE(e, make_scalar_constant(0) * log(z)) << to_string(e);
    scalar_evaluator<double> ev_inf;
    ev_inf.set(x, 1.0);
    ev_inf.set(z, 1.0);
    EXPECT_TRUE(std::isnan(ev_inf.apply(e))) << to_string(e);
  }
  // sin(e)^2 + cos(e)^2 keeps e beside the zero
  auto const two = make_scalar_constant(2);
  EXPECT_EQ(to_string(pow(sin(e), two) + pow(cos(e), two)), "1+0*log(x)");
  EXPECT_TRUE(is_same<scalar_one>(pow(sin(x), two) + pow(cos(x), two)));
  scalar_evaluator<double> ev;
  ev.set(x, -1.0);
  EXPECT_TRUE(std::isnan(ev.apply(e - e)));
  EXPECT_TRUE(std::isnan(ev.apply(pow(sin(e), two) + pow(cos(e), two))));
  ev.set(x, 2.0);
  EXPECT_EQ(ev.apply(e - e), 0.0);
}

// A kept zero is zero where it has a value: nonnegative and nonpositive,
// never positive, negative or nonzero, and defined only where its factors
// are.
TEST(Definedness, AKeptZeroHasTheFactsOfZero) {
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  for (auto const &z :
       {log(x) - log(x), make_scalar_constant(0) * log(x),
        make_scalar_constant(0) * exp(log(x)), make_scalar_constant(0) / x}) {
    EXPECT_TRUE(detail::is_kept_zero<domain_traits<scalar_expression>>(z))
        << to_string(z);
    EXPECT_TRUE(is_nonnegative(z)) << to_string(z);
    EXPECT_TRUE(is_nonpositive(z)) << to_string(z);
    EXPECT_FALSE(is_positive(z)) << to_string(z);
    EXPECT_FALSE(is_negative(z)) << to_string(z);
    EXPECT_FALSE(is_nonzero(z)) << to_string(z);
    EXPECT_FALSE(defined_everywhere(z)) << to_string(z);
  }
  // an edit that makes the factors defined folds it: x -> p
  EXPECT_TRUE(
      is_same<scalar_zero>(substitute(make_scalar_constant(0) * log(x), x, p)));
}

// A zero beside constants is decided by their value: it drops a constant
// that has one, in every domain, and keeps one without a value.
TEST(Definedness, AZeroDropsAConstantThatHasAValue) {
  using st = domain_traits<scalar_expression>;
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const zero = c(0);
  for (auto const &e : {zero * log(c(2)), zero * tan(c(3)), c(0.0) / cos(c(1)),
                        zero * asin(c(rational_t{1, 2})),
                        zero * atanh(c(rational_t{1, 2})) * log(c(3))}) {
    auto const v = st::try_numeric(e);
    ASSERT_TRUE(v) << to_string(e);
    EXPECT_EQ(*v, scalar_number{0}) << to_string(e);
  }
  // no value, or at the edge of a domain where the double may be rounded
  EXPECT_EQ(to_string(zero * asin(c(2))), "0*asin(2)");
  EXPECT_EQ(to_string(zero * log(c(-1))), "0*log(-1)");
  EXPECT_EQ(to_string(zero * acosh(c(rational_t{1, 2}))), "0*acosh(1/2)");
  EXPECT_EQ(to_string(zero * atanh(c(1))), "0*atanh(1)");
  // a function of a computed constant, or a sum of function values, has no
  // known value: its double may sit on a pole or hide a zero
  auto const one = c(1);
  for (auto const &e :
       {zero * tan(acos(zero)), zero * tan(c(2) * atan(one)),
        zero / cos(c(2) * atan(one)), zero / sin(c(4) * atan(one)),
        zero / (log(c(6)) - log(c(2)) - log(c(3))),
        zero / (log(c(4)) - c(2) * log(c(2)))}) {
    EXPECT_FALSE(st::try_numeric(e)) << to_string(e);
    EXPECT_TRUE(detail::is_kept_zero<st>(e)) << to_string(e);
  }

  auto const A = make_expression<tensor>("A", 3, 2);
  using t2st = domain_traits<tensor_to_scalar_expression>;
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(t2st::from_scalar(log(c(2))) *
                                             t2st::zero()));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(
      t2s_definedness_holder{trace(A)} * t2st::from_scalar(log(c(2))) -
      t2st::from_scalar(log(c(2))) * trace(A)));
  EXPECT_TRUE(
      is_same<tensor_zero>(log(c(2)) * make_expression<tensor_zero>(3, 2)));
}

// The tensor-to-scalar product keeps the same factors; a zero tensor keeps a
// scalar or tensor-to-scalar factor that may not be dropped, and 0*T keeps a
// tensor that may not be dropped.
TEST(Definedness, ZeroTensorsAndTensorToScalarZerosKeepTheirOperands) {
  using t2st = domain_traits<tensor_to_scalar_expression>;
  auto const x = make_expression<scalar>("x");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const zero = make_scalar_constant(0);
  auto const t = trace(A);
  auto const t2s_zero = t2st::zero();
  EXPECT_EQ(to_string(t2s_zero * log(t)), "0*log(tr(A))");
  EXPECT_EQ(to_string(t2s_zero / t), "0/tr(A)");
  EXPECT_EQ(to_string(t2s_zero * (log(t) * det(A))), "0*log(tr(A))");
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(t2s_zero * t));
  // the two zero rules of the tensor-to-scalar product are one
  EXPECT_EQ(t2st::try_numeric(make_scalar_constant(0.0) * pow(t, 3)),
            scalar_number{0.0});
  EXPECT_EQ(t2st::try_numeric(pow(make_scalar_constant(1e-160) * t, 3)),
            scalar_number{0.0});

  auto const zero_tensor = B - B;
  ASSERT_TRUE(is_same<tensor_zero>(zero_tensor));
  for (auto kept : {zero * inv(A), log(x) * zero_tensor, zero_tensor * log(t),
                    inv(A) * t2s_zero, zero_tensor / x, zero_tensor / t})
    EXPECT_FALSE(is_same<tensor_zero>(kept)) << to_string(kept);
  for (auto dropped : {zero * A, x * zero_tensor, zero_tensor * t, A * t2s_zero,
                       zero_tensor / make_scalar_constant(2)})
    EXPECT_TRUE(is_same<tensor_zero>(dropped)) << to_string(dropped);
  // a number that is not finite makes the product NaN (#865)
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  for (auto nan_form : {zero_tensor * (inf * t), (inf * t) * zero_tensor})
    EXPECT_TRUE(domain_traits<tensor_expression>::is_nan_form(nan_form))
        << to_string(nan_form);
  for (auto const &s : {asin(inf), pow(make_scalar_constant(-2),
                                       make_scalar_constant(rational_t{1, 2}))})
    for (auto kept : {zero_tensor * (s * t), (s * t) * zero_tensor})
      EXPECT_FALSE(is_same<tensor_zero>(kept)) << to_string(kept);
}

// A tensor product with a zero has one form in every grouping: the factors
// and the operands it keeps, beside the zero tensor or times the number zero.
TEST(Definedness, ATensorProductWithAZeroHasOneKeptForm) {
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto zero = make_scalar_constant(0);
  auto Z = make_expression<tensor_zero>(3, 2);
  auto iA = inv(A), iB = inv(B);
  auto lx = log(x);
  auto g = log(trace(A));
  auto kept = zero * iA;
  for (auto e : {Z * iA, iA * Z, (B - B) * iA, B * (zero * iA), zero * (B * iA),
                 (zero * iA) * B, x * (Z * iA), -(Z * iA),
                 make_scalar_constant(2) * (Z * iA), (Z * iA) * trace(B)})
    EXPECT_EQ(e, kept) << to_string(e);
  EXPECT_EQ(to_string(kept), "0*inv(A)");
  auto kept_log = (zero * lx) * iA;
  for (auto e : {(lx * Z) * iA, iA * (lx * Z), lx * (zero * iA), Z * (lx * iA),
                 (B * (lx * Z)) * iA})
    EXPECT_EQ(e, kept_log) << to_string(e);
  EXPECT_EQ(to_string(kept_log), "0*log(x)*inv(A)");
  // a tensor-to-scalar factor stays inside, a scalar outside: one tree
  auto kept_g = (zero * iA) * g;
  for (auto e : {(Z * g) * iA, iA * (Z * g), Z * (iA * g)})
    EXPECT_EQ(e, kept_g) << to_string(e);
  EXPECT_EQ(to_string(kept_g), "0*log(tr(A))*inv(A)");
  auto p = pow(trace(B), make_scalar_constant(rational_t{1, 3}));
  EXPECT_EQ((lx * Z) * p, lx * (Z * p));
  EXPECT_EQ((Z * p) * lx, (lx * Z) * p);
  EXPECT_EQ((zero * lx) * (iA * p), lx * ((Z * iA) * p));
  // a zero keeps the operands of a product that may not be dropped, in order
  EXPECT_EQ(zero * ((iA * B) * iB), zero * (iA * iB));
  EXPECT_EQ(to_string(Z * (iA * iB)), "0*inv(A)*inv(B)");
  EXPECT_EQ(zero * (sqrt(B) - A), zero * (A - sqrt(B)));
  EXPECT_EQ((zero * (sqrt(B) - A)) * iA, zero * ((A - sqrt(B)) * iA));
  // like the zero tensor, the kept zero has no number kind
  auto const z0 = make_scalar_constant(0.0);
  EXPECT_EQ((z0 * A) * sqrt(A), z0 * (A * sqrt(A)));
  EXPECT_EQ((make_scalar_constant(2.0) * Z) * (lx * iA),
            make_scalar_constant(2.0) * (Z * (lx * iA)));
  EXPECT_EQ(z0 * iA, kept);
  for (auto e : {Z * B, B * Z, Z * (x * B), (zero * B) * A})
    EXPECT_TRUE(is_same<tensor_zero>(e)) << to_string(e);
  // an inner product of matrices is their product
  EXPECT_EQ(inner_product(Z, sequence{2}, iA, sequence{1}), kept);
  // a zero of another shape than the product stays an operand
  auto Z4 = make_expression<tensor_zero>(3, 4);
  for (auto e :
       {otimes(Z, iA), otimes(iA, Z), otimesu(Z, iA), otimesl(iA, Z), Z4 * iA,
        inner_product(Z4, sequence{3, 4}, iA, sequence{1, 2})})
    EXPECT_FALSE(is_same<tensor_zero>(e)) << to_string(e);
  for (auto e : {otimes(Z, A), otimesu(A, Z), Z4 * A,
                 inner_product(Z4, sequence{3, 4}, A, sequence{1, 2})})
    EXPECT_TRUE(is_same<tensor_zero>(e)) << to_string(e);
  EXPECT_EQ(otimes(lx * Z, iA), lx * otimes(Z, iA));
  EXPECT_EQ(otimes(Z, lx * iA), lx * otimes(Z, iA));
  EXPECT_EQ(to_string(otimes(lx * Z, A)), "log(x)*zero_tensor(3,4)");
}

// A product that keeps the zero tensor as an operand, because the shape does
// not fit, is the zero of its shape: a factor, a sign or a number that may be
// dropped goes in every grouping, one that may not stays outside.
TEST(Definedness, AProductHoldingTheZeroTensorIsAKeptZero) {
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto C = make_expression<tensor>("C", 3, 4);
  auto Z = make_expression<tensor_zero>(3, 2);
  auto Z4 = make_expression<tensor_zero>(3, 4);
  auto zero = make_scalar_constant(0);
  auto two = make_scalar_constant(2);
  auto iA = inv(A), iC = inv(C);
  auto lx = log(x);
  auto const outer = otimes(Z, iA);
  for (auto e :
       {otimes(x * Z, iA), otimes(Z, x * iA), x * outer, otimes(Z, -iA),
        otimes(-Z, iA), otimes(two * Z, iA), otimes(Z, two * iA), zero * outer,
        outer - outer, outer + outer})
    EXPECT_EQ(e, outer) << to_string(e);
  EXPECT_EQ(otimesu(x * Z, iA), otimesu(Z, iA));
  EXPECT_EQ(otimesl(Z, -iA), otimesl(Z, iA));
  auto mul = Z4 * iA;
  for (auto e : {(x * Z4) * iA, Z4 * (x * iA), (-Z4) * iA, Z4 * (-iA),
                 (Z4 * B) * iA, Z4 * (B * iA), (Z4 * iA) * B, Z4 * (iA * B)})
    EXPECT_EQ(e, mul) << to_string(e);
  EXPECT_EQ(to_string(mul), "zero_tensor(3,4)*inv(A)");
  auto const inner = inner_product(Z4, sequence{3, 4}, iA, sequence{1, 2});
  EXPECT_EQ(inner_product(x * Z4, sequence{3, 4}, iA, sequence{1, 2}), inner);
  EXPECT_EQ(inner_product(Z4, sequence{3, 4}, x * iA, sequence{1, 2}), inner);
  // a factor that may not be dropped stays outside, without a sign
  auto const kept_log = lx * outer;
  for (auto e : {otimes(lx * Z, -iA), -(lx * outer), otimes(Z, lx * (x * iA))})
    EXPECT_EQ(e, kept_log) << to_string(e);
  EXPECT_EQ(lx * (Z4 * iA), Z4 * (lx * iA));
  auto const g = log(trace(A));
  EXPECT_EQ((Z4 * iA) * g, Z4 * (iA * g));
  EXPECT_EQ(lx * ((Z4 * iA) * g), (lx * (Z4 * iA)) * g);
  // a rank-2 zero beside a rank-4 operand drops a rank-2 factor that may be
  // dropped, as a zero of rank 2 does
  for (auto e : {(iC * Z) * B, iC * (Z * B), (iC * B) * Z, zero * (iC * B),
                 (iC * Z) * (x * B)})
    EXPECT_EQ(e, zero * iC) << to_string(e);
  EXPECT_EQ((iC * Z) * inv(B), iC * (Z * inv(B)));
}

// A kept zero tensor has no value where an operand it keeps has none, as the
// product it comes from; one that keeps nothing is the zero.
TEST(Definedness, AKeptZeroTensorHasNoValueAtASingularOperand) {
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto Z = make_expression<tensor_zero>(3, 2);
  auto zero = make_scalar_constant(0);
  tensor_evaluator<double> ev;
  ev.set(A, diagonal_data(0.0, 1.0, 2.0));
  ev.set(B, diagonal_data(1.0, 1.0, 2.0));
  for (auto e : {(B - B) * inv(A), B * (Z * inv(A)), (Z * B) * inv(A),
                 zero * (inv(A) * B), Z * (inv(A) * inv(B))}) {
    ASSERT_FALSE(is_same<tensor_zero>(e)) << to_string(e);
    auto value = ev.apply(e);
    EXPECT_TRUE(std::isnan(value->raw_data()[0])) << to_string(e);
  }
  EXPECT_EQ(ev.apply(Z * B)->raw_data()[0], 0.0);
  // a product that holds the zero tensor has no value there either
  auto Z4 = make_expression<tensor_zero>(3, 4);
  for (auto e : {Z4 * inv(A), otimes(Z, inv(A))}) {
    auto value = ev.apply(e);
    EXPECT_TRUE(std::isnan(value->raw_data()[0])) << to_string(e);
  }
}

// A tensor solve reads a kept zero that X = 0 makes as no constant term; a
// kept zero 0*T the equation holds stays in the root, as in the scalar solve.
TEST(Definedness, ATensorSolveKeepsOnlyTheKeptZerosOfTheEquation) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto X = make_expression<tensor>("X", 3, 2);
  auto Z = make_expression<tensor_zero>(3, 2);
  auto zero = make_scalar_constant(0);
  auto const root = [&X](auto e) {
    auto roots = solve(e, X).roots();
    EXPECT_EQ(roots.size(), 1u) << to_string(e);
    return roots.empty() ? expression_holder<tensor_expression>{}
                         : roots.front().root;
  };
  for (auto e : {log(x) * X, X + log(x) * Z})
    EXPECT_TRUE(is_same<tensor_zero>(root(e))) << to_string(e);
  auto const scalar_roots = solve(y + zero * log(x), y).roots();
  ASSERT_EQ(scalar_roots.size(), 1u);
  EXPECT_EQ(scalar_roots.front().root, zero * log(x));
  for (auto e : {X + zero * inv(A), X + Z * inv(A)})
    EXPECT_EQ(root(e), zero * inv(A)) << to_string(e);
  EXPECT_EQ(root(X + (log(x) * Z) * inv(A)), (zero * log(x)) * inv(A));
  EXPECT_EQ(root(X - A + zero * inv(A)), A + zero * inv(A));
}

// A kept zero with X as written has no value where its operand has none, so
// the tensor solve refuses it as not linear, as the scalar solve refuses
// y + 0*log(x + y); a kept zero whose operand beside the zero drops X is one
// without X.
TEST(Definedness, ATensorSolveRefusesAKeptZeroWithTheUnknown) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto X = make_expression<tensor>("X", 3, 2);
  auto Z = make_expression<tensor_zero>(3, 2);
  auto Z4 = make_expression<tensor_zero>(3, 4);
  auto zero = make_scalar_constant(0);
  EXPECT_TRUE(solve(y + zero * log(x + y), y).is<solve_unsupported>());
  for (auto e : {X + zero * inv(A + X), X - A + zero * inv(A + X),
                 X + Z * inv(X), X + log(trace(X)) * Z,
                 X + inner_product(Z4, sequence{3, 4}, inv(X), sequence{1, 2})})
    EXPECT_TRUE(solve(e, X).is<solve_unsupported>()) << to_string(e);
  auto const e =
      X + inner_product(Z4, sequence{3, 4}, X * inv(A), sequence{1, 2});
  EXPECT_EQ(e, X + inner_product(Z4, sequence{3, 4}, inv(A), sequence{1, 2}));
  auto const roots = solve(e, X).roots();
  ASSERT_EQ(roots.size(), 1u);
  EXPECT_EQ(roots.front().root,
            inner_product(Z4, sequence{3, 4}, inv(A), sequence{1, 2}));
}

// The chain rule's product with a zero derivative is 0: a derivative is that
// of the real extension, also beside a kept zero.
TEST(Definedness, DerivativesOfConstantsStayZero) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  for (auto const &d :
       {diff(log(y), x), diff(pow(y, -1), x),
        diff(make_scalar_constant(0) * log(x), x), diff(sqrt(y) * tan(y), x)})
    EXPECT_TRUE(is_same<scalar_zero>(d)) << to_string(d);
  EXPECT_EQ(diff(x * log(y), x), log(y));
  EXPECT_TRUE(is_same<tensor_zero>(diff(log(trace(B)), A)));
  EXPECT_TRUE(is_same<tensor_zero>(diff(inv(B), A)));
  EXPECT_TRUE(is_same<tensor_zero>(diff(log(x) * B, A)));
  EXPECT_TRUE(is_same<tensor_zero>(diff(-(log(x) * B), A)));
  // a kept zero tensor, also one that holds the zero tensor as an operand
  auto const Z = make_expression<tensor_zero>(3, 2);
  auto const Z4 = make_expression<tensor_zero>(3, 4);
  for (auto d :
       {diff(Z * inv(A), A), diff((A - A) * inv(A), A),
        diff(make_scalar_constant(0) * inv(A), A), diff(Z4 * inv(A), A),
        diff(otimes(Z, inv(A)), A), diff((log(x) * Z) * inv(A), x),
        diff(log(x) * otimes(Z, inv(A)), x), diff(Z4 * (x * inv(A)), x)})
    EXPECT_TRUE(is_same<tensor_zero>(d)) << to_string(d);
  // a kept zero in a power: its zero derivative takes the chain rule along
  auto const z = make_scalar_constant(0.0);
  auto n = make_expression<scalar>("n");
  n.assumption(negative{});
  for (auto const &d :
       {diff(pow(make_scalar_constant(-0.5), tan(x) * z), x),
        diff(pow(y, z * sqrt(x)), x), diff(pow(tan(n) * z, y), n)}) {
    auto const v = domain_traits<scalar_expression>::try_numeric(d);
    EXPECT_TRUE(v && *v == scalar_number{0}) << to_string(d);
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

// A walk that finds no inf or NaN is kept on the node until an edit.
TEST(Definedness, NodesKeepAFiniteWalkUntilAnEdit) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto sum = make_expression<scalar_add>();
  sum.get<scalar_add>().push_back(x);
  EXPECT_FALSE(sum.get().cached_finite());
  EXPECT_FALSE(detail::holds_nonfinite(sum));
  EXPECT_TRUE(sum.get().cached_finite());
  auto const copy =
      make_expression<scalar_add>(std::as_const(sum).get<scalar_add>());
  EXPECT_FALSE(copy.get().cached_finite());

  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  sum.get<scalar_add>().push_back(asin(inf) * y);
  EXPECT_FALSE(sum.get().cached_finite());
  EXPECT_TRUE(detail::holds_nonfinite(sum));
  EXPECT_FALSE(sum.get().cached_finite());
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
