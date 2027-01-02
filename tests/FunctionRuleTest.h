#ifndef FUNCTIONRULETEST_H
#define FUNCTIONRULETEST_H

#include "numsim_tenscas/core/simplifier/function_rules.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/visitors/scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace numsim::tenscas {

namespace {
using function_rule_holder = expression_holder<scalar_expression>;
using function_rule_t2s = expression_holder<tensor_to_scalar_expression>;
} // namespace

// The rule types the definedness tests name are the registry's.
static_assert(std::same_as<scalar_rules::exp_of_log,
                           detail::rule_of<detail::inverse_of<detail::fn_log>,
                                           domain_traits<scalar_expression>>>);
static_assert(
    std::same_as<t2s_rules::log_of_exp,
                 detail::rule_of<detail::inverse_of<detail::fn_exp>,
                                 domain_traits<tensor_to_scalar_expression>>>);
static_assert(std::same_as<
              scalar_rules::sign_of_positive,
              detail::rule_of<detail::sign_of_signed<detail::fact_positive, 1>,
                              domain_traits<scalar_expression>>>);

// abs and sign see through negation and numeric scaling, and products of
// abs, sign and an indicator have one form.
TEST(FunctionRules, SignRulesSeeThroughNegationAndScaling) {
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ(abs(-x), abs(x));
  EXPECT_EQ(abs(-2 * x), 2 * abs(x));
  EXPECT_EQ(sign(-x), -sign(x));
  EXPECT_EQ(sign(2 * x), sign(x));
  EXPECT_EQ(abs(x) * abs(x), pow(x, 2));
  EXPECT_EQ(sign(x) * abs(x), x);
  EXPECT_EQ(sign(pow(x, 2)), sign(x) * sign(x));
  EXPECT_EQ(heaviside(x) * heaviside(x), heaviside(x));

  EXPECT_EQ(to_string(abs(-x)), "abs(x)");
  EXPECT_EQ(to_string(abs(-2 * x)), "2*abs(x)");
  EXPECT_EQ(to_string(sign(-x)), "-sign(x)");
  EXPECT_EQ(to_string(sign(2 * x)), "sign(x)");
  EXPECT_EQ(to_string(abs(x) * abs(x)), "pow(x,2)");
  EXPECT_EQ(to_string(sign(x) * abs(x)), "x");
  EXPECT_EQ(to_string(heaviside(x) * heaviside(x)), to_string(heaviside(x)));

  // Either order, inside a larger product, and the powers of one factor.
  EXPECT_EQ(abs(x) * sign(x), x);
  EXPECT_EQ(y * sign(x) * abs(x), x * y);
  EXPECT_EQ(sign(x) * y * abs(x), x * y);
  EXPECT_EQ(abs(x) * abs(x) * abs(x), pow(abs(x), 3));
  EXPECT_EQ(pow(abs(x), 3), pow(x, 2) * abs(x));
  EXPECT_EQ(pow(abs(x), -2), pow(x, -2));
  EXPECT_EQ(sign(x) * sign(x) * sign(x), sign(x));
  EXPECT_EQ(pow(sign(x), 4), pow(sign(x), 2));
  EXPECT_EQ(sign(pow(x, 3)), sign(x));
  EXPECT_EQ(pow(heaviside(x), 3), heaviside(x));
  EXPECT_EQ(pow(heaviside(x), make_scalar_constant(scalar_number{1, 2})),
            heaviside(x));
  EXPECT_EQ(abs(x / 2), abs(x) / 2);
  EXPECT_EQ(sign(-2 * x * y), -sign(x * y));
  EXPECT_EQ(abs(-x * y), abs(x * y));

  // A number keeps its kind, and a coefficient of a double stays a double.
  EXPECT_EQ(abs(make_scalar_constant(2.0) * x),
            make_scalar_constant(2.0) * abs(x));
  // An odd power of abs below 3 and a negative odd power keep their form.
  EXPECT_EQ(to_string(pow(abs(x), -1)), "pow(abs(x),-1)");
  EXPECT_EQ(to_string(pow(abs(x), -3)), "pow(abs(x),-3)");
}

// sign(b)^m*|b|^n*b^k has one form for every order and bracketing.
TEST(FunctionRules, SignAbsProductsHaveOneForm) {
  auto [x, y] = make_scalar_variable("x", "y");
  function_rule_holder const s = sign(x), a = abs(x);
  EXPECT_EQ((s * s) * a, a);
  EXPECT_EQ(s * (s * a), a);
  EXPECT_EQ((s * a) * s, a);
  EXPECT_EQ((a * a) * s, x * a);
  EXPECT_EQ((a * s) * a, x * a);
  EXPECT_EQ(a * (a * s), x * a);
  EXPECT_EQ(s * x, a);
  EXPECT_EQ(s * s * x, x);
  EXPECT_EQ(s * pow(x, 2), x * a);
  EXPECT_EQ(s * a * x, pow(x, 2));
  EXPECT_EQ(to_string(s * x), "abs(x)");
  EXPECT_EQ(to_string((a * a) * s), to_string(x * a));
  // Every order and bracketing of three factors gives one form.
  std::vector<function_rule_holder> const pool{s,         a,         x, y,
                                               pow(s, 2), pow(x, 2), -x};
  for (auto const &p : pool)
    for (auto const &q : pool)
      for (auto const &r : pool) {
        auto const ref = (p * q) * r;
        for (auto const &e : {p * (q * r), (q * p) * r, q * (r * p),
                              (r * q) * p, r * (p * q), (p * r) * q})
          EXPECT_EQ(e, ref) << to_string(e) << " vs " << to_string(ref);
      }
  // A negative or non-integer power of x keeps the factors apart.
  EXPECT_EQ(to_string(s / x), "sign(x)/x");
}

// sign(b)^m*|b|^n with powers of b of any exponent has one form for every
// order and bracketing, with the value of the product wherever it has one
// and no value at b = 0 where it has none.
TEST(FunctionRules, SignAbsProductsWithPowersOfTheirBase) {
  auto [x, y, q, z] = make_scalar_variable("x", "y", "q", "z");
  q.assumption(nonnegative{});
  z.assumption(nonzero{});
  auto const c = [](std::int64_t a, std::int64_t b = 1) {
    return make_scalar_constant(scalar_number{a, b});
  };
  // The sets of three whose forms depend on the order, for base b.
  auto const dependent = [&](function_rule_holder const &b) {
    function_rule_holder const sb = sign(b);
    std::vector<function_rule_holder> const pool{sb,
                                                 abs(b),
                                                 b,
                                                 pow(b, c(2)),
                                                 pow(b, c(-1)),
                                                 pow(b, c(-2)),
                                                 pow(b, c(1, 2)),
                                                 pow(b, y),
                                                 pow(b, q),
                                                 pow(b, q + c(1)),
                                                 pow(sb, c(2)),
                                                 y};
    auto const value = [&](function_rule_holder const &e, double v) {
      scalar_evaluator<double> ev;
      ev.set(b, v);
      ev.set(y, 0.8189722278108631);
      ev.set(q, 0.37);
      return ev.apply(e);
    };
    int count = 0;
    for (std::size_t i = 0; i < pool.size(); ++i)
      for (std::size_t j = i; j < pool.size(); ++j)
        for (std::size_t k = j; k < pool.size(); ++k) {
          auto const &p = pool[i], &r = pool[j], &t = pool[k];
          auto const ref = (p * r) * t;
          bool one = true;
          for (auto const &e : {p * (r * t), (r * p) * t, r * (t * p),
                                (t * r) * p, t * (p * r), (p * t) * r})
            one = one && e == ref;
          count += one ? 0 : 1;
          for (double const v : {-1.3, 0.0, 0.7}) {
            if (b == z && v == 0.0)
              continue;
            double const want = value(p, v) * value(r, v) * value(t, v);
            double const got = value(ref, v);
            if (std::isfinite(want))
              EXPECT_NEAR(got, want, 1e-12 * std::max(1.0, std::abs(want)))
                  << to_string(ref) << " at " << v;
            else
              EXPECT_FALSE(std::isfinite(got)) << to_string(ref) << " at " << v;
          }
        }
    return count;
  };
  EXPECT_EQ(dependent(x), 0);
  // sign(z)^2 next to no power of z, such as z*z^-1*sign(z)^2, stays for a
  // nonzero z: it is 1, which no rule gives yet (#682).
  EXPECT_LE(dependent(z), 3);

  function_rule_holder const s = sign(x), a = abs(x);
  // The one forms: an abs takes a b from the powers, a root makes b >= 0.
  EXPECT_EQ(s * x * pow(x, y), a * pow(x, y));
  EXPECT_EQ(s * a * pow(x, y), x * pow(x, y));
  EXPECT_EQ(s * pow(x, q + c(1)), a * pow(x, q));
  EXPECT_EQ(s * pow(x, c(1, 2)), pow(x, c(1, 2)));
  EXPECT_EQ(a * pow(x, c(1, 2)), pow(x, c(3, 2)));
  EXPECT_EQ(a * pow(x, c(-2)), s / x);
  EXPECT_EQ(pow(s, c(2)) / x, pow(x, c(-1)));
  EXPECT_EQ(to_string(s * x / x), "abs(x)/x");
  EXPECT_EQ(to_string(s * pow(x, y)), "pow(x,y)*sign(x)");
  EXPECT_EQ(to_string(pow(s, c(2)) * pow(x, y)), "pow(x,y)*pow(sign(x),2)");
  EXPECT_EQ(sign(z) / z, abs(z) / pow(z, c(2)));
  EXPECT_EQ(pow(sign(z), c(2)) * pow(z, y), pow(z, y));

  // The exponent taken down by one has no bound: sign(z)*z^k at the least
  // int64 k is |z|*z^(k-1), a wider exact integer.
  auto const least = scalar_number{std::numeric_limits<std::int64_t>::min()};
  EXPECT_EQ(sign(z) * pow(z, make_scalar_constant(least)),
            abs(z) * pow(z, make_scalar_constant(least - scalar_number{1})));
  // A double exponent stays a double, whichever factors meet first.
  auto const two = make_scalar_constant(2.0);
  EXPECT_EQ((a * pow(x, two)) * a, (a * a) * pow(x, two));
  EXPECT_EQ(to_string((a * pow(x, two)) * a), "pow(x,4.0)");
  EXPECT_EQ(to_string(pow(s, two) * pow(x, y)), "pow(x,y)*pow(sign(x),2.0)");
  // Next to a root every power of |x| is a power of x, and a power of |z|
  // to a whole part w >= 1 gives w to the abs factors.
  EXPECT_EQ((a * sqrt(x)) * pow(a, c(1, 2)), (a * pow(a, c(1, 2))) * sqrt(x));
  EXPECT_EQ((abs(z) * sqrt(z)) / abs(z), sqrt(z));
  EXPECT_EQ((abs(z) / z) * pow(abs(z), c(1, 2)),
            (abs(z) * pow(abs(z), c(1, 2))) / z);
}

// sign(b)^-1 and |b|^-1 keep their pole at b = 0: the rule leaves the base.
TEST(FunctionRules, SignAbsProductsKeepTheirPoles) {
  auto [x] = make_scalar_variable("x");
  function_rule_holder const s = sign(x), a = abs(x);
  struct pole_case {
    std::string name;
    function_rule_holder e;
    double at_minus_two;
  };
  std::vector<pole_case> const cases{
      {"pow(s,2)*pow(s,-1)*a", pow(s, 2) * pow(s, -1) * a, -2.0},
      {"s*s/s*a", s * s / s * a, -2.0},
      {"a/a*s*x", a / a * s * x, 2.0},
      {"(a/a)*(s*x)", (a / a) * (s * x), 2.0},
  };
  for (auto const &c : cases) {
    EXPECT_NE(c.e, x) << c.name << ": " << to_string(c.e);
    EXPECT_NE(c.e, a) << c.name << ": " << to_string(c.e);
    scalar_evaluator<double> ev;
    ev.set(x, 0.0);
    EXPECT_FALSE(std::isfinite(ev.apply(c.e)))
        << c.name << ": " << to_string(c.e);
    ev.set(x, -2.0);
    EXPECT_NEAR(ev.apply(c.e), c.at_minus_two, 1e-12) << c.name;
  }
}

// A product or power base is not one factor of the product, so the rule
// leaves it; sign(sign(b)), |sign(b)| and sign(|b|) fold first, so a nested
// base does not occur.
TEST(FunctionRules, SignAbsProductsOfProductAndNestedBases) {
  auto [x, y] = make_scalar_variable("x", "y");
  function_rule_holder const s = sign(x * y), a = abs(x * y);
  auto const ref = (s * s) * a;
  EXPECT_EQ(s * (s * a), ref);
  EXPECT_EQ((s * a) * s, ref);
  EXPECT_EQ((s * a) * a, (a * a) * s);
  EXPECT_EQ((a * s) * a, (a * a) * s);

  function_rule_holder const ps = sign(pow(x, y)), pa = abs(pow(x, y)),
                             p = pow(x, y);
  EXPECT_EQ((ps * ps) * pa, ps * (ps * pa));
  EXPECT_EQ((ps * pa) * ps, ps * (ps * pa));
  EXPECT_EQ((ps * pa) * pa, (pa * pa) * ps);
  EXPECT_EQ((ps * p) * ps, ps * (p * ps));

  function_rule_holder const sx = sign(x), ax = abs(x);
  EXPECT_EQ(sign(ax), pow(sx, 2));
  function_rule_holder const sa = sign(ax);
  EXPECT_EQ((sa * ax) * sx, x);
  EXPECT_EQ(sa * (ax * sx), x);
  EXPECT_EQ((sa * ax) * ax, pow(x, 2));
  EXPECT_EQ(sa * (ax * ax), pow(x, 2));
  EXPECT_EQ(sign(sx), sx);
  EXPECT_EQ(abs(sx), pow(sx, 2));
  function_rule_holder const ss = sign(sx);
  EXPECT_EQ((sx * ss) * ax, ax);
  EXPECT_EQ((ax * ss) * sx, ax);
  EXPECT_EQ((sx * ax) * ss, ax);
  // sign(sign(x)) is both a part of base sign(x) and, as sign(x), of base x.
  EXPECT_EQ(ss * sx * ax, ax);
  scalar_evaluator<double> ev;
  ev.set(x, -2.0);
  EXPECT_NEAR(ev.apply(ss * sx * ax), 2.0, 1e-12);
}

// The new folds agree with the input wherever it is defined and are
// undefined wherever it is not: none widens the domain.
TEST(FunctionRules, SignRulesKeepValueAndDomain) {
  auto [x] = make_scalar_variable("x");
  auto const sgn = [](double v) { return double((v > 0) - (v < 0)); };
  struct value_case {
    std::string name;
    function_rule_holder built;
    std::function<double(double)> input;
  };
  std::vector<value_case> const cases{
      {"abs(-x)", abs(-x), [](double v) { return std::abs(-v); }},
      {"abs(-2x)", abs(-2 * x), [](double v) { return std::abs(-2 * v); }},
      {"sign(-x)", sign(-x), [&](double v) { return sgn(-v); }},
      {"sign(2x)", sign(2 * x), [&](double v) { return sgn(2 * v); }},
      {"abs*abs", abs(x) * abs(x),
       [](double v) { return std::abs(v) * std::abs(v); }},
      {"sign*abs", sign(x) * abs(x),
       [&](double v) { return sgn(v) * std::abs(v); }},
      {"sign*x", sign(x) * x, [&](double v) { return sgn(v) * v; }},
      {"abs*abs*sign", abs(x) * abs(x) * sign(x),
       [&](double v) { return std::abs(v) * std::abs(v) * sgn(v); }},
      {"sign*abs*x", sign(x) * abs(x) * x,
       [&](double v) { return sgn(v) * std::abs(v) * v; }},
      {"sign^2*abs*x^3", pow(sign(x), 2) * abs(x) * pow(x, 3),
       [&](double v) { return sgn(v) * sgn(v) * std::abs(v) * v * v * v; }},
      {"sign(sign x)", sign(sign(x)), [&](double v) { return sgn(sgn(v)); }},
      {"abs(sign x)", abs(sign(x)), [&](double v) { return std::abs(sgn(v)); }},
      {"sign(abs x)", sign(abs(x)), [&](double v) { return sgn(std::abs(v)); }},
      {"sign(x^2)", sign(pow(x, 2)), [&](double v) { return sgn(v * v); }},
      {"sign(x^3)", sign(pow(x, 3)), [&](double v) { return sgn(v * v * v); }},
      {"H*H", heaviside(x) * heaviside(x),
       [](double v) { return double(v >= 0) * double(v >= 0); }},
      {"abs^3", pow(abs(x), 3),
       [](double v) { return std::pow(std::abs(v), 3); }},
      {"sign^3", pow(sign(x), 3),
       [&](double v) { return std::pow(sgn(v), 3); }},
      {"log(sqrt x)", log(sqrt(x)),
       [](double v) { return std::log(std::sqrt(v)); }},
      {"sqrt(exp x)", sqrt(exp(x)),
       [](double v) { return std::sqrt(std::exp(v)); }},
  };
  for (auto const &c : cases) {
    for (double const v : {-2.0, -0.5, 0.0, 0.5, 2.0}) {
      scalar_evaluator<double> ev;
      ev.set(x, v);
      double const got = ev.apply(c.built);
      double const want = c.input(v);
      if (std::isfinite(want))
        EXPECT_NEAR(got, want, 1e-12) << c.name << " at " << v;
      else
        EXPECT_FALSE(std::isfinite(got)) << c.name << " at " << v;
    }
  }
}

// f(1) has the kind of its argument: an exact 1 gives an exact value, a
// double 1 a double.
TEST(FunctionRules, ValueAtOneHasTheKindOfTheArgument) {
  using traits = domain_traits<scalar_expression>;
  auto const one = make_scalar_constant(1);
  auto const one_d = make_scalar_constant(1.0);
  EXPECT_EQ(log(one), get_scalar_zero());
  EXPECT_EQ(sqrt(one), get_scalar_one());
  EXPECT_EQ(acos(one), get_scalar_zero());
  EXPECT_EQ(traits::try_numeric(log(one_d)), scalar_number{0.0});
  EXPECT_EQ(traits::try_numeric(sqrt(one_d)), scalar_number{1.0});
  EXPECT_EQ(traits::try_numeric(acos(one_d)), scalar_number{0.0});
  EXPECT_FALSE(is_exact(*traits::try_numeric(log(one_d))));
  EXPECT_FALSE(is_exact(*traits::try_numeric(sqrt(one_d))));
  EXPECT_FALSE(is_exact(*traits::try_numeric(acos(one_d))));
}

// The tensor-to-scalar functions take the same rules as the scalar ones.
TEST(FunctionRules, TensorToScalarFoldsMatchTheScalarOnes) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  auto const X = make_expression<tensor>("X", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  C.assumption(positive_definite{});
  function_rule_t2s const tr = trace(X);
  function_rule_t2s const d = det(C);
  auto const half = traits::make_constant(scalar_number{1, 2});

  EXPECT_EQ(log(exp(tr)), tr);
  EXPECT_EQ(exp(log(d)), d);
  EXPECT_EQ(log(traits::one()), traits::zero());
  EXPECT_EQ(log(traits::make_constant(1.0)), traits::make_constant(0.0));
  EXPECT_EQ(sqrt(traits::make_constant(1.0)), traits::make_constant(1.0));
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(sqrt(traits::make_constant(1))));
  EXPECT_EQ(log(sqrt(tr)), log(tr) * half);
  EXPECT_EQ(log(pow(d, 3)), traits::make_constant(3) * log(d));
  EXPECT_EQ(sqrt(pow(d, 2)), d);
  EXPECT_EQ(sqrt(exp(tr)), exp(tr * half));
  EXPECT_EQ(sqrt(traits::one()), traits::one());

  // Without the fact the folds keep the input.
  EXPECT_EQ(to_string(log(pow(tr, 2))), "log(pow(tr(X),2))");
  EXPECT_EQ(to_string(sqrt(pow(tr, 2))), "sqrt(pow(tr(X),2))");
  EXPECT_EQ(to_string(exp(log(tr))), "exp(log(tr(X)))");
}

// Every rule of every function either has a rule type in a domain that has
// the function, or is listed here with the reason it cannot have one. The
// table is generated from the rule lists, so a new rule shows up here.
TEST(FunctionRules, CoverageTableListsEveryRule) {
  using key = std::pair<std::string, std::string>;
  // (domain, function) -> why the domain has no such function or rule.
  std::map<key, std::string> const not_applicable{
      {{"tensor-to-scalar", "sin"}, "no tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "cos"}, "no tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "tan"}, "no tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "asin"}, "no tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "acos"}, "no tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "atan"}, "no tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "abs"}, "no tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "sign"}, "no tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "pow"},
       "the rules are on abs, sign and comparisons, which have no "
       "tensor-to-scalar node (#497)"},
      {{"tensor-to-scalar", "sum: sin(x)^2+cos(x)^2"},
       "the rule is on sin and cos, which have no tensor-to-scalar "
       "node (#497)"},
      {{"scalar", "sum: w(s)+w(t) = w(s+t)"},
       "the scalar domain wraps no other domain"},
      {{"scalar", "sum: P:A+Q:A"}, "projectors act on tensors"},
      {{"tensor-to-scalar", "sum: P:A+Q:A"}, "projectors act on tensors"},
      {{"tensor-to-scalar", "product: sign(b)^m*|b|^n*b^k"},
       "the rule is on abs and sign, which have no tensor-to-scalar "
       "node (#497)"},
      {{"scalar", "product: w(s)*w(t) = w(s*t)"},
       "the scalar domain wraps no other domain"},
  };
  std::map<key, int> applied;
  std::map<key, int> unused_reasons;
  for (auto const &[k, why] : not_applicable)
    unused_reasons[k] = 0;

  auto const check = [&](std::string const &domain, auto const &rows) {
    for (auto const &row : rows) {
      std::string const rule =
          std::string(row.function) + ": " + std::string(row.rule);
      std::string const what = domain + " " + rule;
      // A reason is listed for a function, or for one rule of it.
      key const of_function{domain, std::string(row.function)};
      key const k = not_applicable.contains(key{domain, rule})
                        ? key{domain, rule}
                        : of_function;
      if (row.has_function && row.applies) {
        ++applied[of_function];
        EXPECT_FALSE(not_applicable.contains(k))
            << what << " applies, but is listed as not applicable";
        continue;
      }
      EXPECT_TRUE(not_applicable.contains(k))
          << what << " has no rule type and no listed reason";
      if (not_applicable.contains(k))
        ++unused_reasons[k];
    }
  };
  check("scalar",
        detail::function_rule_coverage<domain_traits<scalar_expression>>());
  check("tensor-to-scalar", detail::function_rule_coverage<
                                domain_traits<tensor_to_scalar_expression>>());
  for (auto const &[k, n] : unused_reasons)
    EXPECT_GT(n, 0) << k.first << " " << k.second
                    << " is listed but every rule applies";

  // The functions of the issue's table that exist in both domains have the
  // same rules in both.
  auto const count = [&](std::string const &domain, std::string const &fn) {
    return applied[key{domain, fn}];
  };
  for (std::string const fn : {"exp", "log", "sqrt"})
    EXPECT_EQ(count("scalar", fn), count("tensor-to-scalar", fn)) << fn;
  EXPECT_EQ(count("tensor-to-scalar", "log"), 4);
  EXPECT_EQ(count("tensor-to-scalar", "sqrt"), 4);
}

} // namespace numsim::tenscas

#endif // FUNCTIONRULETEST_H
