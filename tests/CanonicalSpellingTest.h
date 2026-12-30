#ifndef CANONICALSPELLINGTEST_H
#define CANONICALSPELLINGTEST_H

// The canonical spellings of docs/canonical-spellings.md: every spelling of
// one value builds one node, prints alike and evaluates alike.

#include "ScalarProgramHelpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/scalar_program.h"
#include "numsim_tenscas/scalar/visitors/scalar_evaluator.h"
#include "numsim_tenscas/tensor/data/tensor_data.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace numsim::tenscas {

namespace canonical_spelling_test {

using expr_t = expression_holder<scalar_expression>;
using t2s_t = expression_holder<tensor_to_scalar_expression>;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// The points where the spellings of x^(k/2) differ first: signed zero, the
// infinities, NaN and a negative x.
inline std::vector<double> const &edge_points() {
  static const std::vector<double> points{-0.0, 0.0, 0.25, 4.0,
                                          -4.0, inf, -inf, nan};
  return points;
}

inline expr_t q(std::int64_t num, std::int64_t den = 1) {
  return make_scalar_constant(scalar_number{num, den});
}

inline t2s_t tq(std::int64_t num, std::int64_t den = 1) {
  return domain_traits<tensor_to_scalar_expression>::from_scalar(q(num, den));
}

// x^p as evaluated: IEEE pow, and outside the domain at -inf.
inline double power_value(double x, double p) {
  return piecewise_kernel<double>{}.pow(x, p);
}

using value_fn = std::function<double(double)>;

// x^(k/2) for an odd k: the value of pow(x,k/2).
inline value_fn half_power(double p) {
  return [p](double v) { return power_value(v, p); };
}

// sqrt(x)^n, with sqrt(-0) = +0: a power of x that is real for x >= 0 only.
inline value_fn root_power(int n) {
  return [n](double v) { return std::pow(power_value(v, 0.5), n); };
}

struct spelling {
  std::string name;
  expr_t e;
};

// One value written several ways: all are one node and evaluate to `value`
// at every edge point, by the evaluator and by the program.
inline void expect_one_spelling(expr_t const &x, value_fn const &value,
                                std::vector<spelling> const &spellings) {
  auto const &first = spellings.front();
  for (auto const &s : spellings) {
    EXPECT_EQ(s.e, first.e) << s.name << " is " << to_string(s.e) << ", "
                            << first.name << " is " << to_string(first.e);
    EXPECT_EQ(s.e.get().hash_value(), first.e.get().hash_value()) << s.name;
    EXPECT_EQ(to_string(s.e), to_string(first.e)) << s.name;
    scalar_program const program({s.e}, {x});
    for (double const v : edge_points()) {
      scalar_evaluator<double> ev;
      ev.set(x, v);
      EXPECT_TRUE(program_test::same(ev.apply(s.e), value(v)))
          << s.name << " at " << v << ": " << ev.apply(s.e);
      EXPECT_TRUE(
          program_test::same(program(std::vector<double>{v})[0], value(v)))
          << s.name << " at " << v << " (program)";
    }
  }
}

} // namespace canonical_spelling_test

TEST(CanonicalSpelling, PowOfOneHalfIsTheSqrtNode) {
  using namespace canonical_spelling_test;
  auto const x = make_expression<scalar>("x");
  EXPECT_EQ(pow(x, q(1, 2)), sqrt(x));
  EXPECT_TRUE(is_same<scalar_sqrt>(pow(x, q(1, 2))));
  EXPECT_EQ(to_string(pow(x, q(1, 2))), "sqrt(x)");
  EXPECT_EQ(to_latex(pow(x, q(1, 2))), "\\sqrt{x}");
  // A double exponent is another number kind and stays a power.
  EXPECT_TRUE(is_same<scalar_pow>(pow(x, make_scalar_constant(0.5))));

  auto const A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  EXPECT_EQ(pow(t, tq(1, 2)), sqrt(t));
  EXPECT_TRUE(is_same<tensor_to_scalar_sqrt>(pow(t, tq(1, 2))));
  EXPECT_EQ(to_string(pow(t, tq(1, 2))), "sqrt(tr(A))");
}

// The acceptance cases of #641.
TEST(CanonicalSpelling, SqrtAndPowOfOneHalfMerge) {
  using namespace canonical_spelling_test;
  EXPECT_EQ(sqrt(q(2)) * pow(q(2), q(1, 2)), q(2));
  auto y = make_expression<scalar>("y");
  y.assumption(nonnegative{});
  EXPECT_EQ(sqrt(y) * pow(y, q(1, 2)), y);
  EXPECT_EQ(sqrt(pow(q(2), q(5, 2))), pow(q(2), q(5, 4)));
  EXPECT_EQ(to_string(pow(q(2), q(3, 2))), "2*sqrt(2)");
  EXPECT_EQ(pow(sqrt(q(2)), q(3)), pow(q(2), q(3, 2)));
}

TEST(CanonicalSpelling, ScalarSpellingsOfAHalfPowerAreOneNode) {
  using namespace canonical_spelling_test;
  auto const x = make_expression<scalar>("x");
  auto const r = sqrt(x);
  auto const h = pow(x, q(1, 2));
  expect_one_spelling(x, half_power(0.5),
                      {{"sqrt(x)", r},
                       {"pow(x,1/2)", h},
                       {"pow(pow(x,1/4),2)", pow(pow(x, q(1, 4)), q(2))}});
  expect_one_spelling(x, half_power(1.5),
                      {{"pow(x,3/2)", pow(x, q(3, 2))},
                       {"pow(sqrt(x),3)", pow(r, q(3))},
                       {"pow(pow(x,1/2),3)", pow(h, q(3))},
                       {"sqrt(x)*sqrt(x)*sqrt(x)", r * r * r},
                       {"sqrt(x)*pow(x,1/2)*sqrt(x)", r * h * r}});
  expect_one_spelling(x, half_power(-0.5),
                      {{"pow(x,-1/2)", pow(x, q(-1, 2))},
                       {"1/sqrt(x)", 1 / r},
                       {"pow(sqrt(x),-1)", pow(r, q(-1))},
                       {"1/pow(x,1/2)", 1 / h}});
  expect_one_spelling(x, half_power(-1.5),
                      {{"pow(x,-3/2)", pow(x, q(-3, 2))},
                       {"pow(sqrt(x),-3)", pow(r, q(-3))},
                       {"1/(sqrt(x)*sqrt(x)*sqrt(x))", 1 / (r * r * r)}});
  // x^1 and x^3 for x >= 0 only: the root stays, as the product normal form
  // keeps it (#475's three trees are one).
  expect_one_spelling(x, root_power(2),
                      {{"pow(sqrt(x),2)", pow(r, q(2))},
                       {"sqrt(x)*sqrt(x)", r * r},
                       {"pow(x,1/2)*pow(x,1/2)", h * h},
                       {"sqrt(x)*pow(x,1/2)", r * h},
                       {"pow(pow(x,1/2),2)", pow(h, q(2))}});
  expect_one_spelling(
      x, root_power(6),
      {{"pow(sqrt(x),6)", pow(r, q(6))},
       {"pow(sqrt(x),3)*pow(sqrt(x),3)", pow(r, q(3)) * pow(r, q(3))},
       {"pow(pow(sqrt(x),3),2)", pow(pow(r, q(3)), q(2))},
       {"pow(x,3/2)*pow(x,3/2)", pow(x, q(3, 2)) * pow(x, q(3, 2))},
       {"pow(pow(x,3/2),2)", pow(pow(x, q(3, 2)), q(2))}});
}

TEST(CanonicalSpelling, PrintsOfTheHalfPowers) {
  using namespace canonical_spelling_test;
  auto const x = make_expression<scalar>("x");
  EXPECT_EQ(to_string(pow(sqrt(x), q(3))), "pow(x,3/2)");
  EXPECT_EQ(to_string(pow(sqrt(x), q(2))), "pow(sqrt(x),2)");
  EXPECT_EQ(to_string(pow(pow(x, q(3, 2)), q(2))), "pow(sqrt(x),6)");
  EXPECT_EQ(to_string(1 / sqrt(x)), "pow(x,-1/2)");
  // A power of -1/2 in a product is a sqrt in the denominator.
  EXPECT_EQ(to_string(diff(sqrt(x), x)), "(1/2)/sqrt(x)");
  EXPECT_EQ(to_string(x / sqrt(x * x + 1) * 3), "3*x/sqrt(1+pow(x,2))");
  EXPECT_EQ(to_latex(diff(sqrt(x), x)), "\\frac{\\frac{1}{2}}{\\sqrt{x}}");
}

// A zero takes a root of a negative number with it; a pole
// 0^(-1/2) does not print as 1/sqrt(0), which is 1/0; and pow(pow(x,a),n)
// with a < 0 stays nested, as pow(pow(x,a),-n) does.
TEST(CanonicalSpelling, HalfPowersOfNumbersAndPolesKeepTheirForm) {
  using namespace canonical_spelling_test;
  auto const x = make_expression<scalar>("x");
  EXPECT_EQ(q(0) * sqrt(q(-2)), q(0));
  EXPECT_EQ(q(0) * x * pow(q(-2), q(1, 2)), q(0));
  auto const pole = x * pow(q(0), q(-1, 2));
  EXPECT_EQ(to_string(pole).find("sqrt(0)"), std::string::npos)
      << to_string(pole);
  auto const nested = pow(pow(x, q(-1, 2)), q(2));
  ASSERT_TRUE(is_same<scalar_pow>(nested));
  EXPECT_TRUE(is_same<scalar_pow>(nested.get<scalar_pow>().expr_lhs()));
}

// An even power keeps the root: pow(x,1) would be defined for x < 0. No fold
// widens the domain, also not at -inf.
TEST(CanonicalSpelling, PowOfSqrtWidensNoDomain) {
  using namespace canonical_spelling_test;
  auto const x = make_expression<scalar>("x");
  throw_on_undefined<double> const strict;
  auto const defined_at = [&](expr_t const &e, double v) {
    scalar_evaluator<double> ev(strict);
    ev.set(x, v);
    try {
      [[maybe_unused]] double const value = ev.apply(e);
      return true;
    } catch (evaluation_error const &) {
      return false;
    }
  };
  for (int n : {-4, -3, -2, -1, 1, 2, 3, 4, 5}) {
    auto const e = pow(sqrt(x), q(n));
    for (double const v : {-4.0, -0.5, -inf}) {
      EXPECT_FALSE(defined_at(e, v)) << to_string(e) << " at " << v;
    }
    for (double const v : {0.0, -0.0, 0.25, 4.0, inf}) {
      // a negative power has a pole at +-0 (#758)
      EXPECT_EQ(defined_at(e, v), n > 0 || v != 0.0)
          << to_string(e) << " at " << v;
      scalar_evaluator<double> ev;
      ev.set(x, v);
      EXPECT_TRUE(program_test::same(ev.apply(e), root_power(n)(v)))
          << to_string(e) << " at " << v;
    }
  }
  auto y = make_expression<scalar>("y");
  y.assumption(nonnegative{});
  EXPECT_EQ(pow(sqrt(y), q(2)), y);
  EXPECT_EQ(pow(sqrt(y), q(4)), pow(y, q(2)));
}

// sqrt(-0) is +0, as pow(-0,1/2) is, on every evaluation path; so are the
// values derived from it.
TEST(CanonicalSpelling, SqrtOfNegativeZeroIsPositiveZero) {
  using namespace canonical_spelling_test;
  auto const x = make_expression<scalar>("x");
  for (auto const &[e, value] :
       std::vector<std::pair<expr_t, double>>{{sqrt(x), 0.0},
                                              {pow(x, q(1, 2)), 0.0},
                                              {1 / sqrt(x), inf},
                                              {pow(sqrt(x), q(3)), 0.0},
                                              {diff(sqrt(x), x), inf}}) {
    scalar_evaluator<double> ev;
    ev.set(x, -0.0);
    EXPECT_TRUE(program_test::same(ev.apply(e), value)) << to_string(e);
    scalar_program const program({e}, {x});
    EXPECT_TRUE(
        program_test::same(program(std::vector<double>{-0.0})[0], value))
        << to_string(e);
  }
  auto const A = make_expression<tensor>("A", 1, 2);
  auto data = std::make_shared<tensor_data<double, 1, 2>>();
  data->raw_data()[0] = 0.0;
  tensor_to_scalar_evaluator<double> ev;
  ev.set(A, data);
  EXPECT_TRUE(program_test::same(ev.apply(sqrt(-trace(A))), 0.0));
}

// A negative radicand is still the policy's: the node it names is sqrt.
TEST(CanonicalSpelling, PowOfOneHalfOutsideTheDomainAsksThePolicy) {
  using namespace canonical_spelling_test;
  auto const x = make_expression<scalar>("x");
  throw_on_undefined<double> const strict;
  for (double const v : {-1.0, -inf}) {
    scalar_evaluator<double> ev(strict);
    ev.set(x, v);
    try {
      [[maybe_unused]] double const value = ev.apply(pow(x, q(1, 2)));
      ADD_FAILURE() << "no domain error at " << v;
    } catch (evaluation_error const &error) {
      EXPECT_NE(std::string(error.what()).find("sqrt"), std::string::npos)
          << error.what();
    }
  }
}

TEST(CanonicalSpelling, TensorToScalarSpellingsOfAHalfPowerAreOneNode) {
  using namespace canonical_spelling_test;
  auto const A = make_expression<tensor>("A", 1, 2);
  auto const t = trace(A);
  auto const r = sqrt(t);
  auto const h = pow(t, tq(1, 2));
  struct group {
    value_fn value;
    std::vector<std::pair<std::string, t2s_t>> spellings;
  };
  for (auto const &[value, spellings] : std::vector<group>{
           {half_power(0.5), {{"sqrt(t)", r}, {"pow(t,1/2)", h}}},
           {half_power(1.5),
            {{"pow(t,3/2)", pow(t, tq(3, 2))},
             {"pow(sqrt(t),3)", pow(r, tq(3))},
             {"sqrt(t)*t", r * t},
             {"sqrt(t)*pow(t,1/2)*sqrt(t)", r * h * r}}},
           {half_power(-0.5),
            {{"pow(t,-1/2)", pow(t, tq(-1, 2))},
             {"pow(sqrt(t),-1)", pow(r, tq(-1))}}},
           {root_power(2),
            {{"pow(sqrt(t),2)", pow(r, tq(2))},
             {"sqrt(t)*sqrt(t)", r * r},
             {"pow(t,1/2)*pow(t,1/2)", h * h},
             {"sqrt(t)*pow(t,1/2)", r * h}}},
           {root_power(6),
            {{"pow(sqrt(t),6)", pow(r, tq(6))},
             {"pow(sqrt(t),3)*pow(sqrt(t),3)", pow(r, tq(3)) * pow(r, tq(3))},
             {"pow(pow(sqrt(t),3),2)", pow(pow(r, tq(3)), tq(2))},
             {"pow(pow(t,3/2),2)", pow(pow(t, tq(3, 2)), tq(2))}}}}) {
    auto const &first = spellings.front().second;
    for (auto const &[name, e] : spellings) {
      EXPECT_EQ(e, first) << name << " is " << to_string(e) << ", "
                          << spellings.front().first << " is "
                          << to_string(first);
      EXPECT_EQ(to_string(e), to_string(first)) << name;
      for (double const v : edge_points()) {
        if (v == 0 && std::signbit(v))
          continue; // the trace of -0 is +0
        auto data = std::make_shared<tensor_data<double, 1, 2>>();
        data->raw_data()[0] = v;
        tensor_to_scalar_evaluator<double> ev;
        ev.set(A, data);
        EXPECT_TRUE(program_test::same(ev.apply(e), value(v)))
            << name << " at " << v << ": " << ev.apply(e);
      }
    }
  }
}

} // namespace numsim::tenscas

#endif // CANONICALSPELLINGTEST_H
