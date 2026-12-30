#ifndef SCALARHYPERBOLICTEST_H
#define SCALARHYPERBOLICTEST_H

#include <cmath>
#include <gtest/gtest.h>
#include <string>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/substitute.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <numsim_tenscas/scalar/scalar_diff.h>
#include <numsim_tenscas/scalar/scalar_latex_io.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_program.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/scalar/visitors/scalar_limit_visitor.h>
#include <numsim_tenscas/scalar/visitors/scalar_substitution.h>

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#endif

namespace numsim::tenscas {

namespace hyperbolic_test {
inline double at(expression_holder<scalar_expression> const &e,
                 expression_holder<scalar_expression> const &x, double v) {
  scalar_evaluator<double> ev;
  ev.set(x, v);
  return ev.apply(e);
}
} // namespace hyperbolic_test

TEST(ScalarHyperbolic, BuildersMakeNodes) {
  auto x = make_expression<scalar>("x");
  EXPECT_TRUE(is_same<scalar_sinh>(sinh(x)));
  EXPECT_TRUE(is_same<scalar_cosh>(cosh(x)));
  EXPECT_TRUE(is_same<scalar_tanh>(tanh(x)));
}

TEST(ScalarHyperbolic, ValuesEqualTheStandardLibrary) {
  using hyperbolic_test::at;
  auto x = make_expression<scalar>("x");
  for (double v : {-3.0, -0.4, 0.0, 0.7, 2.5}) {
    EXPECT_EQ(at(sinh(x), x, v), std::sinh(v)) << v;
    EXPECT_EQ(at(cosh(x), x, v), std::cosh(v)) << v;
    EXPECT_EQ(at(tanh(x), x, v), std::tanh(v)) << v;
  }
}

TEST(ScalarHyperbolic, TanhOfALargeArgumentIsFinite) {
  using hyperbolic_test::at;
  auto x = make_expression<scalar>("x");
  EXPECT_EQ(at(tanh(x), x, 400.0), 1.0);
  EXPECT_EQ(at(tanh(x), x, -400.0), -1.0);
  EXPECT_EQ(at(diff(tanh(x), x), x, 400.0), 0.0);
}

TEST(ScalarHyperbolic, SymmetryFolds) {
  auto x = make_expression<scalar>("x");
  EXPECT_EQ(sinh(-x), -sinh(x));
  EXPECT_EQ(cosh(-x), cosh(x));
  EXPECT_EQ(tanh(-x), -tanh(x));
  EXPECT_TRUE(is_same<scalar_zero>(sinh(get_scalar_zero())));
  EXPECT_TRUE(is_same<scalar_one>(cosh(get_scalar_zero())));
  EXPECT_TRUE(is_same<scalar_zero>(tanh(get_scalar_zero())));
}

TEST(ScalarHyperbolic, Derivatives) {
  using hyperbolic_test::at;
  auto x = make_expression<scalar>("x");
  EXPECT_EQ(diff(sinh(x), x), cosh(x));
  EXPECT_EQ(diff(cosh(x), x), sinh(x));
  for (double v : {-1.5, 0.0, 0.8}) {
    const double t = std::tanh(v);
    EXPECT_NEAR(at(diff(tanh(x), x), x, v), 1.0 - t * t, 1e-14) << v;
    // Chain rule: d sinh(x^2)/dx = 2x cosh(x^2).
    EXPECT_NEAR(at(diff(sinh(x * x), x), x, v), 2 * v * std::cosh(v * v), 1e-12)
        << v;
  }
}

TEST(ScalarHyperbolic, Printing) {
  auto x = make_expression<scalar>("x");
  EXPECT_EQ(to_string(sinh(x)), "sinh(x)");
  EXPECT_EQ(to_string(cosh(x)), "cosh(x)");
  EXPECT_EQ(to_string(tanh(x)), "tanh(x)");
  EXPECT_NE(to_latex(sinh(x)).find("\\sinh"), std::string::npos);
  EXPECT_NE(to_latex(cosh(x)).find("\\cosh"), std::string::npos);
  EXPECT_NE(to_latex(tanh(x)).find("\\tanh"), std::string::npos);
}

TEST(ScalarHyperbolic, Assumptions) {
  auto x = make_expression<scalar>("x");
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  EXPECT_TRUE(is_positive(cosh(x)));
  EXPECT_TRUE(is_positive(sinh(p)));
  EXPECT_TRUE(is_positive(tanh(p)));
  EXPECT_TRUE(is_negative(sinh(-p)));
  EXPECT_FALSE(is_positive(sinh(x)));
}

TEST(ScalarHyperbolic, Limits) {
  using dir = limit_result::direction;
  using pt = limit_target::point;
  auto x = make_expression<scalar>("x");
  auto inv = pow(x, -1);
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(sinh(inv)).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(cosh(-inv)).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(tanh(inv)).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(sinh(x)).dir, dir::zero);
  EXPECT_EQ(v.apply(cosh(x)).dir, dir::finite_positive);
}

TEST(ScalarHyperbolic, Substitution) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  EXPECT_EQ(substitute(tanh(x) + cosh(x), x, y), tanh(y) + cosh(y));
}

TEST(ScalarHyperbolic, ProgramEqualsTheEvaluator) {
  using hyperbolic_test::at;
  auto x = make_expression<scalar>("x");
  auto e = sinh(x) * cosh(x) + tanh(x);
  const scalar_program program({e, diff(e, x)}, {x});
  for (double v : {-2.0, 0.0, 0.3, 500.0}) {
    const std::vector<double> p{v};
    const auto out = program(p);
    EXPECT_EQ(out[0], at(e, x, v)) << v;
    EXPECT_EQ(out[1], at(diff(e, x), x, v)) << v;
  }
}

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
TEST(ScalarHyperbolic, ParsedFunctionsAreNodes) {
  parser::symbol_table st;
  EXPECT_TRUE(is_same<scalar_sinh>(parser::parse_scalar("sinh(x)", st)));
  EXPECT_TRUE(is_same<scalar_cosh>(parser::parse_scalar("cosh(x)", st)));
  EXPECT_TRUE(is_same<scalar_tanh>(parser::parse_scalar("tanh(x)", st)));
}
#endif

} // namespace numsim::tenscas

#endif // SCALARHYPERBOLICTEST_H
