#ifndef SCALARLATEXPRINTERTEST_H
#define SCALARLATEXPRINTERTEST_H

#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <numsim_tenscas/scalar/visitors/scalar_latex_printer.h>

#include <cmath>
#include <sstream>
#include <string>
#include <tuple>

#define EXPECT_LATEX(expr, expected)                                           \
  EXPECT_EQ(numsim::tenscas::to_latex((expr)), std::string(expected))

struct ScalarLatexFixture : ::testing::Test {
  using scalar_expr =
      numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;

  scalar_expr x, y, z;
  scalar_expr a, b, c;
  scalar_expr _1, _2, _3;

  scalar_expr _zero{numsim::tenscas::get_scalar_zero()};
  scalar_expr _one{numsim::tenscas::get_scalar_one()};

  ScalarLatexFixture() {
    std::tie(x, y, z) = numsim::tenscas::make_scalar_variable("x", "y", "z");
    std::tie(a, b, c) = numsim::tenscas::make_scalar_variable("a", "b", "c");
    std::tie(_1, _2, _3) = numsim::tenscas::make_scalar_constant(1, 2, 3);
  }
};

using std::abs;
using std::acos;
using std::asin;
using std::atan;
using std::cos;
using std::exp;
using std::log;
using std::pow;
using std::sin;
using std::sqrt;
using std::tan;

// --- Fundamentals ---
TEST_F(ScalarLatexFixture, LATEX_Fundamentals) {
  EXPECT_LATEX(x, "x");
  EXPECT_LATEX(_zero, "0");
  EXPECT_LATEX(_one, "1");
  EXPECT_LATEX(_1, "1");
}

// --- Addition ---
TEST_F(ScalarLatexFixture, LATEX_Addition) {
  EXPECT_LATEX(x + y, "x+y");
  EXPECT_LATEX(x + y + z, "x+y+z");
}

// --- Negation ---
TEST_F(ScalarLatexFixture, LATEX_Negation) {
  EXPECT_LATEX(-x, "-x");
  EXPECT_LATEX(x - y, "x-y");
}

// --- Multiplication ---
TEST_F(ScalarLatexFixture, LATEX_Multiplication) {
  EXPECT_LATEX(x * y, "x \\cdot y");
  EXPECT_LATEX(_2 * x, "2 \\cdot x");
}

// --- Division via fraction ---
TEST_F(ScalarLatexFixture, LATEX_Division) {
  EXPECT_LATEX(x / y, "\\frac{x}{y}");
  // 1/x simplifies to pow(x,-1) = {x}^{-1}
  EXPECT_LATEX(_1 / x, "{x}^{-1}");
  EXPECT_LATEX(x / (y * z), "\\frac{x}{y \\cdot z}");
}

// --- Power ---
TEST_F(ScalarLatexFixture, LATEX_Power) {
  EXPECT_LATEX(pow(x, _2), "{x}^{2}");
  EXPECT_LATEX(pow(x + y, _2), "{\\left(x+y\\right)}^{2}");
}

// #518 — a negative power base is parenthesised with its sign.
TEST_F(ScalarLatexFixture, LATEX_NegativePowerBase) {
  auto const c = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  EXPECT_LATEX(pow(c(-3.5), x), "{\\left(-3.5\\right)}^{x}");
  EXPECT_LATEX(pow(-x, c(2.5)), "{\\left(-x\\right)}^{2.5}");
  EXPECT_LATEX(pow(-(x + y), c(2.5)), "{\\left(-x-y\\right)}^{2.5}");
  EXPECT_LATEX(-x * y, "-x \\cdot y");
}

// --- Trig functions ---
TEST_F(ScalarLatexFixture, LATEX_TrigFunctions) {
  EXPECT_LATEX(sin(x), "\\sin\\left(x\\right)");
  EXPECT_LATEX(cos(x), "\\cos\\left(x\\right)");
  EXPECT_LATEX(tan(x), "\\tan\\left(x\\right)");
  EXPECT_LATEX(asin(x), "\\arcsin\\left(x\\right)");
  EXPECT_LATEX(acos(x), "\\arccos\\left(x\\right)");
  EXPECT_LATEX(atan(x), "\\arctan\\left(x\\right)");
}

// --- Math functions ---
TEST_F(ScalarLatexFixture, LATEX_MathFunctions) {
  EXPECT_LATEX(log(x), "\\ln\\left(x\\right)");
  EXPECT_LATEX(exp(x), "\\exp\\left(x\\right)");
  EXPECT_LATEX(sqrt(x), "\\sqrt{x}");
  EXPECT_LATEX(abs(x), "\\left|x\\right|");
  EXPECT_LATEX(numsim::tenscas::sign(x), "\\operatorname{sgn}\\left(x\\right)");
}

// --- Rational constants ---
TEST_F(ScalarLatexFixture, LATEX_RationalConstants) {
  auto r =
      numsim::tenscas::make_scalar_constant(numsim::tenscas::rational_t{3, 4});
  EXPECT_LATEX(r, "\\frac{3}{4}");
}

TEST_F(ScalarLatexFixture, LATEX_DoubleConstantsKeepAllDigits) {
  EXPECT_LATEX(numsim::tenscas::make_scalar_constant(1.0 / 3.0),
               "0.3333333333333333");
  EXPECT_LATEX(numsim::tenscas::make_scalar_constant(1.23456789012345678e-7),
               "1.2345678901234568e-07");
  EXPECT_LATEX(numsim::tenscas::make_scalar_constant(2.0), "2.0");
  EXPECT_LATEX(numsim::tenscas::make_scalar_constant(2.0) * x, "2.0 \\cdot x");
  EXPECT_LATEX(pow(x, numsim::tenscas::make_scalar_constant(2.0)), "{x}^{2.0}");
}

// --- Comparison nodes (#136) ---
TEST_F(ScalarLatexFixture, LATEX_Comparisons) {
  using numsim::tenscas::eq;
  using numsim::tenscas::ge;
  using numsim::tenscas::gt;
  using numsim::tenscas::le;
  using numsim::tenscas::lt;
  using numsim::tenscas::ne;
  EXPECT_LATEX(lt(x, y), "\\left(x < y\\right)");
  EXPECT_LATEX(gt(x, y), "\\left(x > y\\right)");
  EXPECT_LATEX(le(x, y), "\\left(x \\le y\\right)");
  EXPECT_LATEX(ge(x, y), "\\left(x \\ge y\\right)");
  EXPECT_LATEX(eq(x, y), "\\left(x = y\\right)");
  EXPECT_LATEX(ne(x, y), "\\left(x \\ne y\\right)");
}

// A whole double prints with ".0"; an exact number does not.
TEST_F(ScalarLatexFixture, LATEX_WholeDouble) {
  auto const c = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  EXPECT_LATEX(c(1.0) * x, "1.0 \\cdot x");
  EXPECT_LATEX(pow(x, c(1.0)), "{x}^{1.0}");
  EXPECT_LATEX(c(2.0) * x, "2.0 \\cdot x");
  EXPECT_LATEX(_2 * x, "2 \\cdot x");
  EXPECT_LATEX(x * pow(y, c(-2.0)), "\\frac{x}{{y}^{2.0}}");
}

#undef EXPECT_LATEX

TEST(ScalarLatexPrinter, DefaultConfigPrinterAndPublicFunction) {
  using namespace numsim::tenscas;
  auto x = make_expression<scalar>("x");
  std::stringstream ss;
  scalar_latex_printer<std::stringstream> printer(ss);
  printer.apply(sin(x));
  EXPECT_EQ(ss.str(), "\\sin\\left(x\\right)");
  EXPECT_EQ(to_latex(sin(x)), "\\sin\\left(x\\right)");
}

#endif // SCALARLATEXPRINTERTEST_H
