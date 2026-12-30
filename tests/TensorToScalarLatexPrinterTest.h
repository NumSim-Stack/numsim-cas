#ifndef TENSORTOSCALARLATEXPRINTERTEST_H
#define TENSORTOSCALARLATEXPRINTERTEST_H

#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_latex_printer.h>

#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_divided_difference.h>

#include <cstddef>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
using T2SLatexTestDims =
    ::testing::Types<std::integral_constant<std::size_t, 2>,
                     std::integral_constant<std::size_t, 3>>;
} // namespace

template <typename DimTag>
class TensorToScalarLatexPrinterTest : public ::testing::Test {
protected:
  static constexpr std::size_t Dim = DimTag::value;

  using tensor_t =
      numsim::tenscas::expression_holder<numsim::tenscas::tensor_expression>;
  using scalar_t =
      numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;

  TensorToScalarLatexPrinterTest() {
    std::tie(X, Y, Z) = numsim::tenscas::make_tensor_variable(
        std::tuple{"X", Dim, 2}, std::tuple{"Y", Dim, 2},
        std::tuple{"Z", Dim, 2});

    std::tie(A, B, C) = numsim::tenscas::make_tensor_variable(
        std::tuple{"A", Dim, 4}, std::tuple{"B", Dim, 4},
        std::tuple{"C", Dim, 4});

    std::tie(x, y, z) = numsim::tenscas::make_scalar_variable("x", "y", "z");
    std::tie(a, b, c) = numsim::tenscas::make_scalar_variable("a", "b", "c");

    std::tie(_1, _2, _3) = numsim::tenscas::make_scalar_constant(1, 2, 3);

    _zero = scalar_t{numsim::tenscas::get_scalar_zero()};
    _one = scalar_t{numsim::tenscas::get_scalar_one()};

    _Zero = tensor_t{
        numsim::tenscas::make_expression<numsim::tenscas::tensor_zero>(Dim, 2)};
    _One = tensor_t{
        numsim::tenscas::make_expression<numsim::tenscas::identity_tensor>(
            Dim, std::size_t{2})};
  }

  tensor_t X, Y, Z;
  tensor_t A, B, C;

  scalar_t x, y, z;
  scalar_t a, b, c;

  scalar_t _1, _2, _3;
  scalar_t _zero, _one;

  tensor_t _Zero, _One;
};

TYPED_TEST_SUITE(TensorToScalarLatexPrinterTest, T2SLatexTestDims);

#define EXPECT_T2S_LATEX(expr, expected)                                       \
  EXPECT_EQ(numsim::tenscas::to_latex((expr)), std::string(expected))

// --- Trace ---
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_Trace) {
  auto &X = this->X;
  EXPECT_T2S_LATEX(numsim::tenscas::trace(X),
                   "\\operatorname{tr}\\left(\\boldsymbol{X}\\right)");
}

// #518 — a negative power base is parenthesised with its sign.
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_NegativePowerBase) {
  auto &X = this->X;
  auto const tr = numsim::tenscas::trace(X);
  auto const c = numsim::tenscas::make_scalar_constant(2.5);
  EXPECT_T2S_LATEX(pow(-tr, c), "{\\left(-\\operatorname{tr}\\left("
                                "\\boldsymbol{X}\\right)\\right)}^{2.5}");
  EXPECT_T2S_LATEX(pow(tr, c),
                   "{\\operatorname{tr}\\left(\\boldsymbol{X}\\right)}^{2.5}");
  EXPECT_T2S_LATEX(-tr, "-\\operatorname{tr}\\left(\\boldsymbol{X}\\right)");
}

// --- Determinant ---
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_Det) {
  auto &X = this->X;
  EXPECT_T2S_LATEX(numsim::tenscas::det(X),
                   "\\det\\left(\\boldsymbol{X}\\right)");
}

// --- Norm ---
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_Norm) {
  auto &X = this->X;
  EXPECT_T2S_LATEX(numsim::tenscas::norm(X),
                   "\\left\\|\\boldsymbol{X}\\right\\|");
}

// --- Double contraction to scalar ---
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_DoubleContraction) {
  auto &X = this->X;
  auto &Y = this->Y;
  EXPECT_T2S_LATEX(
      numsim::tenscas::dot_product(X, numsim::tenscas::sequence{1, 2}, Y,
                                   numsim::tenscas::sequence{1, 2}),
      "\\boldsymbol{X} : \\boldsymbol{Y}");
}

// --- Sqrt ---
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_Sqrt) {
  auto &X = this->X;
  auto tr_x = numsim::tenscas::trace(X);
  EXPECT_T2S_LATEX(numsim::tenscas::sqrt(tr_x),
                   "\\sqrt{\\operatorname{tr}\\left(\\boldsymbol{X}\\right)}");
}

// --- Constants ---
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_Constants) {
  auto t2s_zero = numsim::tenscas::expression_holder<
      numsim::tenscas::tensor_to_scalar_expression>{
      numsim::tenscas::make_expression<
          numsim::tenscas::tensor_to_scalar_zero>()};
  auto t2s_one = numsim::tenscas::expression_holder<
      numsim::tenscas::tensor_to_scalar_expression>{
      numsim::tenscas::make_expression<
          numsim::tenscas::tensor_to_scalar_one>()};
  EXPECT_T2S_LATEX(t2s_zero, "0");
  EXPECT_T2S_LATEX(t2s_one, "1");
}

// --- Divided difference: the argument must appear, so tangents of different
// tensors render differently ---
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_DividedDifference) {
  auto &X = this->X;
  auto &Y = this->Y;

  auto ddX = numsim::tenscas::make_expression<
      numsim::tenscas::tensor_to_scalar_divided_difference>(
      X, numsim::tenscas::isotropic_kind::log, std::vector<std::size_t>{0, 1});
  auto ddY = numsim::tenscas::make_expression<
      numsim::tenscas::tensor_to_scalar_divided_difference>(
      Y, numsim::tenscas::isotropic_kind::log, std::vector<std::size_t>{0, 1});

  EXPECT_T2S_LATEX(ddX, "\\left[\\log;\\lambda_{0},\\lambda_{1}\\right]\\left("
                        "\\boldsymbol{X}\\right)");
  EXPECT_NE(numsim::tenscas::to_latex(ddX), numsim::tenscas::to_latex(ddY));
}

// A scalar divisor of a product is typeset in the denominator of one
// fraction, ahead of the tensor-to-scalar divisors.
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_ScalarDivisor) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &x = this->x;
  auto &y = this->y;
  auto const tr = numsim::tenscas::trace(X);
  EXPECT_T2S_LATEX(tr / x,
                   "\\frac{\\operatorname{tr}\\left(\\boldsymbol{X}\\right)}"
                   "{x}");
  EXPECT_EQ(numsim::tenscas::to_latex(tr * pow(x, -1)),
            numsim::tenscas::to_latex(tr / x));
  EXPECT_T2S_LATEX(y / cos(x) / numsim::tenscas::norm(Y),
                   "\\frac{y}{\\cos\\left(x\\right) \\cdot "
                   "\\left\\|\\boldsymbol{Y}\\right\\|}");
  EXPECT_EQ(numsim::tenscas::to_latex(y / numsim::tenscas::norm(Y) / cos(x)),
            numsim::tenscas::to_latex(y / cos(x) / numsim::tenscas::norm(Y)));
  EXPECT_T2S_LATEX(y * tr / x, "\\frac{y \\cdot \\operatorname{tr}\\left("
                               "\\boldsymbol{X}\\right)}{x}");
  // a sum among the factors of the numerator keeps its brackets
  auto &z = this->z;
  EXPECT_T2S_LATEX(((x + y) / z) * tr,
                   "\\frac{\\left(x+y\\right) \\cdot "
                   "\\operatorname{tr}\\left(\\boldsymbol{X}\\right)}{z}");
  EXPECT_T2S_LATEX((x + y) * tr / numsim::tenscas::det(X),
                   "\\frac{\\left(x+y\\right) \\cdot "
                   "\\operatorname{tr}\\left(\\boldsymbol{X}\\right)}{"
                   "\\det\\left(\\boldsymbol{X}\\right)}");
  EXPECT_T2S_LATEX((x + y) / numsim::tenscas::det(X),
                   "\\frac{x+y}{\\det\\left(\\boldsymbol{X}\\right)}");
  EXPECT_T2S_LATEX(tr / sqrt(x), "\\frac{\\operatorname{tr}\\left("
                                 "\\boldsymbol{X}\\right)}{\\sqrt{x}}");
}

// A whole double prints with ".0"; an exact number does not.
TYPED_TEST(TensorToScalarLatexPrinterTest, LATEX_WholeDouble) {
  auto const tr = numsim::tenscas::trace(this->X);
  auto const c = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  std::string const t = "\\operatorname{tr}\\left(\\boldsymbol{X}\\right)";
  EXPECT_T2S_LATEX(c(1.0) * tr, "1.0 \\cdot " + t);
  EXPECT_T2S_LATEX(pow(tr, c(1.0)), "{" + t + "}^{1.0}");
  EXPECT_T2S_LATEX(c(2.0) * tr, "2.0 \\cdot " + t);
  EXPECT_T2S_LATEX(this->_2 * tr, "2 \\cdot " + t);
}

#undef EXPECT_T2S_LATEX

TEST(TensorToScalarLatexPrinter, DefaultConfigPrinterAndPublicFunction) {
  using namespace numsim::tenscas;
  auto A = make_expression<tensor>("A", 3, 4);
  auto B = make_expression<tensor>("B", 3, 4);
  auto const expr =
      dot_product(A, sequence{1, 2, 3, 4}, B, sequence{1, 2, 3, 4});
  std::string const expected = "\\mathbb{A} :: \\mathbb{B}";
  std::stringstream ss;
  tensor_to_scalar_latex_printer<std::stringstream> printer(ss);
  printer.apply(expr);
  EXPECT_EQ(ss.str(), expected);
  EXPECT_EQ(to_latex(expr), expected);
}

#endif // TENSORTOSCALARLATEXPRINTERTEST_H
