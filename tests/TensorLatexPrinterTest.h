#ifndef TENSORLATEXPRINTERTEST_H
#define TENSORLATEXPRINTERTEST_H

#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <numsim_tenscas/tensor/visitors/tensor_latex_printer.h>

#include <cmath>
#include <cstddef>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>

namespace {
using TensorLatexTestDims =
    ::testing::Types<std::integral_constant<std::size_t, 2>,
                     std::integral_constant<std::size_t, 3>>;
} // namespace

template <typename DimTag>
class TensorLatexPrinterTest : public ::testing::Test {
protected:
  static constexpr std::size_t Dim = DimTag::value;

  using tensor_t =
      numsim::tenscas::expression_holder<numsim::tenscas::tensor_expression>;
  using scalar_t =
      numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;

  TensorLatexPrinterTest() {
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
  scalar_t _zero;
  scalar_t _one;

  tensor_t _Zero;
  tensor_t _One;
};

TYPED_TEST_SUITE(TensorLatexPrinterTest, TensorLatexTestDims);

#define EXPECT_TENSOR_LATEX(expr, expected)                                    \
  EXPECT_EQ(numsim::tenscas::to_latex((expr)), std::string(expected))

#define EXPECT_TENSOR_LATEX_CFG(expr, cfg, expected)                           \
  EXPECT_EQ(numsim::tenscas::to_latex((expr), (cfg)), std::string(expected))

// --- Basic tensor names ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_TensorNames) {
  EXPECT_TENSOR_LATEX(this->X, "\\boldsymbol{X}");
  EXPECT_TENSOR_LATEX(this->A, "\\mathbb{A}");
}

// --- Kronecker delta ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_KroneckerDelta) {
  EXPECT_TENSOR_LATEX(this->_One, "\\boldsymbol{I}");
}

// --- Zero tensor ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_ZeroTensor) {
  EXPECT_TENSOR_LATEX(this->_Zero, "0");
}

// --- Addition ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_Addition) {
  auto &X = this->X;
  auto &Y = this->Y;
  EXPECT_TENSOR_LATEX(X + Y, "\\boldsymbol{X}+\\boldsymbol{Y}");
}

// #518 — a power base is parenthesised, a negative one with its sign.
TYPED_TEST(TensorLatexPrinterTest, LATEX_PowerBase) {
  auto &X = this->X;
  auto &Y = this->Y;
  EXPECT_TENSOR_LATEX(pow(X, 2), "{\\boldsymbol{X}}^{2}");
  EXPECT_TENSOR_LATEX(pow(X + Y, 2),
                      "{\\left(\\boldsymbol{X}+\\boldsymbol{Y}\\right)}^{2}");
  EXPECT_TENSOR_LATEX(pow(-X, 3), "-{\\boldsymbol{X}}^{3}");
  EXPECT_TENSOR_LATEX(pow(-X, this->x),
                      "{\\left(-\\boldsymbol{X}\\right)}^{x}");
  EXPECT_TENSOR_LATEX(-X, "-\\boldsymbol{X}");
}

// --- Negation ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_Negation) {
  auto &X = this->X;
  EXPECT_TENSOR_LATEX(-X, "-\\boldsymbol{X}");
}

// --- Scalar multiplication ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_ScalarMul) {
  auto &X = this->X;
  auto &x = this->x;
  EXPECT_TENSOR_LATEX(x * X, "x \\cdot \\boldsymbol{X}");
}

// --- Scalar division ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_ScalarDiv) {
  auto &X = this->X;
  auto &x = this->x;
  EXPECT_TENSOR_LATEX(X / x, "\\frac{\\boldsymbol{X}}{x}");
}

// --- Inverse ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_Inverse) {
  auto &X = this->X;
  EXPECT_TENSOR_LATEX(numsim::tenscas::inv(X), "{\\boldsymbol{X}}^{-1}");
}

// --- Transpose ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_Transpose) {
  auto &X = this->X;
  EXPECT_TENSOR_LATEX(numsim::tenscas::trans(X),
                      "{\\boldsymbol{X}}^{\\mathrm{T}}");
}

// --- Double contraction ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_DoubleContraction) {
  auto &X = this->X;
  auto &Y = this->Y;
  EXPECT_TENSOR_LATEX(
      numsim::tenscas::inner_product(X, numsim::tenscas::sequence{1, 2}, Y,
                                     numsim::tenscas::sequence{1, 2}),
      "\\boldsymbol{X} : \\boldsymbol{Y}");
}

// --- Projector functions ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_ProjectorFunctions) {
  auto &X = this->X;
  EXPECT_TENSOR_LATEX(numsim::tenscas::dev(X),
                      "\\operatorname{dev}\\left(\\boldsymbol{X}\\right)");
  EXPECT_TENSOR_LATEX(numsim::tenscas::sym(X),
                      "\\operatorname{sym}\\left(\\boldsymbol{X}\\right)");
  EXPECT_TENSOR_LATEX(numsim::tenscas::vol(X),
                      "\\operatorname{vol}\\left(\\boldsymbol{X}\\right)");
  EXPECT_TENSOR_LATEX(numsim::tenscas::skew(X),
                      "\\operatorname{skew}\\left(\\boldsymbol{X}\\right)");
}

// --- Custom config ---
TYPED_TEST(TensorLatexPrinterTest, LATEX_CustomConfig) {
  auto &X = this->X;
  numsim::tenscas::latex_config cfg =
      numsim::tenscas::latex_config::default_config();
  cfg.tensor_fonts[2] = "\\mathbf";
  EXPECT_TENSOR_LATEX_CFG(X, cfg, "\\mathbf{X}");
}

// A whole double prints with ".0"; an exact number does not.
TYPED_TEST(TensorLatexPrinterTest, LATEX_WholeDouble) {
  auto &A = this->X;
  auto const c = [](double v) {
    return numsim::tenscas::make_scalar_constant(v);
  };
  std::string const a = "\\boldsymbol{X}";
  EXPECT_TENSOR_LATEX(c(1.0) * A, "1.0 \\cdot " + a);
  EXPECT_TENSOR_LATEX(c(-1.0) * A, "-1.0 \\cdot " + a);
  EXPECT_TENSOR_LATEX(c(2.0) * A, "2.0 \\cdot " + a);
  EXPECT_TENSOR_LATEX(this->_2 * A, "2 \\cdot " + a);
  EXPECT_TENSOR_LATEX(c(1.0) * numsim::tenscas::trace(A) * A,
                      "1.0 \\cdot \\operatorname{tr}\\left(" + a +
                          "\\right) \\cdot " + a);
  EXPECT_TENSOR_LATEX(A * pow(this->x, -c(1.0)),
                      "\\frac{" + a + "}{{x}^{1.0}}");
}

#undef EXPECT_TENSOR_LATEX
#undef EXPECT_TENSOR_LATEX_CFG

TEST(TensorLatexPrinter, TensorToScalarSumFactorIsBracketed) {
  using namespace numsim::tenscas;
  auto C = make_expression<tensor>("C", 3, 2);
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto I = make_expression<identity_tensor>(3, std::size_t{2});
  auto x = make_expression<scalar>("x");
  auto lambda = make_expression<scalar>("lambda");
  EXPECT_EQ(to_latex(diff(lambda / 2 * pow(trace((C - I) / 2), 2), C)),
            "-\\frac{1}{4} \\cdot lambda \\cdot "
            "\\left(3-\\operatorname{tr}\\left(\\boldsymbol{C}\\right)"
            "\\right) \\cdot \\boldsymbol{I}");
  EXPECT_EQ(to_latex((x + trace(A)) * (A + B)),
            "\\left(x+\\operatorname{tr}\\left(\\boldsymbol{A}\\right)"
            "\\right) \\cdot \\left(\\boldsymbol{A}+\\boldsymbol{B}"
            "\\right)");
  EXPECT_EQ(to_latex(-(trace(A) + det(A)) * A),
            "-\\left(\\operatorname{tr}\\left(\\boldsymbol{A}\\right)+"
            "\\det\\left(\\boldsymbol{A}\\right)\\right) \\cdot "
            "\\boldsymbol{A}");
  EXPECT_EQ(to_latex(trace(A) * det(A) * A),
            "\\operatorname{tr}\\left(\\boldsymbol{A}\\right) \\cdot "
            "\\det\\left(\\boldsymbol{A}\\right) \\cdot "
            "\\boldsymbol{A}");
}

TEST(TensorLatexPrinter, DefaultConfigPrinterAndPublicFunction) {
  using namespace numsim::tenscas;
  auto A = make_expression<tensor>("A", 3, 4);
  std::stringstream ss;
  tensor_latex_printer<std::stringstream> printer(ss);
  printer.apply(A);
  EXPECT_EQ(ss.str(), "\\mathbb{A}");
  EXPECT_EQ(to_latex(A), "\\mathbb{A}");
}

#endif // TENSORLATEXPRINTERTEST_H
