#ifndef TENSORTOSCALARSUBSTITUTIONTEST_H
#define TENSORTOSCALARSUBSTITUTIONTEST_H

#pragma once

#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <numsim_tenscas/core/substitute.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

namespace {

using T2sSubTestDims = ::testing::Types<std::integral_constant<std::size_t, 1>,
                                        std::integral_constant<std::size_t, 2>,
                                        std::integral_constant<std::size_t, 3>>;

} // namespace

template <typename DimTag>
class TensorToScalarSubstitutionTest : public ::testing::Test {
protected:
  static constexpr std::size_t Dim = DimTag::value;

  using tensor_t =
      numsim::tenscas::expression_holder<numsim::tenscas::tensor_expression>;
  using scalar_t =
      numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;
  using t2s_t = numsim::tenscas::expression_holder<
      numsim::tenscas::tensor_to_scalar_expression>;

  TensorToScalarSubstitutionTest() {
    std::tie(X, Y, Z) = numsim::tenscas::make_tensor_variable(
        std::tuple{"X", Dim, 2}, std::tuple{"Y", Dim, 2},
        std::tuple{"Z", Dim, 2});

    std::tie(x, y, z) = numsim::tenscas::make_scalar_variable("x", "y", "z");
  }

  tensor_t X, Y, Z;
  scalar_t x, y, z;
};

TYPED_TEST_SUITE(TensorToScalarSubstitutionTest, T2sSubTestDims);

// t2s -> t2s: subs(trace(X)+norm(X), trace(X), det(X)) -> det(X)+norm(X)
TYPED_TEST(TensorToScalarSubstitutionTest, T2sForT2s) {
  auto &X = this->X;

  auto trX = numsim::tenscas::trace(X);
  auto nX = numsim::tenscas::norm(X);
  auto detX = numsim::tenscas::det(X);

  auto expr = trX + nX;
  auto result = numsim::tenscas::substitute(expr, trX, detX);
  auto expected = detX + nX;
  EXPECT_TRUE(result == expected)
      << "Expected " << testcas::S(expected) << ", got: " << testcas::S(result);
}

// scalar -> scalar in t2s: subs(x+trace(X), x, y) -> y+trace(X) (via wrapper)
TYPED_TEST(TensorToScalarSubstitutionTest, ScalarInT2s) {
  auto &X = this->X;
  auto &x = this->x;
  auto &y = this->y;

  auto trX = numsim::tenscas::trace(X);
  auto expr = x + trX;
  auto result = numsim::tenscas::substitute(expr, x, y);
  auto expected = y + trX;
  EXPECT_TRUE(result == expected)
      << "Expected " << testcas::S(expected) << ", got: " << testcas::S(result);
}

// tensor -> tensor in t2s: subs(trace(X), X, Y) -> trace(Y)
TYPED_TEST(TensorToScalarSubstitutionTest, TensorInT2s) {
  auto &X = this->X;
  auto &Y = this->Y;

  auto expr = numsim::tenscas::trace(X);
  auto result = numsim::tenscas::substitute(expr, X, Y);
  auto expected = numsim::tenscas::trace(Y);
  EXPECT_TRUE(result == expected)
      << "Expected " << testcas::S(expected) << ", got: " << testcas::S(result);
}

// A t2s needle inside a tensor child must be reachable: the tensor subtree of
// trace() carries the t2s factor.
TYPED_TEST(TensorToScalarSubstitutionTest, T2sNeedleInsideTensorChild) {
  auto &X = this->X;
  auto &Y = this->Y;

  auto trX = numsim::tenscas::trace(X);
  auto trY = numsim::tenscas::trace(Y);

  auto expr = numsim::tenscas::trace(trX * Y);
  auto result = numsim::tenscas::substitute(expr, trX, trY);
  auto expected = numsim::tenscas::trace(trY * Y);
  EXPECT_TRUE(result == expected)
      << "Expected " << testcas::S(expected) << ", got: " << testcas::S(result);
}

// Same, with the needle in the t2s condition of a tensor if_then_else.
TYPED_TEST(TensorToScalarSubstitutionTest, T2sNeedleInsideTensorIfThenElse) {
  auto &X = this->X;
  auto &Y = this->Y;

  auto trX = numsim::tenscas::trace(X);
  auto detX = numsim::tenscas::det(X);

  auto expr = numsim::tenscas::trace(numsim::tenscas::if_then_else(trX, X, Y));
  auto result = numsim::tenscas::substitute(expr, trX, detX);
  auto expected =
      numsim::tenscas::trace(numsim::tenscas::if_then_else(detX, X, Y));
  EXPECT_TRUE(result == expected)
      << "Expected " << testcas::S(expected) << ", got: " << testcas::S(result);
}

// Substitution rebuilds through the eigenvalue node, preserving the index.
TYPED_TEST(TensorToScalarSubstitutionTest, EigenvalueTensorSub) {
  auto &X = this->X;
  auto &Y = this->Y;

  // eigendecomposition is dim-2/3 only.
  if constexpr (TestFixture::Dim == 1)
    return;

  auto expr = numsim::tenscas::eigen_decomposition(X).value(0);
  auto result = numsim::tenscas::substitute(expr, X, Y);
  auto expected = numsim::tenscas::eigen_decomposition(Y).value(0);
  EXPECT_TRUE(result == expected)
      << "Expected " << testcas::S(expected) << ", got: " << testcas::S(result);
}

#endif // TENSORTOSCALARSUBSTITUTIONTEST_H
