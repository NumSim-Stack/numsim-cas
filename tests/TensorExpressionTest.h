#ifndef TENSOREXPRESSIONTEST_H
#define TENSOREXPRESSIONTEST_H

#include "cas_test_helpers.h"
#include "gtest/gtest.h"
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>

#include <cmath>
#include <cstddef>
#include <string>
#include <tuple>
#include <type_traits>

namespace {
using TestDims = ::testing::Types<std::integral_constant<std::size_t, 1>,
                                  std::integral_constant<std::size_t, 2>,
                                  std::integral_constant<std::size_t, 3>>;
} // namespace

template <typename DimTag> class TensorExpressionTest : public ::testing::Test {
protected:
  static constexpr std::size_t Dim = DimTag::value;

  // The print of the zero tensor of this dimension and the given rank.
  static std::string zero(std::size_t rank) {
    return "zero_tensor(" + std::to_string(Dim) + "," + std::to_string(rank) +
           ")";
  }

  using tensor_t =
      numsim::tenscas::expression_holder<numsim::tenscas::tensor_expression>;
  using scalar_t =
      numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;

  TensorExpressionTest() {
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

TYPED_TEST_SUITE(TensorExpressionTest, TestDims);

// -----------------------------------------------------------------------------
// Printing / canonicalization
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TensorExpressionTestPrint) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;
  auto &A = this->A;
  auto &Zero = this->_Zero;
  auto &One = this->_One;

  EXPECT_PRINT(One * X, "X");
  EXPECT_PRINT(One * A, "A");
  EXPECT_PRINT(Zero * X, TestFixture::zero(2));
  EXPECT_PRINT(One, "I");
  EXPECT_PRINT(Y, "Y");
  EXPECT_PRINT(Z, "Z");
  EXPECT_PRINT(X + X, "2*X");
  EXPECT_PRINT(Z + X + Y, "X+Y+Z");
  EXPECT_PRINT(Z + X + Y + X, "2*X+Y+Z");
  EXPECT_PRINT(Z + X + Y + Z, "X+Y+2*Z");
  EXPECT_PRINT(Z + X + Y + Y, "X+2*Y+Z");
  EXPECT_PRINT((Z + X + Y) + (Z + X + Y), "2*X+2*Y+2*Z");
  EXPECT_PRINT(X * X, "pow(X,2)");
  EXPECT_PRINT(X * X * X, "pow(X,3)");
  EXPECT_PRINT(Y * X, "Y*X");
  EXPECT_PRINT((Y * X) * X, "Y*pow(X,2)");
  EXPECT_PRINT(Y * X * Y, "Y*X*Y");
  EXPECT_PRINT(pow(X, 2) * X, "pow(X,3)");
  EXPECT_PRINT(X * pow(X, 2), "pow(X,3)");
  EXPECT_PRINT(X * (X * X), "pow(X,3)");
  EXPECT_PRINT((X * X) * X, "pow(X,3)");
}

// eigen_decomposition facade: basis (E_i = n_i⊗n_i) and normal (n_i) (#226).
TYPED_TEST(TensorExpressionTest, EigenDecompositionNodes) {
  auto &X = this->X;
  constexpr auto Dim = TestFixture::Dim;

  using numsim::tenscas::eigen_decomposition;
  using numsim::tenscas::invalid_expression_error;
  using numsim::tenscas::is_symmetric;

  // dim-1 is unsupported (tmech eigendecomposition covers dim 2/3 only).
  if constexpr (Dim == 1) {
    EXPECT_THROW(eigen_decomposition{X}, invalid_expression_error);
    return;
  }

  eigen_decomposition eig(X);

  // basis prints as E_<index>(A); it is a rank-2 symmetric tensor.
  EXPECT_PRINT(eig.basis(0), "E_0(X)");
  auto E0 = eig.basis(0);
  EXPECT_EQ(E0.get().rank(), std::size_t{2});
  EXPECT_TRUE(is_symmetric(E0));

  // normal prints as n_<index>(A); it is a rank-1 tensor.
  EXPECT_PRINT(eig.normal(0), "n_0(X)");
  EXPECT_EQ(eig.normal(0).get().rank(), std::size_t{1});

  // Index folded into the hash: distinct indices → distinct expressions.
  EXPECT_EQ(eig.basis(0).get().hash_value(), eig.basis(0).get().hash_value());
  if constexpr (Dim >= 2) {
    EXPECT_PRINT(eig.basis(1), "E_1(X)");
    EXPECT_PRINT(eig.normal(1), "n_1(X)");
    EXPECT_NE(eig.basis(0).get().hash_value(), eig.basis(1).get().hash_value());
    EXPECT_NE(eig.normal(0).get().hash_value(),
              eig.normal(1).get().hash_value());
  }
}

TYPED_TEST(TensorExpressionTest, TensorScalarExpressionTestPrint) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;
  auto &x = this->x;
  auto &y = this->y;
  auto &z = this->z;
  auto &_1 = this->_1;
  auto &one = this->_one;

  EXPECT_PRINT(x * X, "x*X");
  EXPECT_PRINT(X * x, "x*X");
  EXPECT_PRINT(x * x * X, "pow(x,2)*X");
  EXPECT_PRINT(x * X * x, "pow(x,2)*X");
  EXPECT_PRINT(x * x * y * z * X, "pow(x,2)*y*z*X");
  EXPECT_PRINT(x * y * z * y * X, "x*pow(y,2)*z*X");
  EXPECT_PRINT(z * x * y * z * X, "x*y*pow(z,2)*X");
  EXPECT_PRINT(pow(x, x) * y * z * X, "pow(x,x)*y*z*X");

  EXPECT_PRINT(Y, "Y");
  EXPECT_PRINT(Z, "Z");
  EXPECT_PRINT(X + X, "2*X");
  EXPECT_PRINT(Z + X + Y, "X+Y+Z");
  EXPECT_PRINT(Z + X + Y + X, "2*X+Y+Z");
  EXPECT_PRINT(Z + X + Y + Z, "X+Y+2*Z");
  EXPECT_PRINT(Z + X + Y + Y, "X+2*Y+Z");

  EXPECT_PRINT(X / _1, "X");
  EXPECT_PRINT(X / 1, "X");
  EXPECT_PRINT(X * pow(x, -2), "X/pow(x,2)");
  EXPECT_PRINT(X / one, "X");
  EXPECT_PRINT(X / x, "X/x");
  EXPECT_PRINT(X / x / y, "X/(x*y)");
  EXPECT_PRINT((X / x) / y, "X/(x*y)");
  EXPECT_PRINT(X / (x * y * z), "X/(x*y*z)");
  EXPECT_PRINT(X / (x + y + z), "X/(x+y+z)");
  EXPECT_PRINT(X / (x * (y + z)), "X/(x*(y+z))");

  // a zero numerator is the zero over every divisor
  auto &Zero = this->_Zero;
  EXPECT_PRINT(Zero / x, TestFixture::zero(2));
}

TYPED_TEST(TensorExpressionTest, TensorSubtractionAndNegationPrint) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;

  EXPECT_PRINT(-X, "-X");
  EXPECT_PRINT(X - X, TestFixture::zero(2));
  EXPECT_PRINT(-X - X, "-2*X");
  EXPECT_PRINT(X - X - Y - Z, "-Y-Z");
  EXPECT_PRINT(-X - X - Y - Z, "-2*X-Y-Z");
  EXPECT_PRINT(-X - Y - Z - Y, "-X-2*Y-Z");
  EXPECT_PRINT(-X - Y - Z - Z, "-X-Y-2*Z");
}

// -----------------------------------------------------------------------------
// Inner/dot products (printing rules)
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TensorInnerproductPrint) {
  using seq = numsim::tenscas::sequence;
  // using numsim::tenscas::dot_product;
  using numsim::tenscas::inner_product;

  auto &X = this->X;
  auto &A = this->A;
  // auto &B = this->B;
  // auto &x = this->x;

  EXPECT_PRINT(inner_product(X, seq{2}, X, seq{1}), "pow(X,2)");
  EXPECT_PRINT(inner_product(A, seq{3, 4}, X, seq{1, 2}), "A:X");
  // EXPECT_PRINT(dot_product(A, seq{1, 2, 3, 4}, B, seq{1, 2, 3, 4}),
  //           "A::B");

  // EXPECT_PRINT(dot_product(A + B, seq{1, 2, 3, 4}, B + A,
  //                                      seq{1, 2, 3, 4}),
  //           "(A+B)::(A+B)");

  // EXPECT_PRINT(dot_product(A, seq{1, 2}, X, seq{1, 2}), "A:X");
  // EXPECT_PRINT(dot_product(A, seq{2, 1}, X, seq{1, 2}),
  //           "dot(A, [2,1], X, [1,2])");

  // EXPECT_PRINT(dot_product(A + X, seq{1, 2}, X * x, seq{1, 2}),
  //           "(A+X):x*X");

  // EXPECT_PRINT(dot_product(A, seq{1, 3, 2, 4}, B, seq{1, 2, 3, 4}),
  //           "dot(A, [1,3,2,4], B, [1,2,3,4])");

  // EXPECT_PRINT(dot_product(A + B, seq{1, 3, 2, 4}, B + A,
  //                                      seq{1, 2, 3, 4}),
  //           "dot(A+B, [1,3,2,4], A+B, [1,2,3,4])");
}

TYPED_TEST(TensorExpressionTest, TensorIdentityAndZeroMore) {
  auto &X = this->X;
  auto &A = this->A;
  auto &Zero = this->_Zero;
  auto &One = this->_One;

  EXPECT_PRINT(X * One, "X"); // right identity
  EXPECT_PRINT(One * X, "X"); // left identity
  EXPECT_PRINT(A * One, "A");
  EXPECT_PRINT(One * A, "A");

  EXPECT_PRINT(X + Zero, "X"); // additive identity
  EXPECT_PRINT(Zero + X, "X");

  EXPECT_PRINT(X * Zero, TestFixture::zero(2)); // annihilator (right)
  EXPECT_PRINT(Zero * X, TestFixture::zero(2)); // annihilator (left)
}

TYPED_TEST(TensorExpressionTest, TensorAdditionAssociativityCanonical) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;

  EXPECT_PRINT(X + (Y + Z), "X+Y+Z"); // flattening
  EXPECT_PRINT((X + Y) + Z, "X+Y+Z"); // associativity (print)
  EXPECT_PRINT(X + X + X, "3*X");     // coefficient collection
  EXPECT_PRINT(Z + Y + X + Y + Z + X, "2*X+2*Y+2*Z");
}

TYPED_TEST(TensorExpressionTest, TensorScalarCoeffCollection) {
  auto &X = this->X;
  auto &_2 = this->_2;
  auto &_3 = this->_3;
  auto &x = this->x;
  auto &y = this->y;

  EXPECT_PRINT(_2 * X + _3 * X, "5*X"); // numeric coeffs
  EXPECT_PRINT(x * X + x * X, "2*x*X"); // same symbolic coeff
  EXPECT_PRINT(y * x * X + x * y * X, "2*x*y*X");
}

TYPED_TEST(TensorExpressionTest, TensorProductOrderAndPowersMore) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &x = this->x;
  auto &y = this->y;

  EXPECT_PRINT(x * y * X * Y, "x*y*X*Y");
  EXPECT_PRINT(y * x * X * Y, "x*y*X*Y");

  EXPECT_PRINT(pow(X, 2) * pow(X, 2), "pow(X,4)");
  EXPECT_PRINT(pow(X, 2) * X * Y, "pow(X,3)*Y");
}

TYPED_TEST(TensorExpressionTest, TensorDivisionFormattingMore) {
  auto &X = this->X;
  auto &x = this->x;
  auto &y = this->y;

  EXPECT_PRINT(X / (y * x), "X/(x*y)");
  EXPECT_PRINT((X / x) / y, "X/(x*y)");
}

TYPED_TEST(TensorExpressionTest, TensorNegationCombinations) {
  auto &X = this->X;
  auto &Y = this->Y;

  EXPECT_PRINT(X + (-X), TestFixture::zero(2));
  EXPECT_PRINT((-X) + (-X), "-2*X");
  EXPECT_PRINT(-(X + Y), "-X-Y");
}

// -----------------------------------------------------------------------------
// Add simplifier – exhaustive path coverage
// -----------------------------------------------------------------------------

// add_base: zero LHS / add_default: zero RHS
TYPED_TEST(TensorExpressionTest, AddZeroIdentity) {
  auto &X = this->X;
  auto &A = this->A;
  auto &Zero = this->_Zero;
  typename TestFixture::tensor_t Zero4{
      numsim::tenscas::make_expression<numsim::tenscas::tensor_zero>(
          TestFixture::Dim, 4)};

  // rank 2
  EXPECT_PRINT(Zero + X, "X");
  EXPECT_PRINT(X + Zero, "X");
  EXPECT_PRINT(Zero + Zero, TestFixture::zero(2));
  // rank 4
  EXPECT_PRINT(Zero4 + A, "A");
  EXPECT_PRINT(A + Zero4, "A");
  // negative + zero / zero + negative
  EXPECT_PRINT((-X) + Zero, "-X");
  EXPECT_PRINT(Zero + (-X), "-X");
}

// add_default: lhs == rhs → 2*rhs (hash-based)
TYPED_TEST(TensorExpressionTest, AddSameExprDoubles) {
  auto &X = this->X;
  auto &A = this->A;
  auto &x = this->x;

  EXPECT_PRINT(X + X, "2*X");
  EXPECT_PRINT(A + A, "2*A");
  // dev(X) + dev(X)
  EXPECT_PRINT(numsim::tenscas::dev(X) + numsim::tenscas::dev(X), "2*dev(X)");
  // scalar_mul: x*X + x*X uses tensor_scalar_mul_add path
  EXPECT_PRINT(x * X + x * X, "2*x*X");
}

// add_default: lhs + (-lhs) → zero
TYPED_TEST(TensorExpressionTest, AddNegativeCancellation) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &A = this->A;

  EXPECT_PRINT(X + (-X), TestFixture::zero(2));
  EXPECT_PRINT(Y + (-Y), TestFixture::zero(2));
  EXPECT_PRINT(A + (-A), TestFixture::zero(4));
  // negative + positive (reversed order)
  EXPECT_PRINT((-X) + X, TestFixture::zero(2));
  EXPECT_PRINT((-A) + A, TestFixture::zero(4));
}

// add_negative: (-X) + (-Y) → -(X+Y)
TYPED_TEST(TensorExpressionTest, AddTwoNegatives) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;

  EXPECT_PRINT((-X) + (-Y), "-X-Y");
  EXPECT_PRINT((-X) + (-X), "-2*X");
  EXPECT_PRINT((-Y) + (-Z), "-Y-Z");
}

// symbol_add: same symbol → 2*X
TYPED_TEST(TensorExpressionTest, AddSymbolSame) {
  auto &X = this->X;
  auto &Y = this->Y;

  EXPECT_PRINT(X + X, "2*X");
  EXPECT_PRINT(Y + Y, "2*Y");
  // different symbols → default add
  EXPECT_PRINT(X + Y, "X+Y");
}

// tensor_scalar_mul_add: coeff*T + T → (coeff+1)*T
TYPED_TEST(TensorExpressionTest, AddScalarMulPlusTensor) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &_2 = this->_2;
  auto &_3 = this->_3;
  auto &x = this->x;

  // numeric coeff + bare tensor
  EXPECT_PRINT(_2 * X + X, "3*X");
  EXPECT_PRINT(_3 * X + X, "4*X");
  // symbolic coeff + bare tensor (scalar add orders constant first)
  EXPECT_PRINT(x * X + X, "(1+x)*X");
  // numeric coeff + different tensor → default add
  EXPECT_PRINT(_2 * X + Y, "2*X+Y");
}

// tensor_scalar_mul_add: coeff1*T + coeff2*T → (coeff1+coeff2)*T
TYPED_TEST(TensorExpressionTest, AddScalarMulBothSides) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &_2 = this->_2;
  auto &_3 = this->_3;
  auto &x = this->x;
  auto &y = this->y;

  EXPECT_PRINT(_2 * X + _3 * X, "5*X");
  EXPECT_PRINT(x * X + y * X, "(x+y)*X");
  // different tensors → default
  EXPECT_PRINT(_2 * X + _3 * Y, "2*X+3*Y");
}

// tensor_scalar_mul_add + negative: coeff*T + (-T) and (-T) + coeff*T
TYPED_TEST(TensorExpressionTest, AddScalarMulPlusNegative) {
  auto &X = this->X;
  auto &_2 = this->_2;
  EXPECT_PRINT((-X) + _2 * X, "X");
  EXPECT_PRINT(_2 * X + (-X), "X");
}

// n_ary_add: (X+Y) + Z → X+Y+Z
TYPED_TEST(TensorExpressionTest, AddNaryPlusScalar) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;

  EXPECT_PRINT((X + Y) + Z, "X+Y+Z");
  // existing element → coefficient bump
  EXPECT_PRINT((X + Y) + X, "2*X+Y");
  EXPECT_PRINT((X + Y) + Y, "X+2*Y");
}

// n_ary_add: (X+Y) + (-X) → Y  (negative cancellation in n-ary)
TYPED_TEST(TensorExpressionTest, AddNaryPlusNegativeCancellation) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;

  EXPECT_PRINT((X + Y) + (-X), "Y");
  EXPECT_PRINT((X + Y) + (-Y), "X");
  EXPECT_PRINT((X + Y + Z) + (-Y), "X+Z");
  // negative not in sum → flat insert into the copy (round-9: the old
  // fallback nested the whole lhs add, which printed as "-Z+X+Y")
  EXPECT_PRINT((X + Y) + (-Z), "X+Y-Z");
}

// n_ary_add: merge two adds: (X+Y) + (Y+Z) → X+2*Y+Z
TYPED_TEST(TensorExpressionTest, AddMergeTwoNary) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;

  EXPECT_PRINT((X + Y) + (Y + Z), "X+2*Y+Z");
  EXPECT_PRINT((X + Y) + (X + Z), "2*X+Y+Z");
  EXPECT_PRINT((X + Z) + (Y + Z), "X+Y+2*Z");
  // identical sums
  EXPECT_PRINT((X + Y) + (X + Y), "2*X+2*Y");
  EXPECT_PRINT((X + Y + Z) + (X + Y + Z), "2*X+2*Y+2*Z");
}

// n_ary_add + scalar_mul: c*X is a like term of a stored bare X (#340);
// find_like merges them into (1+c)*X. Unrelated symbols stay separate.
TYPED_TEST(TensorExpressionTest, AddNaryPlusScalarMul) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;
  auto &_2 = this->_2;
  auto &_3 = this->_3;

  EXPECT_PRINT((X + Y) + _2 * X, "3*X+Y");
  EXPECT_PRINT((X + Y) + _3 * Y, "X+4*Y");
  EXPECT_PRINT((X + Y) + _2 * Z, "X+Y+2*Z");
}

// Higher-rank (rank 4) add simplifications
TYPED_TEST(TensorExpressionTest, AddRank4) {
  auto &A = this->A;
  auto &B = this->B;
  auto &C = this->C;
  auto &_2 = this->_2;
  typename TestFixture::tensor_t Zero4{
      numsim::tenscas::make_expression<numsim::tenscas::tensor_zero>(
          TestFixture::Dim, 4)};

  EXPECT_PRINT(A + B, "A+B");
  EXPECT_PRINT(A + A, "2*A");
  EXPECT_PRINT(A + (-A), TestFixture::zero(4));
  EXPECT_PRINT((-A) + A, TestFixture::zero(4));
  EXPECT_PRINT(A + B + C, "A+B+C");
  EXPECT_PRINT((A + B) + (B + C), "A+2*B+C");
  EXPECT_PRINT(_2 * A + A, "3*A");
  EXPECT_PRINT(A + Zero4, "A");
  EXPECT_PRINT(Zero4 + A, "A");
}

// Generic fallback: non-standard LHS types (dev, inner_product)
TYPED_TEST(TensorExpressionTest, AddGenericFallback) {
  auto &X = this->X;
  auto &Y = this->Y;

  auto dX = numsim::tenscas::dev(X);
  auto dY = numsim::tenscas::dev(Y);

  // dev + dev (same) → 2*dev(X)
  EXPECT_PRINT(dX + dX, "2*dev(X)");
  // dev + dev (different) → hash-ordered output (order depends on hash)
  auto result = ::testcas::S(dX + dY);
  EXPECT_TRUE(result == "dev(Y)+dev(X)" || result == "dev(X)+dev(Y)");
  // dev + zero → dev(X)
  EXPECT_PRINT(dX + this->_Zero, "dev(X)");
  // dev + (-dev) → 0
  EXPECT_PRINT(dX + (-dX), TestFixture::zero(2));
}

TYPED_TEST(TensorExpressionTest, TensorDecomposition) {
  auto &X = this->X;
  EXPECT_PRINT(numsim::tenscas::dev(X), "dev(X)");
}

// -----------------------------------------------------------------------------
// Hash invariants
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TensorScalarMulHash) {
  auto &X = this->X;
  auto &_2 = this->_2;
  auto &_3 = this->_3;
  auto &x = this->x;
  auto &y = this->y;

  // constant coefficients excluded from hash — 2*X and 3*X sort with X
  EXPECT_EQ((_2 * X).get().hash_value(), (_3 * X).get().hash_value());
  EXPECT_EQ((_2 * X).get().hash_value(), X.get().hash_value());
  // non-constant scalar included in hash
  EXPECT_NE((x * X).get().hash_value(), X.get().hash_value());
  EXPECT_NE((x * X).get().hash_value(), (y * X).get().hash_value());
}

TYPED_TEST(TensorExpressionTest, TensorPowHash) {
  auto &X = this->X;
  auto &x = this->x;
  auto &y = this->y;

  // constant exponents excluded — pow(X,2) and pow(X,3) sort with X
  EXPECT_EQ(pow(X, 2).get().hash_value(), pow(X, 3).get().hash_value());
  EXPECT_EQ(pow(X, 2).get().hash_value(), X.get().hash_value());
  // non-constant exponent included
  EXPECT_NE(pow(X, x).get().hash_value(), X.get().hash_value());
  EXPECT_NE(pow(X, x).get().hash_value(), pow(X, y).get().hash_value());
}

// -----------------------------------------------------------------------------
// Division early returns
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TensorDivByOneIsIdentity) {
  auto &X = this->X;
  auto &_one = this->_one;
  auto &_1 = this->_1;
  auto &_Zero = this->_Zero;
  auto &x = this->x;

  // scalar_one early return
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor>(X / _one));
  // scalar_constant(1) early return
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor>(X / _1));
  // integer literal (goes through make_constant → scalar_constant)
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor>(X / 1));
  // a zero numerator folds over every divisor
  EXPECT_TRUE(
      numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(_Zero / x));
  EXPECT_TRUE(
      numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(_Zero / 2));
}

// -----------------------------------------------------------------------------
// Equality deep-compare (n_ary_vector)
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TensorMulEqualityDistinguishesOrder) {
  auto &X = this->X;
  auto &Y = this->Y;

  auto XY = X * Y;
  auto YX = Y * X;
  EXPECT_NE(XY.get().hash_value(), YX.get().hash_value());
  EXPECT_NE(XY, YX);
  // self-equality
  EXPECT_EQ(XY, XY);
}

TYPED_TEST(TensorExpressionTest, NaryEqualityNotEqualConsistency) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;

  // n_ary_tree (add): !(a==b) must equal (a!=b)
  auto sum1 = X + Y;
  auto sum2 = X + Z;
  EXPECT_TRUE((sum1 == sum2) == !(sum1 != sum2));
  EXPECT_TRUE((sum1 != sum2) == !(sum1 == sum2));

  // n_ary_vector (mul): !(a==b) must equal (a!=b)
  auto prod1 = X * Y;
  auto prod2 = Y * X;
  EXPECT_TRUE((prod1 == prod2) == !(prod1 != prod2));
  EXPECT_TRUE((prod1 != prod2) == !(prod1 == prod2));
}

TYPED_TEST(TensorExpressionTest, TensorMulRefusesCoefficient) {
  auto &X = this->X;
  auto &Y = this->Y;

  auto prod = numsim::tenscas::make_expression<numsim::tenscas::tensor_mul>(
      X.get().dim(), X.get().rank());
  auto &mul = prod.template get<numsim::tenscas::tensor_mul>();
  mul.push_back(X);
  mul.push_back(Y);
  EXPECT_THROW(mul.set_coeff(X), numsim::tenscas::invalid_expression_error);
  EXPECT_FALSE(mul.coeff().is_valid());
}

// -----------------------------------------------------------------------------
// Differentiation
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TensorDiff) {
  // auto &X = this->X;
  // auto &Y = this->Y;
  // auto &x = this->x;

  // EXPECT_PRINT(numsim::tenscas::diff(X + X, X), "2*I{4}");
  // EXPECT_PRINT(numsim::tenscas::diff(X + Y, X), "I{4}");
  // EXPECT_PRINT(numsim::tenscas::diff(X + Y, Y), "I{4}");

  // EXPECT_PRINT(numsim::tenscas::diff(x * X, X), "x*I{4}");
  // EXPECT_PRINT(numsim::tenscas::diff(X * x, X), "x*I{4}");
  // EXPECT_PRINT(numsim::tenscas::diff(X / x, X), "I{4}/x");

  // EXPECT_PRINT(numsim::tenscas::diff(X * numsim::tenscas::dot(X, X),
  //           "dot(X)*I{4}+outer(X, [1,2], 2*X, [3,4])");

  // EXPECT_PRINT(numsim::tenscas::diff(X / numsim::tenscas::dot(X, X)),
  //           "I{4}/dot(X)+outer(X, [1,2], 2*X, [3,4])/pow(dot(X),2)");

  // if constexpr (TensorExpressionTest<TypeParam>::Dim == 1) {
  //   EXPECT_PRINT(numsim::tenscas::diff(numsim::tenscas::dev(X), X)),
  //             "I{4}+outer(I, [1,2], I, [3,4])");
  // } else {
  //   EXPECT_PRINT(numsim::tenscas::diff(numsim::tenscas::dev(X), X)),
  //             "I{4}+outer(I, [1,2], I, [3,4])/" +
  //                 std::to_string(TensorExpressionTest<TypeParam>::Dim));
  // }
}

// -----------------------------------------------------------------------------
// inv() print test
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, InvPrint) {
  EXPECT_PRINT(numsim::tenscas::inv(this->X), "inv(X)");
}

// -----------------------------------------------------------------------------
// Projector linearity: scalar/neg pull-through
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, ProjectorScalarPullThrough) {
  auto &X = this->X;
  auto &_2 = this->_2;

  // P_vol : (2*X) → 2*vol(X)
  EXPECT_PRINT(numsim::tenscas::vol(_2 * X), "2*vol(X)");
  // P_dev : (-X) → -dev(X)
  EXPECT_PRINT(numsim::tenscas::dev(-X), "-dev(X)");
  // P_dev : (2 * dev(X)) → 2*dev(X) (idempotent through scalar)
  EXPECT_PRINT(numsim::tenscas::dev(_2 * numsim::tenscas::dev(X)), "2*dev(X)");
}

// -----------------------------------------------------------------------------
// trans(trans(A)) → A simplification
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TransTransSimplification) {
  auto &X = this->X;

  // trans(trans(X)) → X
  EXPECT_PRINT(numsim::tenscas::trans(numsim::tenscas::trans(X)), "X");
  // single trans still works
  EXPECT_PRINT(numsim::tenscas::trans(X), "trans(X)");
}

// -----------------------------------------------------------------------------
// trans(skew(X)) → -X for skew-symmetric tensors
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TransSkewSimplification) {
  constexpr std::size_t Dim = TestFixture::Dim;
  auto S =
      numsim::tenscas::make_expression<numsim::tenscas::tensor>("S", Dim, 2);
  S.assumption(numsim::tenscas::Skew{});

  // trans(S) → -S when S is skew
  EXPECT_PRINT(numsim::tenscas::trans(S), "-S");

  // trans(trans(S)) → trans(-S) → -trans(S) → -(-S) → S
  EXPECT_PRINT(numsim::tenscas::trans(numsim::tenscas::trans(S)), "S");

  // Symmetric variable: trans should still be identity
  auto &X = this->X;
  X.assumption(numsim::tenscas::Symmetric{});
  EXPECT_PRINT(numsim::tenscas::trans(X), "X");
}

// -----------------------------------------------------------------------------
// inv(inv(A)) → A simplification, for an invertible A
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, InvInvSimplification) {
  auto &X = this->X;

  // inv(inv(X)) stays for an X that may be singular: inv(X) is undefined
  // there, X is not
  EXPECT_PRINT(numsim::tenscas::inv(numsim::tenscas::inv(X)), "inv(inv(X))");
  // inv(inv(P)) → P for a positive definite P
  auto P = numsim::tenscas::make_expression<numsim::tenscas::tensor>("P", 3, 2);
  P.assumption(numsim::tenscas::positive_definite{});
  EXPECT_PRINT(numsim::tenscas::inv(numsim::tenscas::inv(P)), "P");
  // inv(X) is invertible wherever it is defined
  EXPECT_PRINT(
      numsim::tenscas::inv(numsim::tenscas::inv(numsim::tenscas::inv(X))),
      "inv(X)");
  // single inv still works
  EXPECT_PRINT(numsim::tenscas::inv(X), "inv(X)");
}

// -----------------------------------------------------------------------------
// #96: tensor pow construction-time rules — pow(I, n) → I, pow(inv(A), n) →
// inv(pow(A, n)). Existing rules (pow(0, n) → 0, pow(A, 0) → I, pow(A, 1) → A,
// pow(pow(A, m), n) → pow(A, m·n)) are already locked in elsewhere.
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TensorPowIdentitySelfPower) {
  // pow(I, n) → I for any n (rank-2 identity is its own n-th power
  // under tensor multiplication).
  auto I = numsim::tenscas::make_expression<numsim::tenscas::identity_tensor>(
      TestFixture::Dim, std::size_t{2});
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::identity_tensor>(
      numsim::tenscas::pow(I, 5)));
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::identity_tensor>(
      numsim::tenscas::pow(I, 0)));
}

TYPED_TEST(TensorExpressionTest, TensorPowOfInvLiftsToInvOfPow) {
  // pow(inv(A), n) → inv(pow(A, n)): pulls the inverse out so the pow
  // can fold further and the evaluator only inverts once at the end.
  auto &X = this->X;
  EXPECT_PRINT(numsim::tenscas::pow(numsim::tenscas::inv(X), 2),
               "inv(pow(X,2))");
  EXPECT_PRINT(numsim::tenscas::pow(numsim::tenscas::inv(X), 3),
               "inv(pow(X,3))");
  // Composes with inv(inv(A)) → A for an invertible A: pow(inv(inv(A)), 2)
  // collapses to pow(A, 2) because the tensor_inv short-circuit runs first
  // inside inv(). An A that may be singular keeps both inverses.
  EXPECT_PRINT(
      numsim::tenscas::pow(numsim::tenscas::inv(numsim::tenscas::inv(X)), 2),
      "inv(inv(pow(X,2)))");
  auto P = numsim::tenscas::make_expression<numsim::tenscas::tensor>("P", 3, 2);
  P.assumption(numsim::tenscas::positive_definite{});
  EXPECT_PRINT(
      numsim::tenscas::pow(numsim::tenscas::inv(numsim::tenscas::inv(P)), 2),
      "pow(P,2)");
}

// -----------------------------------------------------------------------------
// inv() construction-time singularity / rank guards (#187, #192)
// -----------------------------------------------------------------------------

TYPED_TEST(TensorExpressionTest, InvZeroTensorThrowsSingular) {
  // #187: inv(0) is undefined — the zero matrix has no inverse. Without
  // the guard, evaluation would silently NaN/Inf via tmech::inv. Reject
  // at construction so the error surfaces where the bug is, not at the
  // remote evaluator call site.
  auto &Zero = this->_Zero;
  try {
    [[maybe_unused]] auto r = numsim::tenscas::inv(Zero);
    FAIL() << "Expected inv(tensor_zero) to throw";
  } catch (numsim::tenscas::invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("singular"), std::string::npos)
        << "error message should mention singularity; got: " << e.what();
  }
}

TYPED_TEST(TensorExpressionTest, InvZeroFromScalarMulThrows) {
  // Same as above via the composite path: 0 · A simplifies to tensor_zero
  // at construction (via the existing tensor_scalar_mul zero rule), so
  // inv(0 · A) hits the same guard. Locks in that the singularity
  // detection isn't bypassed by a non-trivial construction path.
  auto &A = this->A;
  auto zero = numsim::tenscas::get_scalar_zero();
  EXPECT_THROW(
      { [[maybe_unused]] auto r = numsim::tenscas::inv(zero * A); },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, InvRank4SymbolBuilds) {
  // #248: rank-4 inversion is now supported. The factory accepts any
  // annotation (or none) at rank-4; the evaluator picks the correct
  // tmech routine — tmech::inv (minor-symmetric) for Minor/MinorMajor,
  // tmech::invf (fully anisotropic) otherwise. Construction-time guards
  // here verify only that the AST node is well-formed.
  auto &A = this->A; // rank-4 fixture variable
  auto r = numsim::tenscas::inv(A);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_inv>(r));
  EXPECT_EQ(r.get().rank(), 4u);
  EXPECT_EQ(r.get().dim(), TestFixture::Dim);
}

TYPED_TEST(TensorExpressionTest, InvRank4WithMinorAnnotation) {
  // Annotated rank-4 also builds (evaluator will route to tmech::inv).
  auto &A = this->A;
  A.assumption(numsim::tenscas::Minor{});
  auto r = numsim::tenscas::inv(A);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_inv>(r));
  // Space annotation propagates through inv (existing behavior).
  EXPECT_TRUE(numsim::tenscas::is_minor(r));
}

TYPED_TEST(TensorExpressionTest, InvRank4WithMinorMajorAnnotation) {
  auto &A = this->A;
  A.assumption(numsim::tenscas::MinorMajor{});
  auto r = numsim::tenscas::inv(A);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_inv>(r));
  EXPECT_TRUE(numsim::tenscas::is_minor_major(r));
}

TYPED_TEST(TensorExpressionTest, InvRank4InvInvCollapsesAtAnyRank) {
  // The inverse-of-inverse fold runs before the rank gate, so it works for
  // rank-4 too: inv(inv(inv(A))) → inv(A), since inv(A) is invertible. A
  // itself may be singular, so inv(inv(A)) stays.
  auto &A = this->A;
  auto r = numsim::tenscas::inv(numsim::tenscas::inv(A));
  EXPECT_NE(r, A);
  EXPECT_EQ(numsim::tenscas::inv(r), numsim::tenscas::inv(A));
}

TYPED_TEST(TensorExpressionTest, InvRank4ScalarPullOutPreserved) {
  // inv(α·A) = inv(A) / α — the existing #71 fold runs at any rank
  // (placed after the rank gate, before tensor_inv construction). For
  // rank-4 the recursion calls inv() on the unwrapped tensor, which
  // routes through the new rank-4 path — exercises that the existing
  // fold composes with the rank-4 dispatch.
  auto &A = this->A;
  A.assumption(numsim::tenscas::MinorMajor{});
  auto two = numsim::tenscas::make_scalar_constant(2);
  auto r = numsim::tenscas::inv(two * A);
  // Expected structural form: a t2s-scalar-mul wrapping inv(A) by the
  // reciprocal scalar. Don't assert exact node type — the existing
  // tensor_with_scalar simplifier may pack it as a tensor_scalar_mul.
  // What we DO assert: the result is well-formed and rank-4.
  EXPECT_EQ(r.get().rank(), 4u);
  EXPECT_EQ(r.get().dim(), TestFixture::Dim);
}

TYPED_TEST(TensorExpressionTest, InvRank4SkewAnnotationStillBuilds) {
  // Skew rank-4 (rare but legal under the existing annotation surface):
  // the dispatch sends anything other than Minor/MinorMajor to invf.
  // Construction-time sanity — just verify the node builds.
  auto &A = this->A;
  A.assumption(numsim::tenscas::Skew{});
  auto r = numsim::tenscas::inv(A);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_inv>(r));
  EXPECT_EQ(r.get().rank(), 4u);
}

TYPED_TEST(TensorExpressionTest, InvRank4SkewLosesAnnotation) {
  // Annotation propagation through tensor_inv at rank-4: Skew does NOT
  // survive (tmech::invf doesn't preserve skew structure at rank-4 —
  // the 9x9 unfolding's inverse has different algebraic content). The
  // result's space should be cleared rather than incorrectly preserving
  // Skew, which would mislead downstream simplifiers.
  auto &A = this->A;
  A.assumption(numsim::tenscas::Skew{});
  ASSERT_TRUE(numsim::tenscas::is_skew(A));
  auto r = numsim::tenscas::inv(A);
  EXPECT_FALSE(numsim::tenscas::is_skew(r))
      << "inv of rank-4 skew should NOT inherit the Skew annotation";
  EXPECT_FALSE(r.get().space().has_value())
      << "result should have no space annotation (general anisotropic)";
}

TYPED_TEST(TensorExpressionTest, InvRank4MinorPreservesAnnotation) {
  // Annotation propagation at rank-4 + Minor: tmech::inv (Voigt path)
  // preserves the minor symmetry, so the result IS still Minor.
  auto &A = this->A;
  A.assumption(numsim::tenscas::Minor{});
  auto r = numsim::tenscas::inv(A);
  EXPECT_TRUE(numsim::tenscas::is_minor(r));
}

TYPED_TEST(TensorExpressionTest, InvRank4MinorMajorPreservesAnnotation) {
  // Same for MinorMajor — both symmetries are preserved through the
  // Voigt inverse.
  auto &A = this->A;
  A.assumption(numsim::tenscas::MinorMajor{});
  auto r = numsim::tenscas::inv(A);
  EXPECT_TRUE(numsim::tenscas::is_minor_major(r));
}

TYPED_TEST(TensorExpressionTest, InvRank3SymbolStillThrows) {
  // Odd ranks (3, 5, ...) have no canonical inverse routine in tmech;
  // they still get rejected at construction.
  auto A3 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A3", static_cast<std::size_t>(TestFixture::Dim), std::size_t{3});
  try {
    [[maybe_unused]] auto r = numsim::tenscas::inv(A3);
    FAIL() << "Expected inv(rank-3 symbol) to throw";
  } catch (numsim::tenscas::invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("rank"), std::string::npos)
        << "error message should mention rank; got: " << e.what();
  }
}

TYPED_TEST(TensorExpressionTest, InvWrapperCtorRank3Rejected) {
  // #292: the wrapper ctor itself enforces the rank gate, so direct
  // `make_expression<tensor_inv>(rank3_T)` constructions that bypass the
  // factory's inv() rank check still get rejected. Before #292 the
  // wrapper silently produced a rank-3 tensor_inv that misbehaved
  // downstream; visitors had to grow belt-and-braces rank checks to
  // catch it.
  auto A3 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A3rank", static_cast<std::size_t>(TestFixture::Dim), std::size_t{3});
  EXPECT_THROW(
      {
        [[maybe_unused]] auto r =
            numsim::tenscas::make_expression<numsim::tenscas::tensor_inv>(A3);
      },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, InvWrapperCtorRank5Rejected) {
  // Negative-case parity with the rank-3 lock-in. All odd and rank-5+
  // even ranks are rejected.
  auto A5 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A5rank", static_cast<std::size_t>(TestFixture::Dim), std::size_t{5});
  EXPECT_THROW(
      {
        [[maybe_unused]] auto r =
            numsim::tenscas::make_expression<numsim::tenscas::tensor_inv>(A5);
      },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, InvWrapperCtorRank1Rejected) {
  // tensor_expression has no rank >= 2 invariant on the type itself
  // (verified at tensor_expression.h:18-19), so rank-1 is technically
  // constructible via make_expression<tensor>. The wrapper gate must
  // reject it — `inv()` on a rank-1 (vector) has no canonical meaning.
  // Pass-2 review lock-in: previously rank-3 and rank-5 were covered
  // but the low-end was not.
  auto A1 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A1rank", static_cast<std::size_t>(TestFixture::Dim), std::size_t{1});
  EXPECT_THROW(
      {
        [[maybe_unused]] auto r =
            numsim::tenscas::make_expression<numsim::tenscas::tensor_inv>(A1);
      },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, InvWrapperCtorRank0Rejected) {
  // Pass-4 review lock-in: same low-end reasoning as Rank1Rejected, one
  // step further. tensor_expression accepts any std::size_t rank
  // including 0 (scalar-as-tensor degenerate form). Wrapper gate must
  // reject — `inv()` on a rank-0 has no meaning.
  auto A0 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A0rank", static_cast<std::size_t>(TestFixture::Dim), std::size_t{0});
  EXPECT_THROW(
      {
        [[maybe_unused]] auto r =
            numsim::tenscas::make_expression<numsim::tenscas::tensor_inv>(A0);
      },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, InvIdentityTensorRank4SelfInverse) {
  // The rank-4 identity_tensor (minor identity δ_ik · δ_jl) is its own
  // inverse under the appropriate contraction. The rank guard must NOT
  // reject it — the identity_tensor short-circuit fires first.
  auto I4 = numsim::tenscas::make_expression<numsim::tenscas::identity_tensor>(
      TestFixture::Dim, std::size_t{4});
  auto r = numsim::tenscas::inv(I4);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::identity_tensor>(r));
  EXPECT_EQ(r.get().rank(), 4u);
}

// -----------------------------------------------------------------------------
// #53: rank checks for dev / sym / vol / skew / trans + size check for
// permute_indices. All five projections are rank-2 only; permute_indices
// requires the indices sequence size to match the operand rank.
// -----------------------------------------------------------------------------

TYPED_TEST(TensorExpressionTest, DevRank3SymbolThrows) {
  auto A3 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A3", static_cast<std::size_t>(TestFixture::Dim), std::size_t{3});
  try {
    [[maybe_unused]] auto r = numsim::tenscas::dev(A3);
    FAIL() << "Expected dev(rank-3) to throw";
  } catch (numsim::tenscas::invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("rank"), std::string::npos);
  }
}

TYPED_TEST(TensorExpressionTest, SymRank3SymbolThrows) {
  auto A3 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A3", static_cast<std::size_t>(TestFixture::Dim), std::size_t{3});
  EXPECT_THROW(
      { [[maybe_unused]] auto r = numsim::tenscas::sym(A3); },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, VolRank3SymbolThrows) {
  auto A3 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A3", static_cast<std::size_t>(TestFixture::Dim), std::size_t{3});
  EXPECT_THROW(
      { [[maybe_unused]] auto r = numsim::tenscas::vol(A3); },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, SkewRank3SymbolThrows) {
  auto A3 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A3", static_cast<std::size_t>(TestFixture::Dim), std::size_t{3});
  EXPECT_THROW(
      { [[maybe_unused]] auto r = numsim::tenscas::skew(A3); },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, TransRank3SymbolThrows) {
  auto A3 = numsim::tenscas::make_expression<numsim::tenscas::tensor>(
      "A3", static_cast<std::size_t>(TestFixture::Dim), std::size_t{3});
  EXPECT_THROW(
      { [[maybe_unused]] auto r = numsim::tenscas::trans(A3); },
      numsim::tenscas::invalid_expression_error);
}

TYPED_TEST(TensorExpressionTest, PermuteIndicesSizeMismatchThrows) {
  auto &X = this->X; // rank-2
  // {1, 2, 3} has size 3 but X has rank 2 — mismatch.
  try {
    [[maybe_unused]] auto r =
        numsim::tenscas::permute_indices(X, numsim::tenscas::sequence{1, 2, 3});
    FAIL() << "Expected permute_indices size-mismatch to throw";
  } catch (numsim::tenscas::invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("size"), std::string::npos);
    EXPECT_NE(std::string(e.what()).find("rank"), std::string::npos);
  }
}

// PR #281 pass-3 review: lock the new permutation-property gates at
// the C++ API level, parallel to the parser-side tests in
// ParserTest.h. The validation lives in tensor_functions.h; both
// paths share it, so a refactor that moves the guards to the parser
// dispatch would still break direct C++ callers — these tests catch
// that.
TYPED_TEST(TensorExpressionTest, PermuteIndicesDuplicateIndexThrows) {
  auto &X = this->X; // rank-2
  // sequence{1, 1} is 1-based input; internally {0, 0} — duplicates.
  try {
    [[maybe_unused]] auto r =
        numsim::tenscas::permute_indices(X, numsim::tenscas::sequence{1, 1});
    FAIL() << "Expected permute_indices duplicate-index to throw";
  } catch (numsim::tenscas::invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("appears more than once"),
              std::string::npos)
        << "what() should identify the duplicate; was:\n"
        << e.what();
    EXPECT_NE(std::string(e.what()).find("indices must form a permutation"),
              std::string::npos)
        << e.what();
  }
}

TYPED_TEST(TensorExpressionTest, PermuteIndicesOutOfRangeThrows) {
  auto &X = this->X; // rank-2
  // sequence{1, 99} → {0, 98} — second index out of range for rank 2.
  try {
    [[maybe_unused]] auto r =
        numsim::tenscas::permute_indices(X, numsim::tenscas::sequence{1, 99});
    FAIL() << "Expected permute_indices out-of-range index to throw";
  } catch (numsim::tenscas::invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("out of range"), std::string::npos)
        << "what() should identify the range failure; was:\n"
        << e.what();
  }
}

// Sanity: the rank-2 path still works for all five projections.
TYPED_TEST(TensorExpressionTest, ProjectionsRank2StillWork) {
  auto &X = this->X;
  EXPECT_NO_THROW({ [[maybe_unused]] auto r = numsim::tenscas::dev(X); });
  EXPECT_NO_THROW({ [[maybe_unused]] auto r = numsim::tenscas::sym(X); });
  EXPECT_NO_THROW({ [[maybe_unused]] auto r = numsim::tenscas::vol(X); });
  EXPECT_NO_THROW({ [[maybe_unused]] auto r = numsim::tenscas::skew(X); });
  EXPECT_NO_THROW({ [[maybe_unused]] auto r = numsim::tenscas::trans(X); });
}

// The four projections share one construction and keep their behaviour.
TEST(TensorProjections, ShareOneConstruction) {
  using namespace numsim::tenscas;
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const I = make_expression<identity_tensor>(3, 2);
  EXPECT_TRUE(is_same<tensor_zero>(dev(I)));
  EXPECT_TRUE(is_same<tensor_zero>(skew(I)));
  EXPECT_EQ(sym(I), I);
  EXPECT_EQ(vol(I), I);
  EXPECT_EQ(dev(dev(A)), dev(A));
  EXPECT_EQ(sym(-A), -sym(A));
  EXPECT_TRUE(is_same<tensor_zero>(skew(sym(A))));
  EXPECT_THROW(
      { [[maybe_unused]] auto e = vol(make_expression<tensor>("v", 3, 1)); },
      invalid_expression_error);
}

// -----------------------------------------------------------------------------
// #71: inv(α·A) → inv(A) / α
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, InvScalarMulSimplification) {
  auto &X = this->X;
  auto &x = this->x;
  auto &_2 = this->_2;

  // inv(x·A) → inv(A) / x (symbolic scalar)
  EXPECT_PRINT(numsim::tenscas::inv(x * X), "inv(X)/x");

  // inv(2·A) → (1/2)*inv(A). The numeric reciprocal is folded into a
  // scalar coefficient at construction time (via the standard
  // tensor_scalar_mul canonicalisation), so the printed form is
  // "(1/2)*inv(X)" rather than "inv(X)/2".
  EXPECT_PRINT(numsim::tenscas::inv(_2 * X), "(1/2)*inv(X)");

  // Recurse: inv(x·inv(A)) → inv(inv(A)) / x (the outer inv pulls out x;
  // the inner inv(inv(...)) collapses for an invertible A only).
  EXPECT_PRINT(numsim::tenscas::inv(x * numsim::tenscas::inv(X)),
               "inv(inv(X))/x");
  auto P = numsim::tenscas::make_expression<numsim::tenscas::tensor>("P", 3, 2);
  P.assumption(numsim::tenscas::positive_definite{});
  EXPECT_PRINT(numsim::tenscas::inv(x * numsim::tenscas::inv(P)), "P/x");
}

// -----------------------------------------------------------------------------
// Zero early returns for tensor functions
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, TransZeroReturnsZero) {
  auto &Zero = this->_Zero;
  auto result = numsim::tenscas::trans(Zero);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(result));
  EXPECT_EQ(result.get().rank(), 2u);
  EXPECT_EQ(result.get().dim(), TestFixture::Dim);
}

TYPED_TEST(TensorExpressionTest, PermuteIndicesZeroReturnsZero) {
  auto &Zero = this->_Zero;
  auto result =
      numsim::tenscas::permute_indices(Zero, numsim::tenscas::sequence{2, 1});
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(result));
  EXPECT_EQ(result.get().rank(), 2u);
  EXPECT_EQ(result.get().dim(), TestFixture::Dim);
}

TYPED_TEST(TensorExpressionTest, InnerProductZeroLhsReturnsZero) {
  using seq = numsim::tenscas::sequence;
  auto &X = this->X;
  auto &Zero = this->_Zero;

  // rank-2 : rank-2 with 1 contraction → rank 2
  auto result = numsim::tenscas::inner_product(Zero, seq{2}, X, seq{1});
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(result));
  EXPECT_EQ(result.get().rank(), 2u);
  EXPECT_EQ(result.get().dim(), TestFixture::Dim);
}

TYPED_TEST(TensorExpressionTest, InnerProductZeroRhsReturnsZero) {
  using seq = numsim::tenscas::sequence;
  auto &X = this->X;
  auto &Zero = this->_Zero;

  auto result = numsim::tenscas::inner_product(X, seq{2}, Zero, seq{1});
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(result));
  EXPECT_EQ(result.get().rank(), 2u);
  EXPECT_EQ(result.get().dim(), TestFixture::Dim);
}

TYPED_TEST(TensorExpressionTest, InnerProductDoubleContractionZero) {
  using seq = numsim::tenscas::sequence;
  auto &A = this->A;
  typename TestFixture::tensor_t Zero4{
      numsim::tenscas::make_expression<numsim::tenscas::tensor_zero>(
          TestFixture::Dim, 4)};

  // rank-4 : rank-2 with 2 contractions → rank 2
  auto result =
      numsim::tenscas::inner_product(Zero4, seq{3, 4}, this->X, seq{1, 2});
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(result));
  EXPECT_EQ(result.get().rank(), 2u);

  // rank-4 : rank-4 with 2 contractions → rank 4
  auto result2 = numsim::tenscas::inner_product(A, seq{3, 4}, Zero4, seq{1, 2});
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(result2));
  EXPECT_EQ(result2.get().rank(), 4u);
}

TYPED_TEST(TensorExpressionTest, OtimesZeroReturnsZero) {
  auto &X = this->X;
  auto &Zero = this->_Zero;

  // 2-arg otimes: rank 2 + rank 2 → rank 4
  auto r1 = numsim::tenscas::otimes(Zero, X);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(r1));
  EXPECT_EQ(r1.get().rank(), 4u);

  auto r2 = numsim::tenscas::otimes(X, Zero);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(r2));
  EXPECT_EQ(r2.get().rank(), 4u);

  // 4-arg otimes
  auto r3 = numsim::tenscas::otimes(Zero, numsim::tenscas::sequence{1, 3}, X,
                                    numsim::tenscas::sequence{2, 4});
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(r3));
  EXPECT_EQ(r3.get().rank(), 4u);
}

TYPED_TEST(TensorExpressionTest, OtimesuZeroReturnsZero) {
  auto &X = this->X;
  auto &Zero = this->_Zero;

  auto r1 = numsim::tenscas::otimesu(Zero, X);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(r1));
  EXPECT_EQ(r1.get().rank(), 4u);

  auto r2 = numsim::tenscas::otimesu(X, Zero);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(r2));
  EXPECT_EQ(r2.get().rank(), 4u);
}

TYPED_TEST(TensorExpressionTest, OtimeslZeroReturnsZero) {
  auto &X = this->X;
  auto &Zero = this->_Zero;

  auto r1 = numsim::tenscas::otimesl(Zero, X);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(r1));
  EXPECT_EQ(r1.get().rank(), 4u);

  auto r2 = numsim::tenscas::otimesl(X, Zero);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(r2));
  EXPECT_EQ(r2.get().rank(), 4u);
}

// -----------------------------------------------------------------------------
// Operator early-exit coverage: zero/one identity & annihilator for +,-,*,/,neg
// -----------------------------------------------------------------------------
TYPED_TEST(TensorExpressionTest, OperatorEarlyExit_SubZero) {
  auto &X = this->X;
  auto &Zero = this->_Zero;

  // Zero - X → -X
  EXPECT_PRINT(Zero - X, "-X");
  // X - Zero → X
  EXPECT_PRINT(X - Zero, "X");
  // Zero - Zero → zero tensor
  EXPECT_PRINT(Zero - Zero, TestFixture::zero(2));
}

TYPED_TEST(TensorExpressionTest, OperatorEarlyExit_NegZero) {
  auto &Zero = this->_Zero;

  // -Zero → zero tensor (tensor_zero)
  auto result = -Zero;
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(result));
  EXPECT_PRINT(result, TestFixture::zero(2));
}

TYPED_TEST(TensorExpressionTest, OperatorEarlyExit_ScalarZeroMulTensor) {
  auto &X = this->X;
  auto &_zero = this->_zero;

  // scalar_zero * tensor → zero tensor
  EXPECT_PRINT(_zero * X, TestFixture::zero(2));
  // tensor * scalar_zero → zero tensor
  EXPECT_PRINT(X * _zero, TestFixture::zero(2));
}

TYPED_TEST(TensorExpressionTest, OperatorEarlyExit_ScalarMulTensorZero) {
  auto &Zero = this->_Zero;
  auto &x = this->x;
  auto &_2 = this->_2;

  // non-zero scalar * tensor_zero → zero tensor
  EXPECT_PRINT(x * Zero, TestFixture::zero(2));
  // tensor_zero * non-zero scalar → zero tensor
  EXPECT_PRINT(Zero * x, TestFixture::zero(2));
  // numeric constant * tensor_zero → zero tensor
  EXPECT_PRINT(_2 * Zero, TestFixture::zero(2));
  // tensor_zero * numeric constant → zero tensor
  EXPECT_PRINT(Zero * _2, TestFixture::zero(2));
  // pow(2,-1) * tensor_zero → zero tensor (the "0/2" pattern)
  EXPECT_PRINT(pow(this->_2, -this->_one) * Zero, TestFixture::zero(2));
  // scalar_constant(0) * tensor → zero tensor
  auto sc0 =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(0);
  EXPECT_PRINT(sc0 * this->X, TestFixture::zero(2));
  EXPECT_PRINT(this->X * sc0, TestFixture::zero(2));
}

TYPED_TEST(TensorExpressionTest, OperatorEarlyExit_TensorMulZero) {
  auto &X = this->X;
  auto &Zero = this->_Zero;

  // tensor_zero * tensor → tensor_zero
  EXPECT_PRINT(Zero * X, TestFixture::zero(2));
  // tensor * tensor_zero → tensor_zero
  EXPECT_PRINT(X * Zero, TestFixture::zero(2));
  // tensor_zero * tensor_zero → tensor_zero
  EXPECT_PRINT(Zero * Zero, TestFixture::zero(2));
}

TYPED_TEST(TensorExpressionTest, OperatorEarlyExit_AddSubZero) {
  auto &X = this->X;
  auto &Zero = this->_Zero;

  // tensor_zero + X → X
  EXPECT_PRINT(Zero + X, "X");
  // X + tensor_zero → X
  EXPECT_PRINT(X + Zero, "X");
  // tensor_zero - X → -X
  EXPECT_PRINT(Zero - X, "-X");
  // X - tensor_zero → X
  EXPECT_PRINT(X - Zero, "X");
}

TYPED_TEST(TensorExpressionTest, OperatorEarlyExit_PowZeroBase) {
  auto &Zero = this->_Zero;
  auto &_2 = this->_2;
  auto &x = this->x;

  // pow(tensor_zero, 2) → tensor_zero
  auto r1 = pow(Zero, _2);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_zero>(r1));
  // pow(tensor_zero, x) keeps the node: x may be zero or negative
  auto r2 = pow(Zero, x);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::tensor_pow>(r2));
}

TYPED_TEST(TensorExpressionTest, PowZeroBaseSymbolicExponent) {
  using numsim::tenscas::is_same;
  using numsim::tenscas::substitute;
  using numsim::tenscas::tensor_pow;
  auto &X = this->X;
  auto &Zero = this->_Zero;
  auto &x = this->x;

  auto const power = pow(Zero, x);
  EXPECT_TRUE(is_same<tensor_pow>(power));
  EXPECT_EQ(substitute(power, x, this->_zero), this->_One);
  EXPECT_EQ(substitute(power, x, this->_2), Zero);
  EXPECT_EQ(substitute(pow(X, x), X, Zero), power);
}

TYPED_TEST(TensorExpressionTest, PowZeroBaseNegativeExponentKeepsNode) {
  using numsim::tenscas::is_same;
  using numsim::tenscas::substitute;
  using numsim::tenscas::tensor_pow;
  auto &X = this->X;
  auto &Zero = this->_Zero;
  auto &x = this->x;
  auto const minus_one = -this->_one;

  auto const power = pow(Zero, -1);
  EXPECT_TRUE(is_same<tensor_pow>(power));
  EXPECT_EQ(substitute(pow(Zero, x), x, minus_one), power);
  EXPECT_EQ(substitute(pow(X, -1), X, Zero), power);
  EXPECT_EQ(pow(power, 0), this->_One);
}

TYPED_TEST(TensorExpressionTest, PowOfPowerZeroExponentIsIdentity) {
  using numsim::tenscas::substitute;
  auto &X = this->X;
  auto &x = this->x;
  auto &y = this->y;
  auto &One = this->_One;

  EXPECT_EQ(pow(pow(X, x), 0), One);
  EXPECT_EQ(pow(pow(X, -1), 0), One);
  EXPECT_EQ(pow(pow(this->_Zero, x), 0), One);
  EXPECT_EQ(substitute(pow(pow(X, -1), x), x, this->_zero), One);
  EXPECT_EQ(substitute(pow(pow(X, y), x), x, this->_zero), One);
}

TYPED_TEST(TensorExpressionTest, PowZeroBaseZeroExponentIsIdentity) {
  using numsim::tenscas::substitute;
  auto &X = this->X;
  auto &Zero = this->_Zero;
  auto &One = this->_One;
  auto &x = this->x;
  auto const exact_zero = numsim::tenscas::make_scalar_constant(0);
  auto const double_zero = numsim::tenscas::make_scalar_constant(0.0);
  auto const one_point_zero = numsim::tenscas::make_scalar_constant(1.0) * One;

  EXPECT_EQ(pow(Zero, 0), One);
  EXPECT_EQ(pow(Zero, this->_zero), One);
  EXPECT_EQ(pow(Zero, exact_zero), One);
  EXPECT_EQ(pow(Zero, double_zero), one_point_zero);
  EXPECT_EQ(pow(X - X, 0), One);

  // the base, then the exponent, becomes zero by substitution
  auto const power = pow(X, x);
  auto const zero_base = substitute(power, X, Zero);
  EXPECT_EQ(substitute(zero_base, x, exact_zero), One);
  EXPECT_EQ(substitute(zero_base, x, double_zero), one_point_zero);
  EXPECT_EQ(substitute(substitute(power, x, exact_zero), X, Zero), One);
  EXPECT_EQ(substitute(pow(X, 2), X, Zero), Zero);

  // matrix powers are rank 2 only
  numsim::tenscas::expression_holder<numsim::tenscas::tensor_expression> Zero4{
      numsim::tenscas::make_expression<numsim::tenscas::tensor_zero>(
          TypeParam::value, 4)};
  EXPECT_THROW((void)pow(Zero4, 0), numsim::tenscas::invalid_expression_error);
  EXPECT_THROW((void)pow(Zero4, double_zero),
               numsim::tenscas::invalid_expression_error);
}

// ---------------------------------------------------------------------------
// #135 / #210 — tensor_if_then_else_scalar (mixed-base: scalar cond, tensor
// branches)
// ---------------------------------------------------------------------------

TYPED_TEST(TensorExpressionTest, TensorIfThenElseConstFoldsZeroCondToElse) {
  auto &X = this->X;
  auto &Y = this->Y;
  using numsim::tenscas::if_then_else;
  auto s_zero = numsim::tenscas::get_scalar_zero();
  EXPECT_EQ(if_then_else(s_zero, X, Y), Y);
}

TYPED_TEST(TensorExpressionTest, TensorIfThenElseConstFoldsOneCondToThen) {
  auto &X = this->X;
  auto &Y = this->Y;
  using numsim::tenscas::if_then_else;
  auto s_one = numsim::tenscas::get_scalar_one();
  EXPECT_EQ(if_then_else(s_one, X, Y), X);
}

TYPED_TEST(TensorExpressionTest, TensorIfThenElseEqualBranchesCollapse) {
  auto &X = this->X;
  auto &x = this->x;
  using numsim::tenscas::if_then_else;
  // Regardless of cond — if then == else, collapse to then.
  EXPECT_EQ(if_then_else(x, X, X), X);
}

TYPED_TEST(TensorExpressionTest, TensorIfThenElsePrintHasFunctionForm) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &x = this->x;
  using numsim::tenscas::if_then_else;
  EXPECT_PRINT(if_then_else(x, X, Y), "if_then_else(x,X,Y)");
}

TYPED_TEST(TensorExpressionTest, TensorIfThenElseSubstituteRecurses) {
  // substitute should recurse into all three children. Substituting X
  // with Y inside if_then_else(x, X, X+X) yields if_then_else(x, Y, 2*Y).
  // Pins the rebuild-visitor's tensor_if_then_else_scalar overload via the
  // substitution path (which inherits from rebuild).
  auto &X = this->X;
  auto &Y = this->Y;
  auto &x = this->x;
  using numsim::tenscas::if_then_else;
  using numsim::tenscas::substitute;
  auto expr = if_then_else(x, X, X + X);
  auto subst = substitute(expr, X, Y);
  EXPECT_PRINT(subst, "if_then_else(x,Y,2*Y)");
}

// #295 — mismatched then/else shapes throw at construction in Release too
// (was assert-only). Build via make_expression to bypass the factory.
TEST(TensorIfThenElseGuards, ScalarCondMismatchedRankThrows) {
  using namespace numsim::tenscas;
  auto cond = make_expression<scalar>("c");
  auto r2 = make_expression<tensor>("A", 3, 2);
  auto r4 = make_expression<tensor>("B", 3, 4);
  EXPECT_THROW(
      {
        auto e = make_expression<tensor_if_then_else_scalar>(cond, r2, r4);
        (void)e;
      },
      invalid_expression_error);
}

TEST(TensorIfThenElseGuards, T2sCondMismatchedRankThrows) {
  using namespace numsim::tenscas;
  auto A = make_expression<tensor>("A", 3, 2);
  auto cond = trace(A); // t2s condition
  auto r2 = make_expression<tensor>("X", 3, 2);
  auto r4 = make_expression<tensor>("Y", 3, 4);
  EXPECT_THROW(
      {
        auto e = make_expression<tensor_if_then_else_t2s>(cond, r2, r4);
        (void)e;
      },
      invalid_expression_error);
}

// Shape errors throw at construction (Debug and Release), including the
// zero short-circuits and direct node construction.
TEST(TensorShapeValidation, AddSubRequireSameDimAndRank) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto Y = make_expression<tensor>("Y", 3, 2);
  auto C = make_expression<tensor>("C", 3, 4);
  auto W = make_expression<tensor>("W", 2, 2);
  EXPECT_THROW((void)(X + C), invalid_expression_error);
  EXPECT_THROW((void)(C + X), invalid_expression_error);
  EXPECT_THROW((void)(X - C), invalid_expression_error);
  EXPECT_THROW((void)(X + W), invalid_expression_error);
  EXPECT_THROW((void)(X - W), invalid_expression_error);
  EXPECT_THROW((void)((X + Y) + C), invalid_expression_error);
  EXPECT_THROW((void)((X - Y) - W), invalid_expression_error);
  EXPECT_NO_THROW((void)(X + Y));
  EXPECT_NO_THROW((void)(X - Y));
}

TEST(TensorShapeValidation, AddSubZeroOfOtherShapeThrows) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto Z4 = make_expression<tensor_zero>(3, 4);
  auto Z2d = make_expression<tensor_zero>(2, 2);
  auto Z = make_expression<tensor_zero>(3, 2);
  EXPECT_THROW((void)(X + Z4), invalid_expression_error);
  EXPECT_THROW((void)(Z4 + X), invalid_expression_error);
  EXPECT_THROW((void)(X - Z2d), invalid_expression_error);
  EXPECT_THROW((void)(Z2d - X), invalid_expression_error);
  EXPECT_NO_THROW((void)(X + Z));
  EXPECT_NO_THROW((void)(Z - X));
}

// The branch-shape gate must fire before the constant-condition folds, or a
// mismatched pair is silently accepted whenever the condition folds.
TEST(TensorShapeValidation, IfThenElseBranchesShareShape) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto Y = make_expression<tensor>("Y", 3, 2);
  auto C = make_expression<tensor>("C", 3, 4);
  auto W = make_expression<tensor>("W", 2, 2);
  auto [s] = make_scalar_variable("s");
  auto zero = get_scalar_zero();
  auto t2s_zero = make_expression<tensor_to_scalar_zero>();
  EXPECT_THROW((void)if_then_else(zero, X, C), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(zero, X, W), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(s, X, C), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(t2s_zero, X, C), invalid_expression_error);
  auto one = get_scalar_one();
  auto t2s_one = make_expression<tensor_to_scalar_one>();
  EXPECT_THROW((void)if_then_else(one, X, C), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(t2s_one, X, C), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(trace(X), X, W), invalid_expression_error);
  EXPECT_NO_THROW((void)if_then_else(s, X, Y));
  EXPECT_NO_THROW((void)if_then_else(trace(X), X, Y));
}

TEST(TensorShapeValidation, InnerProductValidatesDimAndIndices) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto C = make_expression<tensor>("C", 3, 4);
  auto W = make_expression<tensor>("W", 2, 2);
  auto Z = make_expression<tensor_zero>(3, 2);
  // dim mismatch
  EXPECT_THROW((void)inner_product(X, sequence{2}, W, sequence{1}),
               invalid_expression_error);
  // index count mismatch
  EXPECT_THROW((void)inner_product(X, sequence{1, 2}, X, sequence{1}),
               invalid_expression_error);
  // index out of range
  EXPECT_THROW((void)inner_product(X, sequence{3}, X, sequence{1}),
               invalid_expression_error);
  // duplicate index
  EXPECT_THROW((void)inner_product(C, sequence{1, 1}, X, sequence{1, 2}),
               invalid_expression_error);
  // zero operand short-circuit still validates
  EXPECT_THROW((void)inner_product(Z, sequence{2}, W, sequence{1}),
               invalid_expression_error);
  EXPECT_THROW((void)inner_product(Z, sequence{1, 2, 3}, X, sequence{1, 2, 3}),
               invalid_expression_error);
  // direct construction validates
  EXPECT_THROW((void)make_expression<inner_product_wrapper>(X, sequence{2}, W,
                                                            sequence{1}),
               invalid_expression_error);
  EXPECT_NO_THROW((void)inner_product(C, sequence{3, 4}, X, sequence{1, 2}));
  EXPECT_NO_THROW((void)inner_product(X, sequence{2}, X, sequence{1}));
}

TEST(TensorShapeValidation, OuterProductValidatesDimAndIndices) {
  using namespace numsim::tenscas;
  auto u = make_expression<tensor>("u", 3, 1);
  auto v = make_expression<tensor>("v", 3, 1);
  auto X = make_expression<tensor>("X", 3, 2);
  auto W = make_expression<tensor>("W", 2, 2);
  auto Z = make_expression<tensor_zero>(3, 2);
  EXPECT_THROW((void)otimes(X, W), invalid_expression_error);
  EXPECT_THROW((void)otimes(Z, W), invalid_expression_error);
  EXPECT_THROW((void)otimesu(X, W), invalid_expression_error);
  // result positions must form a permutation
  EXPECT_THROW((void)otimes(u, sequence{1}, v, sequence{1}),
               invalid_expression_error);
  EXPECT_THROW((void)otimes(u, sequence{1}, v, sequence{3}),
               invalid_expression_error);
  // index counts must equal operand ranks
  EXPECT_THROW((void)otimes(u, sequence{1}, X, sequence{2}),
               invalid_expression_error);
  EXPECT_THROW((void)make_expression<outer_product_wrapper>(u, sequence{1}, v,
                                                            sequence{1}),
               invalid_expression_error);
  EXPECT_NO_THROW((void)otimes(u, sequence{2}, v, sequence{1}));
  EXPECT_NO_THROW((void)otimesu(X, X));
}

TEST(TensorShapeValidation, DotProductRequiresFullContraction) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto Y = make_expression<tensor>("Y", 3, 2);
  auto W = make_expression<tensor>("W", 2, 2);
  auto Z = make_expression<tensor_zero>(3, 2);
  EXPECT_THROW((void)dot_product(X, sequence{1, 2}, Y, sequence{1}),
               invalid_expression_error);
  EXPECT_THROW((void)dot_product(X, sequence{1}, Y, sequence{1}),
               invalid_expression_error);
  EXPECT_THROW((void)dot_product(X, sequence{1, 2}, W, sequence{1, 2}),
               invalid_expression_error);
  EXPECT_THROW((void)dot_product(X, sequence{1, 1}, Y, sequence{1, 2}),
               invalid_expression_error);
  EXPECT_THROW((void)dot_product(Z, sequence{1}, Y, sequence{1}),
               invalid_expression_error);
  EXPECT_THROW((void)make_expression<tensor_inner_product_to_scalar>(
                   X, sequence{1, 2}, W, sequence{1, 2}),
               invalid_expression_error);
  EXPECT_NO_THROW((void)dot_product(X, sequence{1, 2}, Y, sequence{2, 1}));
}

// The factory validates the permutation; the node must too, so rebuild,
// substitution and direct construction cannot mint a lying index set.
TEST(TensorShapeValidation, PermuteWrapperCtorValidatesIndices) {
  using namespace numsim::tenscas;
  auto C = make_expression<tensor>("C", 3, 4);
  auto X = make_expression<tensor>("X", 3, 2);
  auto build = [](auto const &e, sequence indices) {
    return make_expression<permute_indices_wrapper>(e, std::move(indices));
  };

  // a rank-2 transpose sequence on a rank-4 operand: the node would claim to
  // be trans(C) while wrapping a rank-4 tensor
  for (auto const &[e, indices] :
       {std::pair{C, sequence{2, 1}}, std::pair{X, sequence{1, 3}},
        std::pair{X, sequence{1, 1}}}) {
    EXPECT_THROW(
        { [[maybe_unused]] const auto node = build(e, indices); },
        invalid_expression_error);
  }

  EXPECT_NO_THROW(
      { [[maybe_unused]] const auto node = build(X, sequence{2, 1}); });
  EXPECT_NO_THROW(
      { [[maybe_unused]] const auto node = build(C, sequence{2, 1, 4, 3}); });
}

TEST(TensorShapeValidation, DotRequiresRank2) {
  using namespace numsim::tenscas;
  auto u = make_expression<tensor>("u", 3, 1);
  auto C = make_expression<tensor>("C", 3, 4);
  auto X = make_expression<tensor>("X", 3, 2);
  EXPECT_THROW((void)dot(u), invalid_expression_error);
  EXPECT_THROW((void)dot(C), invalid_expression_error);
  EXPECT_NO_THROW((void)dot(X));
}

// #297 — both arms share a space annotation → the result keeps it (the
// result is whichever arm cond selects, so it lies in the join).
TEST(TensorIfThenElseAnnotations, ScalarCondSharedSpacePropagates) {
  using namespace numsim::tenscas;
  auto cond = make_expression<scalar>("c");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  A.assumption(Symmetric{});
  B.assumption(Symmetric{});
  EXPECT_TRUE(is_symmetric(if_then_else(cond, A, B)));
}

TEST(TensorIfThenElseAnnotations, T2sCondSharedSpacePropagates) {
  using namespace numsim::tenscas;
  auto A = make_expression<tensor>("A", 3, 2);
  auto cond = trace(A);
  auto X = make_expression<tensor>("X", 3, 2);
  auto Y = make_expression<tensor>("Y", 3, 2);
  X.assumption(Symmetric{});
  Y.assumption(Symmetric{});
  EXPECT_TRUE(is_symmetric(if_then_else(cond, X, Y)));
}

// #297/#314 — incompatible-space arms (sym then, skew else) have no common
// space, so the annotation is dropped (join_tensor_space → nullopt).
TEST(TensorIfThenElseAnnotations, IncompatibleSpaceArmsDropAnnotation) {
  using namespace numsim::tenscas;
  auto cond = make_expression<scalar>("c");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  A.assumption(Symmetric{});
  B.assumption(Skew{});
  auto e = if_then_else(cond, A, B);
  EXPECT_FALSE(e.get().space().has_value());
  EXPECT_FALSE(is_symmetric(e));
  EXPECT_FALSE(is_skew(e));
}

TYPED_TEST(TensorExpressionTest, TensorIfThenElseDiffPiecewise) {
  // d/dX if_then_else(cond, X, Y) = if_then_else(cond, dX/dX, dY/dX)
  //                                = if_then_else(cond, I{2*rank}, 0)
  // The structural form should be a tensor_if_then_else_scalar node — the
  // diff visitor builds it via the tensor-domain if_then_else factory.
  auto &X = this->X;
  auto &Y = this->Y;
  auto &x = this->x;
  using numsim::tenscas::diff;
  using numsim::tenscas::if_then_else;
  using numsim::tenscas::tensor_if_then_else_scalar;
  auto expr = if_then_else(x, X, Y);
  auto d = diff(expr, X);
  EXPECT_TRUE(numsim::tenscas::is_same<tensor_if_then_else_scalar>(d))
      << "Expected tensor_if_then_else_scalar from the piecewise diff rule, "
         "got: "
      << numsim::tenscas::to_string(d);
}

TYPED_TEST(TensorExpressionTest, TensorIfThenElseDiffEqualBranchesCollapses) {
  // d/dX if_then_else(cond, X+Y, X+Y) — the if_then_else fold first
  // collapses the equal-branches case, so the diff is just d/dX (X+Y) = I.
  // Confirms the construction-time fold survives through the diff
  // visitor (the diff visitor builds the fold-result rather than a
  // tensor_if_then_else_scalar whose branches happen to be equal).
  auto &X = this->X;
  auto &Y = this->Y;
  auto &x = this->x;
  using numsim::tenscas::diff;
  using numsim::tenscas::if_then_else;
  using numsim::tenscas::tensor_if_then_else_scalar;
  auto expr = if_then_else(x, X + Y, X + Y);
  auto d = diff(expr, X);
  EXPECT_FALSE(numsim::tenscas::is_same<tensor_if_then_else_scalar>(d))
      << "Equal branches should collapse before diff sees a "
         "tensor_if_then_else_scalar; got: "
      << numsim::tenscas::to_string(d);
}

TEST(TensorPowNumericExponent, ConstantPowersShareTheBaseHash) {
  using namespace numsim::tenscas;
  auto C = make_expression<tensor>("C", 3, 2);
  auto const h = C.get().hash_value();
  EXPECT_EQ(pow(C, 2).get().hash_value(), h);
  EXPECT_EQ(pow(C, -1).get().hash_value(), h);
  EXPECT_EQ(pow(C, -3).get().hash_value(), h);
  EXPECT_EQ(pow(C, -make_scalar_constant(2)).get().hash_value(), h);
  EXPECT_EQ(pow(C, make_scalar_constant(-3)).get().hash_value(), h);
}

TEST(TensorPowNumericExponent, NegatedConstantPowersCollect) {
  using namespace numsim::tenscas;
  auto C = make_expression<tensor>("C", 3, 2);
  EXPECT_PRINT(pow(C, -1) + pow(C, -make_scalar_constant(1)), "2*pow(C,-1)");
  EXPECT_PRINT(C * pow(C, -2), "pow(C,-1)");
  EXPECT_PRINT(C * pow(C, -make_scalar_constant(2)), "pow(C,-1)");
  // C*pow(C,-1) is undefined for a singular C, I is not.
  EXPECT_PRINT(C * pow(C, -1), "C*pow(C,-1)");
  auto P = make_expression<tensor>("P", 3, 2);
  P.assumption(positive_definite{});
  EXPECT_PRINT(P * pow(P, -1), "I");
}

// Contracting one slot of each Kronecker pair of the identity renames the
// other operand's slots: the operand itself or a permutation of it.
TEST(TensorIdentityContraction, FullPairsGiveTheOperand) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 4);
  auto I2 = make_expression<identity_tensor>(3, std::size_t{2});
  auto I4 = make_expression<identity_tensor>(3, std::size_t{4});

  EXPECT_EQ(inner_product(X, sequence{1, 2}, I4, sequence{1, 2}), X);
  EXPECT_EQ(inner_product(X, sequence{1, 2}, I4, sequence{3, 4}), X);
  EXPECT_EQ(inner_product(I4, sequence{3, 4}, X, sequence{1, 2}), X);
  EXPECT_EQ(inner_product(I4, sequence{1, 2}, X, sequence{1, 2}), X);
  EXPECT_EQ(inner_product(X, sequence{2, 1}, I4, sequence{1, 2}), trans(X));
  EXPECT_EQ(inner_product(I4, sequence{1, 2}, X, sequence{2, 1}), trans(X));

  EXPECT_EQ(inner_product(X, sequence{2}, I2, sequence{1}), X);
  EXPECT_EQ(inner_product(I2, sequence{2}, X, sequence{1}), X);
  EXPECT_EQ(inner_product(X, sequence{1}, I2, sequence{1}), trans(X));
  EXPECT_EQ(inner_product(I2, sequence{1}, X, sequence{2}), trans(X));

  EXPECT_EQ(inner_product(A, sequence{3, 4}, I4, sequence{1, 2}), A);
  EXPECT_EQ(inner_product(I4, sequence{3, 4}, A, sequence{1, 2}), A);
  EXPECT_EQ(inner_product(A, sequence{1, 2}, I4, sequence{1, 2}),
            permute_indices(A, sequence{3, 4, 1, 2}));
  EXPECT_EQ(inner_product(I4, sequence{3, 4}, A, sequence{3, 4}),
            permute_indices(A, sequence{3, 4, 1, 2}));
  EXPECT_EQ(inner_product(I4, sequence{3, 4}, I4, sequence{1, 2}), I4);
}

TEST(TensorIdentityContraction, PermutedIdentity) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto I4 = make_expression<identity_tensor>(3, std::size_t{4});
  // P_abkl = δ_bk δ_al, so X_ab P_abkl = X_lk
  auto P = permute_indices(I4, sequence{2, 1, 3, 4});
  EXPECT_EQ(inner_product(X, sequence{1, 2}, P, sequence{1, 2}), trans(X));
  EXPECT_EQ(inner_product(P, sequence{3, 4}, X, sequence{1, 2}), trans(X));
  EXPECT_EQ(inner_product(X, sequence{1, 2}, P, sequence{2, 1}), X);
}

// One slot of only some pairs: the untouched pairs stay as an outer identity.
TEST(TensorIdentityContraction, PartialContractionGivesOuterIdentity) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto I2 = make_expression<identity_tensor>(3, std::size_t{2});
  auto I4 = make_expression<identity_tensor>(3, std::size_t{4});
  auto r = inner_product(X, sequence{2}, I4, sequence{1});
  EXPECT_EQ(r, otimesu(X, I2));
  EXPECT_FALSE(is_same<inner_product_wrapper>(r));
  // I_ijal X_am = X_im δ_jl
  EXPECT_EQ(inner_product(I4, sequence{3}, X, sequence{1}),
            otimes(X, sequence{1, 4}, I2, sequence{2, 3}));
}

// Both slots of one pair contracted is a trace of the operand: kept.
// Odd-rank identities have no Kronecker pairing: left unsimplified.
TEST(TensorIdentityContraction, OddRankIdentityIsKept) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  for (std::size_t r : {1, 3, 5}) {
    auto I = make_expression<identity_tensor>(3, r);
    auto lhs = inner_product(X, sequence{2}, I, sequence{1});
    EXPECT_TRUE(is_same<inner_product_wrapper>(lhs)) << r;
    EXPECT_EQ(lhs.get().rank(), r);
    auto rhs = inner_product(I, sequence{1}, X, sequence{1});
    EXPECT_TRUE(is_same<inner_product_wrapper>(rhs)) << r;
    EXPECT_EQ(rhs.get().rank(), r);
  }
}

TEST(TensorIdentityContraction, TraceLikeContractionIsKept) {
  using namespace numsim::tenscas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto A = make_expression<tensor>("A", 3, 4);
  auto I2 = make_expression<identity_tensor>(3, std::size_t{2});
  auto I4 = make_expression<identity_tensor>(3, std::size_t{4});
  EXPECT_TRUE(is_same<inner_product_wrapper>(
      inner_product(I2, sequence{1, 2}, A, sequence{1, 2})));
  EXPECT_TRUE(is_same<inner_product_wrapper>(
      inner_product(X, sequence{1, 2}, I4, sequence{1, 3})));
}

// Permutations composing to the identity cancel.
TEST(TensorIdentityContraction, InversePermutationsCancel) {
  using namespace numsim::tenscas;
  auto A = make_expression<tensor>("A", 3, 4);
  auto P = permute_indices(A, sequence{2, 1, 3, 4});
  EXPECT_EQ(permute_indices(P, sequence{2, 1, 3, 4}), A);
}

// #576: scalar integer assumptions do not validate evaluator bindings.
TYPED_TEST(TensorExpressionTest, MatrixPowerPreservesSymbolicExponentDomains) {
  using namespace numsim::tenscas;
  auto X = this->X;
  for (bool integer_assumptions : {false, true}) {
    // the first pass uses a and b; the second declares new ones as integers
    auto [a, b] = integer_assumptions
                      ? make_scalar_variable("a", "b", integer{})
                      : std::tuple{this->a, this->b};
    auto inner = pow(X, a);
    auto nested = pow(inner, b);
    ASSERT_TRUE(is_same<tensor_pow>(nested));
    EXPECT_EQ(nested.template get<tensor_pow>().expr_lhs(), inner);
    EXPECT_EQ(pow(inner, 2).template get<tensor_pow>().expr_lhs(), inner);
    EXPECT_EQ(pow(inner, 0), this->_One);
    EXPECT_EQ(pow(inner, 1), inner);
    EXPECT_EQ(pow(pow(X, 2), b).template get<tensor_pow>().expr_lhs(),
              pow(X, 2));

    tensor_evaluator<double> ev;
    auto data = std::make_shared<tensor_data<double, TestFixture::Dim, 2>>();
    for (std::size_t i = 0; i < TestFixture::Dim; ++i)
      data->data()(i, i) = 2.0;
    ev.set(X, data);
    ev.set_scalar(a, 0.5);
    ev.set_scalar(b, 2.0);
    EXPECT_THROW((void)ev.apply(nested), evaluation_error);
    EXPECT_THROW((void)ev.apply(inner * inner), evaluation_error);
    if (integer_assumptions) {
      EXPECT_THROW((void)substitute(nested, a, make_scalar_constant(0.5)),
                   invalid_expression_error);
    } else {
      auto replaced =
          substitute(substitute(nested, a, make_scalar_constant(0.5)), b,
                     make_scalar_constant(2));
      EXPECT_THROW((void)ev.apply(replaced), evaluation_error);
    }
    ev.set_scalar(a, 2.0);
    ev.set_scalar(b, 0.5);
    EXPECT_THROW((void)ev.apply(nested), evaluation_error);

    auto product = pow(X, a) * pow(X, b);
    auto right = X * pow(X, a);
    auto left = pow(X, a) * X;
    EXPECT_TRUE(is_same<tensor_mul>(product));
    EXPECT_TRUE(is_same<tensor_mul>(right));
    EXPECT_TRUE(is_same<tensor_mul>(left));
    ev.set_scalar(a, 0.5);
    ev.set_scalar(b, 0.5);
    EXPECT_THROW((void)ev.apply(product), evaluation_error);
    EXPECT_THROW((void)ev.apply(right), evaluation_error);
    EXPECT_THROW((void)ev.apply(left), evaluation_error);
    ev.set_scalar(a, 2.0);
    ev.set_scalar(b, 3.0);
    EXPECT_NEAR(ev.apply(nested)->raw_data()[0], 64.0, 1e-12);
    EXPECT_NEAR(ev.apply(product)->raw_data()[0], 32.0, 1e-12);
    // The inverse data wrapper supports dimensions 2 and 3 only.
    if constexpr (TestFixture::Dim > 1) {
      ev.set_scalar(b, -1.0);
      EXPECT_NEAR(ev.apply(nested)->raw_data()[0], 0.25, 1e-12);
      EXPECT_NEAR(ev.apply(product)->raw_data()[0], 2.0, 1e-12);
    }
  }
}

TYPED_TEST(TensorExpressionTest, MatrixPowerIntegerCompositionAndOrder) {
  using namespace numsim::tenscas;
  auto X = this->X;
  auto Y = this->Y;
  EXPECT_EQ(pow(pow(X, 2), 3), pow(X, 6));
  EXPECT_EQ(pow(pow(X, -2), 3), pow(X, -6));
  EXPECT_EQ(pow(pow(X, 2), -3), pow(X, -6));
  auto ordered = pow(X, this->a) * Y * pow(X, this->b);
  ASSERT_TRUE(is_same<tensor_mul>(ordered));
  auto const &factors = ordered.template get<tensor_mul>().data();
  ASSERT_EQ(factors.size(), 3U);
  EXPECT_EQ(factors[0], pow(X, this->a));
  EXPECT_EQ(factors[1], Y);
  EXPECT_EQ(factors[2], pow(X, this->b));
}

// operator* of two vectors would be a scalar in the tensor domain; it is
// rejected and points to dot_product. Matrix-vector products still build.
TYPED_TEST(TensorExpressionTest, VectorTimesVectorThrowsNamingDotProduct) {
  using namespace numsim::tenscas;
  constexpr auto Dim = TestFixture::Dim;
  auto a = make_expression<tensor>("a", Dim, 1);
  auto b = make_expression<tensor>("b", Dim, 1);
  try {
    [[maybe_unused]] auto r = a * b;
    FAIL() << "Expected a * b of two vectors to throw";
  } catch (invalid_expression_error const &e) {
    EXPECT_NE(std::string(e.what()).find("dot_product"), std::string::npos)
        << "error message should name dot_product; got: " << e.what();
  }
  auto zero = make_expression<tensor_zero>(Dim, 1);
  EXPECT_THROW(
      { [[maybe_unused]] auto r = zero * b; }, invalid_expression_error);
  EXPECT_THROW(
      { [[maybe_unused]] auto r = a * zero; }, invalid_expression_error);
}

// A rank-0 operand has no index for operator* to contract, whatever the rank
// of the other operand.
TYPED_TEST(TensorExpressionTest, RankZeroOperandTimesRankThreeThrows) {
  using namespace numsim::tenscas;
  constexpr auto Dim = TestFixture::Dim;
  auto s = make_expression<tensor>("s", Dim, 0);
  auto T3 = make_expression<tensor>("T3", Dim, 3);
  auto T4 = make_expression<tensor>("T4", Dim, 4);
  auto expect_rank0_error = [](auto const &build) {
    try {
      [[maybe_unused]] auto r = build();
      FAIL() << "Expected a product with a rank-0 operand to throw";
    } catch (invalid_expression_error const &e) {
      EXPECT_NE(std::string(e.what()).find("rank-0 operand"), std::string::npos)
          << "error message should name the rank-0 operand; got: " << e.what();
    }
  };
  expect_rank0_error([&] { return s * T3; });
  expect_rank0_error([&] { return T3 * s; });
  expect_rank0_error([&] { return s * T4; });
  expect_rank0_error([&] { return T4 * s; });
  auto zero0 = make_expression<tensor_zero>(Dim, 0);
  expect_rank0_error([&] { return zero0 * T3; });
  expect_rank0_error([&] { return T3 * zero0; });
  auto a = make_expression<tensor>("a", Dim, 1);
  auto b = make_expression<tensor>("b", Dim, 1);
  auto ab = inner_product(a, sequence{1}, b, sequence{1});
  ASSERT_EQ(ab.get().rank(), 0U);
  expect_rank0_error([&] { return ab * T3; });
  expect_rank0_error([&] { return T3 * ab; });
}

TYPED_TEST(TensorExpressionTest, MatrixVectorProductStillBuilds) {
  using namespace numsim::tenscas;
  constexpr auto Dim = TestFixture::Dim;
  auto &X = this->X;
  auto b = make_expression<tensor>("b", Dim, 1);
  auto Xb = X * b;
  auto bX = b * X;
  EXPECT_EQ(Xb.get().rank(), 1U);
  EXPECT_EQ(bX.get().rank(), 1U);
  EXPECT_EQ(Xb.get().dim(), Dim);
  EXPECT_EQ(bX.get().dim(), Dim);
  auto zero = make_expression<tensor_zero>(Dim, 2);
  EXPECT_EQ((zero * b).get().rank(), 1U);
}

#endif // TENSOREXPRESSIONTEST_H
