#ifndef TENSORTOSCALAREXPRESSIONTEST_H
#define TENSORTOSCALAREXPRESSIONTEST_H

#include "cas_test_helpers.h"
#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/tensor_to_scalar/simplifier/tensor_to_scalar_function_rules.h"
#include "gtest/gtest.h"

namespace {

using TestDims = ::testing::Types<std::integral_constant<std::size_t, 1>,
                                  std::integral_constant<std::size_t, 2>,
                                  std::integral_constant<std::size_t, 3>>;

} // namespace

template <typename DimTag>
class TensorToScalarExpressionTest : public ::testing::Test {
protected:
  static constexpr std::size_t Dim = DimTag::value;

  using tensor_t =
      numsim::cas::expression_holder<numsim::cas::tensor_expression>;
  using scalar_t =
      numsim::cas::expression_holder<numsim::cas::scalar_expression>;

  TensorToScalarExpressionTest() {
    std::tie(X, Y, Z) = numsim::cas::make_tensor_variable(
        std::tuple{"X", Dim, 2}, std::tuple{"Y", Dim, 2},
        std::tuple{"Z", Dim, 2});

    std::tie(A, B, C) = numsim::cas::make_tensor_variable(
        std::tuple{"A", Dim, 4}, std::tuple{"B", Dim, 4},
        std::tuple{"C", Dim, 4});

    std::tie(x, y, z) = numsim::cas::make_scalar_variable("x", "y", "z");
    std::tie(a, b, c) = numsim::cas::make_scalar_variable("a", "b", "c");

    // IMPORTANT: do NOT "using std::pow;" in these tests.
    // Keep constants built through CAS so operator overloads stay in CAS-land.
    std::tie(_1, _2, _3) = numsim::cas::make_scalar_constant(1, 2, 3);

    _zero = scalar_t{numsim::cas::get_scalar_zero()};
    _one = scalar_t{numsim::cas::get_scalar_one()};

    _Zero = tensor_t{
        numsim::cas::make_expression<numsim::cas::tensor_zero>(Dim, 2)};
    _One = tensor_t{numsim::cas::make_expression<numsim::cas::identity_tensor>(
        Dim, std::size_t{2})};
  }

  // tensors
  tensor_t X, Y, Z;
  tensor_t A, B, C;

  // scalars
  scalar_t x, y, z;
  scalar_t a, b, c;

  // scalar constants / special
  scalar_t _1, _2, _3;
  scalar_t _zero, _one;

  // tensor special
  tensor_t _Zero, _One;
};

TYPED_TEST_SUITE(TensorToScalarExpressionTest, TestDims);

// ---------- Basics: print and simple algebra ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_Basics_PrintAndAlgebra) {
  auto &X = this->X;

  auto X_tr = numsim::cas::trace(X);
  auto X_norm = numsim::cas::norm(X);
  auto X_det = numsim::cas::det(X);

  EXPECT_PRINT(X_tr, "tr(X)");
  EXPECT_PRINT(X_norm, "norm(X)");
  EXPECT_PRINT(X_det, "det(X)");
  EXPECT_PRINT(X_tr + X_tr, "2*tr(X)");
  EXPECT_PRINT(X_tr * X_tr, "pow(tr(X),2)");
  EXPECT_PRINT(X_tr / X_tr, "tr(X)/tr(X)");

  EXPECT_PRINT(X_norm * X_norm, "pow(norm(X),2)");
  EXPECT_PRINT(X_det * X_det, "pow(det(X),2)");
}

// ---------- Mixing with scalar symbols ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_WithScalars_OrderingAndPowers) {
  auto &X = this->X;
  auto &x = this->x;

  auto X_tr = numsim::cas::trace(X);

  EXPECT_SAME_PRINT(x + X_tr, X_tr + x);
  EXPECT_SAME_PRINT((x + X_tr) + x, 2 * x + X_tr);
  EXPECT_SAME_PRINT(x + (X_tr + x), 2 * x + X_tr);
  EXPECT_SAME_PRINT((x + X_tr) + X_tr, x + 2 * X_tr);
  EXPECT_SAME_PRINT(X_tr + (X_tr + x), x + 2 * X_tr);
  EXPECT_SAME_PRINT((X_tr + x) + (X_tr + x), 2 * x + 2 * X_tr);

  EXPECT_SAME_PRINT(x * X_tr, X_tr * x);
  EXPECT_PRINT((x * X_tr) * x, "pow(x,2)*tr(X)");
  EXPECT_PRINT(x * (X_tr * x), "pow(x,2)*tr(X)");
}

// ---------- Division chains with tensor-to-scalar nodes ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_Division_ChainsAndSimplify) {
  auto &Y = this->Y;
  auto &_2 = this->_2;
  auto &_3 = this->_3;

  using numsim::cas::norm;
  using numsim::cas::trace;

  auto trY = trace(Y);
  auto nY = norm(Y);

  auto scalar_norm = (_2 / nY);
  auto norm_scalar = nY / _2;

  // EXPECT_PRINT(numsim::cas::diff(trace(Y), Y), "I");
  // EXPECT_PRINT(numsim::cas::diff(trace(Y * Y), Y), "2*I");
  // EXPECT_PRINT(numsim::cas::diff(numsim::cas::dot(Y), Y), "2*Y");

  EXPECT_PRINT((_3 / trY), "3/tr(Y)");
  EXPECT_SAME_PRINT((_3 / trY) / (_2 / nY), (_3 * nY) / (_2 * trY));
  EXPECT_SAME_PRINT(norm_scalar / (_3 / trY), (nY * trY) / (_3 * _2));
  EXPECT_SAME_PRINT(norm_scalar / _3, nY / (_2 * _3));
  EXPECT_SAME_PRINT(scalar_norm / trY, _2 / (nY * trY));
}

// ---------- Mixed products ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_MixedProductsAndPowers) {
  auto &X = this->X;
  auto &x = this->x;

  auto t = numsim::cas::trace(X);
  EXPECT_PRINT(x * t * t, "x*pow(tr(X),2)");
}

// ---------- Subtraction ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_Subtraction_BasicRules) {
  auto &X = this->X;
  auto &Y = this->Y;

  auto X_tr = numsim::cas::trace(X);
  auto Y_tr = numsim::cas::trace(Y);

  // tr(X) - tr(X) --> 0
  EXPECT_PRINT(X_tr - X_tr, "0");

  // tr(X) - 0 --> tr(X)
  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();
  EXPECT_PRINT(X_tr - t2s_zero, "tr(X)");

  // 0 - tr(X) --> -tr(X)
  EXPECT_PRINT(t2s_zero - X_tr, "-tr(X)");

  // tr(X) - tr(Y) --> tr(X)-tr(Y)  (default: add with negation)
  auto diff = X_tr - Y_tr;
  // Just check it doesn't crash and produces something reasonable
  auto s = testcas::S(diff);
  EXPECT_FALSE(s.empty());
}

// ---------- Numeric coefficient placement in add/mul ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_NumericCoefficientPlacement) {
  auto &X = this->X;
  auto &_2 = this->_2;
  auto &_3 = this->_3;

  using numsim::cas::trace;

  auto trX = trace(X);
  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();
  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();

  // --- Addition: numeric scalar goes to coeff slot ---
  // scalar_constant(3) + tr(X) --> coeff=3, child=tr(X)
  EXPECT_PRINT(_3 + trX, "3+tr(X)");
  // tr(X) + scalar_constant(3) --> same result (commutative)
  EXPECT_PRINT(trX + _3, "3+tr(X)");

  // --- Addition: fold two numeric operands ---
  // t2s_one + t2s_one --> 2
  EXPECT_PRINT(t2s_one + t2s_one, "2");
  // scalar_constant(3) + t2s_one --> 4
  EXPECT_PRINT(_3 + t2s_one, "4");

  // --- Addition: n_ary_add folds numeric coeff with incoming numeric ---
  // (2 + tr(X)) + t2s_one --> 3 + tr(X)
  EXPECT_PRINT((_2 + trX) + t2s_one, "3+tr(X)");
  // (2 + tr(X)) + scalar_constant(3) --> 5 + tr(X)
  EXPECT_PRINT((_2 + trX) + _3, "5+tr(X)");

  // --- Addition: zero identity ---
  EXPECT_PRINT(t2s_zero + trX, "tr(X)");
  EXPECT_PRINT(trX + t2s_zero, "tr(X)");

  // --- Multiplication: numeric scalar goes to coeff slot ---
  // scalar_constant(3) * tr(X) --> coeff=3, child=tr(X)
  EXPECT_PRINT(_3 * trX, "3*tr(X)");
  // tr(X) * scalar_constant(3) --> same result
  EXPECT_PRINT(trX * _3, "3*tr(X)");

  // --- Multiplication: fold two numeric operands ---
  // scalar_constant(2) * scalar_constant(3) --> 6
  EXPECT_PRINT(_2 * _3 * trX, "6*tr(X)");

  // --- Subtraction with numerics ---
  // wrap(3) - t2s_one --> 2
  auto t2s_3 = numsim::cas::make_expression<
      numsim::cas::tensor_to_scalar_scalar_wrapper>(
      numsim::cas::make_expression<numsim::cas::scalar_constant>(3));
  EXPECT_PRINT(t2s_3 - t2s_one, "2");
  // t2s_one - t2s_one --> 0
  EXPECT_PRINT(t2s_one - t2s_one, "0");
}

// ---------- Pow simplification ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_PowSimplification) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &x = this->x;
  auto &_2 = this->_2;
  auto &_3 = this->_3;

  using numsim::cas::norm;
  using numsim::cas::trace;

  auto trX = trace(X);
  auto trY = trace(Y);
  auto nX = norm(X);

  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();
  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();

  // --- Identity / zero exponent ---
  EXPECT_PRINT(numsim::cas::pow(trX, 0), "1");
  EXPECT_PRINT(numsim::cas::pow(trX, 1), "tr(X)");
  EXPECT_PRINT(numsim::cas::pow(trX, t2s_zero), "1");
  EXPECT_PRINT(numsim::cas::pow(trX, t2s_one), "tr(X)");
  EXPECT_PRINT(numsim::cas::pow(t2s_one, trX), "1");
  EXPECT_PRINT(numsim::cas::pow(t2s_one, 5), "1");

  // numeric 0/1 via scalar_wrapper
  EXPECT_PRINT(numsim::cas::pow(trX, this->_zero), "1");
  EXPECT_PRINT(numsim::cas::pow(trX, this->_one), "tr(X)");

  // --- pow of pow: pow(pow(tr(X),a),b) → pow(tr(X),a*b) ---
  EXPECT_PRINT(numsim::cas::pow(numsim::cas::pow(trX, 2), 3), "pow(tr(X),6)");
  EXPECT_PRINT(numsim::cas::pow(numsim::cas::pow(trX, 3), 2), "pow(tr(X),6)");
  EXPECT_PRINT(numsim::cas::pow(numsim::cas::pow(trX, _2), _3), "pow(tr(X),6)");
  // a symbolic exponent may be fractional, and (t^2)^(1/2) is |t|, so the
  // nesting stays (the t2s path has no positivity or integer query to lift it)
  EXPECT_PRINT(numsim::cas::pow(numsim::cas::pow(trX, x), _2),
               "pow(pow(tr(X),x),2)");

  // pow of pow with different base expressions
  EXPECT_PRINT(numsim::cas::pow(numsim::cas::pow(nX, 2), 3), "pow(norm(X),6)");

  // --- Negative base: sign pull-out only for integer exponents (#344).
  // pow(-tr(X), 2) is +tr(X)^2.
  EXPECT_PRINT(numsim::cas::pow(-trX, 2), "pow(tr(X),2)");
  EXPECT_PRINT(numsim::cas::pow(-trX, _3), "-pow(tr(X),3)");

  // --- No division folds: pow(e, -e) is e^(-e), not e/e (#344) ---
  EXPECT_PRINT(numsim::cas::pow(trX, -trX), "pow(tr(X),-tr(X))");
  EXPECT_PRINT(numsim::cas::pow(trX * nX, -nX), "pow(norm(X)*tr(X),-norm(X))");

  // --- Mul-pow extraction: pow(a*pow(b,c), d) → pow(a,d)*pow(b,c*d) ---
  EXPECT_PRINT(numsim::cas::pow(trX * numsim::cas::pow(nX, 2), 3),
               "pow(tr(X),3)*pow(norm(X),6)");

  // --- Interplay with existing mul simplifier ---
  // tr(X)*tr(X) creates pow(tr(X),2), then pow(pow(tr(X),2),3) simplifies
  auto t_sq = trX * trX;
  EXPECT_PRINT(t_sq, "pow(tr(X),2)");
  EXPECT_PRINT(numsim::cas::pow(t_sq, 3), "pow(tr(X),6)");
}

// ---------- ADD: constant_add (LHS = scalar_wrapper) ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_ConstantAdd_Simplification) {
  auto &X = this->X;
  auto &_2 = this->_2;

  using numsim::cas::trace;
  auto trX = trace(X);

  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();

  auto wrap = [](int v) {
    return numsim::cas::make_expression<
        numsim::cas::tensor_to_scalar_scalar_wrapper>(
        numsim::cas::make_expression<numsim::cas::scalar_constant>(v));
  };

  // scalar_wrapper + scalar_wrapper → constant fold
  EXPECT_PRINT(wrap(3) + wrap(2), "5");
  EXPECT_PRINT(wrap(5) + wrap(-5), "0");

  // scalar_wrapper + one → constant fold
  EXPECT_PRINT(wrap(3) + t2s_one, "4");
  EXPECT_PRINT(wrap(-1) + t2s_one, "0");

  // scalar_wrapper + add → merge into coeff
  EXPECT_PRINT(wrap(3) + (_2 + trX), "5+tr(X)");

  // scalar_wrapper + (-scalar_wrapper) → constant fold
  EXPECT_PRINT(wrap(3) + (-wrap(1)), "2");
  EXPECT_PRINT(wrap(1) + (-wrap(1)), "0");

  // scalar_wrapper + non-numeric → get_default (creates add)
  EXPECT_PRINT(wrap(3) + trX, "3+tr(X)");
}

// ---------- ADD: one_add (LHS = tensor_to_scalar_one) ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_OneAdd_Simplification) {
  auto &X = this->X;
  auto &_2 = this->_2;

  using numsim::cas::trace;
  auto trX = trace(X);

  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();

  auto wrap = [](int v) {
    return numsim::cas::make_expression<
        numsim::cas::tensor_to_scalar_scalar_wrapper>(
        numsim::cas::make_expression<numsim::cas::scalar_constant>(v));
  };

  // one + scalar_wrapper → constant fold
  EXPECT_PRINT(t2s_one + wrap(3), "4");

  // one + one → 2
  EXPECT_PRINT(t2s_one + t2s_one, "2");

  // one + add → merge into coeff
  EXPECT_PRINT(t2s_one + (_2 + trX), "3+tr(X)");

  // one + (-one) → 0
  EXPECT_PRINT(t2s_one + (-t2s_one), "0");

  // one + non-numeric → get_default (creates add)
  EXPECT_PRINT(t2s_one + trX, "1+tr(X)");
}

// ---------- ADD/SUB: n_ary_mul coefficient combination ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_MulCoeffCombination) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &_2 = this->_2;
  auto &_3 = this->_3;

  using numsim::cas::trace;
  auto trX = trace(X);
  auto trY = trace(Y);

  // n_ary_mul_add: c1*expr + c2*expr → (c1+c2)*expr
  EXPECT_PRINT((_3 * trX) + (_2 * trX), "5*tr(X)");

  // n_ary_mul_add: different children → not combined
  auto sum = (_3 * trX) + (_2 * trY);
  auto s = testcas::S(sum);
  EXPECT_FALSE(s.empty()); // just verify it doesn't crash

  // n_ary_mul_sub: c1*expr - c2*expr → (c1-c2)*expr
  EXPECT_PRINT((_3 * trX) - (_2 * trX), "tr(X)");

  // n_ary_mul_sub: equal → 0
  EXPECT_PRINT((_3 * trX) - (_3 * trX), "0");

  // n_ary_mul_sub: reversed sign
  EXPECT_PRINT((_2 * trX) - (_3 * trX), "-tr(X)");
}

// ---------- SUB: constant_sub and one_sub ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_ConstantAndOneSub_Simplification) {
  auto &X = this->X;
  auto &_2 = this->_2;

  using numsim::cas::trace;
  auto trX = trace(X);

  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();

  auto wrap = [](int v) {
    return numsim::cas::make_expression<
        numsim::cas::tensor_to_scalar_scalar_wrapper>(
        numsim::cas::make_expression<numsim::cas::scalar_constant>(v));
  };

  // constant_sub: scalar_wrapper - scalar_wrapper → constant fold
  EXPECT_PRINT(wrap(5) - wrap(2), "3");

  // constant_sub: scalar_wrapper - one → constant fold
  EXPECT_PRINT(wrap(3) - t2s_one, "2");

  // constant_sub: scalar_wrapper - add → adjust coeff and negate children
  EXPECT_PRINT(wrap(5) - (_2 + trX), "3-tr(X)");

  // one_sub: one - scalar_wrapper → constant fold
  EXPECT_PRINT(t2s_one - wrap(3), "-2");

  // negative_sub: -expr - (coeff + x) → -(expr + coeff + x)
  EXPECT_PRINT(-trX - (_2 + trX), "-(2+2*tr(X))");
  EXPECT_SAME_PRINT(-trX - (wrap(3) + trX), -(wrap(3) + _2 * trX));
}

// ---------- MUL: zero, one, negative, constant_mul ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_MulSimplifier_Specializations) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &_2 = this->_2;

  using numsim::cas::trace;
  auto trX = trace(X);
  auto trY = trace(Y);

  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();
  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();

  auto wrap = [](int v) {
    return numsim::cas::make_expression<
        numsim::cas::tensor_to_scalar_scalar_wrapper>(
        numsim::cas::make_expression<numsim::cas::scalar_constant>(v));
  };

  // zero * expr → zero
  EXPECT_PRINT(t2s_zero * trX, "0");

  // one * expr → expr
  EXPECT_PRINT(t2s_one * trX, "tr(X)");

  // (-expr) * expr → -(expr * expr)
  EXPECT_SAME_PRINT((-trX) * trY, -(trX * trY));

  // constant_mul: scalar_wrapper * scalar_wrapper → numeric multiply
  EXPECT_PRINT(wrap(3) * wrap(2), "6");

  // constant_mul: scalar_wrapper(1) * expr → identity
  EXPECT_PRINT(wrap(1) * trX, "tr(X)");

  // constant_mul: scalar_wrapper * mul → merge coeff
  EXPECT_PRINT(wrap(3) * (_2 * trX), "6*tr(X)");

  // constant_mul: scalar_wrapper * non-numeric → creates mul
  EXPECT_PRINT(wrap(3) * trX, "3*tr(X)");
}

// ---------- Cross-domain subtraction (scalar - t2s, t2s - scalar) ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_CrossDomainSubtraction) {
  auto &X = this->X;
  auto &x = this->x;
  auto &_2 = this->_2;
  auto &_3 = this->_3;

  using numsim::cas::trace;

  auto trX = trace(X);

  // t2s - scalar: tr(X) - scalar_constant(2)
  EXPECT_PRINT(trX - _2, "-2+tr(X)");

  // scalar - t2s: scalar_constant(3) - tr(X)
  EXPECT_PRINT(_3 - trX, "3-tr(X)");

  // t2s - scalar_variable: tr(X) - x
  EXPECT_PRINT(trX - x, "-x+tr(X)");

  // scalar_variable - t2s: x - tr(X)
  EXPECT_PRINT(x - trX, "x-tr(X)");
}

// ---------- Scalar wrapper merging across operations ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_ScalarWrapperMerging) {
  auto &X = this->X;
  auto &x = this->x;
  auto &y = this->y;
  auto &_2 = this->_2;

  using numsim::cas::trace;

  auto trX = trace(X);

  // --- constant_add: wrapper(a) + wrapper(b) → wrapper(a+b) ---
  // Non-numeric scalar wrappers should merge in scalar domain
  EXPECT_SAME_PRINT(trX + x + y, x + y + trX);

  // --- constant_sub: wrapper(a) - wrapper(b) → wrapper(a-b) ---
  EXPECT_SAME_PRINT(x - y + trX, trX + x - y);

  // --- n_ary_add scanning: (trX + wrapper(x)) + wrapper(y) merges wrappers ---
  EXPECT_SAME_PRINT((trX + x) + y, x + y + trX);

  // --- n_ary_sub scanning: (trX + wrapper(x)) - wrapper(y) merges wrappers ---
  EXPECT_SAME_PRINT((trX + x) - y, x - y + trX);

  // --- wrapper cancellation via scalar sub ---
  EXPECT_PRINT(trX + x - x, "tr(X)");

  // --- constant_mul: wrapper(a) * wrapper(b) → wrapper(a*b) ---
  EXPECT_SAME_PRINT((x * trX) * (y * trX), numsim::cas::pow(trX, _2) * x * y);
}

// ---------- trace() simplification ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_TraceSimplification) {
  auto &X = this->X;
  auto &x = this->x;
  auto &_2 = this->_2;
  auto &Zero = this->_Zero;
  auto &One = this->_One;

  using numsim::cas::trace;

  // trace(0) → 0
  EXPECT_PRINT(trace(Zero), "0");

  // trace(I) → dim
  EXPECT_PRINT(trace(One), std::to_string(TestFixture::Dim));

  // #72: trace(identity_tensor) → dim. identity_tensor is a separate
  // node from kronecker_delta (kronecker_delta is rank-2-only; the
  // general identity_tensor carries a rank parameter and arises from
  // differentiation results).
  auto Ident = numsim::cas::make_expression<numsim::cas::identity_tensor>(
      TestFixture::Dim, 2);
  EXPECT_PRINT(trace(Ident), std::to_string(TestFixture::Dim));

  // trace(s*A) → s*trace(A)
  EXPECT_PRINT(trace(_2 * X), "2*tr(X)");
  EXPECT_PRINT(trace(x * X), "x*tr(X)");

  // normal case unchanged
  EXPECT_PRINT(trace(X), "tr(X)");
}

//
// trace and the Frobenius norm are transpose-invariant
//
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_TraceNormTransGaps) {
  auto &X = this->X;
  using numsim::cas::norm;
  using numsim::cas::trace;
  using numsim::cas::trans;
  EXPECT_PRINT(trace(trans(X)), "tr(X)");
  EXPECT_PRINT(norm(trans(X)), "norm(X)");
}

//
// Invariants of a negated argument and the trace of a rank-1 outer product
//
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_NegationAndOuterFolds) {
  auto &X = this->X;
  auto Dim = TestFixture::Dim;
  using numsim::cas::det;
  using numsim::cas::dot;
  using numsim::cas::norm;
  using numsim::cas::otimes;
  using numsim::cas::trace;
  EXPECT_SAME_PRINT(trace(-X), -trace(X));
  EXPECT_SAME_PRINT(norm(-X), norm(X));
  EXPECT_SAME_PRINT(dot(-X), dot(X));
  EXPECT_SAME_PRINT(det(-X), Dim % 2 == 0 ? det(X) : -det(X));

  auto [u, v] = numsim::cas::make_tensor_variable(std::tuple{"u", Dim, 1},
                                                  std::tuple{"v", Dim, 1});
  EXPECT_SAME_PRINT(trace(otimes(u, v)),
                    numsim::cas::dot_product(u, numsim::cas::sequence{1}, v,
                                             numsim::cas::sequence{1}));
}

//
// Every t2s rule fires on its pattern and declines otherwise; chirality and
// outer-product are covered by the end-to-end det tests
//
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_FunctionRulesUnitCoverage) {
  namespace r = numsim::cas::t2s_rules;
  using numsim::cas::inv;
  using numsim::cas::trans;
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Zero = this->_Zero;
  auto &One = this->_One;
  auto &_2 = this->_2;

  // dot
  EXPECT_TRUE(r::try_dot_product_zero(Zero, X));
  EXPECT_FALSE(r::try_dot_product_zero(X, Y));
  EXPECT_TRUE(r::try_dot_zero(Zero));
  EXPECT_FALSE(r::try_dot_zero(X));
  EXPECT_TRUE(r::try_dot_negative(-X));
  EXPECT_FALSE(r::try_dot_negative(X));

  // trace
  EXPECT_TRUE(r::try_trace_zero(Zero));
  EXPECT_FALSE(r::try_trace_zero(X));
  EXPECT_TRUE(r::try_trace_identity(One));
  EXPECT_FALSE(r::try_trace_identity(X));
  EXPECT_TRUE(r::try_trace_scalar_mul(_2 * X));
  EXPECT_FALSE(r::try_trace_scalar_mul(X));
  EXPECT_TRUE(r::try_trace_add(X + Y));
  EXPECT_FALSE(r::try_trace_add(X));
  EXPECT_TRUE(r::try_trace_negative(-X));
  EXPECT_FALSE(r::try_trace_negative(X));
  auto [u, v] =
      numsim::cas::make_tensor_variable(std::tuple{"u", TestFixture::Dim, 1},
                                        std::tuple{"v", TestFixture::Dim, 1});
  EXPECT_TRUE(r::try_trace_outer_product(numsim::cas::otimes(u, v)));
  EXPECT_FALSE(r::try_trace_outer_product(X));

  // norm
  EXPECT_TRUE(r::try_norm_zero(Zero));
  EXPECT_FALSE(r::try_norm_zero(X));
  EXPECT_TRUE(r::try_norm_scalar_mul(_2 * X));
  EXPECT_FALSE(r::try_norm_scalar_mul(X));
  EXPECT_TRUE(r::try_norm_negative(-X));
  EXPECT_FALSE(r::try_norm_negative(X));

  // det
  EXPECT_TRUE(r::try_det_zero(Zero));
  EXPECT_FALSE(r::try_det_zero(X));
  EXPECT_TRUE(r::try_det_identity(One));
  EXPECT_FALSE(r::try_det_identity(X));
  EXPECT_TRUE(r::try_det_inv(inv(X)));
  EXPECT_FALSE(r::try_det_inv(X));
  EXPECT_TRUE(r::try_det_scalar_mul(_2 * X));
  EXPECT_FALSE(r::try_det_scalar_mul(X));
  EXPECT_TRUE(r::try_det_mul(X * Y));
  EXPECT_FALSE(r::try_det_mul(X));
  EXPECT_TRUE(r::try_det_negative(-X));
  EXPECT_FALSE(r::try_det_negative(X));

  // transpose-keyed rules (trans is degenerate at dim 1)
  EXPECT_FALSE(r::try_trace_of_trans(X));
  EXPECT_FALSE(r::try_norm_of_trans(X));
  EXPECT_FALSE(r::try_det_trans(X));
  if constexpr (TestFixture::Dim >= 2) {
    EXPECT_TRUE(r::try_trace_of_trans(trans(X)));
    EXPECT_TRUE(r::try_norm_of_trans(trans(X)));
    EXPECT_TRUE(r::try_det_trans(trans(X)));
  }

  // exp / sqrt take t2s scalars
  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();
  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();
  auto trX = numsim::cas::trace(X); // a t2s expr, not zero/one/log/wrapper
  auto logtr = numsim::cas::log(trX);
  auto wrap1 = numsim::cas::make_expression<
      numsim::cas::tensor_to_scalar_scalar_wrapper>(
      numsim::cas::get_scalar_one());
  EXPECT_TRUE(r::try_exp_zero(t2s_zero));
  EXPECT_FALSE(r::try_exp_zero(trX));
  EXPECT_TRUE(r::try_exp_of_log(logtr));
  EXPECT_FALSE(r::try_exp_of_log(trX));
  EXPECT_TRUE(r::try_sqrt_zero(t2s_zero));
  EXPECT_FALSE(r::try_sqrt_zero(trX));
  EXPECT_TRUE(r::try_sqrt_one(t2s_one));
  EXPECT_FALSE(r::try_sqrt_one(trX));
  EXPECT_TRUE(r::try_sqrt_wrapper_one(wrap1));
  EXPECT_FALSE(r::try_sqrt_wrapper_one(trX));
}

// ---------- det() simplification ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_DetSimplification) {
  auto &X = this->X;
  auto &Zero = this->_Zero;
  auto &One = this->_One;

  using numsim::cas::det;

  // det(0) → 0
  EXPECT_PRINT(det(Zero), "0");

  // det(I) → 1 (kronecker_delta form)
  EXPECT_PRINT(det(One), "1");

  // normal case unchanged
  EXPECT_PRINT(det(X), "det(X)");
}

// ---------- det() construction-time rules added by #70 ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_DetExtendedRules) {
  auto &X = this->X;
  constexpr auto Dim = TestFixture::Dim;

  using numsim::cas::det;
  using numsim::cas::inv;
  using numsim::cas::otimes;
  using numsim::cas::trans;

  // #70: det(identity_tensor) → 1 (general identity, distinct node from
  // kronecker_delta which is already covered above).
  auto Ident =
      numsim::cas::make_expression<numsim::cas::identity_tensor>(Dim, 2);
  EXPECT_PRINT(det(Ident), "1");

  // #70: det(inv(A)) → 1/det(A)
  EXPECT_PRINT(det(inv(X)), "pow(det(X),-1)");

  // #70: det(trans(A)) → det(A)
  EXPECT_PRINT(det(trans(X)), "det(X)");

  // #70: det(u ⊗ v) → 0 for dim ≥ 2. For dim = 1 the outer product is
  // a 1×1 scalar whose determinant is the scalar itself — don't fold.
  auto u = numsim::cas::make_expression<numsim::cas::tensor>(
      "u", static_cast<std::size_t>(Dim), std::size_t{1});
  auto v = numsim::cas::make_expression<numsim::cas::tensor>(
      "v", static_cast<std::size_t>(Dim), std::size_t{1});
  if constexpr (Dim >= 2) {
    EXPECT_PRINT(det(otimes(u, v)), "0");
  }
}

// ---------- Composition: #70 × #71 interaction ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_DetInvScalarComposition) {
  auto &X = this->X;
  auto &x = this->x;
  constexpr auto Dim = TestFixture::Dim;

  using numsim::cas::det;
  using numsim::cas::inv;

  // det(inv(inv(A))) → det(A). Tests that the inner inv(inv) collapses
  // to A before det() sees it (rather than redundantly forming
  // pow(pow(det(A),-1),-1)).
  EXPECT_PRINT(det(inv(inv(X))), "det(X)");

  // det(x · inv(A)) → x^dim / det(A). Exercises both rules together:
  // the scalar pulls out as x^dim (existing rule), and the inv reduces
  // to 1/det(A) (new #70 rule). Locks in the interaction.
  if constexpr (Dim == 1) {
    EXPECT_PRINT(det(x * inv(X)), "x/det(X)");
  } else if constexpr (Dim == 2) {
    EXPECT_PRINT(det(x * inv(X)), "pow(x,2)/det(X)");
  } else if constexpr (Dim == 3) {
    EXPECT_PRINT(det(x * inv(X)), "pow(x,3)/det(X)");
  }
}

// ---------- norm() simplification ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_NormSimplification) {
  auto &X = this->X;
  auto &Zero = this->_Zero;

  using numsim::cas::norm;

  // norm(0) → 0
  EXPECT_PRINT(norm(Zero), "0");

  // normal case unchanged
  EXPECT_PRINT(norm(X), "norm(X)");
}

// ---------- eigenvalue() (#226) ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_Eigenvalue) {
  auto &X = this->X;
  constexpr auto Dim = TestFixture::Dim;

  using numsim::cas::eigen_decomposition;
  using numsim::cas::invalid_expression_error;

  // eigendecomposition is only defined for dim 2/3 (tmech support);
  // dim-1 is rejected at construction.
  if constexpr (Dim == 1) {
    EXPECT_THROW(eigen_decomposition{X}, invalid_expression_error);
    return;
  } else {
    // Prints as eig_<index>(A).
    EXPECT_PRINT(eigen_decomposition(X).value(0), "eig_0(X)");

    // Same tensor + same index → identical expression (equal hash).
    EXPECT_EQ(eigen_decomposition(X).value(0).get().hash_value(),
              eigen_decomposition(X).value(0).get().hash_value());

    // Index is folded into the hash: different eigenvalues of the same
    // tensor are distinct expressions (#266-style disambiguation).
    EXPECT_PRINT(eigen_decomposition(X).value(1), "eig_1(X)");
    EXPECT_NE(eigen_decomposition(X).value(0).get().hash_value(),
              eigen_decomposition(X).value(1).get().hash_value());
  }
}

// ---------- trace() linearity ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_TraceLinearity) {
  auto &X = this->X;
  auto &Y = this->Y;
  auto &Z = this->Z;
  auto &_2 = this->_2;

  using numsim::cas::trace;

  // trace(A+B) → trace(A) + trace(B)
  EXPECT_SAME_PRINT(trace(X + Y), trace(X) + trace(Y));

  // trace(A+B+C) → trace(A) + trace(B) + trace(C)
  EXPECT_SAME_PRINT(trace(X + Y + Z), trace(X) + trace(Y) + trace(Z));

  // trace(2*A + B) → 2*trace(A) + trace(B) (scalar pull-through composes)
  EXPECT_SAME_PRINT(trace(_2 * X + Y), _2 * trace(X) + trace(Y));
}

// ---------- det() scaling ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_DetScaling) {
  auto &X = this->X;
  auto &x = this->x;
  auto &_2 = this->_2;

  using numsim::cas::det;

  constexpr auto Dim = TestFixture::Dim;

  // det(2*A) → 2^dim * det(A)  (pow(2,dim) folds to a numeric constant)
  if constexpr (Dim == 1) {
    EXPECT_PRINT(det(_2 * X), "2*det(X)");
  } else if constexpr (Dim == 2) {
    EXPECT_PRINT(det(_2 * X), "4*det(X)");
  } else if constexpr (Dim == 3) {
    EXPECT_PRINT(det(_2 * X), "8*det(X)");
  }

  // det(x*A) → pow(x, dim) * det(A)
  if constexpr (Dim == 1) {
    EXPECT_PRINT(det(x * X), "x*det(X)");
  } else {
    EXPECT_PRINT(det(x * X), "pow(x," + std::to_string(Dim) + ")*det(X)");
  }
}

// ---------- det() multiplicativity ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_DetMultiplicativity) {
  auto &X = this->X;
  auto &Y = this->Y;

  using numsim::cas::det;

  // det(A*B) → det(A)*det(B)
  EXPECT_SAME_PRINT(det(X * Y), det(X) * det(Y));
}

// ---------- norm() scaling ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_NormScaling) {
  auto &X = this->X;
  auto &x = this->x;
  auto &_2 = this->_2;

  using numsim::cas::norm;

  // norm(2*A) → 2*norm(A)  (abs(2)=2 since 2 is positive)
  EXPECT_PRINT(norm(_2 * X), "2*norm(X)");

  // norm(x*A) → abs(x)*norm(A)
  EXPECT_PRINT(norm(x * X), "abs(x)*norm(X)");
}

// ---------- exp() simplification ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_ExpSimplification) {
  auto &X = this->X;

  using numsim::cas::exp;
  using numsim::cas::log;
  using numsim::cas::trace;

  auto trX = trace(X);
  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();

  // exp(0) → 1
  EXPECT_PRINT(exp(t2s_zero), "1");

  // exp(log(tr(X))) → tr(X) (inverse pair)
  EXPECT_PRINT(exp(log(trX)), "tr(X)");

  // normal case unchanged
  EXPECT_PRINT(exp(trX), "exp(tr(X))");

  // exp(tr(X)) + exp(tr(X)) → 2*exp(tr(X))
  EXPECT_PRINT(exp(trX) + exp(trX), "2*exp(tr(X))");
}

// ---------- sqrt() simplification ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_SqrtSimplification) {
  auto &X = this->X;

  using numsim::cas::sqrt;
  using numsim::cas::trace;

  auto trX = trace(X);
  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();
  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();

  // sqrt(0) → 0
  EXPECT_PRINT(sqrt(t2s_zero), "0");

  // sqrt(1) → 1
  EXPECT_PRINT(sqrt(t2s_one), "1");

  // normal case unchanged
  EXPECT_PRINT(sqrt(trX), "sqrt(tr(X))");
}

// ---------- exp(a)^n → exp(n*a) ----------
TYPED_TEST(TensorToScalarExpressionTest, TensorToScalar_ExpPowSimplification) {
  auto &X = this->X;
  auto &_2 = this->_2;

  using numsim::cas::exp;
  using numsim::cas::trace;

  auto trX = trace(X);

  EXPECT_PRINT(numsim::cas::pow(exp(trX), _2), "exp(2*tr(X))");
}

// ---------- Operator early-exit coverage: zero/one for +,-,*,/,neg ----------
TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_OperatorEarlyExit_MulRhsZeroAndOne) {
  auto &X = this->X;

  using numsim::cas::trace;
  auto trX = trace(X);

  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();
  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();

  // expr * 0 → 0
  EXPECT_PRINT(trX * t2s_zero, "0");
  // expr * 1 → expr
  EXPECT_PRINT(trX * t2s_one, "tr(X)");
}

TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_OperatorEarlyExit_NegZero) {
  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();

  // -0 → 0
  auto result = -t2s_zero;
  EXPECT_TRUE(numsim::cas::is_same<numsim::cas::tensor_to_scalar_zero>(result));
  EXPECT_PRINT(result, "0");
}

TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_OperatorEarlyExit_NegNeg) {
  auto &X = this->X;

  using numsim::cas::trace;
  auto trX = trace(X);

  // -(-tr(X)) → tr(X)
  EXPECT_PRINT(-(-trX), "tr(X)");
}

// ---------------------------------------------------------------------------
// #135 / #210 — tensor_to_scalar_if_then_else
// ---------------------------------------------------------------------------

TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_IfThenElseConstFoldsZeroCondToElse) {
  auto &X = this->X;
  using numsim::cas::if_then_else;
  auto t2s_zero =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_zero>();
  auto trX = numsim::cas::trace(X);
  auto detX = numsim::cas::det(X);
  EXPECT_EQ(if_then_else(t2s_zero, trX, detX), detX);
}

TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_IfThenElseConstFoldsOneCondToThen) {
  auto &X = this->X;
  using numsim::cas::if_then_else;
  auto t2s_one =
      numsim::cas::make_expression<numsim::cas::tensor_to_scalar_one>();
  auto trX = numsim::cas::trace(X);
  auto detX = numsim::cas::det(X);
  EXPECT_EQ(if_then_else(t2s_one, trX, detX), trX);
}

TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_IfThenElseEqualBranchesCollapse) {
  auto &X = this->X;
  using numsim::cas::if_then_else;
  auto trX = numsim::cas::trace(X);
  auto detX = numsim::cas::det(X);
  // if_then_else(cond, a, a) → a regardless of cond
  EXPECT_EQ(if_then_else(detX, trX, trX), trX);
}

TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_IfThenElsePrintHasFunctionForm) {
  auto &X = this->X;
  using numsim::cas::if_then_else;
  auto trX = numsim::cas::trace(X);
  auto detX = numsim::cas::det(X);
  EXPECT_PRINT(if_then_else(detX, trX, detX),
               "if_then_else(det(X),tr(X),det(X))");
}

TYPED_TEST(TensorToScalarExpressionTest,
           TensorToScalar_IfThenElseDiffProducesT2sConditionedTensor) {
  // #241 close: d/dA t2s_if_then_else(cond, a(A), b(A)) now returns
  // tensor_if_then_else_t2s(cond, da/dA, db/dA) — the t2s-conditioned
  // tensor selector added in this PR. Pre-#241 this threw
  // not_implemented_error (an immediate mitigation against the
  // silent-wrong behavior described in the issue body).
  auto &X = this->X;
  using numsim::cas::if_then_else;
  auto trX = numsim::cas::trace(X);
  auto detX = numsim::cas::det(X);
  // Use a non-constant cond so the factory's const-cond folds don't
  // collapse the if_then_else before diff sees it.
  auto expr = if_then_else(trX, trX, detX);
  numsim::cas::expression_holder<numsim::cas::tensor_expression> d;
  ASSERT_NO_THROW(d = numsim::cas::diff(expr, X));
  ASSERT_TRUE(d.is_valid());
  // The result is a tensor_if_then_else_t2s with the original cond
  // and branches replaced by their derivatives.
  EXPECT_TRUE(numsim::cas::is_same<numsim::cas::tensor_if_then_else_t2s>(d))
      << "Expected tensor_if_then_else_t2s; got: " << numsim::cas::to_string(d);
  EXPECT_EQ(d.get().rank(), X.get().rank());
  EXPECT_EQ(d.get().dim(), X.get().dim());
}

// #354 — a symbolic scalar_wrapper multiplied into an existing t2s mul must
// survive as a factor (it was silently dropped and the coefficient reset).
TYPED_TEST(TensorToScalarExpressionTest,
           SymbolicWrapperFactorSurvivesMulMerge) {
  auto &X = this->X;
  auto &x = this->x;
  using numsim::cas::det;
  using numsim::cas::trace;
  auto f = trace(X) * det(X); // tensor_to_scalar_mul
  auto w = numsim::cas::make_expression<
      numsim::cas::tensor_to_scalar_scalar_wrapper>(x);
  auto e = w * f; // wrapper-first: hits constant_mul::dispatch(mul)
  auto const s = numsim::cas::to_string(e);
  EXPECT_NE(s.find("x"), std::string::npos) << s;
}

// Review on #354: chained wrapper collisions must fold, not throw.
TYPED_TEST(TensorToScalarExpressionTest, ChainedWrapperCollisionFolds) {
  auto &X = this->X;
  auto &x = this->x;
  using numsim::cas::trace;
  auto w = [](auto e) {
    return numsim::cas::make_expression<
        numsim::cas::tensor_to_scalar_scalar_wrapper>(e);
  };
  // build a mul already holding w(x) and w(x*x); multiplying by w(x) makes
  // w(x)*w(x) -> w(x^2) collide with the stored w(x*x)
  auto m = (trace(X) * w(x)) * w(x * x);
  numsim::cas::expression_holder<numsim::cas::tensor_to_scalar_expression> e;
  EXPECT_NO_THROW(e = w(x) * m);
  auto const s = numsim::cas::to_string(e);
  EXPECT_NE(s.find("pow("), std::string::npos) << s;
}

// The invariants are defined for rank-2 operands only; a malformed node must
// not reach the evaluator in Release either.
TEST(T2sShapeValidation, InvariantsRejectNonRank2) {
  using namespace numsim::cas;
  auto X = make_expression<tensor>("X", 3, 2);
  auto C = make_expression<tensor>("C", 3, 4);
  auto u = make_expression<tensor>("u", 3, 1);
  auto Z4 = make_expression<tensor_zero>(3, 4);
  EXPECT_THROW((void)trace(C), invalid_expression_error);
  EXPECT_THROW((void)trace(u), invalid_expression_error);
  EXPECT_THROW((void)norm(C), invalid_expression_error);
  EXPECT_THROW((void)det(C), invalid_expression_error);
  // rules that short-circuit must validate first
  EXPECT_THROW((void)trace(Z4), invalid_expression_error);
  EXPECT_THROW((void)norm(Z4), invalid_expression_error);
  EXPECT_THROW((void)det(Z4), invalid_expression_error);
  // the invariant wrappers inherit the gate
  EXPECT_THROW((void)first_invariant(C), invalid_expression_error);
  EXPECT_THROW((void)third_invariant(C), invalid_expression_error);
  EXPECT_NO_THROW((void)trace(X));
  EXPECT_NO_THROW((void)norm(X));
  EXPECT_NO_THROW((void)det(X));
}

// A numeric exponent is canonicalised like the scalar domain's: a negative
// number is the negation of a positive constant.
TEST(T2sPowNumericExponent, NegativeExponentIsCanonical) {
  using namespace numsim::cas;
  auto C = make_expression<tensor>("C", 3, 2);
  auto t = trace(C);
  using sc = expression_holder<scalar_expression>;
  auto const canon_int = -sc{make_expression<scalar_constant>(2)};
  auto const canon_flt = -sc{make_expression<scalar_constant>(2.5)};
  EXPECT_TRUE(*pow(t, -2) == *pow(t, canon_int));
  EXPECT_TRUE(*pow(t, -2.5) == *pow(t, canon_flt));
  EXPECT_TRUE(*pow(det(C), -2) == *pow(det(C), canon_int));
  const long long ll = -2;
  EXPECT_TRUE(*pow(t, ll) == *pow(t, canon_int));
}

TEST(T2sPowNumericExponent, DerivativePrintsCanonically) {
  using namespace numsim::cas;
  auto C = make_expression<tensor>("C", 3, 2);
  auto t = trace(C);
  using sc = expression_holder<scalar_expression>;
  auto const canon = -sc{make_expression<scalar_constant>(2)};
  EXPECT_EQ(to_string(diff(pow(t, -2), C)), to_string(diff(pow(t, canon), C)));
  EXPECT_PRINT(diff(pow(t, -2), C), "-(2)/pow(tr(C),3)*I");
}

TEST(TensorPowNumericExponent, NegativeExponentIsCanonical) {
  using namespace numsim::cas;
  auto A = make_expression<tensor>("A", 3, 2);
  using sc = expression_holder<scalar_expression>;
  auto const canon = -sc{make_expression<scalar_constant>(2)};
  EXPECT_TRUE(*pow(A, -2) == *pow(A, canon));
}

#endif // TENSORTOSCALAREXPRESSIONTEST_H
