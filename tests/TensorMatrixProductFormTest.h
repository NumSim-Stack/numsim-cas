#ifndef TENSORMATRIXPRODUCTFORMTEST_H
#define TENSORMATRIXPRODUCTFORMTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/tensor/visitors/tensor_evaluator.h"
#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <memory>
#include <tmech/tmech.h>
#include <tuple>
#include <type_traits>

namespace numsim::tenscas {

namespace {

using mpf_holder = expression_holder<tensor_expression>;

// One single-index contraction of two rank-2 operands: contracted slot of
// each (1-based) and the matrix product it is.
struct mpf_spelling {
  std::size_t lhs_slot;
  std::size_t rhs_slot;
  bool trans_lhs;
  bool trans_rhs;
};

constexpr std::array<mpf_spelling, 4> mpf_spellings{{{2, 1, false, false},
                                                     {1, 1, true, false},
                                                     {2, 2, false, true},
                                                     {1, 2, true, true}}};

mpf_holder mpf_contract(mpf_holder const &a, mpf_spelling s,
                        mpf_holder const &b) {
  return inner_product(a, sequence{s.lhs_slot}, b, sequence{s.rhs_slot});
}

// The contraction as an inner_product node, built past the factory: the old
// spelling, evaluated and differentiated by the inner-product rules.
mpf_holder mpf_old_spelling(mpf_holder const &a, mpf_spelling s,
                            mpf_holder const &b) {
  return make_expression<inner_product_wrapper>(a, sequence{s.lhs_slot}, b,
                                                sequence{s.rhs_slot});
}

mpf_holder mpf_product(mpf_holder const &a, mpf_spelling s,
                       mpf_holder const &b) {
  return (s.trans_lhs ? trans(a) : a) * (s.trans_rhs ? trans(b) : b);
}

template <std::size_t Dim, std::size_t Rank>
tmech::tensor<double, Dim, Rank> mpf_value(tensor_evaluator<double> &ev,
                                           mpf_holder const &e) {
  auto const r = ev.apply(e);
  return static_cast<tensor_data<double, Dim, Rank> const &>(*r).data();
}

} // namespace

template <typename DimT>
class TensorMatrixProductFormTest : public ::testing::Test {
protected:
  static constexpr std::size_t dim = DimT::value;

  TensorMatrixProductFormTest() {
    std::tie(F, X, A, B) =
        make_tensor_variable(std::tuple{"F", dim, std::size_t{2}},
                             std::tuple{"X", dim, std::size_t{2}},
                             std::tuple{"A", dim, std::size_t{2}},
                             std::tuple{"B", dim, std::size_t{2}});
    std::tie(s) = make_scalar_variable("s");
    set(F, 0.3);
    set(X, -0.7);
    set(A, 1.1);
    set(B, 0.4);
    ev.set_scalar(s, 1.7);
  }

  // A fixed, non-symmetric value for each symbol.
  void set(mpf_holder const &t, double shift) {
    tmech::tensor<double, dim, 2> v;
    for (std::size_t i = 0; i < dim; ++i)
      for (std::size_t j = 0; j < dim; ++j)
        v(i, j) = shift + 0.5 * static_cast<double>(i) -
                  0.25 * static_cast<double>(j * j) + (i == j ? 1.0 : 0.0);
    ev.set(t, std::make_shared<tensor_data<double, dim, 2>>(v));
  }

  template <std::size_t Rank>
  bool same_value(mpf_holder const &lhs, mpf_holder const &rhs) {
    return tmech::almost_equal(mpf_value<dim, Rank>(ev, lhs),
                               mpf_value<dim, Rank>(ev, rhs), 1e-11);
  }

  mpf_holder F, X, A, B;
  expression_holder<scalar_expression> s;
  tensor_evaluator<double> ev;
};

using MatrixProductFormDims =
    ::testing::Types<std::integral_constant<std::size_t, 2>,
                     std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(TensorMatrixProductFormTest, MatrixProductFormDims);

// The spellings of the issue compare equal and their like terms cancel.
TYPED_TEST(TensorMatrixProductFormTest, IssueSpellingsAreOneExpression) {
  auto const &F = this->F;
  auto const &X = this->X;
  auto const C1 = trans(F) * F;
  auto const C2 = inner_product(F, sequence{1}, F, sequence{1});
  auto const C3 = inner_product(trans(F), sequence{2}, F, sequence{1});
  EXPECT_EQ(C1, C3);
  EXPECT_EQ(C1, C2);
  EXPECT_EQ(trace(C1), trace(C2));
  EXPECT_TRUE(is_same<tensor_zero>(C1 - C3)) << C1 - C3;
  EXPECT_TRUE(is_same<tensor_zero>(C1 - C2)) << C1 - C2;
  auto const d = F * X - inner_product(F, sequence{2}, X, sequence{1});
  EXPECT_TRUE(is_same<tensor_zero>(d)) << d;
}

// Every single-index contraction of two rank-2 operands is the matrix
// product, with the value of the inner product it replaces.
TYPED_TEST(TensorMatrixProductFormTest, EachSpellingIsTheMatrixProduct) {
  auto const &A = this->A;
  auto const &B = this->B;
  for (auto const sp : mpf_spellings) {
    SCOPED_TRACE(::testing::Message() << "inner(A,{" << sp.lhs_slot << "},B,{"
                                      << sp.rhs_slot << "})");
    auto const c = mpf_contract(A, sp, B);
    EXPECT_FALSE(is_same<inner_product_wrapper>(c)) << c;
    EXPECT_EQ(c, mpf_product(A, sp, B));
    EXPECT_TRUE(this->template same_value<2>(c, mpf_old_spelling(A, sp, B)));
  }
}

// An operand that is already a transpose loses it: no trans(trans(A)).
TYPED_TEST(TensorMatrixProductFormTest, TransposedOperandsFold) {
  auto const &A = this->A;
  auto const &B = this->B;
  EXPECT_EQ(inner_product(trans(A), sequence{1}, B, sequence{1}), A * B);
  EXPECT_EQ(inner_product(A, sequence{2}, trans(B), sequence{2}), A * B);
  EXPECT_EQ(inner_product(trans(A), sequence{1}, trans(B), sequence{2}), A * B);
  EXPECT_EQ(inner_product(trans(A), sequence{2}, trans(B), sequence{1}),
            trans(A) * trans(B));
  for (auto const sp : mpf_spellings) {
    auto const tA = trans(A);
    auto const c = mpf_contract(tA, sp, B);
    EXPECT_TRUE(this->template same_value<2>(c, mpf_old_spelling(tA, sp, B)))
        << c;
  }
}

// Sums, scaled and negated operands take the same form, and like terms of
// the different spellings merge.
TYPED_TEST(TensorMatrixProductFormTest, CompoundOperandsAndLikeTerms) {
  auto const &A = this->A;
  auto const &B = this->B;
  auto const &X = this->X;
  auto const &s = this->s;
  std::array<std::pair<mpf_holder, mpf_holder>, 4> const operands{
      {{A + B, X}, {s * A, B}, {-A, B}, {A, 2 * (B - X)}}};
  for (auto const &[l, r] : operands) {
    for (auto const sp : mpf_spellings) {
      SCOPED_TRACE(::testing::Message()
                   << "inner(" << l << ",{" << sp.lhs_slot << "}," << r << ",{"
                   << sp.rhs_slot << "})");
      auto const c = mpf_contract(l, sp, r);
      EXPECT_EQ(c, mpf_product(l, sp, r));
      EXPECT_TRUE(this->template same_value<2>(c, mpf_old_spelling(l, sp, r)));
      auto const diff_of_spellings = c - mpf_product(l, sp, r);
      EXPECT_TRUE(is_same<tensor_zero>(diff_of_spellings)) << diff_of_spellings;
    }
  }
  auto const twice =
      inner_product(A, sequence{1}, B, sequence{1}) + trans(A) * B;
  EXPECT_EQ(twice, 2 * (trans(A) * B));
}

// The derivative of the matrix product has the value of the derivative of
// the inner product it replaces, with respect to either operand.
TYPED_TEST(TensorMatrixProductFormTest, DerivativesKeepTheirValue) {
  auto const &F = this->F;
  auto const &A = this->A;
  auto const &B = this->B;
  for (auto const sp : mpf_spellings) {
    SCOPED_TRACE(::testing::Message()
                 << "spelling {" << sp.lhs_slot << "},{" << sp.rhs_slot << "}");
    auto const c = mpf_contract(A, sp, B);
    auto const old = mpf_old_spelling(A, sp, B);
    EXPECT_TRUE(this->template same_value<4>(diff(c, A), diff(old, A)));
    EXPECT_TRUE(this->template same_value<4>(diff(c, B), diff(old, B)));
    auto const cF = mpf_contract(F, sp, F);
    auto const oldF = mpf_old_spelling(F, sp, F);
    EXPECT_TRUE(this->template same_value<4>(diff(cF, F), diff(oldF, F)));
    EXPECT_TRUE(
        this->template same_value<2>(diff(trace(cF), F), diff(trace(oldF), F)));
    auto const sA = this->s * A;
    auto const cs = mpf_contract(sA, sp, B);
    auto const olds = mpf_old_spelling(sA, sp, B);
    EXPECT_TRUE(this->template same_value<4>(diff(cs, A), diff(olds, A)));
  }
  // d tr(F^T F)/dF = 2F in every spelling.
  auto const C2 = inner_product(F, sequence{1}, F, sequence{1});
  EXPECT_TRUE(this->template same_value<2>(diff(trace(C2), F), 2 * F));
}

// Symmetric, skew and orthogonal operands and the Gram form keep the rules
// of the matrix product.
TYPED_TEST(TensorMatrixProductFormTest, AnnotatedOperands) {
  constexpr auto dim = TestFixture::dim;
  auto const &B = this->B;
  auto const &F = this->F;
  auto [S] =
      make_tensor_variable(std::tuple{"S", dim, std::size_t{2}}, Symmetric{});
  auto [W] = make_tensor_variable(std::tuple{"W", dim, std::size_t{2}}, Skew{});
  auto [R] =
      make_tensor_variable(std::tuple{"R", dim, std::size_t{2}}, orthogonal{});
  tmech::tensor<double, dim, 2> w;
  for (std::size_t i = 0; i < dim; ++i)
    for (std::size_t j = 0; j < dim; ++j)
      w(i, j) = 0.3 * static_cast<double>(i) - 0.3 * static_cast<double>(j) +
                (i < j ? 0.2 : (i > j ? -0.2 : 0.0));
  this->ev.set(W, std::make_shared<tensor_data<double, dim, 2>>(w));

  auto const sb = inner_product(S, sequence{1}, B, sequence{1});
  EXPECT_EQ(sb, S * B);
  EXPECT_EQ(sb, inner_product(S, sequence{2}, B, sequence{1}));
  auto const wb = inner_product(W, sequence{1}, B, sequence{1});
  EXPECT_EQ(wb, (-W) * B);
  EXPECT_TRUE(this->template same_value<2>(
      wb, mpf_old_spelling(W, mpf_spellings[1], B)));
  EXPECT_TRUE(
      is_same<identity_tensor>(inner_product(R, sequence{1}, R, sequence{1})));
  EXPECT_TRUE(
      is_same<identity_tensor>(inner_product(R, sequence{2}, R, sequence{2})));

  auto const gram = inner_product(F, sequence{1}, F, sequence{1});
  EXPECT_TRUE(is_symmetric(gram));
  EXPECT_TRUE(is_positive_semidefinite(gram));
  EXPECT_TRUE(is_symmetric(inner_product(F, sequence{2}, F, sequence{2})));
}

// The derivative with respect to a scalar keeps its value too.
TYPED_TEST(TensorMatrixProductFormTest, ScalarDerivativeKeepsItsValue) {
  auto const &A = this->A;
  auto const &B = this->B;
  auto const &X = this->X;
  auto const &s = this->s;
  auto const l = A + s * B;
  for (auto const sp : mpf_spellings) {
    SCOPED_TRACE(::testing::Message()
                 << "spelling {" << sp.lhs_slot << "},{" << sp.rhs_slot << "}");
    auto const c = mpf_contract(l, sp, X);
    auto const old = mpf_old_spelling(l, sp, X);
    EXPECT_TRUE(this->template same_value<2>(diff(c, s), diff(old, s)));
    auto const cc = mpf_contract(l, sp, l);
    auto const oldcc = mpf_old_spelling(l, sp, l);
    EXPECT_TRUE(this->template same_value<2>(diff(cc, s), diff(oldcc, s)));
  }
}

// Other contractions keep the inner-product node.
TYPED_TEST(TensorMatrixProductFormTest, OtherContractionsAreUnchanged) {
  constexpr auto dim = TestFixture::dim;
  auto const &A = this->A;
  auto const T3 = make_expression<tensor>("T", dim, std::size_t{3});
  EXPECT_TRUE(is_same<inner_product_wrapper>(
      inner_product(T3, sequence{3}, A, sequence{1})));
  EXPECT_TRUE(is_same<inner_product_wrapper>(
      inner_product(A, sequence{2}, T3, sequence{1})));
  auto const P = P_sym(dim);
  EXPECT_TRUE(is_same<inner_product_wrapper>(
      inner_product(P, sequence{4}, otimes(A, A), sequence{1})));
}

} // namespace numsim::tenscas

#endif // TENSORMATRIXPRODUCTFORMTEST_H
