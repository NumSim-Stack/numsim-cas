#ifndef TENSORTRANSPOSEFORMTEST_H
#define TENSORTRANSPOSEFORMTEST_H

#include "numsim_cas/core/diff.h"
#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/tensor/visitors/tensor_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <ranges>
#include <string>
#include <tmech/tmech.h>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace numsim::cas {

namespace transpose_form_test {

using holder = expression_holder<tensor_expression>;

// trans(X) as a permutation node, built past trans(): the spelling the
// normal form must agree with in value and derivative.
inline holder raw_trans(holder const &x) {
  return make_expression<permute_indices_wrapper>(x, sequence{2, 1});
}

inline bool is_transpose(holder const &e) {
  return is_same<permute_indices_wrapper>(e) &&
         e.get<permute_indices_wrapper>().indices() == sequence{2, 1};
}

// Whether a transpose anywhere in e is not in normal form: over a sign, a
// factor, a power, a matrix product or another transpose.
inline bool has_unfolded_trans(holder const &e) {
  if (is_transpose(e)) {
    auto const &x = e.get<permute_indices_wrapper>().expr();
    bool const matrix_product =
        is_same<tensor_mul>(x) &&
        std::ranges::all_of(x.get<tensor_mul>().data(), [](holder const &f) {
          return f.get().rank() == 2;
        });
    if (is_same<permute_indices_wrapper>(x) || is_same<tensor_negative>(x) ||
        is_same<tensor_scalar_mul>(x) ||
        is_same<tensor_to_scalar_with_tensor_mul>(x) ||
        is_same<tensor_pow>(x) || is_same<tensor_inv>(x) ||
        is_same<tensor_add>(x) || matrix_product)
      return true;
    return has_unfolded_trans(x);
  }
  if (auto const *n = detail::as<tensor_negative>(e))
    return has_unfolded_trans(n->expr());
  if (auto const *m = detail::as<tensor_scalar_mul>(e))
    return has_unfolded_trans(m->expr_rhs());
  if (auto const *m = detail::as<tensor_to_scalar_with_tensor_mul>(e))
    return has_unfolded_trans(m->expr_lhs());
  if (auto const *p = detail::as<tensor_pow>(e))
    return has_unfolded_trans(p->expr_lhs());
  if (auto const *v = detail::as<tensor_inv>(e))
    return has_unfolded_trans(v->expr());
  if (auto const *m = detail::as<tensor_mul>(e))
    return std::ranges::any_of(m->data(), has_unfolded_trans);
  if (auto const *a = detail::as<tensor_add>(e))
    return std::ranges::any_of(a->symbol_map() | std::views::values,
                               has_unfolded_trans);
  return false;
}

template <std::size_t Dim, std::size_t Rank>
tmech::tensor<double, Dim, Rank> value(tensor_evaluator<double> &ev,
                                       holder const &e) {
  auto const r = ev.apply(e);
  return static_cast<tensor_data<double, Dim, Rank> const &>(*r).data();
}

// Entry by entry, a NaN matching a NaN.
template <std::size_t Dim, std::size_t Rank>
bool same_entries(tmech::tensor<double, Dim, Rank> const &a,
                  tmech::tensor<double, Dim, Rank> const &b) {
  auto const *pa = a.raw_data();
  auto const *pb = b.raw_data();
  std::size_t n = 1;
  for (std::size_t r = 0; r < Rank; ++r)
    n *= Dim;
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isnan(pa[i]) || std::isnan(pb[i])) {
      if (std::isnan(pa[i]) != std::isnan(pb[i]))
        return false;
    } else if (pa[i] != pb[i] &&
               std::abs(pa[i] - pb[i]) > 1e-12 * (1 + std::abs(pa[i]))) {
      return false;
    }
  }
  return true;
}

} // namespace transpose_form_test

template <typename DimT>
class TensorTransposeFormTest : public ::testing::Test {
protected:
  static constexpr std::size_t dim = DimT::value;
  using holder = transpose_form_test::holder;

  TensorTransposeFormTest() {
    std::tie(A, B, C, X) =
        make_tensor_variable(std::tuple{"A", dim, std::size_t{2}},
                             std::tuple{"B", dim, std::size_t{2}},
                             std::tuple{"C", dim, std::size_t{2}},
                             std::tuple{"X", dim, std::size_t{2}});
    std::tie(s) = make_scalar_variable("s");
    set_all(0.0);
  }

  // Non-symmetric values; special != 0 puts it at one entry of A and B.
  void set_all(double special) {
    set(A, 0.3, special, 0);
    set(B, -0.7, special, dim - 1);
    set(C, 1.1, 0.0, 0);
    set(X, 0.4, 0.0, 0);
    ev.set_scalar(s, 1.7);
  }

  void set(holder const &t, double shift, double special, std::size_t at) {
    tmech::tensor<double, dim, 2> v;
    for (std::size_t i = 0; i < dim; ++i)
      for (std::size_t j = 0; j < dim; ++j)
        v(i, j) = shift + 0.5 * static_cast<double>(i) -
                  0.25 * static_cast<double>(j * j) + (i == j ? 1.0 : 0.0);
    if (special != 0.0)
      v(at, 0) = special;
    ev.set(t, std::make_shared<tensor_data<double, dim, 2>>(v));
  }

  template <std::size_t Rank>
  bool same_value(holder const &lhs, holder const &rhs) {
    return transpose_form_test::same_entries<dim, Rank>(
        transpose_form_test::value<dim, Rank>(ev, lhs),
        transpose_form_test::value<dim, Rank>(ev, rhs));
  }

  // Operands of trans whose sign or factors move out, or that are products
  // of two matrices.
  std::vector<holder> operands() const {
    auto const two = make_scalar_constant(2);
    std::vector<holder> v{two * A,
                          -A,
                          s * A,
                          -(s * A),
                          trace(B) * A,
                          s * (trace(B) * A),
                          B * A,
                          (two * A) * B,
                          A * (-B),
                          trans(A) * B,
                          -(s * trans(A) * B),
                          pow(A, 2),
                          A + trans(B),
                          two * A - B,
                          A * B + C,
                          -(A + s * trans(B))};
    // the evaluator has no inverse in dim 1
    if constexpr (dim >= 2)
      for (auto const &x : {inv(A), inv(A * B), inv(two * A) + B})
        v.push_back(x);
    return v;
  }

  // Products of three or more matrices and pow(A,n) for n >= 3: the normal
  // form evaluates them in another bracketing. That is exact in exact
  // arithmetic, but in floating point, as for any product re-associated since
  // #716, rounding differs (absorbed by the tolerance) and a partial product
  // may overflow in one bracketing only, also at finite entries. At 0, inf
  // and NaN entries they are therefore checked by value at finite data only.
  std::vector<holder> long_products() const {
    return {A * B * C, -(s * (trans(C) * B * A)), pow(A, 3)};
  }

  std::vector<holder> all_operands() const {
    auto all = operands();
    for (auto const &x : long_products())
      all.push_back(x);
    return all;
  }

  holder A, B, C, X;
  expression_holder<scalar_expression> s;
  tensor_evaluator<double> ev;
};

using TransposeFormDims =
    ::testing::Types<std::integral_constant<std::size_t, 1>,
                     std::integral_constant<std::size_t, 2>,
                     std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(TensorTransposeFormTest, TransposeFormDims);

TYPED_TEST(TensorTransposeFormTest, FactorsAndSignsMoveOut) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const two = make_scalar_constant(2);
  EXPECT_EQ(trans(two * A), two * trans(A));
  EXPECT_EQ(trans(-A), -trans(A));
  EXPECT_EQ(trans(this->s * A), this->s * trans(A));
  EXPECT_EQ(trans(trace(B) * A), trace(B) * trans(A));
  EXPECT_EQ(trans(-(this->s * (trace(B) * A))),
            -(this->s * trace(B) * trans(A)));
  EXPECT_EQ(trans(A) * trans(B), trans(B * A));
  EXPECT_EQ(trans(two * A) * B, two * (trans(A) * B));
}

// One form for a transposed product, whatever the bracketing, also as
// neighbouring factors of a longer product.
TYPED_TEST(TensorTransposeFormTest, TransposedProductHasOneForm) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const reversed = trans(C) * trans(B) * trans(A);
  EXPECT_EQ(trans((A * B) * C), reversed);
  EXPECT_EQ(trans(A * (B * C)), reversed);
  EXPECT_EQ(trans(C) * (trans(B) * trans(A)), reversed);
  EXPECT_EQ(trans(B * C) * trans(A), reversed);
  EXPECT_EQ(X * trans(A * B), (X * trans(B)) * trans(A));
  EXPECT_EQ(X * (trans(B) * trans(A)), X * trans(A * B));
  EXPECT_EQ(trans(trans(A) * trans(B)), B * A);
  EXPECT_EQ(trans(A * A), trans(A) * trans(A));
  EXPECT_EQ(trans(pow(A, this->s)), pow(trans(A), this->s));
}

// tr, norm and det of trans(X) are those of X for every X, and a pair X,
// trans(X) has one trace, norm and determinant.
TYPED_TEST(TensorTransposeFormTest, InvariantsOfTheTranspose) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto xs = this->all_operands();
  for (auto const &x : {A * trans(B), trans(A) * B, pow(A, 2), trace(C) * A,
                        trans(A), A + trans(B), A * B * trans(C)})
    xs.push_back(x);
  for (auto const &x : xs) {
    EXPECT_EQ(trace(trans(x)), trace(x)) << x;
    EXPECT_EQ(norm(trans(x)), norm(x)) << x;
    EXPECT_EQ(det(trans(x)), det(x)) << x;
    EXPECT_EQ(trace(trans(x)), trace(transpose_form_test::raw_trans(x))) << x;
  }
  EXPECT_EQ(trace(A * trans(B)), trace(B * trans(A)));
  EXPECT_EQ(norm(A * trans(B)), norm(B * trans(A)));
  EXPECT_EQ(trace(trans(A) * trans(A)), trace(A * A));
}

// trace and norm read a product of transposes as the transposed product.
TYPED_TEST(TensorTransposeFormTest, TraceAndNormOfATransposedProduct) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  EXPECT_EQ(trace(trans(A * B)), trace(A * B));
  EXPECT_EQ(trace(trans(B) * trans(A)), trace(A * B));
  EXPECT_EQ(trace(trans(C) * trans(B) * A), trace(trans(A) * B * C));
  EXPECT_EQ(norm(trans(A * B * C)), norm(A * B * C));
  EXPECT_EQ(norm(trans(C) * (trans(B) * trans(A))), norm(A * B * C));
}

// The transpose moves onto the terms of a sum and the operand of an inverse.
TYPED_TEST(TensorTransposeFormTest, SumsAndInversesHaveOneForm) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const two = make_scalar_constant(2);
  EXPECT_EQ(trans(A + B), trans(A) + trans(B));
  EXPECT_EQ(trans(two * A - B + C), two * trans(A) - trans(B) + trans(C));
  EXPECT_EQ(trans(A * B + C), trans(B) * trans(A) + trans(C));
  EXPECT_EQ(trans(trans(A) + B), A + trans(B));
  EXPECT_EQ(trans(-(A + B)), -(trans(A) + trans(B)));
  EXPECT_EQ(trans(inv(A)), inv(trans(A)));
  EXPECT_EQ(trans(inv(A * B)), inv(trans(B) * trans(A)));
  EXPECT_EQ(trans(inv(trans(A))), inv(A));
  EXPECT_EQ(trans(inv(A) + trans(B)), inv(trans(A)) + B);
  EXPECT_EQ(substitute(trans(X), X, A + B), trans(A) + trans(B));
  EXPECT_EQ(substitute(trans(X), X, inv(A)), inv(trans(A)));
  EXPECT_EQ(norm(trans(A) + trans(B)), norm(A + B));
  EXPECT_EQ(det(inv(trans(A))), det(inv(A)));
}

TYPED_TEST(TensorTransposeFormTest, InnerProductPullsOutFactors) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const two = make_scalar_constant(2);
  for (std::size_t l = 1; l <= 2; ++l)
    for (std::size_t r = 1; r <= 2; ++r) {
      auto const plain = inner_product(A, sequence{l}, B, sequence{r});
      EXPECT_EQ(inner_product(two * A, sequence{l}, B, sequence{r}),
                two * plain);
      EXPECT_EQ(inner_product(-A, sequence{l}, B, sequence{r}), -plain);
      EXPECT_EQ(inner_product(A, sequence{l}, this->s * B, sequence{r}),
                this->s * plain);
      EXPECT_EQ(inner_product(A, sequence{l}, -(two * B), sequence{r}),
                -(two * plain));
    }
}

TYPED_TEST(TensorTransposeFormTest, NoNestedTranspose) {
  for (auto const &x : this->all_operands()) {
    auto const t = trans(x);
    EXPECT_FALSE(transpose_form_test::has_unfolded_trans(t)) << t;
    EXPECT_FALSE(transpose_form_test::has_unfolded_trans(trans(x + t))) << x;
    EXPECT_FALSE(transpose_form_test::has_unfolded_trans(trans(this->X * t)))
        << x;
    EXPECT_EQ(trans(t), x) << x;
    EXPECT_EQ(trans(-t), -x) << x;
  }
}

// X + trans(X), X - trans(X) and the Gram products keep their spaces when
// trans(X) is no permutation node.
TYPED_TEST(TensorTransposeFormTest, SumsAndGramProductsKeepTheirSpace) {
  for (auto const &x : this->all_operands()) {
    EXPECT_TRUE(is_symmetric(x + trans(x))) << x;
    EXPECT_TRUE(is_symmetric(trans(x) + x)) << x;
    EXPECT_TRUE(is_skew(x - trans(x))) << x;
    EXPECT_TRUE(is_skew(trans(x) - x)) << x;
  }
  // a tensor-to-scalar factor of the product drops the space of the rest
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const two = make_scalar_constant(2);
  for (auto const &x : {two * A, -(this->s * A), B * A, (two * A) * B,
                        -(this->s * trans(A) * B), A * B * C, pow(A, 2)}) {
    EXPECT_TRUE(is_symmetric(trans(x) * x)) << x;
    EXPECT_TRUE(is_symmetric(x * trans(x))) << x;
  }
  // trans() keeps a symmetric factor and negates a skew one; a sign of a
  // Gram product moves out
  auto const S = B + trans(B);
  auto const W = B - trans(B);
  ASSERT_TRUE(is_symmetric(S));
  ASSERT_TRUE(is_skew(W));
  for (auto const &x :
       {A * S, A * W, S * A * B, two * W, A * (two * W), W * A * W,
        trans(A) * W * A, -(A * W), this->s * (S * A), pow(W, 2) * A}) {
    EXPECT_TRUE(is_symmetric(x + trans(x))) << x;
    EXPECT_TRUE(is_skew(x - trans(x))) << x;
    EXPECT_TRUE(is_skew(trans(x) - x)) << x;
    // a skew X is its own transpose up to the sign, not a Gram pair
    if (!is_skew(x)) {
      EXPECT_TRUE(is_positive_semidefinite(x * trans(x))) << x;
      EXPECT_TRUE(is_positive_semidefinite(trans(x) * x)) << x;
    }
    // a skew matrix of odd size is singular
    if constexpr (TestFixture::dim == 3) {
      EXPECT_TRUE(is_same<tensor_to_scalar_zero>(det(x - trans(x))))
          << det(x - trans(x));
    }
  }
  // not a transpose pair: no definiteness claimed
  using pair =
      std::pair<transpose_form_test::holder, transpose_form_test::holder>;
  auto const m2 = make_scalar_constant(-2);
  for (auto const &[l, r] : std::vector<pair>{{m2 * trans(A), A},
                                              {-trans(A), A},
                                              {trans(A), -A},
                                              {this->s * trans(A), A},
                                              {trans(A), this->s * A},
                                              {trans(A), B},
                                              {trans(A * B), B * A},
                                              {trace(C) * trans(A), A},
                                              {trans(A) * W, A}})
    EXPECT_FALSE(is_positive_semidefinite(l * r)) << l * r;
  EXPECT_FALSE(is_symmetric(trans(A) * W * A));
  // transpose pairs, a sign or factor moved out of them included
  for (auto const &x : {-A, A * B, pow(A, 2), this->s * A, trace(C) * A}) {
    EXPECT_TRUE(is_positive_semidefinite(trans(x) * x)) << x;
    EXPECT_TRUE(is_positive_semidefinite(x * trans(x))) << x;
  }
  // definiteness is kept where the scalar factor is known to be positive
  for (auto const &x : {two * A, B * A, (two * A) * B, A * B * C, pow(A, 2)}) {
    EXPECT_TRUE(is_positive_semidefinite(trans(x) * x)) << x;
    EXPECT_TRUE(is_positive_semidefinite(x * trans(x))) << x;
  }
}

// The normal form keeps the value of the plain transpose node, also with
// a zero, an infinite or a NaN entry in the operands.
TYPED_TEST(TensorTransposeFormTest, ValuesAgreeEntryByEntry) {
  double const inf = std::numeric_limits<double>::infinity();
  for (double special :
       {0.0, inf, -inf, std::numeric_limits<double>::quiet_NaN()}) {
    this->set_all(special);
    for (auto const &x :
         special == 0.0 ? this->all_operands() : this->operands())
      EXPECT_TRUE(this->template same_value<2>(
          trans(x), transpose_form_test::raw_trans(x)))
          << x << " with entry " << special;
  }
}

TYPED_TEST(TensorTransposeFormTest, DerivativesAgree) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  for (auto const &x : this->all_operands()) {
    auto const t = trans(x);
    auto const raw = transpose_form_test::raw_trans(x);
    for (auto const &wrt : {A, B})
      EXPECT_TRUE(this->template same_value<4>(diff(t, wrt), diff(raw, wrt)))
          << x;
    EXPECT_TRUE(
        this->template same_value<2>(diff(t, this->s), diff(raw, this->s)))
        << x;
  }
}

// A rank-2 product of other ranks has no reversal: it stays a transpose node.
TYPED_TEST(TensorTransposeFormTest, MixedRankProductStaysATransposeNode) {
  constexpr auto dim = TestFixture::dim;
  auto [T, v] = make_tensor_variable(std::tuple{"T", dim, std::size_t{3}},
                                     std::tuple{"v", dim, std::size_t{1}});
  tmech::tensor<double, dim, 3> tv;
  tmech::tensor<double, dim, 1> vv;
  for (std::size_t i = 0; i < dim; ++i) {
    vv(i) = 0.5 - static_cast<double>(i);
    for (std::size_t j = 0; j < dim; ++j)
      for (std::size_t k = 0; k < dim; ++k)
        tv(i, j, k) =
            static_cast<double>(i + 2 * j) - 0.3 * static_cast<double>(k);
  }
  this->ev.set(T, std::make_shared<tensor_data<double, dim, 3>>(tv));
  this->ev.set(v, std::make_shared<tensor_data<double, dim, 1>>(vv));
  for (auto const &x : {T * v, (this->s * T) * v}) {
    ASSERT_EQ(x.get().rank(), 2u);
    auto const t = trans(x);
    EXPECT_TRUE(transpose_form_test::is_transpose(t) ||
                is_same<tensor_scalar_mul>(t))
        << t;
    EXPECT_TRUE(
        this->template same_value<2>(t, transpose_form_test::raw_trans(x)))
        << x;
  }
}

TYPED_TEST(TensorTransposeFormTest, SubstitutionKeepsTheForm) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const two = make_scalar_constant(2);
  EXPECT_EQ(substitute(trans(X), X, two * A), two * trans(A));
  EXPECT_EQ(substitute(trans(X), X, A * B), trans(B) * trans(A));
  EXPECT_EQ(substitute(trans(X), X, trans(A)), A);
}

} // namespace numsim::cas

#endif // TENSORTRANSPOSEFORMTEST_H
