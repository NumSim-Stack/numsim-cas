#ifndef IDENTITYTRACETEST_H
#define IDENTITYTRACETEST_H

#include "numsim_tenscas/core/diff.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/tensor/visitors/tensor_evaluator.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <cmath>
#include <cstddef>
#include <memory>
#include <tmech/tmech.h>
#include <tuple>
#include <type_traits>

namespace numsim::tenscas {

// I contracted on both of its slots is a trace, in one form.
template <typename DimT> class IdentityTraceTest : public ::testing::Test {
protected:
  static constexpr std::size_t dim = DimT::value;
  using holder = expression_holder<tensor_expression>;
  using t2s = expression_holder<tensor_to_scalar_expression>;

  IdentityTraceTest() {
    std::tie(X, Y, Z) =
        make_tensor_variable(std::tuple{"X", dim, std::size_t{2}},
                             std::tuple{"Y", dim, std::size_t{2}},
                             std::tuple{"Z", dim, std::size_t{2}});
    std::tie(C) = make_tensor_variable(std::tuple{"C", dim, std::size_t{4}});
    I = make_expression<identity_tensor>(dim, std::size_t{2});
    I4 = make_expression<identity_tensor>(dim, std::size_t{4});
    set(X, 0.3);
    set(Y, -0.7);
    set(Z, 1.1);
    tmech::tensor<double, dim, 4> c;
    for (std::size_t n = 0; n < dim * dim * dim * dim; ++n)
      c.raw_data()[n] = 0.2 * static_cast<double>(n % 7) - 0.5;
    bind(C, c);
  }

  template <std::size_t Rank>
  void bind(holder const &x, tmech::tensor<double, dim, Rank> const &v) {
    auto data = std::make_shared<tensor_data<double, dim, Rank>>(v);
    tensors.set(x, data);
    numbers.set(x, data);
  }

  void set(holder const &x, double shift) {
    tmech::tensor<double, dim, 2> v;
    for (std::size_t i = 0; i < dim; ++i)
      for (std::size_t j = 0; j < dim; ++j)
        v(i, j) = shift + 0.5 * static_cast<double>(i) -
                  0.25 * static_cast<double>(j * j) + (i == j ? 1.0 : 0.0);
    bind(x, v);
  }

  double value(t2s const &e) { return numbers.apply(e); }

  tmech::tensor<double, dim, 2> matrix(holder const &e) {
    auto const r = tensors.apply(e);
    return static_cast<tensor_data<double, dim, 2> const &>(*r).data();
  }

  // The contraction of the slots p, q of a rank-4 value, by its entries.
  tmech::tensor<double, dim, 2> traced(holder const &e, std::size_t p,
                                       std::size_t q) {
    auto const r = tensors.apply(e);
    auto const &a = static_cast<tensor_data<double, dim, 4> const &>(*r).data();
    tmech::tensor<double, dim, 2> out;
    for (std::size_t n = 0; n < dim * dim; ++n)
      out.raw_data()[n] = 0.0;
    for (std::size_t n = 0; n < dim * dim * dim * dim; ++n) {
      std::size_t const at[4] = {n / (dim * dim * dim), n / (dim * dim) % dim,
                                 n / dim % dim, n % dim};
      if (at[p] != at[q])
        continue;
      std::size_t rest[2], k = 0;
      for (std::size_t slot = 0; slot < 4; ++slot)
        if (slot != p && slot != q)
          rest[k++] = at[slot];
      out(rest[0], rest[1]) += a.raw_data()[n];
    }
    return out;
  }

  static void expect_equal(tmech::tensor<double, dim, 2> const &a,
                           tmech::tensor<double, dim, 2> const &b) {
    for (std::size_t n = 0; n < dim * dim; ++n)
      EXPECT_NEAR(a.raw_data()[n], b.raw_data()[n], 1e-12);
  }

  holder X, Y, Z, C, I, I4;
  tensor_evaluator<double> tensors;
  tensor_to_scalar_evaluator<double> numbers;
};

using IdentityTraceDims =
    ::testing::Types<std::integral_constant<std::size_t, 1>,
                     std::integral_constant<std::size_t, 2>,
                     std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(IdentityTraceTest, IdentityTraceDims);

TYPED_TEST(IdentityTraceTest, FullContractionIsTheTrace) {
  auto const &[X, Y, I] = std::tie(this->X, this->Y, this->I);
  auto const n = static_cast<int>(TestFixture::dim);
  EXPECT_EQ(dot_product(I, {1, 2}, X, {1, 2}), trace(X));
  EXPECT_EQ(dot_product(I, {2, 1}, X, {1, 2}), trace(X));
  EXPECT_EQ(dot_product(X, {1, 2}, I, {2, 1}), trace(X));
  EXPECT_EQ(dot_product(I, {1, 2}, I, {1, 2}), trace(I));
  EXPECT_EQ(dot(I), trace(I));
  EXPECT_EQ(dot(2 * I), make_scalar_constant(4) * trace(I));
  EXPECT_EQ(dot_product(I, {1, 2}, X + Y, {1, 2}), trace(X) + trace(Y));
  EXPECT_EQ(dot_product(2 * I, {1, 2}, X, {1, 2}),
            make_scalar_constant(2) * trace(X));
  EXPECT_EQ(dot_product(-I, {1, 2}, X, {1, 2}), -trace(X));
  EXPECT_EQ(dot_product(trace(Y) * I, {1, 2}, X, {1, 2}), trace(X) * trace(Y));
  EXPECT_EQ(dot_product(I, {1, 2}, trace(Y) * X, {1, 2}), trace(X) * trace(Y));
  EXPECT_NEAR(this->value(dot(I)), n, 1e-12);
}

TYPED_TEST(IdentityTraceTest, PartialTraceSplitsTheOperand) {
  auto const &[X, Y, C, I, I4] =
      std::tie(this->X, this->Y, this->C, this->I, this->I4);
  auto const n = make_scalar_constant(static_cast<int>(TestFixture::dim));
  EXPECT_EQ(inner_product(I, {1, 2}, I4, {1, 2}), I);
  EXPECT_EQ(inner_product(I4, {2, 4}, I, {1, 2}), n * I);
  auto const product = otimes(X, {1, 3}, Y, {4, 2});
  EXPECT_EQ(inner_product(I, {1, 2}, product, {3, 4}), X * Y);
  EXPECT_EQ(inner_product(I, {1, 2}, product, {1, 2}), trans(Y * X));
  EXPECT_EQ(inner_product(I, {1, 2}, otimes(X, Y), {1, 2}), trace(X) * Y);
  EXPECT_EQ(inner_product(otimes(X, Y), {4, 3}, I, {1, 2}), trace(Y) * X);
  EXPECT_EQ(inner_product(I, {1, 2}, otimes(X, Y) + C, {1, 2}),
            trace(X) * Y + inner_product(I, {1, 2}, C, {1, 2}));
  EXPECT_EQ(inner_product(C, {2, 1}, I, {2, 1}),
            inner_product(I, {1, 2}, C, {1, 2}));
  auto const P = P_devi(TestFixture::dim);
  auto const CC = inner_product(C, {3, 4}, C, {1, 2});
  auto const PC = inner_product(P, {3, 4}, C, {1, 2});
  for (auto const &[s, t] :
       {std::pair<std::size_t, std::size_t>{0, 1}, {1, 2}, {0, 3}, {2, 3}}) {
    sequence slots;
    slots.push_back(s);
    slots.push_back(t);
    for (auto const &a : {C, otimes(X, {1, 3}, Y, {2, 4}), product, I4, P, CC,
                          PC, permute_indices(C, {3, 1, 4, 2}),
                          permute_indices(CC, {2, 4, 1, 3})}) {
      SCOPED_TRACE(to_string(a) + " " + std::to_string(s) + std::to_string(t));
      auto const folded = inner_product(I, sequence{1, 2}, a, sequence{slots});
      this->expect_equal(this->matrix(folded), this->traced(a, s, t));
    }
  }
}

TYPED_TEST(IdentityTraceTest, PartialTraceOfHigherRank) {
  auto const &[X, C, I, I4] = std::tie(this->X, this->C, this->I, this->I4);
  auto const n = make_scalar_constant(static_cast<int>(TestFixture::dim));
  auto const I6 =
      make_expression<identity_tensor>(TestFixture::dim, std::size_t{6});
  EXPECT_EQ(inner_product(I, {1, 2}, I6, {1, 4}), n * I4);
  EXPECT_EQ(inner_product(I, {1, 2}, otimes(C, X), {1, 2}),
            otimes(inner_product(I, {1, 2}, C, {1, 2}), X));
  EXPECT_EQ(inner_product(I, {1, 2}, otimes(C, X), {5, 6}), trace(X) * C);
  auto const u = std::get<0>(
      make_tensor_variable(std::tuple{"u", TestFixture::dim, std::size_t{1}}));
  EXPECT_EQ(inner_product(I, {1, 2}, otimes(X, u), {1, 3}),
            inner_product(X, {1}, u, {1}));
}

TYPED_TEST(IdentityTraceTest, GroupingGivesOneForm) {
  auto const &[X, Y, C, I] = std::tie(this->X, this->Y, this->C, this->I);
  auto const left = inner_product(I, {1, 2}, C, {1, 2});
  EXPECT_EQ(dot_product(I, {1, 2}, inner_product(C, {3, 4}, X, {1, 2}), {1, 2}),
            dot_product(left, {1, 2}, X, {1, 2}));
  EXPECT_EQ(
      inner_product(I, {1, 2}, inner_product(C, {3, 4}, C, {1, 2}), {1, 2}),
      inner_product(left, {1, 2}, C, {1, 2}));
  EXPECT_EQ(trace(left), trace(inner_product(I, {1, 2}, C, {3, 4})));
  EXPECT_EQ(dot_product(inner_product(C, {3, 4}, X, {1, 2}), {1, 2}, I, {1, 2}),
            dot_product(left, {1, 2}, X, {1, 2}));
  EXPECT_EQ(
      dot_product(I, {1, 2}, inner_product(C, {1, 2}, X, {1, 2}), {1, 2}),
      dot_product(inner_product(I, {1, 2}, C, {3, 4}), {1, 2}, X, {1, 2}));
  EXPECT_EQ(trace(dev(X)), dot_product(I, {1, 2}, dev(X), {1, 2}));
  EXPECT_EQ(trace(sym(X)), trace(X));
  EXPECT_EQ(trace(vol(X)), trace(X));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(trace(dev(X))));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(trace(skew(X))));
  EXPECT_NEAR(this->value(dot_product(left, {1, 2}, X, {1, 2})),
              this->value(trace(inner_product(C, {3, 4}, X, {1, 2}))), 1e-12);
}

TYPED_TEST(IdentityTraceTest, TraceDerivativeHasNoIdentityContraction) {
  auto const &X = this->X;
  EXPECT_EQ(diff(trace(X * X), X), 2 * trans(X));
  EXPECT_EQ(diff(trace(X), X), this->I);
}

} // namespace numsim::tenscas

#endif // IDENTITYTRACETEST_H
