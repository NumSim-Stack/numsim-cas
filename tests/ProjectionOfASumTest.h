#ifndef PROJECTIONOFASUMTEST_H
#define PROJECTIONOFASUMTEST_H

#include "numsim_tenscas/core/diff.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/tensor/visitors/tensor_evaluator.h"
#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <ranges>
#include <string>
#include <tmech/tmech.h>
#include <tuple>
#include <type_traits>
#include <vector>

namespace numsim::tenscas {

namespace projection_of_sum_test {

using holder = expression_holder<tensor_expression>;
using projection = std::function<holder(holder const &)>;

// The four projections, each with its name for the messages.
inline std::array<std::pair<char const *, projection>, 4> projections() {
  return {{{"sym", [](holder const &x) { return sym(x); }},
           {"skew", [](holder const &x) { return skew(x); }},
           {"vol", [](holder const &x) { return vol(x); }},
           {"dev", [](holder const &x) { return dev(x); }}}};
}

// P:X as the plain contraction node, built past the projection's builder.
inline holder raw_projection(holder const &p, holder const &x) {
  return make_expression<inner_product_wrapper>(p, sequence{3, 4}, x,
                                                sequence{1, 2});
}

// Whether a projection anywhere in e has a sum as its argument.
inline bool projects_a_sum(holder const &e) {
  if (auto const info = as_projector_contraction(e))
    if (is_same<tensor_add>(info->argument))
      return true;
  if (auto const *n = detail::as<tensor_negative>(e))
    return projects_a_sum(n->expr());
  if (auto const *m = detail::as<tensor_scalar_mul>(e))
    return projects_a_sum(m->expr_rhs());
  if (auto const *a = detail::as<tensor_add>(e))
    return std::ranges::any_of(a->symbol_map() | std::views::values,
                               projects_a_sum);
  return false;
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

} // namespace projection_of_sum_test

template <typename DimT> class ProjectionOfASumTest : public ::testing::Test {
protected:
  static constexpr std::size_t dim = DimT::value;
  using holder = projection_of_sum_test::holder;

  ProjectionOfASumTest() {
    std::tie(A, B, C, X) =
        make_tensor_variable(std::tuple{"A", dim, std::size_t{2}},
                             std::tuple{"B", dim, std::size_t{2}},
                             std::tuple{"C", dim, std::size_t{2}},
                             std::tuple{"X", dim, std::size_t{2}});
    std::tie(x) = make_scalar_variable("x");
    set(A, 0.3);
    set(B, -0.7);
    set(C, 1.1);
    ev.set_scalar(x, 1.7);
  }

  void set(holder const &t, double shift) {
    tmech::tensor<double, dim, 2> v;
    for (std::size_t i = 0; i < dim; ++i)
      for (std::size_t j = 0; j < dim; ++j)
        v(i, j) = shift + 0.5 * static_cast<double>(i) -
                  0.25 * static_cast<double>(j * j) + (i == j ? 1.0 : 0.0);
    ev.set(t, std::make_shared<tensor_data<double, dim, 2>>(v));
  }

  template <std::size_t Rank>
  tmech::tensor<double, dim, Rank> value(holder const &e) {
    auto const r = ev.apply(e);
    return static_cast<tensor_data<double, dim, Rank> const &>(*r).data();
  }

  template <std::size_t Rank>
  bool same_value(holder const &lhs, holder const &rhs) {
    return projection_of_sum_test::same_entries<dim, Rank>(value<Rank>(lhs),
                                                           value<Rank>(rhs));
  }

  // Sums with numeric, symbolic and negative coefficients, products and
  // projections among their terms.
  std::vector<holder> sums() const {
    auto const two = make_scalar_constant(2);
    auto const half = make_scalar_constant(0.5);
    return {A + B,
            two * A + B,
            A - B,
            x * A - two * B + C,
            half * A + half * B,
            A * B + C,
            -(A + x * B),
            A + trans(B),
            A + trace(B) * C};
  }

  holder A, B, C, X;
  expression_holder<scalar_expression> x;
  tensor_evaluator<double> ev;
};

using ProjectionOfASumDims =
    ::testing::Types<std::integral_constant<std::size_t, 1>,
                     std::integral_constant<std::size_t, 2>,
                     std::integral_constant<std::size_t, 3>>;
TYPED_TEST_SUITE(ProjectionOfASumTest, ProjectionOfASumDims);

// A projection moves onto the terms of a sum, with their coefficients.
TYPED_TEST(ProjectionOfASumTest, TheProjectionMovesOntoTheTerms) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const two = make_scalar_constant(2);
  auto const &x = this->x;
  for (auto const &[name, P] : projection_of_sum_test::projections()) {
    EXPECT_EQ(P(A + B), P(A) + P(B)) << name;
    EXPECT_EQ(P(two * A + B), two * P(A) + P(B)) << name;
    EXPECT_EQ(P(A - B), P(A) - P(B)) << name;
    EXPECT_EQ(P(x * A - two * B + C), x * P(A) - two * P(B) + P(C)) << name;
    EXPECT_EQ(P(-(A + B)), -P(A) - P(B)) << name;
    EXPECT_EQ(P(two * (A + B)), two * P(A) + two * P(B)) << name;
    EXPECT_EQ(P(A * B + C), P(A * B) + P(C)) << name;
    for (auto const &s : this->sums())
      EXPECT_FALSE(projection_of_sum_test::projects_a_sum(P(s)))
          << name << "(" << s << ") = " << P(s);
  }
}

// The printed form of a projected sum, and its other spellings.
TEST(ProjectionOfASum, PrintedForms) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  auto [x] = make_scalar_variable("x");
  auto const two = make_scalar_constant(2);
  EXPECT_EQ(to_string(sym(A + B)), "sym(A)+sym(B)");
  EXPECT_EQ(to_string(sym(two * A + B)), "2*sym(A)+sym(B)");
  EXPECT_EQ(to_string(dev(A - B)), "dev(A)-dev(B)");
  EXPECT_EQ(to_string(vol(x * A + B)), "x*vol(A)+vol(B)");
  EXPECT_EQ(to_string(skew(A - two * B)), "skew(A)-2*skew(B)");
  EXPECT_EQ(inner_product(A + B, sequence{1, 2}, P_sym(3), sequence{1, 2}),
            sym(A) + sym(B));
  EXPECT_EQ(inner_product(P_devi(3), sequence{3, 4}, A + B, sequence{1, 2}),
            dev(A) + dev(B));
}

// Every grouping of the argument, and of the projected terms, is one form.
TYPED_TEST(ProjectionOfASumTest, EveryGroupingIsOneForm) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const two = make_scalar_constant(2);
  for (auto const &[name, P] : projection_of_sum_test::projections()) {
    auto const spelled = P(A) + P(two * B) - P(C);
    EXPECT_EQ(P((A + two * B) - C), spelled) << name;
    EXPECT_EQ(P(A + (two * B - C)), spelled) << name;
    EXPECT_EQ(P(A + two * B) - P(C), spelled) << name;
    EXPECT_EQ(P(A) + P(two * B - C), spelled) << name;
    EXPECT_EQ(P(A - C) + two * P(B), spelled) << name;
  }
}

// The projections of a sum K join as those of a single tensor do, so
// sym(K)+skew(K) is K again and vol(K)+dev(K) is sym(K).
TYPED_TEST(ProjectionOfASumTest, TheProjectionsOfASumJoinToIt) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  for (auto const &K : {A - B, A + B + C, A * B + C, A * A - B}) {
    EXPECT_EQ(sym(K) + skew(K), K) << K;
    EXPECT_EQ(vol(K) + dev(K), sym(K)) << K;
    EXPECT_TRUE(is_same<tensor_zero>((sym(K) + skew(K)) - K)) << K;
    EXPECT_EQ((sym(K) + skew(K)) + B, K + B) << K;
  }
}

// The derivative of a projection contracts the projector with the derivative
// of its argument, a sum for a product: it is distributed, so the
// projections of the derivative join to the derivative again.
TYPED_TEST(ProjectionOfASumTest, DerivativesOfProjectionsJoin) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  for (auto const &K : {A * A, A * B + B * A, inv(A) * B + B * A}) {
    auto const dK = diff(K, A);
    auto const ds = diff(sym(K), A);
    auto const dk = diff(skew(K), A);
    EXPECT_EQ(ds + dk, dK) << K;
    EXPECT_TRUE(is_same<tensor_zero>((ds + dk) - dK)) << K;
    EXPECT_EQ(diff(vol(K), A) + diff(dev(K), A), ds) << K;
    EXPECT_FALSE(projection_of_sum_test::projects_a_sum(ds)) << ds;
  }
}

// A contraction of a projector with a sum of higher rank is distributed too.
TYPED_TEST(ProjectionOfASumTest, ASumOfHigherRankIsDistributed) {
  constexpr auto dim = TestFixture::dim;
  auto [D, E] = make_tensor_variable(std::tuple{"D", dim, std::size_t{4}},
                                     std::tuple{"E", dim, std::size_t{4}});
  auto const two = make_scalar_constant(2);
  using holder = projection_of_sum_test::holder;
  auto const contract = [](holder const &p, holder const &t) {
    return inner_product(p, sequence{3, 4}, t, sequence{1, 2});
  };
  for (auto const &p : {P_sym(dim), P_skew(dim), P_vol(dim), P_devi(dim)}) {
    EXPECT_EQ(contract(p, D + two * E), contract(p, D) + two * contract(p, E))
        << p;
    EXPECT_FALSE(projection_of_sum_test::projects_a_sum(contract(p, D - E)));
  }
  EXPECT_EQ(contract(P_sym(dim), D - E) + contract(P_skew(dim), D - E), D - E);
}

// A sum known to lie in a subspace keeps the subspace rule: it is its own
// symmetric part, and its skew part is zero.
TYPED_TEST(ProjectionOfASumTest, ASumInASubspaceKeepsItsRule) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const S = A + trans(A);
  EXPECT_EQ(sym(S), S);
  EXPECT_TRUE(is_same<tensor_zero>(skew(S))) << skew(S);
  EXPECT_EQ(sym(S) + skew(S), S);
}

// A term that lies in a subspace some projection annihilates would drop
// with its domain, so a sum that holds one is projected as a whole, by every
// projection alike; its projections still join to it.
TYPED_TEST(ProjectionOfASumTest, ATermInASubspaceKeepsTheSum) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  auto const x = this->x;
  for (auto const &K : {A + sym(B), A - B * trans(B), skew(A) + dev(B) + C,
                        A + x * make_expression<identity_tensor>(
                                    TestFixture::dim, std::size_t{2})}) {
    for (auto const &[name, P] : projection_of_sum_test::projections())
      EXPECT_TRUE(projection_of_sum_test::projects_a_sum(P(K)))
          << name << "(" << K << ") = " << P(K);
    EXPECT_EQ(sym(K) + skew(K), K) << K;
    EXPECT_EQ(vol(K) + dev(K), sym(K)) << K;
  }
}

// skew(A) alone would drop log(B), which is defined for a positive definite B
// only.
TEST(ProjectionOfASum, NoOperandDrops) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  auto const K = A - log(B);
  EXPECT_EQ(to_string(skew(K)), "skew(A-log(B))");
  EXPECT_EQ(sym(K) + skew(K), K);
}

// Substitution builds the projection of a sum through the projection.
TYPED_TEST(ProjectionOfASumTest, SubstitutionKeepsTheForm) {
  auto const &[A, B, C, X] = std::tie(this->A, this->B, this->C, this->X);
  for (auto const &[name, P] : projection_of_sum_test::projections()) {
    EXPECT_EQ(substitute(P(X), X, A + B), P(A) + P(B)) << name;
    EXPECT_EQ(substitute(P(X) + C, X, A - C), P(A) - P(C) + C) << name;
  }
  EXPECT_EQ(substitute(sym(X) + skew(X), X, A - B), A - B);
}

// The distributed form has the value of the plain contraction node, also in
// its derivatives.
TYPED_TEST(ProjectionOfASumTest, ValuesAndDerivativesAgree) {
  constexpr auto dim = TestFixture::dim;
  auto const &A = this->A;
  std::array const projectors{P_sym(dim), P_skew(dim), P_vol(dim), P_devi(dim)};
  for (auto const &s : this->sums())
    for (std::size_t k = 0; k < projectors.size(); ++k) {
      auto const P = projection_of_sum_test::projections()[k].second;
      auto const raw = projection_of_sum_test::raw_projection(projectors[k], s);
      EXPECT_TRUE(this->template same_value<2>(P(s), raw)) << P(s);
      EXPECT_TRUE(this->template same_value<4>(diff(P(s), A), diff(raw, A)))
          << P(s);
    }
}

// Out of range, the projected terms keep their coefficients; a sum whose
// projected terms could join stays the projection of the sum.
TEST(ProjectionOfASum, OutOfRangeCoefficientsStay) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  auto const big = make_scalar_constant(1e308);
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  auto const K = big * A + big * sym(A);
  EXPECT_TRUE(is_same<inner_product_wrapper>(sym(K))) << sym(K);
  EXPECT_EQ(sym(inf * A + B), inf * sym(A) + sym(B));
  EXPECT_EQ(sym(big * A + big * B), big * sym(A) + big * sym(B));
}

} // namespace numsim::tenscas

#endif // PROJECTIONOFASUMTEST_H
