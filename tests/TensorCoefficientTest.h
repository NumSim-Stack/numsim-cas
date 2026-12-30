#ifndef TENSORCOEFFICIENTTEST_H
#define TENSORCOEFFICIENTTEST_H

#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <functional>
#include <tuple>
#include <vector>

namespace numsim::tenscas {

namespace {

using tensor_holder = expression_holder<tensor_expression>;
using scalar_holder = expression_holder<scalar_expression>;

auto coefficient_tensors() {
  return make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                              std::tuple{"B", std::size_t{3}, std::size_t{2}});
}

// Every way of putting the factors onto T one at a time, from either side,
// and of multiplying all of them first.
std::vector<tensor_holder> coefficient_spellings(std::vector<scalar_holder> f,
                                                 tensor_holder const &t) {
  std::vector<tensor_holder> out;
  std::vector<std::size_t> order(f.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  do {
    tensor_holder left{t}, right{t};
    scalar_holder product{f[order[0]]};
    for (auto i : order) {
      left = f[i] * left;
      right = right * f[i];
    }
    for (std::size_t k = 1; k < order.size(); ++k)
      product = product * f[order[k]];
    out.push_back(left);
    out.push_back(right);
    out.push_back(product * t);
  } while (std::next_permutation(order.begin(), order.end()));
  return out;
}

void expect_all_equal(std::vector<tensor_holder> const &spellings,
                      tensor_holder const &expected) {
  for (auto const &s : spellings) {
    EXPECT_EQ(s, expected) << ::testcas::S(s) << " vs "
                           << ::testcas::S(expected);
    EXPECT_EQ(s.get().hash_value(), expected.get().hash_value())
        << ::testcas::S(s);
  }
}

} // namespace

// A coefficient that folds to 1 leaves the tensor itself.
TEST(TensorCoefficient, UnitCoefficientIsDropped) {
  auto [A, B] = coefficient_tensors();
  auto [x] = make_scalar_variable("x");
  x.assumption(nonzero{}); // x/x is 1 only for a nonzero x
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ((x * A) / x, A);
  EXPECT_EQ(x * (pow(x, -1) * A), A);
  EXPECT_EQ((x * A) * pow(x, -1), A);
  auto [u] = make_scalar_variable("u"); // may be zero: u/u stays
  EXPECT_EQ(to_string((u * A) / u), "u/u*A");
  EXPECT_EQ(c(2.0) * (c(0.5) * A), c(1.0) * A);
  EXPECT_NE(c(1.0) * A, A);
  EXPECT_EQ(c(2) * (c(rational_t{1, 2}) * A), A);
  EXPECT_EQ((c(2) * A) / c(2), A);
  EXPECT_PRINT((x * A) / x, "A");
  EXPECT_PRINT((c(2) * A) / c(2), "A");
}

// A coefficient that folds to 0, of either kind, gives the zero tensor.
TEST(TensorCoefficient, ZeroCoefficientGivesTheZeroTensor) {
  auto [A, B] = coefficient_tensors();
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_TRUE(is_same<tensor_zero>(c(0) * (x * A)));
  EXPECT_TRUE(is_same<tensor_zero>(c(0.0) * (x * A)));
  EXPECT_TRUE(is_same<tensor_zero>((x * A) * c(0.0)));
}

// A negative coefficient moves out as a negation, as in scalar products.
TEST(TensorCoefficient, NegativeCoefficientMovesOut) {
  auto [A, B] = coefficient_tensors();
  auto [x] = make_scalar_variable("x");
  x.assumption(nonzero{}); // x/x is 1 only for a nonzero x
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(c(-1) * A, -A);
  EXPECT_EQ(A * c(-1), -A);
  EXPECT_EQ(c(-1.0) * A, -(c(1.0) * A));
  EXPECT_EQ(c(-3) * A, -(c(3) * A));
  EXPECT_EQ(A * c(-3), -(c(3) * A));
  EXPECT_EQ(c(-2) * ((c(rational_t{1, 2})) * A), -A);
  EXPECT_EQ((-x) * (pow(x, -1) * A), -A);
  auto [u] = make_scalar_variable("u"); // may be zero: u/u stays
  EXPECT_EQ(to_string((-u) * (pow(u, -1) * A)), "-u/u*A");
  EXPECT_EQ((-x) * A, -(x * A));
  EXPECT_EQ(x * (-A), -(x * A));
  EXPECT_EQ(c(3) * (-A), -(c(3) * A));
  EXPECT_EQ(c(-3) * (-A), c(3) * A);
  EXPECT_TRUE(is_same<tensor_negative>(c(-3) * A));
  EXPECT_PRINT(c(-1) * A, "-A");
  EXPECT_PRINT(c(-3) * A, "-3*A");
  EXPECT_SAME_PRINT(c(-3) * A, -(c(3) * A));
  EXPECT_PRINT(c(-2) * ((c(rational_t{1, 2})) * A), "-A");
  EXPECT_PRINT((-x) * (pow(x, -1) * A), "-A");
}

// A double keeps its kind: -3.0*A is -(3.0*A), not -(3*A).
TEST(TensorCoefficient, NumberKindIsKept) {
  auto [A, B] = coefficient_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(c(-3.0) * A, -(c(3.0) * A));
  EXPECT_NE(c(-3.0) * A, c(-3) * A);
  EXPECT_EQ(c(2.0) * (c(3) * A), c(6.0) * A);
  EXPECT_NE(c(2.0) * (c(3) * A), c(6) * A);
}

// -(3)*B hashed apart from B, so like terms with a negative coefficient
// collected in one order only.
TEST(TensorCoefficient, NegativeCoefficientsCollectInAnyOrder) {
  auto [A, B] = coefficient_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(A + (B + c(-2) * A), B - A);
  EXPECT_EQ((B + c(-2) * A) + A, B - A);
  EXPECT_EQ((A + B) + c(-2) * A, B - A);
  EXPECT_EQ(A + c(-3) * B + c(2) * B, A - B);
  EXPECT_EQ(c(2) * B + c(-3) * B + A, A - B);
  EXPECT_EQ(c(-3) * B + (A + c(2) * B), A - B);
  EXPECT_EQ((c(-3) * B).get().hash_value(), (-(c(3) * B)).get().hash_value());
}

TEST(TensorCoefficient, OneFormForEveryConstructionOrder) {
  auto [A, B] = coefficient_tensors();
  auto [x, y] = make_scalar_variable("x", "y");
  x.assumption(nonzero{}); // x/x is 1 only for a nonzero x
  auto const c = [](auto v) { return make_scalar_constant(v); };
  expect_all_equal(coefficient_spellings({x, pow(x, -1)}, A), A);
  auto [u] = make_scalar_variable("u"); // may be zero: u/u stays
  expect_all_equal(coefficient_spellings({u, pow(u, -1)}, A), (u / u) * A);
  expect_all_equal(coefficient_spellings({c(2), c(rational_t{1, 2})}, A), A);
  expect_all_equal(coefficient_spellings({c(2.0), c(0.5)}, A), c(1.0) * A);
  expect_all_equal(coefficient_spellings({c(-1), x, pow(x, -1)}, A), -A);
  expect_all_equal(coefficient_spellings({c(-2), c(3), c(rational_t{1, 6})}, A),
                   -A);
  expect_all_equal(coefficient_spellings({c(-3), c(2)}, A), -(c(6) * A));
  expect_all_equal(coefficient_spellings({c(-2), x}, A), -((c(2) * x) * A));
  expect_all_equal(coefficient_spellings({-x, y}, A), -((x * y) * A));
  expect_all_equal(coefficient_spellings({-x, -y}, A), (x * y) * A);
  expect_all_equal(coefficient_spellings({c(-1), c(-1), x}, A), x * A);
}

namespace {

// Three terms summed in every order and bracketing give one result.
void expect_sums_in_every_order(std::vector<tensor_holder> const &terms,
                                tensor_holder const &expected) {
  std::vector<std::size_t> order{0, 1, 2};
  do {
    auto const &p = terms[order[0]];
    auto const &q = terms[order[1]];
    auto const &r = terms[order[2]];
    for (auto const &s : {(p + q) + r, p + (q + r)}) {
      EXPECT_EQ(s, expected)
          << ::testcas::S(s) << " vs " << ::testcas::S(expected);
    }
  } while (std::next_permutation(order.begin(), order.end()));
}

} // namespace

TEST(TensorCoefficient, SumsWithNegativeCoefficientsInEveryOrder) {
  auto [A, B] = coefficient_tensors();
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  expect_sums_in_every_order({A, B, c(-2) * A}, B - A);
  expect_sums_in_every_order({c(-2) * A, c(-3) * A, B}, B - c(5) * A);
  expect_sums_in_every_order({c(-2) * A, c(5) * A, B}, c(3) * A + B);
  expect_sums_in_every_order({(-x) * A, x * A, B}, B);
}

// Two negative coefficients on different tensors meet a term that cancels
// one of them: every order and bracketing leaves -2*B.
TEST(TensorCoefficient, TwoNegativeCoefficientsThenACancellingTerm) {
  auto [A, B] = coefficient_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const expected = -(c(2) * B);
  EXPECT_EQ((c(-3) * A + c(-2) * B) + c(3) * A, expected);
  EXPECT_EQ(c(-3) * A + (c(-2) * B + c(3) * A), expected);
  expect_sums_in_every_order({c(-3) * A, c(-2) * B, c(3) * A}, expected);
}

// A positive coefficient written as the negation of a negative one keeps
// PD/PSD (#256); a negative one drops them.
TEST(TensorCoefficient, NegatedNegativeCoefficientKeepsDefiniteness) {
  auto [A, Q] = coefficient_tensors();
  auto [n] = make_scalar_variable("n");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  n.assumption(negative{});
  A.assumption(positive_semidefinite{});
  Q.assumption(positive_definite{});
  EXPECT_TRUE(is_positive_semidefinite((-n) * A));
  EXPECT_TRUE(is_positive_semidefinite(A * (-n)));
  EXPECT_FALSE(is_positive_definite((-n) * A));
  EXPECT_TRUE(is_positive_definite((-n) * Q));
  EXPECT_TRUE(is_positive_definite(Q * (-n)));
  EXPECT_TRUE(is_positive_semidefinite(c(-3) * (-A)));
  EXPECT_FALSE(is_positive_semidefinite(c(-3) * A));
  EXPECT_FALSE(is_positive_semidefinite(n * A));
}

// A coefficient that folds away returns the shared operand, whose facts must
// stay as they were.
TEST(TensorCoefficient, FoldedCoefficientLeavesSharedOperandUnchanged) {
  auto [A, B] = coefficient_tensors();
  auto [x, n] = make_scalar_variable("x", "n");
  x.assumption(positive{});
  n.assumption(negative{});
  A.assumption(positive_semidefinite{});
  auto const before = A.get().tensor_algebra_assumptions().data().size();
  auto const xA = x * A;
  auto const nA = (-n) * A;
  ASSERT_TRUE(is_positive_semidefinite(xA));
  ASSERT_TRUE(is_positive_semidefinite(nA));
  EXPECT_EQ(xA / x, A);
  EXPECT_EQ((-pow(n, -1)) * nA, A);
  EXPECT_EQ(A.get().tensor_algebra_assumptions().data().size(), before);
  EXPECT_FALSE(is_positive_definite(A));
}

// inv(-T) = -inv(T), so a negative coefficient still pulls out of inv.
TEST(TensorCoefficient, NegativeCoefficientPullsOutOfInv) {
  auto [A, B] = coefficient_tensors();
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(inv(-A), -inv(A));
  EXPECT_EQ(inv(c(-2) * A), -(c(rational_t{1, 2}) * inv(A)));
  EXPECT_EQ(inv(c(-2) * A), -inv(c(2) * A));
  EXPECT_EQ(inv((-x) * A), -(pow(x, -1) * inv(A)));
  EXPECT_EQ(inv(x * (-A)), inv((-x) * A));
  EXPECT_EQ(inv(c(-1) * A), -inv(A));
}

// s*(-T) = -(s*T) for a tensor-to-scalar s, so a negative coefficient still
// merges into the product.
TEST(TensorCoefficient, NegativeCoefficientMergesWithTensorToScalarFactor) {
  auto [A, B] = coefficient_tensors();
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const t = trace(B);
  EXPECT_EQ(t * (c(-3) * A), -(t * (c(3) * A)));
  EXPECT_EQ((c(-3) * A) * t, -(t * (c(3) * A)));
  EXPECT_EQ(t * (-A), -(t * A));
  EXPECT_EQ(t * (c(-3) * A), -(c(3) * (t * A)));
  EXPECT_TRUE(is_same<tensor_negative>(t * (c(-3) * A)));
}

} // namespace numsim::tenscas

#endif // TENSORCOEFFICIENTTEST_H
