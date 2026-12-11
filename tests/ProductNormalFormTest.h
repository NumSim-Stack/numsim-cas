#ifndef PRODUCTNORMALFORMTEST_H
#define PRODUCTNORMALFORMTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace numsim::cas {

namespace {

using product_holder = expression_holder<scalar_expression>;

product_holder exact(std::int64_t num, std::int64_t den = 1) {
  return make_scalar_constant(scalar_number{num, den});
}

// The structures that every order and both groupings of a product give.
template <typename Holder>
std::size_t product_forms(std::vector<Holder> items) {
  std::vector<std::size_t> idx(items.size());
  for (std::size_t i = 0; i < idx.size(); ++i)
    idx[i] = i;
  std::vector<Holder> reps;
  do {
    auto l = items[idx.front()];
    for (std::size_t i = 1; i < idx.size(); ++i)
      l = l * items[idx[i]];
    auto r = items[idx.back()];
    for (std::size_t i = idx.size() - 1; i-- > 0;)
      r = items[idx[i]] * r;
    for (auto const &v : {l, r})
      if (std::ranges::none_of(reps, [&](auto const &e) { return e == v; }))
        reps.push_back(v);
  } while (std::ranges::next_permutation(idx).found);
  return reps.size();
}

} // namespace

// A product holds a number and one factor per base, however it is built.
TEST(ProductNormalForm, OneFactorPerBase) {
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ(x * (sin(x) * pow(x, 2)), pow(x, 3) * sin(x));
  EXPECT_EQ((sin(x) * y) * pow(sin(x), 2), pow(sin(x), 3) * y);
  EXPECT_EQ(pow(x, 2) * (y * pow(x, -2)), y);
  EXPECT_EQ((x * y) * (pow(x, -1) * pow(y, -1)), get_scalar_one());
  EXPECT_EQ((x * pow(y, 2)) * (pow(x, 3) * y), pow(x, 4) * pow(y, 3));
  EXPECT_EQ(exp(x) * (y * exp(y)), exp(x + y) * y);
}

TEST(ProductNormalForm, SignStaysOutside) {
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ((-x) * y, -(x * y));
  EXPECT_EQ(x * (-y), -(x * y));
  EXPECT_EQ((-x) * (-y), x * y);
  EXPECT_EQ(exact(-2) * (x * y), -(exact(2) * x * y));
  EXPECT_EQ(exact(-1) * x, -x);
}

// A numeric coefficient that folds to one leaves the factors.
TEST(ProductNormalForm, UnitCoefficientDrops) {
  auto [x] = make_scalar_variable("x");
  EXPECT_EQ((x * exact(2)) * exact(1, 2), x);
  EXPECT_EQ(make_scalar_constant(2.0) * (make_scalar_constant(-0.5) * log(x)),
            -log(x));
}

// A cancelled factor leaves the rest, never an empty or one-child product.
TEST(ProductNormalForm, CancelledFactorLeavesTheRest) {
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ(pow(x, -1) * (exact(2) * x), exact(2));
  EXPECT_EQ(pow(x, -1) * (x * y), y);
  EXPECT_EQ((exact(2) * x * y) / (x * y), exact(2));
}

// A numeric divisor folds into the coefficient.
TEST(ProductNormalForm, NumericDivisorFolds) {
  auto [x] = make_scalar_variable("x");
  EXPECT_EQ((exact(2) * x) / exact(2), x);
  EXPECT_EQ((exact(6) * x) / exact(4), exact(3, 2) * x);
  EXPECT_EQ(x / make_scalar_constant(0.5), make_scalar_constant(2.0) * x);
  EXPECT_EQ(x / exact(2), exact(1, 2) * x);
}

// An integer power of a product is the product of the powers.
TEST(ProductNormalForm, IntegerPowerOfProductExpands) {
  auto [x, y] = make_scalar_variable("x", "y");
  EXPECT_EQ(x * pow(x * y, 2), pow(x, 3) * pow(y, 2));
  EXPECT_EQ((x * y) * (x * y), pow(x, 2) * pow(y, 2));
  EXPECT_EQ(pow(exact(2) * x, 3), exact(8) * pow(x, 3));
  EXPECT_EQ(pow(x * y, -1), pow(x, -1) * pow(y, -1));
  EXPECT_EQ(x / (x * y), pow(y, -1));
  EXPECT_EQ(pow(-(x * y), 2), pow(x, 2) * pow(y, 2));
}

// A rational power of a product expands only for positive factors.
TEST(ProductNormalForm, RationalPowerOfProductNeedsPositiveFactors) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto [p, q] = make_scalar_variable("p", "q");
  assume(p, positive{});
  assume(q, positive{});
  auto const half = exact(1, 2);
  EXPECT_TRUE(is_same<scalar_pow>(pow(x * y, half)));
  EXPECT_EQ(pow(p * q, half), pow(p, half) * pow(q, half));

  scalar_evaluator<double> ev;
  ev.set(x, -2.0);
  ev.set(y, -8.0);
  EXPECT_NEAR(ev.apply(pow(x * y, half)), 4.0, 1e-14);
}

// pow(pow(x,a),n) composes for an integer n where the real domain is kept.
TEST(ProductNormalForm, IntegerPowerOfRationalPowerComposes) {
  auto [x] = make_scalar_variable("x");
  EXPECT_EQ(pow(pow(x, exact(1, 2)), -1), pow(x, exact(-1, 2)));
  EXPECT_EQ(pow(pow(x, exact(1, 3)), 2), pow(x, exact(2, 3)));
  EXPECT_FALSE(is_same<scalar>(pow(pow(x, exact(1, 2)), 2)));
}

// pow(pow(x,2),k) has the base pow(x,2): it does not take a factor of x.
TEST(ProductNormalForm, PowerOfPowerKeepsItsOwnBase) {
  auto [x] = make_scalar_variable("x");
  auto const half = exact(1, 2);
  EXPECT_EQ(product_forms<product_holder>(
                {pow(x, half), pow(pow(x, 2), half), pow(x, 2)}),
            1u);
  EXPECT_EQ(
      product_forms<product_holder>({pow(x, half), pow(pow(x, half), 2), x}),
      1u);
  EXPECT_EQ(pow(x, half) * pow(pow(x, 2), half) * pow(x, 2),
            pow(x, exact(5, 2)) * pow(pow(x, 2), half));
}

// Large products are built without a duplicate child, in any order.
TEST(ProductNormalForm, RepeatedBasesInLongProducts) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  std::vector<product_holder> const factors{
      x,      pow(y, 2),      sin(z), pow(x, -1), y,
      exp(x), pow(sin(z), 2), exp(z), exact(3),   -x};
  product_holder forward = get_scalar_one(), backward = get_scalar_one();
  for (std::size_t i = 0; i < factors.size(); ++i) {
    EXPECT_NO_THROW(forward = forward * factors[i]);
    EXPECT_NO_THROW(backward = factors[factors.size() - 1 - i] * backward);
  }
  EXPECT_EQ(forward, backward);
  EXPECT_EQ(forward, -(exact(3) * pow(y, 3) * pow(sin(z), 3) * x * exp(x + z)));
}

} // namespace numsim::cas

#endif // PRODUCTNORMALFORMTEST_H
