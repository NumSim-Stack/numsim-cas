#ifndef PRODUCTNORMALFORMTEST_H
#define PRODUCTNORMALFORMTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/data/tensor_data.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string>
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
    auto const note = [&reps](Holder const &v) {
      if (std::ranges::none_of(reps, [&](auto const &e) { return e == v; }))
        reps.push_back(v);
    };
    note(l);
    note(r);
    if (idx.size() == 4)
      note((items[idx[0]] * items[idx[1]]) * (items[idx[2]] * items[idx[3]]));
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

// Factors of one base merge by their exponent sums. Where a non-integer
// exponent of a base of unknown sign sums to an integer k, the product is
// pow(pow(x,1/2),2k): still not real for x < 0, and the same in every order.
TEST(ProductNormalForm, ExponentsOfOneBaseMergeInAnyOrder) {
  auto [x] = make_scalar_variable("x");
  auto const half = exact(1, 2);
  auto const root = [&](std::int64_t k) {
    return pow(pow(x, half), exact(2 * k));
  };
  std::vector<std::vector<product_holder>> const sets{
      {x, pow(x, exact(2, 3)), pow(x, exact(1, 3))},
      {pow(x, exact(1, 3)), pow(x, half), pow(x, exact(1, 6))},
      {pow(x, half), pow(x, half)},
      {pow(x, exact(1, 3)), pow(x, exact(2, 3)), pow(x, exact(-1, 3)),
       pow(x, exact(1, 3))}};
  std::vector<product_holder> const expected{root(2), root(1), root(1),
                                             root(1)};
  for (std::size_t i = 0; i < sets.size(); ++i) {
    EXPECT_EQ(product_forms<product_holder>(sets[i]), 1u) << i;
    auto product = sets[i].front();
    for (std::size_t j = 1; j < sets[i].size(); ++j)
      product = product * sets[i][j];
    EXPECT_EQ(product, expected[i]) << i;
    scalar_evaluator<double> ev;
    ev.set(x, 1.7);
    double reference = 1;
    for (auto const &f : sets[i])
      reference *= ev.apply(f);
    EXPECT_NEAR(ev.apply(product), reference, 1e-12) << i;
    ev.set(x, -1.7);
    EXPECT_TRUE(std::isnan(ev.apply(product))) << i;
  }
}

// One integer exponent, a non-integer sum or a nonnegative base: the
// exponents add into one power.
TEST(ProductNormalForm, ExponentsAddWhereTheRealDomainIsKept) {
  auto [x, p] = make_scalar_variable("x", "p");
  p.assumption(positive{});
  auto const half = exact(1, 2);
  EXPECT_EQ(x * pow(x, exact(2, 3)), pow(x, exact(5, 3)));
  EXPECT_EQ(pow(x, exact(1, 3)) * pow(x, half), pow(x, exact(5, 6)));
  EXPECT_EQ(pow(p, exact(1, 3)) * pow(p, exact(2, 3)), p);
  EXPECT_EQ(pow(p, half) * pow(p, exact(-1, 2)), get_scalar_one());
  EXPECT_EQ(pow(x, 2) * pow(x, -1) * pow(x, -1), get_scalar_one());
}

// A non-integer exponent pair that cancels keeps the domain as
// pow(x,1/2)*pow(x,-1/2), and a symbolic exponent rides along.
TEST(ProductNormalForm, CancelledRootsKeepTheirDomain) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const half = exact(1, 2);
  auto const kept = pow(x, half) * pow(x, -half);
  EXPECT_FALSE(kept == get_scalar_one());
  EXPECT_EQ(product_forms<product_holder>(
                {pow(x, exact(1, 3)), pow(x, exact(-1, 3)), pow(x, y)}),
            1u);
  EXPECT_EQ(product_forms<product_holder>(
                {pow(x, half), pow(x, y), pow(x, half), pow(x, -y)}),
            1u);
  EXPECT_EQ(pow(x, half) * pow(x, y) * pow(x, half) * pow(x, -y),
            pow(pow(x, half), 2));
  scalar_evaluator<double> ev;
  ev.set(x, 2.5);
  EXPECT_NEAR(ev.apply(kept), 1.0, 1e-14);
  ev.set(x, -2.5);
  EXPECT_TRUE(std::isnan(ev.apply(kept)));
}

// Tensor-to-scalar products merge powers of one base by the same rule.
TEST(ProductNormalForm, TensorToScalarPowersOfOneBase) {
  using t2s_holder = expression_holder<tensor_to_scalar_expression>;
  auto const B = make_expression<tensor>("B", 3, 2);
  t2s_holder const d = det(B);
  auto const half = exact(1, 2);
  EXPECT_EQ(product_forms<t2s_holder>({pow(d, 2), pow(d, -1), pow(d, -1)}), 1u);
  // b/b stays in this domain: it is undefined where b is zero.
  EXPECT_EQ(to_string(pow(d, 2) * pow(d, -1) * pow(d, -1)), "det(B)/det(B)");
  EXPECT_EQ(product_forms<t2s_holder>(
                {pow(d, exact(1, 3)), pow(d, exact(2, 3)), d, trace(B)}),
            1u);
  EXPECT_EQ(pow(d, exact(1, 3)) * pow(d, exact(2, 3)) * d,
            pow(pow(d, half), exact(4)));
  EXPECT_EQ(pow(d, half) * d, pow(d, exact(3, 2)));
}

namespace {

// Every order and bracketing of random factors of one or two bases gives one
// structure and the value of the factors: NaN stays NaN.
struct exponent_sweep {
  std::mt19937 rng{572};
  std::vector<scalar_number> pool{
      1,      2,      -1,      3,   {1, 2}, {1, 3}, {2, 3}, {-1, 2},
      {1, 6}, {3, 2}, {-1, 3}, 2.0, 0.5,    -0.5,   1.5,    0.25};
  int sets = 0, dependent = 0, with_double = 0;
  std::vector<std::string> wrong;

  scalar_number const &draw() {
    return pool[std::uniform_int_distribution<std::size_t>(0, pool.size() -
                                                                  1)(rng)];
  }

  template <typename Holder, typename Eval>
  void run(std::vector<Holder> const &bases, Eval eval, int count) {
    for (int size : {3, 4}) {
      for (int i = 0; i < count; ++i) {
        std::vector<Holder> factors;
        bool exact_only = true;
        for (int j = 0; j < size; ++j) {
          auto const &b = bases[std::size_t(j) % bases.size()];
          auto const &e = draw();
          exact_only = exact_only && is_exact(e);
          factors.push_back(e == scalar_number{1}
                                ? b
                                : Holder{pow(b, make_scalar_constant(e))});
        }
        check(factors, eval, exact_only);
      }
    }
  }

  template <typename Holder, typename Eval>
  void check(std::vector<Holder> const &factors, Eval eval, bool exact_only) {
    ++sets;
    std::vector<std::size_t> idx(factors.size());
    for (std::size_t i = 0; i < idx.size(); ++i)
      idx[i] = i;
    auto const reference = eval(factors);
    std::vector<Holder> reps;
    do {
      auto l = factors[idx.front()];
      for (std::size_t i = 1; i < idx.size(); ++i)
        l = l * factors[idx[i]];
      auto r = factors[idx.back()];
      for (std::size_t i = idx.size() - 1; i-- > 0;)
        r = factors[idx[i]] * r;
      for (auto const &v : {l, r}) {
        if (std::ranges::none_of(reps, [&](auto const &e) { return e == v; }))
          reps.push_back(v);
        auto const value = eval(std::vector<Holder>{v});
        for (std::size_t k = 0; k < value.size(); ++k) {
          double const a = value[k], b = reference[k];
          bool const same =
              std::isnan(b)
                  ? std::isnan(a)
                  : std::abs(a - b) <=
                        1e-9 * std::max({1.0, std::abs(a), std::abs(b)});
          if (!same)
            wrong.push_back(to_string(v) + " = " + std::to_string(a) +
                            ", expected " + std::to_string(b));
        }
      }
    } while (std::ranges::next_permutation(idx).found);
    if (reps.size() > 1)
      ++(exact_only ? dependent : with_double);
  }
};

} // namespace

TEST(ProductNormalForm, ExponentOrderSweep) {
  auto [x, y, p] = make_scalar_variable("x", "y", "p");
  p.assumption(positive{});
  std::vector<std::array<double, 3>> const points{
      {0.7, 1.3, 0.7}, {1.9, -0.8, 1.9}, {-0.6, 0.4, 0.3}, {-1.7, -2.1, 2.4}};
  auto const scalar_values = [&](std::vector<product_holder> const &fs) {
    std::vector<double> out;
    for (auto const &pt : points) {
      scalar_evaluator<double> ev;
      ev.set(x, pt[0]);
      ev.set(y, pt[1]);
      ev.set(p, pt[2]);
      double v = 1;
      for (auto const &f : fs)
        v *= ev.apply(f);
      out.push_back(v);
    }
    return out;
  };
  exponent_sweep sweep;
  sweep.run<product_holder>({x}, scalar_values, 60);
  sweep.run<product_holder>({p}, scalar_values, 60);
  sweep.run<product_holder>({x, y}, scalar_values, 60);
  sweep.run<product_holder>({x, p}, scalar_values, 60);

  using t2s_holder = expression_holder<tensor_to_scalar_expression>;
  auto const B = make_expression<tensor>("B", 3, 2);
  std::vector<std::shared_ptr<tensor_data<double, 3, 2>>> values;
  for (double sign : {1.0, -1.0}) {
    double const m[3][3] = {
        {1.6, -0.01, -0.05}, {-0.07, 1.3, -0.02}, {-0.1, 0.008, 1.2}};
    tmech::tensor<double, 3, 2> a;
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j)
        a(i, j) = sign * m[i][j];
    values.push_back(std::make_shared<tensor_data<double, 3, 2>>(a));
  }
  auto const t2s_values = [&](std::vector<t2s_holder> const &fs) {
    std::vector<double> out;
    for (auto const &value : values) {
      tensor_to_scalar_evaluator<double> ev;
      ev.set(B, value);
      double v = 1;
      for (auto const &f : fs)
        v *= ev.apply(f);
      out.push_back(v);
    }
    return out;
  };
  sweep.run<t2s_holder>({det(B)}, t2s_values, 60);
  sweep.run<t2s_holder>({det(B), trace(B)}, t2s_values, 60);

  EXPECT_TRUE(sweep.wrong.empty())
      << sweep.wrong.size() << " wrong values, first: " << sweep.wrong.front();
  EXPECT_EQ(sweep.dependent, 0) << "of " << sweep.sets << " sets";
  // Ratchet: a double exponent sum may round differently by order.
  EXPECT_LE(sweep.with_double, 144) << "of " << sweep.sets << " sets";
}

} // namespace numsim::cas

#endif // PRODUCTNORMALFORMTEST_H
