#ifndef PRODUCTNORMALFORMTEST_H
#define PRODUCTNORMALFORMTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/visitors/scalar_evaluator.h"
#include "numsim_tenscas/tensor/data/tensor_data.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace numsim::tenscas {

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
  // A negative exponent cancels over a nonzero base; else one b/b stays.
  auto [u, v] = make_scalar_variable("u", "v");
  u.assumption(nonzero{});
  v.assumption(nonzero{});
  EXPECT_EQ(pow(u, 2) * (y * pow(u, -2)), y);
  EXPECT_EQ((u * v) * (pow(u, -1) * pow(v, -1)), get_scalar_one());
  EXPECT_EQ(pow(x, 2) * (y * pow(x, -2)), y * (x / x));
  EXPECT_EQ((x * y) * (pow(x, -1) * pow(y, -1)), (x / x) * (y / y));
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
  EXPECT_EQ(exact(-2) * (exact(1, 2) * log(x)), -log(x));
  // a double coefficient that lands on -1.0 stays: only the exact 1 drops
  EXPECT_EQ(make_scalar_constant(2.0) * (make_scalar_constant(-0.5) * log(x)),
            make_scalar_constant(-1.0) * log(x));
}

// A cancelled factor leaves the rest, never an empty or one-child product.
TEST(ProductNormalForm, CancelledFactorLeavesTheRest) {
  auto [x, y] = make_scalar_variable("x", "y");
  x.assumption(nonzero{});
  y.assumption(nonzero{});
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
  EXPECT_EQ(x / (x * y), (x / x) * pow(y, -1));
  auto [u] = make_scalar_variable("u");
  u.assumption(nonzero{});
  EXPECT_EQ(u / (u * y), pow(y, -1));
  EXPECT_EQ(pow(-(x * y), 2), pow(x, 2) * pow(y, 2));
}

// A rational power of a product expands only for positive factors.
TEST(ProductNormalForm, RationalPowerOfProductNeedsPositiveFactors) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto [p, q] = make_scalar_variable("p", "q");
  p.assumption(positive{});
  q.assumption(positive{});
  auto const half = exact(1, 2);
  EXPECT_TRUE(is_same<scalar_sqrt>(pow(x * y, half)));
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
  // x * pow(x,-1) * x keeps the pole of x: pow(x,2)/x
  EXPECT_EQ(forward, -(exact(3) * pow(y, 3) * pow(sin(z), 3) * pow(x, 2) *
                       pow(x, -1) * exp(x + z)));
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
  // The last set holds a negative exponent, so it keeps the pole at zero.
  std::vector<product_holder> const expected{root(2), root(1), root(1),
                                             root(2) * pow(x, -1)};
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
  EXPECT_EQ(pow(p, 2) * pow(p, -1) * pow(p, -1), get_scalar_one());
  EXPECT_EQ(pow(x, 2) * pow(x, -1) * pow(x, -1), x / x);
}

// A non-integer exponent pair that cancels keeps the domain as
// pow(x,1/2)*pow(x,-1/2). A symbolic pair stays apart: x may be zero.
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
  EXPECT_EQ(to_string(pow(x, half) * pow(x, y) * pow(x, half) * pow(x, -y)),
            "pow(x,y)*pow(x,-y)*pow(sqrt(x),2)");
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
  // b/b stays for a base that may be zero: it is undefined there.
  EXPECT_EQ(to_string(pow(d, 2) * pow(d, -1) * pow(d, -1)), "det(B)/det(B)");
  EXPECT_EQ(product_forms<t2s_holder>(
                {pow(d, exact(1, 3)), pow(d, exact(2, 3)), d, trace(B)}),
            1u);
  EXPECT_EQ(pow(d, exact(1, 3)) * pow(d, exact(2, 3)) * d,
            pow(pow(d, half), exact(4)));
  EXPECT_EQ(pow(d, half) * d, pow(d, exact(3, 2)));
}

namespace {

// Whether a and b agree to a relative tolerance; infinities only if equal.
bool close(double a, double b, double tolerance) {
  if (std::isinf(a) || std::isinf(b))
    return a == b;
  return std::abs(a - b) <=
         tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}

// Every order and bracketing of random factors of one or two bases gives one
// structure and the value of the factors: NaN stays NaN. Where allow_widening
// admits a point, a NaN product may take a value (0*inf folded, as for x/x),
// but a defined product never becomes NaN. Where orders give several
// structures, their values agree wherever both are defined: the forms differ
// only by rounding.
struct exponent_sweep {
  std::mt19937 rng{572};
  std::vector<scalar_number> pool{
      1,      2,      -1,      3,   {1, 2}, {1, 3}, {2, 3}, {-1, 2},
      {1, 6}, {3, 2}, {-1, 3}, 2.0, 0.5,    -0.5,   1.5,    0.25};
  std::vector<product_holder> symbolic;
  // Points k where a NaN product may take a value, and where it may be
  // infinite (also undefined: pow(0,-1) evaluates to inf).
  std::function<bool(std::size_t)> allow_widening = [](std::size_t) {
    return false;
  };
  std::function<bool(std::size_t)> allow_infinite = [](std::size_t) {
    return false;
  };
  int sets = 0, dependent = 0, with_double = 0;
  std::vector<std::string> wrong, unrounded;
  std::string first_dependent;

  product_holder draw() {
    auto const k = std::uniform_int_distribution<std::size_t>(
        0, pool.size() + symbolic.size() - 1)(rng);
    return k < pool.size() ? make_scalar_constant(pool[k])
                           : symbolic[k - pool.size()];
  }

  template <typename Holder, typename Eval>
  void run(std::vector<Holder> const &bases, Eval eval, int count) {
    for (int size : {3, 4}) {
      for (int i = 0; i < count; ++i) {
        std::vector<Holder> factors;
        bool exact_only = true;
        for (int j = 0; j < size; ++j) {
          auto const &b = bases[std::size_t(j) % bases.size()];
          auto const e = draw();
          auto const v = domain_traits<scalar_expression>::try_numeric(e);
          exact_only = exact_only && (!v || is_exact(*v));
          factors.push_back(v && *v == scalar_number{1} ? b
                                                        : Holder{pow(b, e)});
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
    std::vector<std::vector<double>> rep_values;
    do {
      auto l = factors[idx.front()];
      for (std::size_t i = 1; i < idx.size(); ++i)
        l = l * factors[idx[i]];
      auto r = factors[idx.back()];
      for (std::size_t i = idx.size() - 1; i-- > 0;)
        r = factors[idx[i]] * r;
      for (auto const &v : {l, r}) {
        auto const value = eval(std::vector<Holder>{v});
        if (std::ranges::none_of(reps, [&](auto const &e) { return e == v; })) {
          reps.push_back(v);
          rep_values.push_back(value);
        }
        for (std::size_t k = 0; k < value.size(); ++k) {
          double const a = value[k], b = reference[k];
          bool const same = std::isnan(b)
                                ? allow_widening(k) || std::isnan(a) ||
                                      (allow_infinite(k) && std::isinf(a))
                                : close(a, b, 1e-9);
          if (!same)
            wrong.push_back(to_string(v) + " = " + std::to_string(a) +
                            ", expected " + std::to_string(b));
        }
      }
    } while (std::ranges::next_permutation(idx).found);
    for (std::size_t i = 1; i < reps.size(); ++i)
      for (std::size_t k = 0; k < reference.size(); ++k) {
        double const a = rep_values[i][k], b = rep_values[0][k];
        if (!std::isnan(a) && !std::isnan(b) && !close(a, b, 1e-12))
          unrounded.push_back(to_string(reps[i]) + " vs " + to_string(reps[0]));
      }
    if (reps.size() > 1 && exact_only && first_dependent.empty())
      first_dependent = to_string(reps[0]) + " | " + to_string(reps[1]);
    if (reps.size() > 1)
      ++(exact_only ? dependent : with_double);
  }
};

// The product of scalar factors at each point (x, y, p).
struct scalar_values {
  product_holder x, y, p;
  std::vector<std::array<double, 3>> points;

  std::vector<double>
  operator()(std::vector<product_holder> const &factors) const {
    std::vector<double> out;
    for (auto const &pt : points) {
      scalar_evaluator<double> ev;
      ev.set(x, pt[0]);
      ev.set(y, pt[1]);
      ev.set(p, pt[2]);
      double v = 1;
      for (auto const &f : factors)
        v *= ev.apply(f);
      out.push_back(v);
    }
    return out;
  }
};

} // namespace

TEST(ProductNormalForm, ExponentOrderSweep) {
  auto [x, y, p] = make_scalar_variable("x", "y", "p");
  p.assumption(positive{});
  std::vector<std::array<double, 3>> const points{
      {0.7, 1.3, 0.7}, {1.9, -0.8, 1.9}, {-0.6, 0.4, 0.3}, {-1.7, -2.1, 2.4}};
  scalar_values const scalar_values{x, y, p, points};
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
  EXPECT_TRUE(sweep.unrounded.empty())
      << sweep.unrounded.size()
      << " sets differ, first: " << sweep.unrounded.front();
  EXPECT_EQ(sweep.dependent, 0)
      << "of " << sweep.sets << " sets, first: " << sweep.first_dependent;
  // Ratchet: a double exponent sum may round differently by order. The pool's
  // doubles are dyadic and add exactly; these sets mix them with exact
  // non-dyadic rationals (1/3, 1/6), rounded into the sum at different steps.
  // Two more keep a double 1 (pow(p,1.0) | 1.0*pow(p,1.0), pow(p,4.0) |
  // 1.0*pow(p,4)): a partial double sum cancels to 0.0 and pow(p,0.0) is 1.0.
  EXPECT_LE(sweep.with_double, 134) << "of " << sweep.sets << " sets";
}

// Symbolic exponents such as y-1/2 may be integers, so they never decide the
// root form; at x < 0 and at x = 0 a defined product keeps its value.
TEST(ProductNormalForm, SymbolicExponentOrderSweep) {
  auto [x, y, p] = make_scalar_variable("x", "y", "p");
  p.assumption(positive{});
  auto const half = exact(1, 2);
  std::vector<std::array<double, 3>> points;
  for (double xv : {-2.0, -0.5, 0.0, 0.5, 2.0})
    for (double yv : {0.5, 1.0 / 3, 1.0, 2.0, -0.5, 1.5})
      points.push_back({xv, yv, 0.7});
  scalar_values const scalar_values{x, y, p, points};
  exponent_sweep sweep;
  sweep.symbolic = {y, -y, y + half, y - half};
  // A negative base gains no value; a zero base gains no finite one
  // (pow(0,-1) evaluates to inf).
  sweep.allow_infinite = [&points](std::size_t k) { return points[k][0] == 0; };
  sweep.run<product_holder>({x}, scalar_values, 60);
  sweep.run<product_holder>({x, p}, scalar_values, 60);

  EXPECT_TRUE(sweep.wrong.empty())
      << sweep.wrong.size() << " wrong values, first: " << sweep.wrong.front();
  EXPECT_TRUE(sweep.unrounded.empty())
      << sweep.unrounded.size()
      << " sets differ, first: " << sweep.unrounded.front();
  EXPECT_EQ(sweep.dependent, 0)
      << "of " << sweep.sets << " sets, first: " << sweep.first_dependent;
  // Ratchet: a double exponent sum may round by order. The 26 sets mix the
  // pool's dyadic doubles with 1/3 or 1/6; a sum that rounds to a whole double
  // takes the root form in one order only (pow(pow(x,0.5),4.0)).
  EXPECT_LE(sweep.with_double, 26) << "of " << sweep.sets << " sets";
}

// The same symbolic exponents over tensor-to-scalar bases: det(B) and tr(B)
// of B = diag(d, 1, 1) at negative, zero and positive d.
TEST(ProductNormalForm, TensorToScalarSymbolicExponentOrderSweep) {
  auto [y] = make_scalar_variable("y");
  auto const half = exact(1, 2);
  using t2s_holder = expression_holder<tensor_to_scalar_expression>;
  auto const B = make_expression<tensor>("B", 3, 2);
  struct point_t {
    std::shared_ptr<tensor_data<double, 3, 2>> b;
    double d, y;
  };
  std::vector<point_t> points;
  for (double d : {-2.0, -0.5, 0.0, 0.5, 2.0})
    for (double yv : {0.5, 1.0 / 3, 1.0, 2.0, -0.5, 1.5}) {
      tmech::tensor<double, 3, 2> a;
      a(0, 0) = d;
      a(1, 1) = a(2, 2) = 1;
      points.push_back({std::make_shared<tensor_data<double, 3, 2>>(a), d, yv});
    }
  auto const t2s_values = [&](std::vector<t2s_holder> const &fs) {
    std::vector<double> out;
    for (auto const &pt : points) {
      tensor_to_scalar_evaluator<double> ev;
      ev.set(B, pt.b);
      ev.set_scalar(y, pt.y);
      double v = 1;
      for (auto const &f : fs)
        v *= ev.apply(f);
      out.push_back(v);
    }
    return out;
  };
  exponent_sweep sweep;
  sweep.symbolic = {y, -y, y + half, y - half};
  // det(B) is 0 at d = 0 and tr(B) at d = -2
  sweep.allow_infinite = [&points](std::size_t k) {
    return points[k].d == 0 || points[k].d == -2;
  };
  sweep.run<t2s_holder>({det(B)}, t2s_values, 60);
  sweep.run<t2s_holder>({det(B), trace(B)}, t2s_values, 60);

  EXPECT_TRUE(sweep.wrong.empty())
      << sweep.wrong.size() << " wrong values, first: " << sweep.wrong.front();
  EXPECT_TRUE(sweep.unrounded.empty())
      << sweep.unrounded.size()
      << " sets differ, first: " << sweep.unrounded.front();
  EXPECT_EQ(sweep.dependent, 0)
      << "of " << sweep.sets << " sets, first: " << sweep.first_dependent;
  // Ratchet: the same 26 rounded sums as the scalar sweep.
  EXPECT_LE(sweep.with_double, 26) << "of " << sweep.sets << " sets";
}

// x^y*x^z is real only for integers y and z, x^(y+z) also for y = z = 1/2:
// over a base not known nonnegative two such exponents do not add. An integer
// one adds to a single other, unless a pole at x = 0 would be lost.
TEST(ProductNormalForm, TwoExponentsNotKnownIntegerDoNotAdd) {
  auto [x, y, z, n, u, nz, q] =
      make_scalar_variable("x", "y", "z", "n", "u", "nz", "q");
  x.assumption(negative{});
  nz.assumption(nonzero{});
  n.assumption(integer{});
  q.assumption(nonnegative{});
  for (product_holder const &b : {x, make_scalar_constant(-2), nz}) {
    auto const by = pow(b, y);
    EXPECT_EQ(by * by, pow(by, 2)) << to_string(by * by);
    EXPECT_EQ(by * by * by, pow(by, 3));
    EXPECT_EQ((by * by) * (by * by), pow(by, 4));
    EXPECT_EQ(pow(by * by, 2), pow(by, 4));
    EXPECT_NE(by * pow(b, -y), make_scalar_constant(1));
    EXPECT_EQ(pow(b, n) * pow(b, n), pow(b, 2 * n));
    EXPECT_EQ(by * pow(b, n), pow(b, y + n)) << to_string(by * pow(b, n));
  }
  EXPECT_EQ(x * pow(x, y), pow(x, y + exact(1)));
  EXPECT_EQ(pow(x, y) * pow(x, y) * x, pow(pow(x, y), 2) * x);
  EXPECT_EQ((x * pow(x, y)) * pow(x, z), x * (pow(x, y) * pow(x, z)));
  EXPECT_EQ((x * pow(x, y)) * pow(x, y), x * (pow(x, y) * pow(x, y)));
  EXPECT_EQ(pow(x, y + exact(1)) * pow(x, y + exact(1)),
            pow(pow(x, y + exact(1)), 2));
  // A base that may be zero keeps a pole apart.
  EXPECT_EQ(to_string(u * pow(u, y)), "u*pow(u,y)");
  EXPECT_EQ(pow(u, q) * pow(u, 2), pow(u, q + exact(2)));
  auto const half = exact(-1, 2);
  EXPECT_EQ(to_string(pow(half, y) * pow(half, z)), "pow(-1/2,y)*pow(-1/2,z)");
}

// The join and the read-back are the same in tensor-to-scalar.
TEST(ProductNormalForm, TensorToScalarExponentsJoinAsScalarOnes) {
  auto [y, q] = make_scalar_variable("y", "q");
  q.assumption(nonnegative{});
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const d = det(B);
  auto const power = [&d](product_holder const &e) {
    return pow(d, domain_traits<tensor_to_scalar_expression>::from_scalar(e));
  };
  auto const one = exact(1);
  EXPECT_EQ(to_string(power(y + one) * pow(d, -1)), "pow(det(B),1+y)/det(B)");
  EXPECT_EQ(power(q) * power(q) * pow(d, 2), pow(power(q + one), 2));
  EXPECT_EQ(to_string(power(y) * d), "det(B)*pow(det(B),y)");
  // next to the kept pole, det(B)^(y+1) is read back as det(B)^y*det(B)
  EXPECT_EQ((power(y + one) * power(y)) * pow(d, -1),
            power(y) * (power(y + one) * pow(d, -1)));
}

// Counts of equal exponents are checked.
TEST(ProductNormalForm, CountOfAKeptExponentDoesNotOverflow) {
  auto [u, y] = make_scalar_variable("u", "y");
  auto const many = pow(pow(u, y), std::int64_t{1} << 62);
  EXPECT_THROW(std::ignore = many * many, internal_error);
}

// Every order and bracketing of `size` powers of one base, three or four, from
// the picked entries of the pool gives one form, with the value of the factors
// and none where they have none.
inline void sweep_kept_exponents(std::size_t size,
                                 std::vector<std::size_t> const &entries) {
  auto [x, y, z, n, u, nz, q] =
      make_scalar_variable("x", "y", "z", "n", "u", "nz", "q");
  auto [m] = make_scalar_variable("m");
  m.assumption(integer{}, nonnegative{});
  x.assumption(negative{});
  nz.assumption(nonzero{});
  n.assumption(integer{});
  q.assumption(nonnegative{});
  struct base_t {
    product_holder expr;
    std::vector<double> points;
  };
  std::vector<base_t> const bases{{x, {-2.0, -0.5}},
                                  {make_scalar_constant(-2), {-2.0}},
                                  {nz, {-2.0, 0.5}},
                                  {u, {-2.0, 0.0, 0.5}}};
  int wrong = 0, dependent = 0;
  std::string first;
  for (auto const &[b, points] : bases) {
    std::vector<product_holder> const all{
        b,
        pow(b, 2),
        pow(b, -1),
        pow(b, y),
        pow(b, z),
        pow(b, -y),
        pow(b, q),
        pow(b, n),
        pow(b, -n),
        pow(b, y + exact(1)),
        pow(b, y + exact(1, 2)),
        pow(pow(b, y), 2),
        sqrt(b),
        pow(b, exact(-1, 2)),
        pow(b, n + y),
        pow(b, q + m),
    };
    std::vector<product_holder> pool;
    for (auto const i : entries)
      pool.push_back(all.at(i));
    auto const value = [&](product_holder const &e, double bv, double yv,
                           double nv) {
      scalar_evaluator<double> ev;
      for (auto const &s : {x, u, nz})
        ev.set(s, bv);
      ev.set(y, yv);
      ev.set(z, 1 - yv);
      ev.set(q, 1.5);
      ev.set(n, nv);
      ev.set(m, 2);
      return ev.apply(e);
    };
    std::vector<std::size_t> pick(size, 0);
    // every multiset of the pool
    while (true) {
      std::vector<product_holder> forms;
      auto order = pick;
      do {
        std::vector<product_holder> f;
        for (auto const i : order)
          f.push_back(pool[i]);
        std::vector<product_holder> built;
        if (size == 3)
          built = {(f[0] * f[1]) * f[2], f[0] * (f[1] * f[2])};
        else
          built = {((f[0] * f[1]) * f[2]) * f[3], (f[0] * f[1]) * (f[2] * f[3]),
                   f[0] * (f[1] * (f[2] * f[3]))};
        for (auto const &e : built)
          if (std::ranges::find(forms, e) == forms.end())
            forms.push_back(e);
      } while (std::ranges::next_permutation(order).found);
      if (forms.size() > 1) {
        ++dependent;
        if (first.empty())
          first = to_string(forms[0]) + " | " + to_string(forms[1]);
      }
      for (double bv : points)
        for (double yv : {-1.0, -0.5, 0.5, 2.0})
          for (double nv : {-1.0, 2.0}) {
            double reference = 1;
            for (auto const i : pick)
              reference *= value(pool[i], bv, yv, nv);
            double const got = value(forms[0], bv, yv, nv);
            bool const ok = std::isfinite(reference)
                                ? std::abs(got - reference) <=
                                      1e-9 * std::max(1.0, std::abs(reference))
                                : !std::isfinite(got);
            if (!ok && ++wrong == 1)
              first = to_string(forms[0]) + " at " + std::to_string(bv) + ", " +
                      std::to_string(yv);
          }
      std::size_t i = size;
      while (i > 0 && pick[i - 1] == pool.size() - 1)
        --i;
      if (i == 0)
        break;
      auto const next = pick[i - 1] + 1;
      for (auto j = i - 1; j < size; ++j)
        pick[j] = next;
    }
  }
  EXPECT_EQ(wrong, 0) << first;
  EXPECT_EQ(dependent, 0) << first;
}

TEST(ProductNormalForm, KeptExponentsOrderSweep) {
  std::vector<std::size_t> entries(16);
  std::iota(entries.begin(), entries.end(), std::size_t{0});
  sweep_kept_exponents(3, entries);
}

// Four factors from fewer entries, as the sets grow with the fourth power of
// the pool: b, 1/b, b^y, b^n, b^(y+1), (b^y)^2, sqrt(b) and b^(-1/2).
TEST(ProductNormalForm, KeptExponentsAndRootsOrderSweep) {
  sweep_kept_exponents(4, {0, 2, 3, 7, 9, 11, 12, 13});
}

// A base known nonnegative merges all its powers, in both domains.
TEST(ProductNormalForm, PowersOfANonnegativeBaseMerge) {
  auto [x, y, p, q] = make_scalar_variable("x", "y", "p", "q");
  p.assumption(positive{});
  q.assumption(nonnegative{});
  for (product_holder const &b : {p, q, make_scalar_constant(2)}) {
    EXPECT_EQ(pow(b, y) * pow(b, y), pow(b, 2 * y));
    EXPECT_EQ(pow(b, 2 * y) * pow(b, y), pow(b, 3 * y));
  }

  auto const X = make_expression<tensor>("X", 3, 2);
  auto const t = trace(X);
  auto const positive_power = pow(exp(t), t);
  EXPECT_EQ(positive_power * positive_power, pow(exp(t), 2 * t));
  auto const unknown_power = pow(t, t);
  EXPECT_EQ(unknown_power * unknown_power, pow(unknown_power, 2))
      << to_string(unknown_power * unknown_power);
}

// Substituting into the kept form gives what the substituted factors give.
TEST(ProductNormalForm, KeptPowersAgreeUnderSubstitution) {
  auto [x, y, p] = make_scalar_variable("x", "y", "p");
  p.assumption(positive{});
  auto const kept = pow(x, y) * pow(x, y);
  auto const half = exact(1, 2);
  EXPECT_EQ(substitute(kept, y, half), sqrt(x) * sqrt(x));
  EXPECT_EQ(substitute(kept, x, p), pow(p, y) * pow(p, y))
      << to_string(substitute(kept, x, p));
}

// A symbolic exponent keeps its number part: the products below are defined
// at these points and stay so (the root form or 0^y*0^(1/2) gave NaN).
TEST(ProductNormalForm, SymbolicExponentsKeepTheirNumberPart) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const half = exact(1, 2);
  struct case_t {
    std::vector<product_holder> factors;
    double x, y;
  };
  std::vector<case_t> const cases{
      {{pow(x, y - half), pow(x, y - half)}, -2.0, 0.5},
      {{pow(x, make_scalar_constant(1.5)), pow(x, y + half)}, 0.0, -0.5},
      {{pow(x, y + half), pow(x, half - y)}, -2.0, 0.5}};
  for (std::size_t i = 0; i < cases.size(); ++i) {
    auto const &c = cases[i];
    auto product = c.factors.front();
    for (std::size_t j = 1; j < c.factors.size(); ++j)
      product = product * c.factors[j];
    scalar_evaluator<double> ev;
    ev.set(x, c.x);
    ev.set(y, c.y);
    double reference = 1;
    for (auto const &f : c.factors)
      reference *= ev.apply(f);
    ASSERT_FALSE(std::isnan(reference)) << i;
    EXPECT_NEAR(ev.apply(product), reference, 1e-12)
        << i << ": " << to_string(product);
  }
  EXPECT_EQ(pow(x, y - half) * pow(x, y - half), pow(pow(x, y - half), 2));
}

} // namespace numsim::tenscas

#endif // PRODUCTNORMALFORMTEST_H
