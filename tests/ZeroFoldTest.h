#ifndef ZEROFOLDTEST_H
#define ZEROFOLDTEST_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/visitors/scalar_evaluator.h"
#include "numsim_tenscas/tensor/visitors/tensor_evaluator.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "sweep/zero_product.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// The named exception of docs/definedness.md: a fold whose value does not
// depend on an operand drops it, defined or not. Numbers join first.

namespace numsim::tenscas {

namespace zero_fold_test {

using scalar_holder = expression_holder<scalar_expression>;
using t2s_holder = expression_holder<tensor_to_scalar_expression>;
using tensor_holder = expression_holder<tensor_expression>;
using st = domain_traits<scalar_expression>;
using t2st = domain_traits<tensor_to_scalar_expression>;
using tt = domain_traits<tensor_expression>;

inline scalar_holder number(scalar_number const &v) {
  return st::make_constant(v);
}
inline scalar_holder inf() {
  return number(std::numeric_limits<double>::infinity());
}
inline scalar_holder nan() {
  return number(std::numeric_limits<double>::quiet_NaN());
}

// A braced list of operands of mixed spelling as one holder type.
template <typename Holder>
std::vector<Holder> list_of(std::initializer_list<Holder> items) {
  return items;
}

// Whether e is the number v of the same kind.
template <typename Traits>
bool is_number(typename Traits::expr_holder_t const &e,
               scalar_number const &v) {
  auto const n = Traits::try_numeric(e);
  return n && *n == v && is_exact(*n) == is_exact(v);
}

template <typename Traits>
bool is_nan_number(typename Traits::expr_holder_t const &e) {
  auto const n = Traits::try_numeric(e);
  return n && detail::is_nan(*n);
}

// The invariant the sweep checks on every seed, read off the print.
template <typename Holder> bool holds_zero_product(Holder const &e) {
  return sweep::shows_zero_product(to_string(e));
}

// Every product of seq in every bracketing.
template <typename Holder>
std::vector<Holder> bracketings(std::vector<Holder> const &seq) {
  if (seq.size() == 1)
    return seq;
  std::vector<Holder> built;
  for (std::size_t cut = 1; cut < seq.size(); ++cut) {
    std::vector<Holder> const left(seq.begin(),
                                   seq.begin() + static_cast<long>(cut));
    std::vector<Holder> const right(seq.begin() + static_cast<long>(cut),
                                    seq.end());
    for (auto const &l : bracketings(left))
      for (auto const &r : bracketings(right))
        built.push_back(l * r);
  }
  return built;
}

// Every product of the operands in every order and bracketing.
template <typename Holder>
std::vector<Holder> groupings(std::vector<Holder> const &operands) {
  std::vector<Holder> out;
  std::vector<std::size_t> order(operands.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  do {
    std::vector<Holder> seq;
    for (auto const i : order)
      seq.push_back(operands[i]);
    for (auto &e : bracketings(seq))
      out.push_back(std::move(e));
  } while (std::ranges::next_permutation(order).found);
  return out;
}

} // namespace zero_fold_test

// Scalar and tensor-to-scalar: each fold gives the number, and the value at a
// point where the dropped operand has none is that number, not NaN.
TEST(ZeroFold, TheNamedException) {
  using namespace zero_fold_test;
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto const zero = number(0), dzero = number(0.0), one = number(1);
  auto const half = number(rational_t{1, 2});
  auto const e = log(x);
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  auto g = make_expression<scalar>("g");
  g.assumption(nonzero{});
  auto const third = number(rational_t{1, 3});
  auto const minus_two = number(-2);
  auto const atan_one = atan(one);
  struct row {
    scalar_holder built;
    scalar_number expected;
  };
  std::vector<row> const rows{
      {zero * e, 0},
      {e * zero, 0},
      {zero * x * e * y, 0},
      {(zero * y) * e, 0},
      {-(zero * e), 0},
      {number(2) * (zero * e), 0},
      {dzero * e, 0.0},
      {e * dzero, 0.0},
      {zero / e, 0},
      {zero / x, 0},
      {zero * pow(x, -2), 0},
      {zero * tan(x), 0},
      {zero * sqrt(number(-2)), 0},
      {zero * pow(number(-2), half), 0},
      {zero * asin(number(2)), 0},
      {zero * asin(inf()), 0},
      {zero * log(zero), 0},
      {zero * atanh(one), 0},
      {zero * pow(number(3), number(100000)), 0},
      {zero / zero, 0},
      {zero * pow(zero, -1), 0},
      {zero / dzero, 0},
      {zero * (x + inf()), 0},
      {zero * sin(inf() * x), 0},
      {zero * (x + y * log(z)), 0},
      {e - e, 0},
      {number(2) * e - e - e, 0},
      {1 / x - 1 / x, 0},
      {x * e - e * x, 0},
      {asin(inf()) - asin(inf()), 0},
      {pow(sin(e), 2) + pow(cos(e), 2), 1},
      {exp(e) * exp(-e), 1},
      {exp(e) / exp(e), 1},
      {cosh(e) / cosh(e), 1},
      {pow(e, zero), 1},
      {pow(e, dzero), 1.0},
      {pow(1 / x, zero), 1},
      {pow(one, e), 1},
      {pow(x, e - e), 1},
      {pow(zero * e, 2), 0},
      {sign(zero * e), 0},
      {abs(zero * e), 0},
      {sin(zero * e), 0},
      {cos(zero * e), 1},
      {exp(zero * e), 1},
      {one + zero * e, 1},
      {one + dzero * e, 1},
      {diff(zero * e, x), 0},
      {diff(pow(e, zero), x), 0},
      {diff(log(y), x), 0},
      {substitute(y * e, y, zero), 0},
      {substitute(pow(e, y), y, zero), 1},
      {(-e) * zero, 0},
      {zero * pow(e, 2), 0},
      {zero * pow(x, number(rational_t{4, 3})), 0},
      {(zero * x) * pow(x, third), 0},
      {zero * (x * pow(x, third)), 0},
      {zero * sqrt(x) * sqrt(x), 0},
      {zero * pow(x, 3) / x, 0},
      {(zero * x) * pow(x, -2), 0},
      {(zero * pow(x, -2)) * x, 0},
      {dzero * sqrt(minus_two), 0.0},
      {zero * (sqrt(minus_two) * x), 0},
      {zero * (x + e), 0},
      {zero * log(p), 0},
      {zero / g, 0},
      {zero / p, 0},
      {zero * exp(x) * sin(y), 0},
      {zero / number(2), 0},
      {zero * exp(e), 0},
      {log(p) - log(p), 0},
      {x * y - y * x, 0},
      {zero * (log(z) + inf()), 0},
      {zero * (x + inf() * log(z)), 0},
      {zero * x * (log(z) + inf()), 0},
      {pow(sin(x), 2) + pow(cos(x), 2), 1},
      {pow(sqrt(minus_two), zero), 1},
      // constants, with and without a value
      {zero * log(number(2)), 0},
      {zero * tan(number(3)), 0},
      {dzero / cos(one), 0.0},
      {zero * asin(half), 0},
      {zero * atanh(half) * log(number(3)), 0},
      {zero * log(number(-1)), 0},
      {zero * acosh(half), 0},
      {zero * tan(acos(zero)), 0},
      {zero * tan(number(2) * atan_one), 0},
      {zero / cos(number(2) * atan_one), 0},
      {zero / sin(number(4) * atan_one), 0},
      {zero / (log(number(6)) - log(number(2)) - log(number(3))), 0},
      {zero / (log(number(4)) - number(2) * log(number(2))), 0},
      // a coefficient that underflows takes its factors
      {(number(1e-200) * x * e) * (number(1e-200) * y), 0.0},
      {(number(1e-200) * x) * (number(1e-200) * y), 0.0},
  };
  // log(x) has no value at x = -1, and 1/x none at 0
  for (double const at : {-1.0, 0.0}) {
    scalar_evaluator<double> ev;
    ev.set(x, at);
    ev.set(y, 3.0);
    ev.set(z, -2.0);
    for (auto const &[built, expected] : rows) {
      EXPECT_TRUE(is_number<st>(built, expected)) << to_string(built);
      EXPECT_EQ(ev.apply(built), *detail::as_double(expected))
          << to_string(built);
    }
  }
  EXPECT_EQ(x + zero * e, x);
  EXPECT_EQ(y * (one + zero * e), y);
  EXPECT_EQ(substitute(x * log(y), x, zero) + y, y);
  EXPECT_EQ(if_then_else(gt(x, y), e, e), e);
  EXPECT_EQ(if_then_else(gt(e, y), x, x), x);
  EXPECT_EQ(to_string(pow(zero * e, -1)), to_string(pow(zero, -1)));
  EXPECT_EQ(pow(zero * e, y), pow(zero, y));

  // the same code builds the tensor-to-scalar product
  auto const A = make_expression<tensor>("A", 3, 2);
  tensor_holder const Z = make_expression<tensor_zero>(3, 2);
  t2s_holder const t = trace(A);
  auto const lt = log(t);
  for (auto const &built : list_of<t2s_holder>(
           {t2st::zero() * lt, lt * t2st::zero(), zero * lt, lt - lt,
            t2st::zero() / t, zero * trace(inv(A)), log(x) * (t - t),
            t * (zero * log(x)), trace(zero * inv(A)), norm(Z * inv(A)),
            det(zero * inv(A)), dot(log(x) * Z)}))
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(built)) << to_string(built);
  EXPECT_TRUE(is_number<t2st>(t2s_holder{dzero * lt}, 0.0));
  auto const w = [](scalar_holder const &v) { return t2st::from_scalar(v); };
  auto const c2 = w(log(number(2)));
  auto const tiny = number(1e-200);
  for (auto const &built :
       list_of<t2s_holder>({t2st::zero() * (log(t) * det(A)), t2st::zero() * t,
                            c2 * t2st::zero(), t * c2 - c2 * t, zero * sqrt(t),
                            zero * (w(sqrt(number(-2))) * t), zero * (x * t)}))
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(built)) << to_string(built);
  for (auto const &built : list_of<t2s_holder>(
           {dzero * pow(t, 3), pow(number(1e-160) * t, 3),
            (tiny * x * t) * (tiny * y), (tiny * x * lt) * (tiny * y),
            w(tiny * x) * w(tiny * y)}))
    EXPECT_TRUE(is_number<t2st>(built, 0.0)) << to_string(built);
  for (auto const &built :
       list_of<t2s_holder>({pow(lt, 0), pow(t2st::one(), lt)}))
    EXPECT_TRUE(is_same<tensor_to_scalar_one>(built)) << to_string(built);
  EXPECT_TRUE(is_same<tensor_zero>(diff(t2s_holder{zero * lt}, A)));
}

// The trace of a deviatoric or skew part is 0 for every operand.
TEST(ZeroFold, TracesOfProjectionsDropTheirOperand) {
  auto [X] = make_tensor_variable(std::tuple{"X", 3, 2});
  auto [C] = make_tensor_variable(std::tuple{"C", 3, 4});
  auto const I = make_expression<identity_tensor>(3, 2);
  auto const e = inv(X);
  auto const projected =
      inner_product(P_devi(3), sequence{3, 4},
                    inner_product(C, {3, 4}, e, {1, 2}), sequence{1, 2});
  for (auto const &built :
       {trace(dev(e)), trace(skew(e)), dot_product(I, {1, 2}, dev(e), {1, 2}),
        dot_product(I, {1, 2}, skew(e), {1, 2}), trace(projected)}) {
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(built)) << to_string(built);
  }
}

// The guarded folds that read a fact of their operand no longer ask whether
// it is defined; the pole rules keep their facts.
TEST(ZeroFold, FactFoldsDropTheirOperand) {
  using namespace zero_fold_test;
  auto [x, y, p] = make_scalar_variable("x", "y", "p");
  p.assumption(positive{});
  auto const zero = number(0);
  auto const e = log(x);
  EXPECT_TRUE(is_number<st>(sign(exp(e)), 1));
  EXPECT_TRUE(is_number<st>(sign(-exp(e)), -1));
  EXPECT_TRUE(is_number<st>(sign(p * exp(e)), 1));
  EXPECT_TRUE(is_number<st>(gt(e, e), 0));
  EXPECT_TRUE(is_number<st>(ge(sqrt(x), zero), 1));
  EXPECT_TRUE(is_number<st>(gt(exp(e), zero), 1));
  // a function of a number outside its domain is an operand like any other
  EXPECT_TRUE(is_number<st>(sign(atanh(number(2.0))), 1));
  EXPECT_TRUE(is_number<st>(sign(exp(sqrt(number(-2)))), 1));
  EXPECT_TRUE(is_number<st>(gt(log(number(-1)), log(number(-1))), 0));
  EXPECT_TRUE(is_number<st>(cosh(asin(number(2))) / cosh(asin(number(2))), 1));
  // numbers are no operands: a sign or a comparison over an inf or NaN
  // number stays
  EXPECT_EQ(to_string(sign(exp(inf() * x))), "sign(exp(inf*x))");
  EXPECT_EQ(to_string(ge(inf() * x, inf() * x)), "(inf*x >= inf*x)");
  // a sign that the facts do not give stays
  EXPECT_EQ(to_string(sign(sqrt(x))), "sign(sqrt(x))");
  EXPECT_EQ(to_string(sign(e)), "sign(log(x))");
  // a pole is not a zero: the strict line for powers of one base holds
  EXPECT_EQ(to_string(x / x), "x/x");
  EXPECT_EQ(to_string(e / e), "log(x)/log(x)");
  EXPECT_EQ(to_string(pow(x, y) * pow(x, -y)), "pow(x,y)*pow(x,-y)");
  EXPECT_EQ(to_string(sqrt(x) / sqrt(x)), "sqrt(x)/sqrt(x)");
  // the inverse pairs keep their facts
  EXPECT_EQ(to_string(exp(e)), "exp(log(x))");
  EXPECT_EQ(to_string(sin(asin(x))), "sin(asin(x))");
}

// Zero times inf or NaN is NaN in every grouping, and a zero power of a
// number that is not finite is 1: the fold comes after the numbers join.
TEST(ZeroFold, NumbersAreUnchanged) {
  using namespace zero_fold_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const zero = number(0), dzero = number(0.0), one = number(1);
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto S = make_expression<tensor>("S", 3, 2);
  S.assumption(Symmetric{});
  tensor_holder const Z = make_expression<tensor_zero>(3, 2);
  t2s_holder const t = trace(A);

  for (auto const &built :
       list_of<scalar_holder>({zero * inf(),
                               inf() * zero,
                               dzero * inf(),
                               zero * nan(),
                               nan() * zero,
                               zero * (inf() * x),
                               (zero * x) * inf(),
                               (inf() * x) * zero,
                               x * (zero * inf()),
                               zero * (x * (inf() * y)),
                               (zero * x) * (inf() * y),
                               (x - x) * inf(),
                               inf() * (x - x),
                               (y - y) * (inf() * x),
                               x * (y - y) * inf(),
                               inf() * x - inf() * x,
                               zero * sin(inf()),
                               zero / nan(),
                               nan() * x,
                               zero * (nan() * log(x)),
                               zero * (number(1e300) * number(1e300)),
                               number(0.0) * pow(number(1e300), number(1.5))}))
    EXPECT_TRUE(is_nan_number<st>(built)) << to_string(built);
  for (auto const &built : list_of<t2s_holder>(
           {zero * (inf() * log(t)), (zero * t) * inf(), inf() * (t - t),
            (t - t) * inf(), t * (zero * inf()), det(inf() * skew(A)),
            inf() * det(skew(A)), zero * (inf() * t),
            (t2st::from_scalar(inf() * x) * t2st::from_scalar(y)) * zero}))
    EXPECT_TRUE(is_nan_number<t2st>(built)) << to_string(built);
  for (auto const &built :
       list_of<tensor_holder>({inf() * Z,           nan() * Z,
                               Z * inf(),           zero * (inf() * A),
                               (zero * A) * inf(),  (inf() * A) * zero,
                               Z * (inf() * A),     (inf() * A) * Z,
                               inf() * (Z * A),     Z * (inf() * t),
                               (inf() * t) * Z,     (zero * A) * (inf() * t),
                               inf() * (A - A),     inf() * A - inf() * A,
                               skew(inf() * S),     inf() * skew(S),
                               vol(inf() * dev(A)), inf() * vol(dev(A)),
                               x * (nan() * Z),     (nan() * Z) * B,
                               B * (nan() * Z)})) {
    EXPECT_TRUE(tt::is_nan_form(built)) << to_string(built);
    EXPECT_EQ(to_string(built), "nan*zero_tensor(3,2)");
  }
  for (auto const &built :
       list_of<tensor_holder>({otimes(Z, inf() * A), otimes(inf() * A, Z),
                               otimesu(Z, inf() * A), otimesl(inf() * A, Z)}))
    EXPECT_EQ(to_string(built), "nan*zero_tensor(3,4)");
  // an inf inside an operand is not a number of the product
  EXPECT_TRUE(is_same<tensor_zero>(Z * (A + inf() * B)));
  EXPECT_TRUE(is_same<tensor_zero>(zero * (A + inf() * B)));
  EXPECT_TRUE(is_number<st>(zero / inf(), 0.0) ||
              is_number<st>(zero / inf(), 0));

  EXPECT_TRUE(is_number<st>(pow(inf(), zero), 1));
  EXPECT_TRUE(is_number<st>(pow(nan(), zero), 1));
  EXPECT_TRUE(is_number<st>(pow(inf(), dzero), 1.0));
  EXPECT_TRUE(is_number<st>(pow(one, inf()), 1.0));
  EXPECT_TRUE(is_nan_number<st>(pow(one, nan())));

  // abs, sign and the comparisons of inf or NaN are the values of C, so a
  // zero beside them gives NaN in every grouping
  EXPECT_TRUE(
      is_number<st>(abs(inf()), std::numeric_limits<double>::infinity()));
  EXPECT_TRUE(
      is_number<st>(abs(-inf()), std::numeric_limits<double>::infinity()));
  EXPECT_TRUE(is_number<st>(sign(inf()), 1));
  EXPECT_TRUE(is_number<st>(sign(-inf()), -1));
  EXPECT_TRUE(is_number<st>(heaviside(inf()), 1));
  EXPECT_TRUE(is_number<st>(heaviside(-inf()), 0));
  EXPECT_TRUE(is_number<st>(gt(inf(), inf()), 0));
  EXPECT_TRUE(is_number<st>(ge(inf(), inf()), 1));
  EXPECT_TRUE(is_number<st>(lt(-inf(), number(2)), 1));
  for (auto const &built : list_of<scalar_holder>(
           {zero * abs(inf()), abs(inf()) * zero, zero * sign(-inf()) * inf(),
            zero * abs(-inf()), zero * (abs(inf()) * x),
            (zero * x) * abs(inf())}))
    EXPECT_TRUE(is_nan_number<st>(built)) << to_string(built);
  std::vector<scalar_holder> of_nan;
  of_nan.push_back(abs(nan()));
  of_nan.push_back(sign(nan()));
  of_nan.push_back(heaviside(nan()));
  of_nan.push_back(lt(number(2), nan()));
  of_nan.push_back(gt(nan(), number(2)));
  of_nan.push_back(eq(nan(), nan()));
  of_nan.push_back(ne(nan(), nan()));
  of_nan.push_back(le(nan(), nan()));
  of_nan.push_back(ge(x, nan()));
  of_nan.push_back(lt(nan(), log(x)));
  // a NaN condition picks no branch, equal ones neither
  of_nan.push_back(if_then_else(gt(nan(), number(0)), x, x));
  of_nan.push_back(if_then_else(nan(), x, x));
  for (auto const &built : of_nan)
    EXPECT_TRUE(is_nan_number<st>(built)) << to_string(built);
  t2s_holder const tr_A = trace(A);
  t2s_holder const w_nan =
      make_expression<tensor_to_scalar_scalar_wrapper>(nan());
  t2s_holder const w_gt_nan =
      make_expression<tensor_to_scalar_scalar_wrapper>(gt(nan(), number(0)));
  for (auto const &cond : {w_nan, w_gt_nan}) {
    t2s_holder const of_t2s = if_then_else(cond, tr_A, tr_A);
    EXPECT_TRUE(is_nan_number<t2st>(of_t2s)) << to_string(of_t2s);
    tensor_holder const of_tensor = if_then_else(cond, A, A);
    EXPECT_EQ(of_tensor, nan() * Z) << to_string(of_tensor);
  }
  for (auto const &cond : {gt(nan(), number(0)), nan()}) {
    tensor_holder const of_tensor = if_then_else(cond, A, A);
    EXPECT_EQ(of_tensor, nan() * Z) << to_string(of_tensor);
  }
  tensor_holder const nan_Z = nan() * Z;
  std::vector<t2s_holder> nan_t2s;
  nan_t2s.push_back(norm(nan() * A));
  nan_t2s.push_back(norm(inf() * Z));
  nan_t2s.push_back(norm(nan_Z));
  nan_t2s.push_back(zero * norm(inf() * A));
  nan_t2s.push_back(norm(inf() * A) * zero);
  nan_t2s.push_back((zero * norm(A)) * inf());
  nan_t2s.push_back(inf() * (zero * norm(A)));
  nan_t2s.push_back(zero * (inf() * norm(A)));
  nan_t2s.push_back(norm(inf() * A) * (zero * t));
  nan_t2s.push_back(dot(nan_Z));
  nan_t2s.push_back(dot(inf() * Z));
  nan_t2s.push_back(dot_product(nan_Z, sequence{1, 2}, B, sequence{1, 2}));
  nan_t2s.push_back(dot_product(B, sequence{1, 2}, nan_Z, sequence{1, 2}));
  nan_t2s.push_back(dot_product(Z, sequence{1, 2}, nan_Z, sequence{1, 2}));
  nan_t2s.push_back(trace(nan_Z));
  nan_t2s.push_back(det(nan_Z));
  for (auto const &built : nan_t2s)
    EXPECT_TRUE(is_nan_number<t2st>(built)) << to_string(built);

  // NaN substituted gives what is built with it: abs(x)*norm(A) becomes
  // abs(nan)*norm(A), which is NaN as norm(nan*A) is
  t2s_holder const norm_xA = substitute(norm(x * A), x, nan());
  EXPECT_EQ(norm_xA, norm(nan() * A)) << to_string(norm_xA);
  EXPECT_TRUE(is_nan_number<t2st>(norm_xA)) << to_string(norm_xA);
  EXPECT_TRUE(is_nan_number<t2st>(zero * norm_xA));
  EXPECT_TRUE(is_nan_number<t2st>(norm_xA * zero));
  scalar_holder const abs_xy = substitute(abs(x * y), y, nan());
  EXPECT_EQ(abs_xy, abs(x * nan())) << to_string(abs_xy);
  EXPECT_TRUE(is_nan_number<st>(abs_xy)) << to_string(abs_xy);
  EXPECT_TRUE(is_nan_number<st>(zero * abs_xy));
  EXPECT_TRUE(is_nan_number<st>(abs_xy * zero));
  std::vector<std::pair<scalar_holder, scalar_holder>> substituted;
  substituted.emplace_back(substitute(sign(x * y), y, nan()), sign(x * nan()));
  substituted.emplace_back(substitute(heaviside(x * y), y, nan()),
                           heaviside(x * nan()));
  substituted.emplace_back(substitute(gt(x, y), y, nan()), gt(x, nan()));
  for (auto const &[e, with_nan] : substituted) {
    EXPECT_EQ(e, with_nan) << to_string(e);
    EXPECT_TRUE(is_nan_number<st>(e)) << to_string(e);
  }
}

// A power of numbers that is not real, or whose exponent or base leaves the
// range of a double, goes with the zero like any other operand.
TEST(ZeroFold, PowersOfNumbersGoWithTheZero) {
  using namespace zero_fold_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto n = make_expression<scalar>("n");
  n.assumption(negative{});
  auto const A = make_expression<tensor>("A", 3, 2);
  t2s_holder const t = trace(A);
  auto const zero = number(0), dzero = number(0.0), one = number(1);
  auto const c = [](auto v) { return number(v); };
  auto const half = number(rational_t{1, 2});
  auto const tiny = pow(c(3), c(-100000));
  auto const other = pow(c(2), c(-100000));
  auto const huge = pow(c(2), c(60));
  auto const r2 = sqrt(c(2));
  auto const r3 = sqrt(c(3));
  auto const p53 = pow(c(2), c(53));
  for (auto const &p :
       list_of<scalar_holder>({pow(c(-2) * pow(c(3), half), half),
                               pow(c(-2), half),
                               pow(-tiny, half),
                               pow(tiny, half),
                               pow(-tiny - other, half),
                               pow(tiny - other, half),
                               sqrt(c(-1e-200) * tiny),
                               pow(c(-2), (huge + one) / c(2)),
                               pow(c(-2), tiny),
                               pow(c(-2), r2 * tiny),
                               pow(c(-2), r2 * huge),
                               pow(c(-2), one + tiny),
                               pow(c(-2), c(2) - tiny),
                               pow(c(-2), -one - tiny),
                               pow(c(-2), c(3) * (one + tiny)),
                               pow(c(-2), one + tiny * tiny),
                               pow(c(-2), p53 - one + tiny),
                               pow(-r3, one + tiny),
                               pow(one - r3, one + tiny),
                               pow(c(-2), one + r2 * tiny),
                               pow(c(-2), one + r2 * pow(c(2), c(-2000))),
                               pow(c(-2), one + r2 / huge),
                               pow(c(-2), one + c(1e-200) * tiny),
                               sqrt(c(1e-200) * tiny + c(1e-200) * other),
                               sqrt(pow(-r3 / c(2), huge + one)),
                               sqrt(pow(one - r3, huge))})) {
    EXPECT_TRUE(is_number<st>(zero * p, 0)) << to_string(p);
    EXPECT_TRUE(is_number<st>(p - p, 0)) << to_string(p);
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(zero * (t * p))) << to_string(p);
    EXPECT_TRUE(is_same<tensor_to_scalar_zero>(t * p - t * p)) << to_string(p);
    EXPECT_TRUE(is_same<tensor_zero>(zero * (p * A))) << to_string(p);
    EXPECT_TRUE(is_same<tensor_zero>(p * A - p * A)) << to_string(p);
  }
  EXPECT_TRUE(is_number<st>(dzero * pow(c(2.0), c(0.5)), 0.0));
  // nor does the zero keep a symbolic power
  auto const k = atanh(c(3));
  for (auto const &z : list_of<scalar_holder>({zero, dzero})) {
    for (auto const &built :
         list_of<scalar_holder>({(z * n) * pow(n, y), z * pow(n, one + y),
                                 z * pow(x, one + y), (pow(x, k) * z) * x}))
      EXPECT_TRUE(st::try_numeric(built) &&
                  *st::try_numeric(built) == scalar_number{0})
          << to_string(built);
  }
}

// Tensor: a zero takes every factor and operand with it and has the shape of
// the result; the value at a singular A is the zero.
TEST(ZeroFold, TensorsFoldToTheZeroOfTheResultShape) {
  using namespace zero_fold_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const zero = number(0), dzero = number(0.0);
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto S = make_expression<tensor>("S", 3, 2);
  S.assumption(Symmetric{});
  tensor_holder const Z = make_expression<tensor_zero>(3, 2);
  tensor_holder const Z4 = make_expression<tensor_zero>(3, 4);
  t2s_holder const t = trace(A);
  auto const iA = inv(A), iB = inv(B);
  auto const iC = inv(make_expression<tensor>("C", 3, 4));
  auto const lx = log(x);
  auto const g = log(t);
  auto const p3 = pow(trace(B), number(rational_t{1, 3}));
  auto const root_diff = sqrt(A) - B;
  struct row {
    tensor_holder built;
    std::size_t rank;
  };
  std::vector<row> const rows{
      {zero * iA, 2},
      {dzero * iA, 2},
      {iA * zero, 2},
      {Z * iA, 2},
      {iA * Z, 2},
      {(B - B) * iA, 2},
      {B * (zero * iA), 2},
      {zero * (B * iA), 2},
      {(zero * iA) * B, 2},
      {x * (Z * iA), 2},
      {-(Z * iA), 2},
      {iA - iA, 2},
      {x * iA - x * iA, 2},
      {log(x) * Z, 2},
      {log(x) * (A - A), 2},
      {Z * log(t), 2},
      {iA * t2st::zero(), 2},
      {(log(x) * Z) * iA, 2},
      {(zero * log(x)) * A, 2},
      {Z / x, 2},
      {Z / log(x), 2},
      {Z / t, 2},
      {Z / zero, 2},
      {Z / (x - x), 2},
      {sin(number(1.0) / number(0.0)) * Z, 2},
      {zero * (B + iA), 2},
      {trans(zero * iA), 2},
      {sym(zero * iA), 2},
      {skew(zero * iA), 2},
      {dev(zero * iA), 2},
      {vol(zero * iA), 2},
      {pow(zero * iA, 2), 2},
      {skew(S), 2},
      {skew(log(S)), 2},
      {skew(sqrt(S)), 2},
      {skew(inv(S)), 2},
      {skew(sym(iA)), 2},
      {vol(dev(log(S))), 2},
      {dev(vol(sqrt(S))), 2},
      {Z4 * iA, 4},
      {iA * Z4, 4},
      {otimes(Z, iA), 4},
      {otimes(iA, Z), 4},
      {otimes(zero * inv(B), iA), 4},
      {otimesu(Z, iA), 4},
      {otimesl(iA, Z), 4},
      {otimes(x * Z, -iA), 4},
      {otimes(Z, B * iA), 4},
      {permute_indices(otimes(Z, iA), sequence{2, 1, 3, 4}), 4},
      {inner_product(iA, sequence{2}, Z, sequence{1}), 2},
      {inner_product(Z4, sequence{3, 4}, iA, sequence{1, 2}), 2},
      {inner_product(otimes(iA, iA), sequence{4}, Z, sequence{1}), 4},
      {diff(zero * iA, A), 4},
      {diff(log(x) * Z, x), 2},
      {diff(inv(B), A), 4},
      {substitute(x * iA, x, zero), 2},
      {substitute(otimes(A, inv(B)), A, Z), 4},
      {substitute(trace(A) * inv(B), A, Z), 2},
      {(Z * iA) * trace(B), 2},
      {number(2) * (Z * iA), 2},
      {(zero * lx) * A, 2},
      {(zero * lx) * iA, 2},
      {iA * (lx * Z), 2},
      {lx * (zero * iA), 2},
      {Z * (lx * iA), 2},
      {(B * (lx * Z)) * iA, 2},
      {(zero * iA) * g, 2},
      {(Z * g) * iA, 2},
      {iA * (Z * g), 2},
      {Z * (iA * g), 2},
      {(lx * Z) * p3, 2},
      {(Z * p3) * lx, 2},
      {(zero * lx) * (iA * p3), 2},
      {zero * ((iA * B) * iB), 2},
      {zero * (iA * B), 2},
      {Z * (iA * iB), 2},
      {(Z * B) * iA, 2},
      {zero * root_diff, 2},
      {(zero * root_diff) * iA, 2},
      {(dzero * A) * sqrt(A), 2},
      {(number(2.0) * Z) * (lx * iA), 2},
      {Z * B, 2},
      {B * Z, 2},
      {Z * (x * B), 2},
      {(zero * B) * A, 2},
      {zero * A, 2},
      {x * Z, 2},
      {Z * t, 2},
      {A * t2st::zero(), 2},
      {Z / number(2), 2},
      {inner_product(Z, sequence{2}, iA, sequence{1}), 2},
      {Z * (asin(inf()) * t), 2},
      {(asin(inf()) * t) * Z, 2},
      {Z * (pow(number(-2), number(rational_t{1, 2})) * t), 2},
      {(pow(number(-2), number(rational_t{1, 2})) * t) * Z, 2},
      {zero * (B * g), 2},
      {(zero * B) * g, 2},
      {B * (zero * g), 2},
      {dzero * (-root_diff), 2},
      {zero * (number(2) * root_diff), 2},
      {(zero * number(2)) * root_diff, 2},
      {skew(exp(S)), 2},
      {skew(inv(log(S))), 2},
      {vol(dev(A)), 2},
      {inner_product(Z4, sequence{3, 4}, A, sequence{1, 2}), 2},
      {inner_product(x * Z4, sequence{3, 4}, iA, sequence{1, 2}), 2},
      {inner_product(Z4, sequence{3, 4}, x * iA, sequence{1, 2}), 2},
      {otimes(Z, x * iA), 4},
      {x * otimes(Z, iA), 4},
      {otimes(Z, -iA), 4},
      {otimes(-Z, iA), 4},
      {otimes(number(2) * Z, iA), 4},
      {otimes(Z, number(2) * iA), 4},
      {zero * otimes(Z, iA), 4},
      {otimes(Z, iA) - otimes(Z, iA), 4},
      {otimes(Z, iA) + otimes(Z, iA), 4},
      {otimesu(x * Z, iA), 4},
      {otimesl(Z, -iA), 4},
      {(x * Z4) * iA, 4},
      {Z4 * (x * iA), 4},
      {(-Z4) * iA, 4},
      {Z4 * (-iA), 4},
      {(Z4 * B) * iA, 4},
      {Z4 * (B * iA), 4},
      {(Z4 * iA) * B, 4},
      {Z4 * (iA * B), 4},
      {(Z4 * iA) * g, 4},
      {Z4 * (iA * g), 4},
      {lx * ((Z4 * iA) * g), 4},
      {otimes(Z, A), 4},
      {otimesu(A, Z), 4},
      {Z4 * A, 4},
      {otimes(lx * Z, iA), 4},
      {otimes(Z, lx * iA), 4},
      {otimes(lx * Z, A), 4},
      {otimes(lx * Z, -iA), 4},
      {-(lx * otimes(Z, iA)), 4},
      {otimes(Z, lx * (x * iA)), 4},
      {lx * (Z4 * iA), 4},
      {Z4 * (lx * iA), 4},
      {(iC * Z) * B, 4},
      {iC * (Z * B), 4},
      {(iC * B) * Z, 4},
      {zero * (iC * B), 4},
      {(iC * Z) * (x * B), 4},
      {(iC * Z) * iB, 4},
      {iC * (Z * iB), 4},
  };
  for (auto const &[built, rank] : rows) {
    ASSERT_TRUE(is_same<tensor_zero>(built)) << to_string(built);
    EXPECT_EQ(built.get().rank(), rank) << to_string(built);
    EXPECT_EQ(built.get().dim(), 3u) << to_string(built);
  }
  EXPECT_EQ(B + zero * iA, B);
  EXPECT_EQ((B + iA) - iA, B);
  EXPECT_EQ(if_then_else(gt(log(x), y), A, A), A);
  EXPECT_EQ(if_then_else(gt(x, y), iA, iA), iA);
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(det(skew(A))));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(det(skew(log(S)))));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(
      det(otimes(make_expression<tensor>("u", 3, 1),
                 make_expression<tensor>("v", 3, 1)))));
  // inv of a zero throws, as inv(A-A) does
  EXPECT_THROW([[maybe_unused]] auto const r = inv(zero * iA), std::exception);
  EXPECT_THROW([[maybe_unused]] auto const r = inv(iA - iA), std::exception);
  // not folded
  EXPECT_EQ(to_string(exp(Z)), "exp(zero_tensor(3,2))");

  // at A = 0 inv(A) has no value; the folded zero has one
  auto const data = std::make_shared<tensor_data<double, 3, 2>>();
  for (std::size_t i = 0; i < 9; ++i)
    data->raw_data()[i] = 0.0;
  tensor_evaluator<double> ev;
  ev.set(A, data);
  ev.set(B, data);
  for (auto const &built :
       list_of<tensor_holder>({zero * iA, Z * iA, iA - iA, (B - B) * iA,
                               B * (Z * iA), (Z * B) * iA, zero * (iA * B),
                               Z * (iA * iB), Z4 * iA, otimes(Z, iA)})) {
    auto const value = ev.apply(built);
    for (std::size_t i = 0; i < 9; ++i)
      EXPECT_EQ(value->raw_data()[i], 0.0) << to_string(built);
  }
}

// One zero among three to five operands, in every bracketing and order, gives
// one form, and no built expression holds a zero beside a factor.
TEST(ZeroFold, OneFormAcrossGroupings) {
  using namespace zero_fold_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const zero = number(0);

  std::vector<std::vector<scalar_holder>> const finite{
      {zero, x, log(x)},
      {zero, log(x), sqrt(number(-2)), 1 / x},
      {number(0.0), x, log(x), 1 / x},
      {zero, x, log(x), 1 / x, pow(x, y)},
      {x - x, log(y), tan(x)},
  };
  for (auto const &operands : finite) {
    for (auto const &e : groupings(operands)) {
      EXPECT_TRUE(st::try_numeric(e) && *st::try_numeric(e) == scalar_number{0})
          << to_string(e);
      EXPECT_FALSE(holds_zero_product(e)) << to_string(e);
    }
  }
  // the kind of the zero does not depend on the grouping
  for (auto const &e :
       groupings(std::vector<scalar_holder>{number(0.0), x, log(x)}))
    EXPECT_TRUE(is_number<st>(e, 0.0)) << to_string(e);
  // with inf among the numbers every grouping is NaN, and so with abs, sign
  // or heaviside of a NaN
  std::vector<std::vector<scalar_holder>> non_finite;
  non_finite.push_back({zero, inf(), x});
  non_finite.push_back({zero, x, log(x), inf()});
  non_finite.push_back({x - x, inf(), log(y)});
  non_finite.push_back({zero, sign(nan()), x});
  non_finite.push_back({zero, abs(nan()), x, log(x)});
  non_finite.push_back({zero, heaviside(nan()), log(y)});
  non_finite.push_back({x - x, sign(nan()), abs(nan())});
  for (auto const &operands : non_finite)
    for (auto const &e : groupings(operands))
      EXPECT_TRUE(is_nan_number<st>(e)) << to_string(e);

  // tensors: scalar factors, a tensor-to-scalar factor and one tensor
  auto const A = make_expression<tensor>("A", 3, 2);
  tensor_holder const Z = make_expression<tensor_zero>(3, 2);
  t2s_holder const t = trace(inv(A));
  auto const scaled = [](tensor_holder const &T,
                         std::vector<scalar_holder> const &factors,
                         t2s_holder const &g) {
    std::vector<tensor_holder> out;
    auto const s = factors.size();
    // each subset of the factors inside, the rest outside, in both orders
    for (unsigned mask = 0; mask < (1u << s); ++mask) {
      tensor_holder inner = T, other = T;
      for (std::size_t i = 0; i < s; ++i)
        if (mask & (1u << i))
          inner = factors[i] * inner;
      other = inner * g;
      inner = g * inner;
      for (std::size_t i = 0; i < s; ++i)
        if (!(mask & (1u << i))) {
          inner = factors[i] * inner;
          other = other * factors[i];
        }
      out.push_back(inner);
      out.push_back(other);
    }
    return out;
  };
  for (auto const &e : scaled(inv(A), {zero, log(x), x}, t))
    EXPECT_TRUE(is_same<tensor_zero>(e)) << to_string(e);
  for (auto const &e : scaled(Z, {log(x), 1 / x}, t))
    EXPECT_TRUE(is_same<tensor_zero>(e)) << to_string(e);
  for (auto const &e : scaled(inv(A), {zero, log(x), inf()}, t))
    EXPECT_TRUE(tt::is_nan_form(e)) << to_string(e);
  for (auto const &e : scaled(Z, {log(x), inf()}, t))
    EXPECT_TRUE(tt::is_nan_form(e)) << to_string(e);
  // tensor products with a zero operand
  auto const B = make_expression<tensor>("B", 3, 2);
  for (auto const &e : groupings(std::vector<tensor_holder>{Z, inv(A), B}))
    EXPECT_TRUE(is_same<tensor_zero>(e)) << to_string(e);
  for (auto const &e :
       groupings(std::vector<tensor_holder>{Z, inv(A), log(x) * B, inv(B)}))
    EXPECT_TRUE(is_same<tensor_zero>(e)) << to_string(e);
  for (auto const &e :
       groupings(std::vector<tensor_holder>{Z, inv(A), inf() * B}))
    EXPECT_TRUE(tt::is_nan_form(e)) << to_string(e);
}

// Sums and solves read no zero term.
TEST(ZeroFold, SumsAndSolvesHoldNoZero) {
  using namespace zero_fold_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const zero = number(0);
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const X = make_expression<tensor>("X", 3, 2);
  tensor_holder const Z = make_expression<tensor_zero>(3, 2);
  auto const e = log(x);
  for (auto const &sum :
       list_of<scalar_holder>({(e + y) - e, y + zero * e, (y + 1 / x) - 1 / x,
                               y + (x * e - e * x), y + number(0.0) * e}))
    EXPECT_EQ(sum, y) << to_string(sum);
  for (auto const &sum : list_of<tensor_holder>(
           {(B + inv(A)) - inv(A), B + zero * inv(A), B + Z * inv(A),
            B + log(x) * Z, B + (x * inv(A) - x * inv(A))}))
    EXPECT_EQ(sum, B) << to_string(sum);
  EXPECT_FALSE(holds_zero_product(x * (y + zero * e) + pow(e, 2)));
  EXPECT_FALSE(holds_zero_product(
      B * (A + zero * inv(A)) +
      inner_product(otimes(Z, A), sequence{3, 4}, B, sequence{1, 2})));

  // the probe X = 0 and the equation hold no zero term to read
  auto const scalar_roots = solve(y + zero * e, y).roots();
  ASSERT_EQ(scalar_roots.size(), 1u);
  EXPECT_TRUE(is_same<scalar_zero>(scalar_roots.front().root));
  auto const other_roots = solve(y + zero * log(x + y), y).roots();
  ASSERT_EQ(other_roots.size(), 1u);
  EXPECT_TRUE(is_same<scalar_zero>(other_roots.front().root));
  tensor_holder const Z4 = make_expression<tensor_zero>(3, 4);
  auto const at = [&Z4](tensor_holder const &T) {
    return inner_product(Z4, sequence{3, 4}, T, sequence{1, 2});
  };
  auto const root = [&X](tensor_holder const &equation) {
    auto roots = solve(equation, X).roots();
    EXPECT_EQ(roots.size(), 1u) << to_string(equation);
    return roots.empty() ? tensor_holder{} : roots.front().root;
  };
  for (auto const &equation : list_of<tensor_holder>(
           {e * X, X + e * Z, X + zero * inv(A), X + Z * inv(A),
            X + (e * Z) * inv(A), X + inv(A) - inv(A), X + zero * inv(A + X),
            X + Z * inv(X), X + log(trace(X)) * Z, X + at(inv(X)),
            X + at(X * inv(A)), X + at(inv(A))}))
    EXPECT_TRUE(is_same<tensor_zero>(root(equation))) << to_string(equation);
  EXPECT_EQ(root(X - A + zero * inv(A)), A);
  EXPECT_EQ(root(X - A + zero * inv(A + X)), A);
}

} // namespace numsim::tenscas

#endif // ZEROFOLDTEST_H
