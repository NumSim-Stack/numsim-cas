#ifndef NONFINITENUMBERTEST_H
#define NONFINITENUMBERTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/visitors/tensor_evaluator.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::cas {

namespace nonfinite_test {

using scalar_holder = expression_holder<scalar_expression>;
using t2s_holder = expression_holder<tensor_to_scalar_expression>;
using tensor_holder = expression_holder<tensor_expression>;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

inline auto c(auto v) { return make_scalar_constant(v); }

// The kept form has the value of the direct double evaluation: NaN where it
// is NaN, else the same value.
inline void expect_ieee(double got, double want, std::string const &where) {
  if (std::isnan(want))
    EXPECT_TRUE(std::isnan(got)) << where << " gave " << got;
  else
    EXPECT_EQ(got, want) << where;
}

inline bool is_number(scalar_holder const &e) {
  return domain_traits<scalar_expression>::try_numeric(e).has_value();
}

inline double eval(scalar_holder const &e, scalar_holder const &x = {},
                   double xv = 0.0) {
  scalar_evaluator<double> ev;
  if (x.is_valid())
    ev.set(x, xv);
  return ev.apply(e);
}

// A = I in three dimensions, so tr(A) = 3.
inline auto identity_data() {
  auto data = std::make_shared<tensor_data<double, 3, 2>>();
  for (std::size_t i = 0; i < 9; ++i)
    data->raw_data()[i] = i % 4 == 0 ? 1.0 : 0.0;
  return data;
}

inline double eval(t2s_holder const &e, tensor_holder const &A) {
  tensor_to_scalar_evaluator<double> ev;
  ev.set(A, identity_data());
  return ev.apply(e);
}

// Each entry of e at A = I against f of the entry of A.
inline void expect_ieee(tensor_holder const &e, tensor_holder const &A,
                        std::function<double(double)> const &f,
                        std::string const &where) {
  tensor_evaluator<double> ev;
  ev.set(A, identity_data());
  auto const value = ev.apply(e);
  ASSERT_NE(value, nullptr) << where;
  for (std::size_t i = 0; i < 9; ++i)
    expect_ieee(value->raw_data()[i], f(i % 4 == 0 ? 1.0 : 0.0),
                where + " entry " + std::to_string(i));
}

// The printed form; to_string of a tensor takes a mutable holder.
inline std::string str(auto e) { return to_string(e); }

inline bool shows_nonfinite(auto const &e) {
  auto const s = str(e);
  return s.find("inf") != std::string::npos ||
         s.find("nan") != std::string::npos;
}

// The scalar domain, counting the expressions asked for their numeric value.
struct counting_scalar_traits : domain_traits<scalar_expression> {
  static inline std::size_t lookups = 0;
  static auto try_numeric(expr_holder_t const &e) {
    ++lookups;
    return domain_traits<scalar_expression>::try_numeric(e);
  }
};

} // namespace nonfinite_test

// A fold whose result leaves the range of a double is done and is the IEEE
// value of the expression; a zero next to a power that is not real is kept.
TEST(NonFiniteNumber, OverflowingFoldsAreTheDoubleResult) {
  using namespace nonfinite_test;
  auto const square = c(1e300) * c(1e300);
  auto const cancelled = c(1e300) * c(1e300) - c(1e300) * c(1e300);
  auto const quotient = c(1e300) / c(1e-300);
  auto const sum = c(1e308) + c(1e308);
  auto const dropped = c(0.0) * asin(pow(c(-1), c(-1) / c(2)));
  for (auto const &[name, e, want, folds] :
       std::vector<std::tuple<std::string, scalar_holder, double, bool>>{
           {"1e300*1e300", square, 1e300 * 1e300, true},
           {"1e300*1e300-1e300*1e300", cancelled, 1e300 * 1e300 - 1e300 * 1e300,
            true},
           {"1e300/1e-300", quotient, 1e300 / 1e-300, true},
           {"1e308+1e308", sum, 1e308 + 1e308, true},
           {"0.0*asin(pow(-1,-1/2))", dropped,
            0.0 * std::asin(std::pow(-1.0, -0.5)), false}}) {
    EXPECT_EQ(is_number(e), folds) << name << " gave " << str(e);
    EXPECT_EQ(shows_nonfinite(e), folds) << name;
    expect_ieee(eval(e), want, name);
  }
}

// An exact value that a double cannot hold is not folded to 0 or inf, until
// it meets a double.
TEST(NonFiniteNumber, ExactValuesAreNotLostToADouble) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  EXPECT_TRUE(is_same<scalar_one>(pow(c(10), c(400)) * pow(c(10), c(-400))));
  auto const small = pow(c(10), c(-400)) * x;
  EXPECT_TRUE(contains_expression(small, x)) << str(small);
  EXPECT_FALSE(is_same<scalar_zero>(small));
  std::int64_t const big = std::int64_t{1} << 62;
  auto const difference = c(rational_t{1, big}) - c(rational_t{1, big + 1});
  EXPECT_EQ(difference,
            c(scalar_number{1} / (scalar_number{big} * scalar_number{big + 1})))
      << str(difference);

  // An exact fold past the range of a double is the real number it stands
  // for.
  auto const p = pow(c(10), c(400));
  EXPECT_TRUE(is_same<scalar_zero>(c(0) * p)) << str(c(0) * p);
  EXPECT_TRUE(is_same<scalar_zero>(p - p)) << str(p - p);
  EXPECT_EQ((x + p) - p, x) << str((x + p) - p);
  EXPECT_EQ((x + p) + (-p), x) << str((x + p) + (-p));
  EXPECT_TRUE(is_same<scalar_one>(p / p)) << str(p / p);

  // A double times such an exact number is the double result: the exact
  // number is rounded to the nearest double, inf, first.
  auto const q = c(1e-300) * p;
  EXPECT_EQ(q, c(inf)) << str(q);
  EXPECT_EQ(c(0) * q, c(nan)) << str(c(0) * q);
  EXPECT_EQ(q - q, c(nan)) << str(q - q);

  // An exact product past the 64-bit range stays exact, so a + 1 - a is 1.
  auto const a = c(std::int64_t{1} << 62) * c(4);
  EXPECT_EQ(str(a), "18446744073709551616");
  EXPECT_TRUE(is_same<scalar_one>((a + c(1)) - a)) << str((a + c(1)) - a);
  EXPECT_EQ(((a + c(1)) - a) * x, x) << str(((a + c(1)) - a) * x);
}

// (1e300*1e300)*T is inf*T in the scalar, the tensor-to-scalar and the
// tensor domain.
TEST(NonFiniteNumber, OverflowingCoefficientsAreTheDoubleResult) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const k = c(1e300) * c(1e300);
  double const kv = 1e300 * 1e300;

  auto const s = k * x;
  EXPECT_EQ(str(s), "inf*x");
  expect_ieee(eval(s, x, 2.0), kv * 2.0, "k*x");
  auto const s2 = c(1e200) * (c(1e200) * x);
  EXPECT_EQ(str(s2), "inf*x");

  auto const t = k * trace(A);
  EXPECT_EQ(str(t), "inf*tr(A)");
  expect_ieee(eval(t, A), kv * 3.0, "k*tr(A)");
  auto const t2 = (c(1e200) * trace(A)) * c(1e200);
  EXPECT_EQ(str(t2), "inf*tr(A)");
  expect_ieee(eval(t2, A), 1e200 * 3.0 * 1e200, "(1e200*tr(A))*1e200");

  auto const T = k * A;
  EXPECT_EQ(str(T), "inf*A");
  expect_ieee(T, A, [&](double a) { return kv * a; }, "k*A");

  // Number terms fold as they come: inf-1e308-1e308 is inf, not 0.
  auto const joined = (((x + c(1e308)) + c(1e308)) - c(1e308)) - c(1e308);
  EXPECT_EQ(joined, x + c(inf)) << str(joined);

  // The inf factor is not cancelled either.
  expect_ieee(eval(s - s, x, 2.0), kv * 2.0 - kv * 2.0, "k*x-k*x");
  expect_ieee(eval(t - t, A), kv * 3.0 - kv * 3.0, "k*tr(A)-k*tr(A)");
  expect_ieee(T - T, A, [&](double a) { return kv * a - kv * a; }, "k*A-k*A");
}

// An inf or NaN constant is kept: 0*c, c-c and c/c do not turn it into a
// finite value, in any domain.
TEST(NonFiniteNumber, InfAndNaNConstantsAreNotDroppedOrCancelled) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  for (double const v : {inf, -inf, nan}) {
    auto const k = c(v);
    std::string const at = " at c = " + std::to_string(v);
    std::vector<std::tuple<std::string, scalar_holder, double>> const scalars{
        {"0*c", c(0) * k, 0.0 * v},
        {"c*0", k * c(0), v * 0.0},
        {"0.0*c", c(0.0) * k, 0.0 * v},
        {"c-c", k - k, v - v},
        {"c+(-c)", k + (-k), v + (-v)},
        {"c/c", k / k, v / v},
        {"0/c", c(0) / k, 0.0 / v},
        {"(x+c)-c", (x + k) - k, (2.0 + v) - v},
        {"c*x-c*x", k * x - k * x, v * 2.0 - v * 2.0},
        {"(c*x)*0", (k * x) * c(0), (v * 2.0) * 0.0},
        {"(c*x)/c", (k * x) / k, (v * 2.0) / v},
        {"exp(c)-exp(c)", exp(k) - exp(k), std::exp(v) - std::exp(v)},
        {"0*sin(c)", c(0) * sin(k), 0.0 * std::sin(v)},
        {"0*exp(c)", c(0) * exp(k), 0.0 * std::exp(v)},
        {"(x+exp(c))+(-exp(c))", (x + exp(k)) + (-exp(k)),
         (2.0 + std::exp(v)) + (-std::exp(v))},
        {"(x+sin(x)+exp(c))+(-exp(c))", (x + sin(x) + exp(k)) + (-exp(k)),
         (2.0 + std::sin(2.0) + std::exp(v)) + (-std::exp(v))},
        {"(1+c)+(-c)", (c(1) + k) + (-k), (1.0 + v) + (-v)}};
    for (auto const &[name, e, want] : scalars)
      expect_ieee(eval(e, x, 2.0), want, name + at + ": " + str(e));

    auto const t = trace(A);
    std::vector<std::tuple<std::string, t2s_holder, double>> const t2s{
        {"c*tr(A)-c*tr(A)", k * t - k * t, v * 3.0 - v * 3.0},
        {"(c*tr(A))*0", (k * t) * c(0), (v * 3.0) * 0.0},
        {"(tr(A)+c)-c", (t + k) - k, (3.0 + v) - v},
        {"(c*tr(A))/c", (k * t) / k, (v * 3.0) / v},
        {"dot(c*A)-dot(c*A)", dot(k * A) - dot(k * A),
         3.0 * v * v - 3.0 * v * v}};
    for (auto const &[name, e, want] : t2s)
      expect_ieee(eval(e, A), want, name + at + ": " + str(e));

    expect_ieee(
        k * A - k * A, A, [&](double a) { return v * a - v * a; },
        "c*A-c*A" + at);
    expect_ieee((k * A) * c(0), A, [&](double a) { return (v * a) * 0.0; },
                "(c*A)*0" + at);
    expect_ieee((k * A) / k, A, [&](double a) { return (v * a) / v; },
                "(c*A)/c" + at);
    expect_ieee((A + k * trans(A)) + (-(k * trans(A))), A,
                [&](double a) { return (a + v * a) + (-(v * a)); },
                "(A+c*trans(A))+(-(c*trans(A)))" + at);
    expect_ieee((c(1) + k) * A - k * A, A,
                [&](double a) { return (1.0 + v) * a - v * a; },
                "(1+c)*A-c*A" + at);
    expect_ieee(
        trans(k * A) - trans(k * A), A, [&](double a) { return v * a - v * a; },
        "trans(c*A)-trans(c*A)" + at);
    expect_ieee(
        k * make_expression<tensor_zero>(3, 2), A,
        [&](double) { return v * 0.0; }, "c*zero_tensor(3,2)" + at);
  }
}

// The same inf or two NaN in a sum count once, whichever way they come in;
// inf and -inf both stay.
TEST(NonFiniteNumber, RepeatedInfOrNaNTermsCollapse) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  EXPECT_EQ((x + c(inf)) + c(inf), x + (c(inf) + c(inf)));
  EXPECT_EQ((x + c(inf)) + c(inf), x + c(inf));
  expect_ieee(eval((x + c(inf)) + c(inf), x, 2.0), inf, "(x+inf)+inf");
  // NaN is never equal to NaN, so these forms are compared as printed.
  EXPECT_EQ(str((x + c(nan)) + c(-nan)), str(x + (c(nan) + c(-nan))));
  EXPECT_EQ(str((x + c(-nan)) + c(nan)), str(x + c(nan)));
  EXPECT_EQ(str((x + c(nan)) + c(nan)), str(x + c(nan)));
  expect_ieee(eval((x + c(nan)) + c(nan), x, 2.0), nan, "(x+nan)+nan");
  auto const both = (x + c(inf)) + c(-inf);
  expect_ieee(eval(both, x, 2.0), nan, "(x+inf)+(-inf): " + str(both));
}

// A constant joins a sum without number terms without a search of its terms,
// so building x1 + 1 + x2 + 2 + ... takes linear time. Counted, not timed.
TEST(NonFiniteNumber, ConstantsJoinALongSumInLinearTime) {
  using namespace nonfinite_test;
  constexpr int n = 2000;
  std::vector<scalar_holder> xs;
  for (int i = 0; i < n; ++i)
    xs.push_back(make_expression<scalar>("x" + std::to_string(i)));

  // The operators keep one node and never open the gate to the search.
  scalar_holder s = xs[0] + xs[1];
  auto const *node = &s.get<scalar_add>();
  for (int i = 2; i < n; ++i) {
    s = std::move(s) + c(i);
    s = std::move(s) + xs[i];
    ASSERT_EQ(&s.get<scalar_add>(), node) << "sum copied at term " << i;
  }
  EXPECT_FALSE(s.get<scalar_add>().may_hold<scalar_constant>());

  // The fold behind `sum + c` looks at a fixed number of expressions per call,
  // where a search of the terms would look at about n * n / 2 in total.
  counting_scalar_traits::lookups = 0;
  for (int i = 0; i < n; ++i)
    s = detail::fold_constant_into_add_coeff<counting_scalar_traits>(
        std::move(s), scalar_number{1});
  EXPECT_EQ(s.get<scalar_add>().size(), std::size_t(n));
  EXPECT_GT(counting_scalar_traits::lookups, 0u);
  EXPECT_LE(counting_scalar_traits::lookups, std::size_t(4 * n));
}

// Commuted numbers that do not fold give one kept form, in every domain.
TEST(NonFiniteNumber, KeptFormsDoNotDependOnOperandOrder) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const two = c(2);
  auto const big = c(1e308);
  EXPECT_EQ(two * big, big * two);
  EXPECT_EQ(c(1) + c(inf), c(inf) + c(1));
  EXPECT_EQ((two * big) * x, x * (big * two));
  EXPECT_EQ((two * x) * big, (big * x) * two);
  auto const t = trace(A);
  EXPECT_EQ((two * big) * t, t * (big * two));
  EXPECT_EQ((two * t) * big, (big * t) * two);
  EXPECT_EQ((two * big) * A, (big * two) * A);
  EXPECT_EQ(two * (big * A), big * (two * A));
}

// Like terms that hold a number that is not finite are kept apart, and T + T
// is 2*T, in a sum and in a derivative (#749). NaN is never equal to NaN, so
// forms are compared as printed.
TEST(NonFiniteNumber, KeptLikeTermsAddInEveryDomain) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  std::vector<std::pair<scalar_holder, double>> const numbers{
      {pow(c(-1), c(1) / c(2)), std::pow(-1.0, 0.5)},
      {c(inf), inf},
      {c(-inf), -inf},
      {c(nan), nan}};
  for (auto const &[k, v] : numbers) {
    std::string const at = " at k = " + str(k);
    auto const T = k * x;
    double const tv = v * 2.0;
    std::vector<std::tuple<std::string, scalar_holder, double>> const scalars{
        {"k*x+k*x", T + T, tv + tv},
        {"3*k*x+5*k*x", c(3) * T + c(5) * T, 3.0 * tv + 5.0 * tv},
        {"-(k*x)+-(k*x)", -T + -T, -tv + -tv},
        {"(k*x+sin(x))+k*x", (T + sin(x)) + T, (tv + std::sin(2.0)) + tv},
        {"k*x+(k*x+sin(x))", T + (T + sin(x)), tv + (tv + std::sin(2.0))},
        {"d(k/x/abs(x))", diff(k / x / abs(x), x), -2.0 * v / 8.0}};
    for (auto const &[name, e, want] : scalars) {
      ASSERT_TRUE(e.is_valid()) << name << at;
      expect_ieee(eval(e, x, 2.0), want, name + at + ": " + str(e));
    }
    EXPECT_EQ(str(T + T), str(c(2) * T)) << at;

    auto const U = k * t;
    double const uv = v * 3.0;
    std::vector<std::tuple<std::string, t2s_holder, double>> const t2s{
        {"k*tr(A)+k*tr(A)", U + U, uv + uv},
        {"3*k*tr(A)+5*k*tr(A)", c(3) * U + c(5) * U, 3.0 * uv + 5.0 * uv},
        {"-(k*tr(A))+-(k*tr(A))", -U + -U, -uv + -uv},
        {"(k*tr(A)+det(A))+k*tr(A)", (U + det(A)) + U, (uv + 1.0) + uv}};
    for (auto const &[name, e, want] : t2s) {
      ASSERT_TRUE(e.is_valid()) << name << at;
      expect_ieee(eval(e, A), want, name + at + ": " + str(e));
    }
    EXPECT_EQ(str(U + U), str(c(2) * U)) << at;

    auto const s = k * sin(c(1));
    double const sv = v * std::sin(1.0);
    expect_ieee(
        s * A + s * A, A, [&](double a) { return sv * a + sv * a; },
        "k*sin(1)*A+k*sin(1)*A" + at);
  }
}

// Two NaN built apart are one key of a sum, which orders its terms by <,
// though == never holds for NaN: like terms holding them add without a
// duplicate key, to a sum with the IEEE value NaN (#755).
TEST(NonFiniteNumber, SeparatelyBuiltNaNTermsAddInEveryDomain) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  for (double const second : {nan, -nan}) {
    auto const n1 = c(nan);
    auto const n2 = c(second);
    std::string const at = " at n2 = " + str(n2);
    auto const check = [&](std::string const &name, auto const &build,
                           auto const &expect_nan) {
      decltype(build()) e;
      ASSERT_NO_THROW(e = build()) << name << at;
      ASSERT_TRUE(e.is_valid()) << name << at;
      expect_nan(e, name + at);
    };
    auto const at_x = [&](scalar_holder const &e, std::string const &where) {
      expect_ieee(eval(e, x, 2.0), nan, where + ": " + str(e));
    };
    std::vector<std::pair<std::string, std::function<scalar_holder()>>> const
        scalars{
            {"sin(n1)+sin(n2)", [&] { return sin(n1) + sin(n2); }},
            {"pow(x,n1)+pow(x,n2)", [&] { return pow(x, n1) + pow(x, n2); }},
            {"(n1*x+sin(x))+n2*x", [&] { return (n1 * x + sin(x)) + n2 * x; }},
            {"(sin(n1)+x)+sin(n2)", [&] { return (sin(n1) + x) + sin(n2); }},
            {"(sin(n1)+x)+(sin(n2)+cos(x))",
             [&] { return (sin(n1) + x) + (sin(n2) + cos(x)); }},
            {"3*sin(n1)+3*sin(n2)",
             [&] { return c(3) * sin(n1) + c(3) * sin(n2); }},
            {"(3*sin(n1)+x)+5*sin(n2)",
             [&] { return (c(3) * sin(n1) + x) + c(5) * sin(n2); }},
            {"-sin(n1)+-sin(n2)", [&] { return -sin(n1) + -sin(n2); }},
            {"sin(n1)-(-sin(n2))", [&] { return sin(n1) - (-sin(n2)); }},
            {"(sin(n1)+x)-(-sin(n2))",
             [&] { return (sin(n1) + x) - (-sin(n2)); }}};
    for (auto const &[name, build] : scalars)
      check(name, build, at_x);
    // NaN is never equal to NaN, so forms are compared as printed
    EXPECT_EQ(str(sin(n1) + sin(n2)), str(c(2) * sin(n2))) << at;
    EXPECT_EQ(str(pow(t, n1) + pow(t, n2)), str(c(2) * pow(t, n2))) << at;

    auto const at_A = [&](t2s_holder const &e, std::string const &where) {
      expect_ieee(eval(e, A), nan, where + ": " + str(e));
    };
    std::vector<std::pair<std::string, std::function<t2s_holder()>>> const t2s{
        {"pow(tr(A),n1)+pow(tr(A),n2)",
         [&] { return pow(t, n1) + pow(t, n2); }},
        {"(n1*tr(A)+det(A))+n2*tr(A)",
         [&] { return (n1 * t + det(A)) + n2 * t; }},
        {"(tr(A)+sin(n1))+sin(n2)", [&] { return (t + sin(n1)) + sin(n2); }},
        {"sin(n1)*tr(A)+sin(n2)*tr(A)",
         [&] { return sin(n1) * t + sin(n2) * t; }},
        {"(pow(tr(A),n1)+det(A))+pow(tr(A),n2)",
         [&] { return (pow(t, n1) + det(A)) + pow(t, n2); }},
        {"(pow(tr(A),n1)+det(A))+(pow(tr(A),n2)+tr(A))",
         [&] { return (pow(t, n1) + det(A)) + (pow(t, n2) + t); }}};
    for (auto const &[name, build] : t2s)
      check(name, build, at_A);

    auto const tensors =
        std::vector<std::pair<std::string, std::function<tensor_holder()>>>{
            {"sin(n1)*A+sin(n2)*A", [&] { return sin(n1) * A + sin(n2) * A; }},
            {"pow(tr(A),n1)*A+pow(tr(A),n2)*A",
             [&] { return pow(t, n1) * A + pow(t, n2) * A; }},
            {"(n1*A+trans(A))+n2*A",
             [&] { return (n1 * A + trans(A)) + n2 * A; }},
            {"(pow(tr(A),n1)*A+trans(A))+pow(tr(A),n2)*A",
             [&] { return (pow(t, n1) * A + trans(A)) + pow(t, n2) * A; }}};
    auto const entries_at_A = [&](tensor_holder const &e,
                                  std::string const &where) {
      expect_ieee(e, A, [](double) { return nan; }, where);
    };
    for (auto const &[name, build] : tensors)
      check(name, build, entries_at_A);
  }
}

// The factors of a product are keyed by < too: two NaN built apart are one
// factor of it (#755).
TEST(NonFiniteNumber, SeparatelyBuiltNaNFactorsMultiply) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const n1 = c(nan);
  auto const n2 = c(nan);
  std::vector<std::pair<std::string, std::function<scalar_holder()>>> const
      scalars{{"sin(n1)*sin(n2)", [&] { return sin(n1) * sin(n2); }},
              {"(x*sin(n1))*sin(n2)", [&] { return (x * sin(n1)) * sin(n2); }},
              {"(x*sin(n1))*(cos(x)*sin(n2))",
               [&] { return (x * sin(n1)) * (cos(x) * sin(n2)); }},
              {"(x+n1)*(x+n2)", [&] { return (x + n1) * (x + n2); }},
              {"(sin(x)*(x+n1))*(x+n2)",
               [&] { return (sin(x) * (x + n1)) * (x + n2); }}};
  for (auto const &[name, build] : scalars) {
    scalar_holder e;
    EXPECT_NO_THROW(e = build()) << name;
    if (e.is_valid())
      expect_ieee(eval(e, x, 2.0), nan, name + ": " + str(e));
  }
  // no factor is lost: NaN is never equal to NaN, so compared as printed
  EXPECT_EQ(str(sin(n1) * sin(n2)), str(pow(sin(n1), c(2))));
  EXPECT_EQ(str((x * sin(n1)) * sin(n2)), str(x * pow(sin(n1), c(2))));
  EXPECT_EQ(str((x + n1) * (x + n2)), str(pow(x + n1, c(2))));
  std::vector<std::pair<std::string, std::function<t2s_holder()>>> const t2s{
      {"(tr(A)+n1)*(tr(A)+n2)", [&] { return (t + n1) * (t + n2); }},
      {"(det(A)*(tr(A)+n1))*(tr(A)+n2)",
       [&] { return (det(A) * (t + n1)) * (t + n2); }},
      {"pow(tr(A),n1)*pow(tr(A),n2)", [&] { return pow(t, n1) * pow(t, n2); }}};
  for (auto const &[name, build] : t2s) {
    t2s_holder e;
    EXPECT_NO_THROW(e = build()) << name;
    if (e.is_valid())
      expect_ieee(eval(e, A), nan, name + ": " + str(e));
  }
  EXPECT_EQ(str((t + n1) * (t + n2)), str(pow(t + n1, c(2))));
}

namespace nonfinite_test {

// Products and sums of a few operands in every order and every bracketing.
// An operand is of any domain; at most one of a product is a tensor.
struct groupings {
  using operand = std::variant<scalar_holder, t2s_holder, tensor_holder>;

  static operand apply(char op, operand const &a, operand const &b) {
    return std::visit(
        [op](auto const &l, auto const &r) -> operand {
          using L = std::decay_t<decltype(l)>;
          using R = std::decay_t<decltype(r)>;
          constexpr int tensors = std::is_same_v<L, tensor_holder> +
                                  std::is_same_v<R, tensor_holder>;
          if constexpr (tensors != 1)
            if (op == '+')
              return l + r;
          if constexpr (tensors < 2)
            if (op == '*')
              return l * r;
          throw std::logic_error("no such operation of these operands");
        },
        a, b);
  }

  static std::vector<operand> bracketings(std::span<operand const> ops,
                                          char op) {
    if (ops.size() == 1)
      return {ops.front()};
    std::vector<operand> out;
    for (std::size_t k = 1; k < ops.size(); ++k)
      for (auto const &l : bracketings(ops.first(k), op))
        for (auto const &r : bracketings(ops.subspan(k), op))
          out.push_back(apply(op, l, r));
    return out;
  }

  // A form is the print and the hash of an expression.
  static std::string form(operand const &e) {
    return std::visit(
        [](auto h) {
          return str(h) + " #" + std::to_string(h.get().hash_value());
        },
        e);
  }

  // The forms of ops under op, and how many expressions were built.
  static std::pair<std::set<std::string>, int> forms(std::vector<operand> ops,
                                                     char op) {
    std::vector<std::size_t> order(ops.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::set<std::string> out;
    int built = 0;
    do {
      std::vector<operand> ordered;
      for (auto const i : order)
        ordered.push_back(ops[i]);
      for (auto const &e : bracketings(ordered, op)) {
        out.insert(form(e));
        ++built;
      }
    } while (std::ranges::next_permutation(order).found);
    return {out, built};
  }

  // Every order and bracketing of ops gives the one form printed as `want`.
  static void expect_one(std::vector<operand> const &ops, char op,
                         std::string const &want, std::string const &what) {
    auto const [got, built] = forms(ops, op);
    ASSERT_FALSE(got.empty()) << what;
    EXPECT_EQ(got.size(), 1u)
        << what << ": " << *got.begin() << " | " << *got.rbegin();
    EXPECT_EQ(got.begin()->substr(0, got.begin()->find(" #")), want) << what;
    EXPECT_GT(built, 1) << what;
  }
};

} // namespace nonfinite_test

// A fold of numbers with a double among them is the double result: an
// overflow is inf, inf and NaN are numbers, and an exact number next to a
// double is rounded to the nearest double first.
TEST(NonFiniteNumber, FoldsAreTheDoubleResult) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  for (auto const &[e, want] : std::vector<std::pair<scalar_holder, double>>{
           {c(1e300) * c(1e300), inf},
           {c(-1e300) * c(1e300), -inf},
           {c(1e300) / c(1e-300), inf},
           {c(1e308) + c(1e308), inf},
           {c(-1e308) - c(1e308), -inf},
           {pow(c(1e300), c(2)), inf},
           {pow(c(-1e300), c(3)), -inf},
           {pow(c(10), c(400)) * c(1e-300), inf},
           {c(2) * c(inf), inf},
           {c(inf) + c(1), inf},
           {c(inf) + c(inf), inf},
           {c(inf) * c(-inf), -inf},
           {pow(c(inf), c(2)), inf},
           {pow(c(inf), c(-1)), 0.0},
           {c(inf) - c(inf), nan},
           {c(inf) + c(-inf), nan},
           {c(0.0) * c(inf), nan},
           {c(0) * c(inf), nan},
           {c(inf) * c(0), nan},
           {c(0) * c(nan), nan},
           {c(inf) / c(inf), nan},
           {c(nan) + c(1), nan},
           {c(2) * c(nan), nan},
           {c(1e300) * c(1e300) - c(1e300) * c(1e300), nan}}) {
    ASSERT_TRUE(is_number(e)) << str(e);
    expect_ieee(eval(e), want, str(e));
    EXPECT_EQ(e, c(want)) << str(e);
    EXPECT_EQ(e.get().hash_value(), c(want).get().hash_value()) << str(e);
  }
  // an underflow is a zero or a subnormal, as it was
  EXPECT_EQ(str(c(1e-300) * c(1e-300)), "0.0");
  EXPECT_EQ(c(1e-160) * c(1e-160), c(1e-160 * 1e-160));

  // the coefficient of a term is such a number in every domain
  EXPECT_EQ(str(c(1e300) * c(1e300) * x), "inf*x");
  EXPECT_EQ(str((c(1e200) * x) * (c(1e200) * x)), "inf*pow(x,2)");
  EXPECT_EQ(str(c(1e300) * (c(1e300) * t)), "inf*tr(A)");
  EXPECT_EQ(str((c(1e200) * t) * c(-1e200)), "-(inf*tr(A))");
  EXPECT_EQ(str(c(1e300) * (c(1e300) * A)), "inf*A");
  EXPECT_EQ(str((c(1e300) * c(-1e300)) * A), "-inf*A");
  EXPECT_EQ(str((c(inf) - c(inf)) * x), "nan");
  EXPECT_EQ(str((c(inf) - c(inf)) * t), "nan");
  EXPECT_EQ(str((c(inf) - c(inf)) * A), "nan*zero_tensor(3,2)");

  // like terms add their coefficients as numbers
  EXPECT_EQ(str(c(1e308) * x + c(1e308) * x), "inf*x");
  EXPECT_EQ(str(c(2) * x + c(inf) * x), "inf*x");
  EXPECT_EQ(str(c(inf) * x - c(inf) * x), "nan");
  EXPECT_EQ(str(c(1e308) * t + c(1e308) * t), "inf*tr(A)");
  EXPECT_EQ(str(c(inf) * t - c(inf) * t), "nan");
  EXPECT_EQ(str(c(1e308) * A + c(1e308) * A), "inf*A");
  EXPECT_EQ(str(c(inf) * A - c(inf) * A), "nan*zero_tensor(3,2)");

  // a division by zero is no fold of numbers, and a zero power is the exact 1
  EXPECT_EQ(str(c(1.0) / c(0.0)), "1.0/0.0");
  EXPECT_EQ(str(c(1) / c(0)), "pow(0,-1)");
  EXPECT_EQ(str(pow(c(0.0), c(-1))), "pow(0.0,-1)");
  EXPECT_TRUE(is_same<scalar_one>(pow(c(inf), c(0))));
  EXPECT_TRUE(is_same<scalar_one>(pow(c(nan), c(0))));
  EXPECT_TRUE(is_same<scalar_one>(pow(c(-inf), c(0))));

  // a fold inside the range is the double it was
  EXPECT_EQ(str(c(0.1) + c(0.2)), "0.30000000000000004");
  EXPECT_EQ(c(1e150) * c(1e150), c(1e150 * 1e150));
}

// Numbers whose folds leave the range of a double have one form in every
// order and bracketing, in a product and a sum of each domain (#741, #759).
TEST(NonFiniteNumber, OverflowingNumbersHaveOneFormInEveryGrouping) {
  using namespace nonfinite_test;
  using operand = groupings::operand;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const expect = [](std::vector<operand> const &ops, char op,
                         std::string const &want) {
    std::string what;
    for (auto const &o : ops)
      what += std::visit([](auto h) { return str(h); }, o) + op;
    groupings::expect_one(ops, op, want, what);
  };
  // 3*2^61: its sums leave the 64-bit range and stay exact.
  auto const b = c(std::int64_t{3} << 61);
  expect({c(2), c(3), c(1e300), c(1e300)}, '*', "inf");
  expect({b, c(-2), b, c(3)}, '+', "13835058055282163713");
  expect({c(2), c(2), c(-1e308)}, '*', "-inf");
  expect({c(1e308), c(1e308), c(1e308)}, '+', "inf");
  expect({c(inf), c(-inf), c(2)}, '+', "nan");
  for (auto const &[symbol, name] :
       std::vector<std::pair<operand, std::string>>{
           {x, "x"}, {t, "tr(A)"}, {A, "A"}}) {
    // a tensor-to-scalar product prints its sign around the product
    auto const negative =
        name == "tr(A)" ? "-(inf*" + name + ")" : "-inf*" + name;
    expect({c(2), c(2), c(-inf), symbol}, '*', negative);
    expect({c(2), c(1e308), c(1e308), symbol}, '*', "inf*" + name);
    expect({c(2), c(-1e308), c(2), symbol}, '*', negative);
    expect({c(2), c(-1e308), c(1e308), symbol}, '*', negative);
    expect({c(2), c(3), c(1e300), c(1e300), symbol}, '*', "inf*" + name);
    expect({c(inf), c(-2), c(nan), symbol}, '*',
           name == "A" ? "nan*zero_tensor(3,2)" : "nan");
    if (name != "A") {
      expect({symbol, c(inf), c(-inf)}, '+', "nan");
      expect({symbol, c(1e308), c(1e308), c(1e308)}, '+', "inf+" + name);
      expect({symbol, b, c(-2), b, c(3)}, '+', "13835058055282163713+" + name);
    }
  }
  // like terms: the coefficients are such numbers
  expect({c(1e308) * x, c(1.5e308) * x, c(1e308) * x}, '+', "inf*x");
  expect({c(1e308) * t, c(1.5e308) * t, c(1e308) * t}, '+', "inf*tr(A)");
  expect({c(1e308) * A, c(1.5e308) * A, c(1e308) * A}, '+', "inf*A");
}

// Like terms join whatever numbers they hold: the coefficients add, and a
// zero coefficient keeps the zero beside a core that holds inf or NaN, as
// zero*core does, in every domain.
TEST(NonFiniteNumber, LikeTermsHoldingInfOrNaNJoin) {
  using namespace nonfinite_test;
  using t2s_traits = domain_traits<tensor_to_scalar_expression>;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  for (auto const &[s, name] :
       std::vector<std::pair<scalar_holder, std::string>>{
           {asin(c(inf)), "asin(inf)"},
           {exp(pow(x, c(nan))), "exp(pow(x,nan))"},
           {sqrt(c(-2)), "sqrt(-2)"}}) {
    EXPECT_EQ(s - s, c(0) * s) << name;
    EXPECT_EQ(str(s - s), "0*" + name);
    EXPECT_EQ(s + (-s), c(0) * s) << name;
    EXPECT_EQ((x + s) - s, x + c(0) * s) << name;
    EXPECT_EQ(c(2.0) * s - c(2.0) * s, c(0.0) * s) << name;
    EXPECT_EQ(str(c(2) * s + c(3) * s), "5*" + name);
    EXPECT_EQ((c(2) * s + x) + c(3) * s, c(5) * s + x) << name;
    EXPECT_EQ(x * s - s * x, c(0) * (x * s)) << name;
    // a kept zero goes beside a term that has its factors
    EXPECT_EQ((x * s - s * x) + x * s, x * s) << name;
    EXPECT_EQ((x * s + x * s) - s * x, x * s) << name;
    EXPECT_EQ(x * s + (x * s - s * x), x * s) << name;
    auto const y = make_expression<scalar>("y");
    EXPECT_EQ((y + (x * s - s * x)) + x * s, y + x * s) << name;
    EXPECT_EQ((y + x * s * log(y)) + (x * s - s * x), y + x * s * log(y))
        << name;
    auto const ts = t2s_traits::from_scalar(x * s) * t;
    EXPECT_EQ(ts - ts, c(0) * ts) << name;
    EXPECT_EQ((ts - ts) + ts, ts) << name;
    EXPECT_EQ((ts + ts) - ts, ts) << name;
    for (auto const &T : {s * inv(A), s * A}) {
      EXPECT_EQ(x * T - T * x, c(0) * (x * T)) << name;
      EXPECT_EQ((x * T - T * x) + x * T, x * T) << name;
      EXPECT_EQ((x * T + x * T) - T * x, x * T) << name;
    }
    EXPECT_EQ(x * s + s * x, c(2) * (x * s)) << name;
    expect_ieee(eval(s - s, x, 2.0), 0.0 * eval(s, x, 2.0), name + "-" + name);
    // one form in every order and grouping
    groupings::expect_one({s, x, -s}, '+', str(x + c(0) * s), "s+x-s");
    groupings::expect_one({s, -s, s}, '+', name, "s-s+s");
    groupings::expect_one({c(2) * s, x, c(-2) * s}, '+', str(x + c(0) * s),
                          "2s+x-2s");
    groupings::expect_one({c(2) * s, x, c(3) * s}, '+', str(c(5) * s + x),
                          "2s+x+3s");
  }
  EXPECT_EQ(str((c(2) + c(inf)) * x), "inf*x");
  EXPECT_EQ(str(c(1e308) * x + c(1.5e308) * x), "inf*x");
  EXPECT_EQ(str(c(inf) * x - c(inf) * x), "nan");
  // c*S - S for a sum S that holds inf
  auto const S = x + asin(c(inf));
  EXPECT_EQ((c(3) * S) - S, c(2) * S);
  EXPECT_EQ(str((c(3) * S) - S), "2*x+2*asin(inf)");

  auto const p = pow(t, c(inf));
  auto const t2s_zero = t2s_traits::zero();
  EXPECT_EQ(p - p, t2s_zero * p);
  EXPECT_EQ(str(p - p), "0*pow(tr(A),inf)");
  EXPECT_EQ(str(c(2) * p + c(3) * p), "5*pow(tr(A),inf)");
  EXPECT_EQ(str((c(2) + c(inf)) * t), "inf*tr(A)");
  EXPECT_EQ(str(c(inf) * t - c(inf) * t), "nan");
  expect_ieee(eval(p - p, A), nan, "p-p");
  groupings::expect_one({p, t, -p}, '+', str(t + t2s_zero * p), "p+t-p");

  auto const T = p * A;
  EXPECT_EQ(T - T, c(0) * T);
  EXPECT_EQ(str(T - T), "pow(tr(A),inf)*zero_tensor(3,2)");
  EXPECT_EQ(str(c(2) * T + c(3) * T), "5*pow(tr(A),inf)*A");
  expect_ieee(T - T, A, [](double) { return nan; }, "T-T");
  groupings::expect_one({T, A, -T}, '+', str(A + (T - T)), "T+A-T");
}

// A kept zero is a like term of every c*e, also for a core of several
// factors, and is its own negation: every spelling of a set gives one form,
// in every domain.
TEST(NonFiniteNumber, KeptZerosJoinAndHaveNoSign) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto const all_one = [](auto const &want, auto const &forms,
                          std::string const &what) {
    for (std::size_t i = 0; i < forms.size(); ++i) {
      EXPECT_EQ(forms[i], want) << what << " #" << i << ": " << str(forms[i]);
      EXPECT_EQ(str(forms[i]), str(want)) << what << " #" << i;
    }
  };
  auto const sets = [&](auto const &u, auto const &w, std::string const &what) {
    using H = std::decay_t<decltype(u)>;
    auto const two = c(2);
    auto const three = c(3);
    all_one(w + (u - u),
            std::vector<H>{w - (u - u), (w - u) + u, (w + u) - u, w + (u - u),
                           w - (u + (-u)), -(u - u) + w, (w - u) - (-u),
                           w + (-u + u)},
            what + ": w and u-u");
    all_one(u - u, std::vector<H>{-(u - u), u + (-u), -u + u, (-u) - (-u)},
            what + ": u-u");
    all_one(three * u,
            std::vector<H>{(two * u - two * u) + three * u,
                           (two * u + three * u) - two * u,
                           three * u + (two * u - two * u), (u - u) + three * u,
                           three * u - (u - u), three * u + (u - u),
                           (three * u - two * u) + two * u,
                           two * u + (three * u - two * u)},
            what + ": 2u-2u+3u");
    groupings::expect_one({two * u, w, -(two * u)}, '+', str(w + (u - u)),
                          what + ": 2u+w-2u");
    groupings::expect_one({two * u, -(two * u), three * u}, '+', str(three * u),
                          what + ": 2u-2u+3u");
  };
  auto const s = asin(c(inf));
  sets(s, x, "s");
  sets(y * s, x, "y*s");
  sets(x * y * s, y, "x*y*s");
  auto const p = pow(trace(A), c(inf));
  sets(p, trace(B), "p");
  sets(trace(B) * p, det(A), "tr(B)*p");
  sets(p * A, B, "p*A");
  sets((x * s) * A, B, "x*s*A");
  sets((trace(B) * p) * A, B, "tr(B)*p*A");
}

// A base that is not zero has a value at pow(n,1+y) where it has one at
// pow(n,y), and no base at pow(x,1+k) for a constant k without a value: a
// zero keeps the power without the integer addend.
TEST(NonFiniteNumber, ZeroKeepsASymbolicPowerWithoutItsIntegerAddend) {
  using namespace nonfinite_test;
  auto n = make_expression<scalar>("n");
  n.assumption(negative{});
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  for (auto const &z : {c(0), c(0.0)}) {
    EXPECT_EQ((z * n) * pow(n, y), z * (n * pow(n, y))) << str(z);
    EXPECT_EQ(str(z * pow(n, c(1) + y)), str(z * pow(n, y))) << str(z);
    // x may be zero: pow(x,1+y) has a value at x = 0 for y = 0
    EXPECT_EQ(str(z * pow(x, c(1) + y)), str(z) + "*pow(x,1+y)") << str(z);
    // an exponent of constants without a value: no power of x has one
    auto const k = atanh(c(3));
    EXPECT_EQ((pow(x, k) * z) * x, pow(x, k) * (z * x)) << str(z);
  }
}

// A zero meets a tensor times a tensor-to-scalar in any grouping alike: a
// factor that may be dropped goes, the others stay beside the zero tensor.
TEST(NonFiniteNumber, ZeroTimesATensorProductHasOneForm) {
  using namespace nonfinite_test;
  using t2s_traits = domain_traits<tensor_to_scalar_expression>;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  for (auto const &z : {c(0), c(0.0)}) {
    for (auto const &g :
         {log(trace(A)), t2s_traits::from_scalar(x),
          t2s_traits::from_scalar(log(x)), sqrt(trace(A)), trace(A)}) {
      auto const want = z * (B * g);
      EXPECT_EQ((z * B) * g, want) << str(z) << ", " << str(g);
      EXPECT_EQ(B * (z * g), want) << str(z) << ", " << str(g);
      EXPECT_EQ(str((z * B) * g), str(want)) << str(z) << ", " << str(g);
      EXPECT_EQ(str(B * (z * g)), str(want)) << str(z) << ", " << str(g);
    }
  }
  EXPECT_EQ(str(c(0) * (B * log(trace(A)))), "log(tr(A))*zero_tensor(3,2)");
  // a kept zero has no sign, also beside a sum
  auto const S = sqrt(A) - B;
  for (auto const &z : {c(0), c(0.0)})
    for (auto const &form : {z * (-S), z * (c(2) * S), (z * c(2)) * S}) {
      EXPECT_EQ(form, z * S) << str(form);
      EXPECT_EQ(str(form), str(z * S));
    }
}

// Factors that meet a zero tensor in any order and grouping give one form:
// numbers, signs and factors that may be dropped go, the others stay.
TEST(NonFiniteNumber, FactorsOfAZeroTensorHaveOneForm) {
  using namespace nonfinite_test;
  using t2s_traits = domain_traits<tensor_to_scalar_expression>;
  using factor = std::variant<scalar_holder, t2s_holder>;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto const times = [](factor const &f, tensor_holder const &t) {
    return std::visit([&t](auto const &g) -> tensor_holder { return t * g; },
                      f);
  };
  auto const scalar_of = [](factor const &f) {
    return std::visit(
        [](auto const &g) -> t2s_holder {
          if constexpr (std::same_as<std::decay_t<decltype(g)>, scalar_holder>)
            return t2s_traits::from_scalar(g);
          else
            return g;
        },
        f);
  };
  std::vector<factor> const pool{c(1) / c(2),
                                 -x,
                                 x,
                                 log(x),
                                 trace(B),
                                 -log(trace(A)),
                                 t2s_traits::from_scalar(log(x + c(1))),
                                 sqrt(trace(A))};
  for (std::size_t i = 0; i < pool.size(); ++i) {
    for (std::size_t j = 0; j < pool.size(); ++j) {
      for (std::size_t k = 0; k < pool.size(); ++k) {
        std::vector<factor> fs{pool[i], pool[j], pool[k]};
        auto const what = str(scalar_of(fs[0])) + ", " + str(scalar_of(fs[1])) +
                          ", " + str(scalar_of(fs[2]));
        auto const want =
            (scalar_of(fs[0]) * scalar_of(fs[1]) * scalar_of(fs[2])) *
            (c(0) * B);
        std::vector<tensor_holder> forms{
            times(fs[2], times(fs[1], times(fs[0], c(0) * B))),
            times(fs[0], times(fs[1], times(fs[2], B - B))),
            times(fs[2], times(fs[1], times(fs[0], B) * c(0))),
            times(fs[2], -times(fs[1], times(fs[0], c(0) * B))),
            times(fs[1], (scalar_of(fs[0]) * scalar_of(fs[2])) * (c(0) * B)),
            c(0) * times(fs[2], times(fs[1], times(fs[0], B)))};
        for (std::size_t n = 0; n < forms.size(); ++n) {
          EXPECT_EQ(forms[n], want) << what << " #" << n;
          EXPECT_EQ(str(forms[n]), str(want)) << what << " #" << n;
        }
      }
    }
  }
}

// There is one NaN: it has no sign, is equal to itself and has one hash,
// whatever builds it.
TEST(NonFiniteNumber, NaNIsOneNumber) {
  using namespace nonfinite_test;
  scalar_number const one_nan{nan};
  scalar_number const infinity{inf};
  double const signed_nan = std::copysign(nan, -1.0);
  ASSERT_TRUE(std::signbit(signed_nan));
  std::vector<std::pair<std::string, scalar_number>> const numbers{
      {"nan", scalar_number{nan}},
      {"-nan", scalar_number{signed_nan}},
      {"float nan", scalar_number{std::numeric_limits<float>::quiet_NaN()}},
      {"-(nan)", -one_nan},
      {"-(-nan)", -scalar_number{signed_nan}},
      {"inf-inf", infinity - infinity},
      {"-inf+inf", -infinity + infinity},
      {"0.0*inf", scalar_number{0.0} * infinity},
      {"0*inf", scalar_number{0} * infinity},
      {"inf*0", infinity * scalar_number{0}},
      {"-inf*0.0", -infinity * scalar_number{0.0}},
      {"inf/inf", infinity / infinity},
      {"-inf/inf", -infinity / infinity},
      {"nan+1", one_nan + scalar_number{1}},
      {"1-nan", scalar_number{1} - one_nan},
      {"nan-nan", one_nan - one_nan},
      {"-2*nan", scalar_number{-2} * one_nan},
      {"nan*-2.5", one_nan * scalar_number{-2.5}},
      {"nan/-2", one_nan / scalar_number{-2}},
      {"(1/3)*nan", scalar_number{1, 3} * one_nan},
      {"2^64*-nan", scalar_number{std::int64_t{1} << 62} * scalar_number{4} *
                        scalar_number{signed_nan}},
      {"|nan|", scalar_number{signed_nan}.abs()},
      {"pow(nan,3)", *pow(scalar_number{signed_nan}, scalar_number{3})},
      {"pow(-nan,-1)", *pow(-one_nan, scalar_number{-1})}};
  for (auto const &[name, v] : numbers) {
    auto const *d = std::get_if<double>(&v.raw());
    ASSERT_NE(d, nullptr) << name;
    EXPECT_TRUE(std::isnan(*d)) << name;
    EXPECT_FALSE(std::signbit(*d)) << name;
    EXPECT_TRUE(v == one_nan) << name;
    EXPECT_FALSE(v != one_nan) << name;
    EXPECT_FALSE(v < one_nan || one_nan < v) << name;
    EXPECT_EQ(str(c(v)), "nan") << name;
    EXPECT_EQ(c(v), c(nan)) << name;
    EXPECT_EQ(c(v).get().hash_value(), c(nan).get().hash_value()) << name;
  }
  EXPECT_FALSE(one_nan == infinity);
  EXPECT_FALSE(one_nan == scalar_number{0.0});
  EXPECT_FALSE(numeric_less(one_nan, one_nan));
}

// NaN negated, subtracted and multiplied on every path of the three domains
// leaves no sign on it: no form prints -nan, and a term and its negation are
// one form.
TEST(NonFiniteNumber, NoPathLeavesASignOnNaN) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  double const signed_nan = std::copysign(nan, -1.0);
  auto const no_sign = [](auto const &e, std::string const &name) {
    auto const s = str(e);
    EXPECT_EQ(s.find("-nan"), std::string::npos) << name << ": " << s;
    EXPECT_EQ(s.find("-(nan"), std::string::npos) << name << ": " << s;
    EXPECT_NE(s.find("nan"), std::string::npos) << name << ": " << s;
  };
  // each way to a NaN constant, as made_nan(k)
  std::vector<std::function<scalar_holder()>> const made{
      [] { return c(nan); },
      [&] { return c(signed_nan); },
      [] { return -c(nan); },
      [] { return c(inf) - c(inf); },
      [] { return c(0.0) * c(inf); },
      [] { return c(-inf) * c(0); },
      [] { return c(-2) * c(nan); },
      [] { return c(nan) / c(-3); },
      [] { return pow(-c(nan), c(3)); },
      [] { return c(1) - c(nan); }};
  for (std::size_t k = 0; k < made.size(); ++k) {
    auto const n = made[k]();
    std::string const at = " for nan " + std::to_string(k);
    ASSERT_EQ(n, c(nan)) << at;

    auto const T = n * x;
    std::vector<std::pair<std::string, scalar_holder>> const scalars{
        {"-n", -n},
        {"0-n", c(0) - n},
        {"-1*n", c(-1) * n},
        {"n*x", T},
        {"-(n*x)", -T},
        {"(-n)*x", (-n) * x},
        {"n*(-x)", n * (-x)},
        {"-1*(n*x)", c(-1) * T},
        {"(n*x)*(-2)", T * c(-2)},
        {"(n*x)/(-2)", T / c(-2)},
        {"(-x)*n*(-y)", ((-x) * n) * (-y)},
        {"-(x*n)*y", -(x * n) * y},
        {"0-n*x", c(0) - T},
        {"x-n*x", x - T},
        {"n*x-n*x", T - T},
        {"-(n*x)-n*x", -T - T},
        {"y-n*x", y - T},
        {"-(y+n*x)", -(y + T)},
        {"-(y-n*x)", -(y - T)},
        {"x-n", x - n},
        {"-(x+n)", -(x + n)},
        {"n-x", n - x},
        {"-(n-x)", -(n - x)},
        {"(x-n)-n", (x - n) - n},
        {"-2*(y-n*x)", c(-2) * (y - T)},
        {"n*(x-y)", n * (x - y)},
        {"-(n*(x-y))", -(n * (x - y))},
        {"n*x*(-2)*y*(-3)", ((T * c(-2)) * y) * c(-3)},
        {"pow(-(n*x),3)", pow(-T, c(3))},
        {"-(n*x*y)", -(T * y)},
        {"d(-(n*x*x))", diff(-(T * x), x)}};
    for (auto const &[name, e] : scalars) {
      no_sign(e, name + at);
      scalar_evaluator<double> ev;
      ev.set(x, 2.0);
      ev.set(y, 3.0);
      expect_ieee(ev.apply(e), nan, name + at);
    }
    EXPECT_EQ(-T, T) << at;
    EXPECT_EQ(c(-1) * T, T) << at;
    EXPECT_EQ(n * (-x), T) << at;
    EXPECT_EQ(T - T, T) << at;
    EXPECT_EQ(x - n, x + n) << at;
    EXPECT_EQ(y - T, y + T) << at;

    auto const t = trace(A);
    auto const d = det(A);
    auto const U = n * t;
    std::vector<std::pair<std::string, t2s_holder>> const t2s{
        {"n*tr", U},
        {"-(n*tr)", -U},
        {"(-n)*tr", (-n) * t},
        {"n*(-tr)", n * (-t)},
        {"-1*(n*tr)", c(-1) * U},
        {"(n*tr)*(-2)", U * c(-2)},
        {"(n*tr)/(-2)", U / c(-2)},
        {"(-tr)*n*(-det)", ((-t) * n) * (-d)},
        {"-(tr*n)*det", -(t * n) * d},
        {"(n*x)*tr", T * t},
        {"-((n*x)*tr)", -(T * t)},
        {"(-(n*x))*(-tr)", (-T) * (-t)},
        {"tr-n*tr", t - U},
        {"n*tr-n*tr", U - U},
        {"-(n*tr)-n*tr", -U - U},
        {"det-n*tr", d - U},
        {"-(det+n*tr)", -(d + U)},
        {"-(det-n*tr)", -(d - U)},
        {"tr-n", t - n},
        {"-(tr+n)", -(t + n)},
        {"n-tr", n - t},
        {"-(n-tr)", -(n - t)},
        {"-2*(det-n*tr)", c(-2) * (d - U)},
        {"n*(tr-det)", n * (t - d)},
        {"-(n*(tr-det))", -(n * (t - d))},
        {"pow(-(n*tr),3)", pow(-U, c(3))},
        {"-(n*tr*det)", -(U * d)}};
    for (auto const &[name, e] : t2s) {
      no_sign(e, name + at);
      tensor_to_scalar_evaluator<double> ev;
      ev.set(A, identity_data());
      ev.set_scalar(x, 2.0);
      expect_ieee(ev.apply(e), nan, name + at);
    }
    EXPECT_EQ(-U, U) << at;
    EXPECT_EQ(c(-1) * U, U) << at;
    EXPECT_EQ(n * (-t), U) << at;
    EXPECT_EQ(U - U, U) << at;
    EXPECT_EQ(t - n, t + n) << at;
    EXPECT_EQ(d - U, d + U) << at;

    tensor_holder const S = n * A;
    std::vector<std::pair<std::string, tensor_holder>> const tensors{
        {"n*A", S},
        {"-(n*A)", -S},
        {"(-n)*A", (-n) * A},
        {"n*(-A)", n * (-A)},
        {"-1*(n*A)", c(-1) * S},
        {"(n*A)*(-2)", S * c(-2)},
        {"(n*A)/(-2)", S / c(-2)},
        {"-2*(-(n*A))", c(-2) * (-S)},
        {"(n*x)*A", T * A},
        {"-((n*x)*A)", -(T * A)},
        {"(-(n*x))*(-A)", (-T) * (-A)},
        {"(n*tr)*A", U * A},
        {"-((n*tr)*A)", -(U * A)},
        {"(-tr)*(n*A)", (-t) * S},
        {"A-n*A", A - S},
        {"n*A-n*A", S - S},
        {"-(n*A)-n*A", -S - S},
        {"B-n*A", B - S},
        {"-(B+n*A)", -(B + S)},
        {"-(B-n*A)", -(B - S)},
        {"-2*(B-n*A)", c(-2) * (B - S)},
        {"n*(A-B)", n * (A - B)},
        {"-(n*(A-B))", -(n * (A - B))},
        {"trans(-(n*A))", trans(-S)},
        {"-trans(n*A)", -trans(S)},
        {"(-(n*A))*B", (-S) * B},
        {"-((n*A)*B)", -(S * B)},
        {"B*(-(n*A))", B * (-S)}};
    for (auto const &[name, e] : tensors) {
      no_sign(e, name + at);
      tensor_evaluator<double> ev;
      ev.set(A, identity_data());
      ev.set(B, identity_data());
      ev.set_scalar(x, 2.0);
      auto const value = ev.apply(e);
      ASSERT_NE(value, nullptr) << name << at;
      for (std::size_t i = 0; i < 9; ++i)
        EXPECT_TRUE(std::isnan(value->raw_data()[i]))
            << name << at << " entry " << i;
    }
    EXPECT_EQ(str(-S), str(S)) << at;
    EXPECT_EQ(-S, S) << at;
    EXPECT_EQ(c(-1) * S, S) << at;
    EXPECT_EQ(n * (-A), S) << at;
    EXPECT_EQ(S - S, S) << at;
    EXPECT_EQ(B - S, B + S) << at;
  }
}

// A fold that orders numbers gives NaN for a NaN operand, wherever it
// stands: the fold does not depend on the order of the operands, and no
// function of NaN gets a value.
TEST(NonFiniteNumber, OrderedFoldsOfNaNAreNaN) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto const big = c(1e300) * c(1e300);
  std::vector<std::pair<std::string, scalar_holder>> const nans{
      {"nan", c(nan)},
      {"big-big", big - big},
      {"0.0*inf", c(0.0) * c(inf)},
      {"1e308+1e308-inf", c(1e308) + c(1e308) - c(inf)}};
  for (auto const &[at, n] : nans) {
    ASSERT_EQ(n, c(nan)) << at;
    for (auto const &other : {c(1), c(2), c(3), c(0), c(-2.5), big, -big, x}) {
      std::string const with = at + " with " + str(other);
      EXPECT_EQ(max(other, n), c(nan)) << with;
      EXPECT_EQ(max(n, other), c(nan)) << with;
      EXPECT_EQ(min(other, n), c(nan)) << with;
      EXPECT_EQ(min(n, other), c(nan)) << with;
    }
    EXPECT_EQ(max(n, n), c(nan)) << at;
    EXPECT_EQ(min(n, n), c(nan)) << at;
    EXPECT_EQ(macauley_plus(n), c(nan)) << at;
    EXPECT_EQ(macauley_minus(n), c(nan)) << at;
    EXPECT_EQ(if_then_else(n, x, c(1)), c(nan)) << at;
    EXPECT_EQ(if_then_else(n, c(1), c(0)), c(nan)) << at;
    // a one base does not hide a NaN exponent, in either number kind
    EXPECT_EQ(pow(c(1), n), c(nan)) << at;
    EXPECT_EQ(pow(c(1.0), n), c(nan)) << at;
    auto const t2s_nan =
        domain_traits<tensor_to_scalar_expression>::from_scalar(n);
    auto const t2s_one =
        domain_traits<tensor_to_scalar_expression>::make_constant(1);
    EXPECT_EQ(str(pow(t2s_one, t2s_nan)), "nan") << at;

    // these stay as written and evaluate to NaN
    std::vector<std::pair<std::string, scalar_holder>> const kept{
        {"lt(n,1)", lt(n, c(1))},
        {"lt(1,n)", lt(c(1), n)},
        {"gt(n,1)", gt(n, c(1))},
        {"gt(1,n)", gt(c(1), n)},
        {"le(n,1)", le(n, c(1))},
        {"le(1,n)", le(c(1), n)},
        {"ge(n,1)", ge(n, c(1))},
        {"ge(1,n)", ge(c(1), n)},
        {"eq(n,1)", eq(n, c(1))},
        {"eq(1,n)", eq(c(1), n)},
        {"ne(n,1)", ne(n, c(1))},
        {"ne(1,n)", ne(c(1), n)},
        {"heaviside(n)", heaviside(n)},
        {"abs(n)", abs(n)},
        {"sign(n)", sign(n)},
        {"sign(n*x)", sign(n * x)},
        {"sign(x*n)", sign(x * n)},
        {"abs(n*x)", abs(n * x)},
        {"sqrt(n)", sqrt(n)},
        {"pow(2,n)", pow(c(2), n)},
        {"pow(x,n)", pow(x, n)},
        {"if(lt(n,1),x,1)", if_then_else(lt(n, c(1)), x, c(1))},
        {"if(ge(n,1),x,1)", if_then_else(ge(n, c(1)), x, c(1))}};
    for (auto const &[name, e] : kept) {
      EXPECT_TRUE(shows_nonfinite(e))
          << name << " for " << at << ": " << str(e);
      expect_ieee(eval(e, x, 2.0), nan, name + " for " + at + ": " + str(e));
    }
  }
  // a one base with any other exponent is 1, as it was
  EXPECT_TRUE(is_same<scalar_one>(pow(c(1), x)));
  EXPECT_TRUE(is_same<scalar_one>(pow(c(1), big)));
  EXPECT_TRUE(is_same<scalar_one>(pow(c(1), c(2.5))));
  // inf has an order
  EXPECT_EQ(max(big, c(1)), c(inf));
  EXPECT_EQ(max(c(1), big), c(inf));
  EXPECT_EQ(min(-big, c(1)), c(-inf));
  EXPECT_EQ(min(c(1), -big), c(-inf));
  EXPECT_EQ(min(big, c(1)), c(1));
  EXPECT_EQ(max(-big, c(1)), c(1));
}

// pow(c*f,n) has the form of the written product of n copies of c*f in every
// domain, whatever the power of c folds to: no power is kept for the range
// of a double.
TEST(NonFiniteNumber, PowerOfAScaledFactorIsTheWrittenProduct) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const one_form = [](auto const &f, int n) {
    auto written = f;
    for (int k = 1; k < n; ++k)
      written = written * f;
    auto const power = pow(f, n);
    EXPECT_EQ(power, written) << str(f) << " ^ " << n;
    EXPECT_EQ(str(power), str(written)) << str(f) << " ^ " << n;
  };
  for (double const v : {1e200, 1e-200, 1e300, -1e300, 1e-160, inf, nan}) {
    for (int const n : {2, 3}) {
      one_form(c(v) * x, n);
      one_form(c(v) * log(x), n);
      one_form(c(v) * (x + y), n);
      one_form(c(v) * t, n);
      one_form(c(v) * (x * t), n);
    }
    one_form(c(v) * A, 2);
  }
  EXPECT_EQ(str(pow(c(1e200) * x, 2)), "inf*pow(x,2)");
  EXPECT_EQ(str(pow(c(1e-200) * x, 2)), "0.0");
  EXPECT_EQ(str(pow(c(1e200) * t, 2)), "inf*pow(tr(A),2)");
  EXPECT_EQ(str(pow(c(1e-200) * t, 2)), "0.0");
  // a zero factor stays in the tensor power, which it would drop
  EXPECT_EQ(str(pow(c(1e200) * A, 2)), "inf*pow(A,2)");
  EXPECT_EQ(str(pow(c(1e-200) * A, 2)), "pow(1e-200*A,2)");
}

// A power of numbers that does not fold and is not real, or is not finite
// as C computes it, keeps the zero beside it.
TEST(NonFiniteNumber, ZeroKeepsAPowerOfNumbersThatIsNotReal) {
  using namespace nonfinite_test;
  auto const half = c(scalar_number{1, 2});
  auto const negative = c(-2) * pow(c(3), half);
  EXPECT_EQ(str(c(0.0) * pow(negative, half)), "0.0*sqrt(-2*sqrt(3))");
  EXPECT_EQ(str(c(0) * pow(c(-2), half)), "0*sqrt(-2)");
  EXPECT_EQ(str(c(0.0) * pow(c(1e300), c(1.5))), "0.0*pow(1e+300,1.5)");
  EXPECT_EQ(c(0.0) * pow(c(2.0), c(0.5)), c(0.0));
  // an exact base below the range of a double keeps its sign
  auto const tiny = pow(c(3), c(-100000));
  EXPECT_FALSE(is_number(c(0) * pow(-tiny, half)));
  EXPECT_EQ(c(0) * pow(tiny, half), c(0));
  // so does a sum of such bases, in every domain and as e - e
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const other = pow(c(2), c(-100000));
  for (auto const &base : {-tiny - other, tiny - other}) {
    auto const root = pow(base, half);
    EXPECT_FALSE(is_number(c(0) * root)) << str(root);
    EXPECT_FALSE(is_number(root - root)) << str(root);
    using t2s = domain_traits<tensor_to_scalar_expression>;
    EXPECT_FALSE(t2s::try_numeric(c(0) * (t * root)).has_value()) << str(root);
    EXPECT_FALSE(t2s::try_numeric(t * root - t * root).has_value())
        << str(root);
    EXPECT_FALSE(is_same<tensor_zero>(c(0) * (root * A))) << str(root);
    EXPECT_FALSE(is_same<tensor_zero>(root * A - root * A)) << str(root);
  }
}

// A kept zero product has no sign: unary minus leaves it as the product with
// a negated operand does, in every domain, and a zero that a power or a
// product of a negative number computes has one form with the written one.
TEST(NonFiniteNumber, NegatedZeroProductsHaveNoSign) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const r = pow(c(-0.5), c(rational_t{1, 2}));
  auto const z = c(0.0) * r;
  EXPECT_EQ(-z, z * c(-1)) << str(-z) << " | " << str(z * c(-1));
  EXPECT_EQ(-(c(0.0) * (r * x)), (c(0.0) * r) * (-x));
  EXPECT_EQ(-(-z), z);
  expect_ieee(eval(-z), nan, "-(0.0*r): " + str(-z));
  EXPECT_EQ(-(c(0) * c(inf)), (c(0) * c(inf)) * c(-1));
  auto const u = trace(A);
  EXPECT_EQ(-(c(0.0) * (r * u)), (c(0.0) * r) * (-u))
      << str(-(c(0.0) * (r * u)));
  EXPECT_EQ(-(c(0.0) * (r * u)), c(-1) * (c(0.0) * (r * u)));
  EXPECT_EQ(-(c(0) * (c(inf) * u)), (c(0) * c(inf)) * (-u))
      << str(-(c(0) * (c(inf) * u)));
  tensor_holder const T = -(c(0.0) * (r * A));
  tensor_holder const S = (c(0.0) * r) * (-A);
  EXPECT_EQ(str(T), str(S));
  EXPECT_EQ(T, S);
  expect_ieee(T, A, [](double) { return nan; }, "-(0.0*(r*A))");

  // the odd power of a negative scaled factor that underflows
  auto const cube = [](auto const &f) { return f * f * f; };
  auto const p = pow(c(-1e-160) * u, c(3));
  EXPECT_EQ(p, cube(c(-1e-160) * u)) << str(p);
  EXPECT_EQ(p, pow(c(1e-160) * u, c(3))) << str(p);
  EXPECT_EQ(str(p), "0.0");
  auto const s = asin(c(inf));
  auto const q = pow(c(-1e300) * s, c(-3));
  EXPECT_EQ(q, pow(c(1e300) * s, c(-3))) << str(q);
  EXPECT_EQ(q, c(0.0) / pow(s, c(3))) << str(q);
  EXPECT_EQ(str(q), "0.0/pow(asin(inf),3)");
  // sin(inf) is the number nan, which takes the product with it
  EXPECT_EQ(str(pow(c(-1e300) * sin(c(inf)), c(-3))), "nan");
  // a zero meets the number of the product it is kept beside
  for (auto const &e : {c(0.0) * (x * c(inf)), c(0.0) * (c(inf) * r),
                        c(0) * -(c(inf) * r), (c(0.0) * r) * c(inf)}) {
    EXPECT_EQ(str(e), "nan");
    EXPECT_EQ(e, c(nan));
  }
  EXPECT_EQ(str(c(0.0) * (u * c(inf))), "nan");
  EXPECT_EQ(c(0.0) * (c(2) * r), z);
}

// A NaN takes a sum or a product it is in with it: nan*x and nan+x are nan in
// the scalar and tensor-to-scalar domains. A tensor keeps its shape only, as
// nan times the zero tensor, so a zero, inf and A give one form in every
// grouping.
TEST(NonFiniteNumber, NaNTakesASumOrAProductWithIt) {
  using namespace nonfinite_test;
  using operand = groupings::operand;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto B = make_expression<tensor>("B", 3, 2);
  auto const t = trace(A);
  auto const r = pow(c(-0.5), c(rational_t{1, 2}));
  for (auto const &e :
       {c(nan) * x, c(nan) + x, x * c(nan) * x, c(nan) * sin(c(inf)),
        c(nan) * r, c(nan) * (c(0.0) * r), c(inf) * x - c(inf) * x,
        x + c(inf) + c(-inf), (c(0.0) * c(inf)) * x, pow(c(nan) * x, c(2)),
        c(1e308) * x + c(1e308) * x - c(inf) * x}) {
    EXPECT_EQ(str(e), "nan");
    EXPECT_EQ(e, c(nan)) << str(e);
  }
  auto const t2s_nan =
      domain_traits<tensor_to_scalar_expression>::make_constant(
          scalar_number{nan});
  for (auto const &e :
       {c(nan) * t, c(nan) + t, c(inf) * t - c(inf) * t, t + c(inf) - c(inf),
        (c(0.0) * c(inf)) * t, trace(c(nan) * A)}) {
    EXPECT_EQ(str(e), "nan");
    EXPECT_EQ(e, t2s_nan) << str(e);
  }
  tensor_holder const zero_tensor = make_expression<tensor_zero>(3, 2);
  tensor_holder const tensor_nan = c(nan) * A;
  EXPECT_EQ(str(tensor_nan), "nan*zero_tensor(3,2)");
  for (auto const &e :
       {c(nan) * B, c(nan) * A + B, c(inf) * A - c(inf) * A, -(c(nan) * A),
        c(inf) * zero_tensor, (c(0.0) * A) * c(nan), c(nan) * A * c(0.0),
        c(0.0) * -(c(inf) * A), zero_tensor * (t2s_nan + t)}) {
    EXPECT_EQ(e, tensor_nan) << str(e);
    expect_ieee(e, A, [](double) { return nan; }, str(e));
  }
  // the NaN of a shape is its own inverse, and a substitution rebuilds to it
  for (auto const &e :
       {inv(c(nan) * A), inv((c(inf) - c(inf)) * A),
        inv(c(inf) * A - c(inf) * A), inv(c(nan) * A + B),
        pow(c(nan) * A, c(-1)), substitute(inv(A + x * B), x, c(nan)),
        substitute(trace(A) * A, A, tensor_nan),
        substitute(trace(A) * A + B, A, tensor_nan),
        substitute(-(trace(A) * A), A, tensor_nan)}) {
    EXPECT_EQ(e, tensor_nan) << str(e);
    EXPECT_EQ(str(e), "nan*zero_tensor(3,2)");
  }
  EXPECT_EQ(det(inv(c(nan) * A)), t2s_nan) << str(det(inv(c(nan) * A)));
  // a zero next to finite numbers and A is the zero tensor, as it was
  EXPECT_EQ(c(0.0) * (c(2) * A), zero_tensor);

  for (auto const &[symbol, want] :
       std::vector<std::pair<operand, std::string>>{
           {x, "nan"}, {t, "nan"}, {A, "nan*zero_tensor(3,2)"}}) {
    groupings::expect_one({c(0.0), c(inf), symbol}, '*', want, want);
    groupings::expect_one({c(inf), c(-2), c(nan), symbol}, '*', want, want);
    groupings::expect_one({c(0), c(2), c(-inf), symbol}, '*', want, want);
  }
  groupings::expect_one({x, c(inf), c(-inf)}, '+', "nan", "x+inf-inf");
  groupings::expect_one({t, c(nan), c(2)}, '+', "nan", "tr(A)+nan+2");
  groupings::expect_one({c(nan) * A, B, c(2) * A}, '+', "nan*zero_tensor(3,2)",
                        "nan*A+B+2*A");
}

namespace nonfinite_test {

// Sets of three numbers drawn from a pool, with at most one symbol, built in
// every order and bracketing. A set has one form, unless the double values C
// computes for its groupings differ too (a partial fold leaves the range or
// rounds): such sets are counted apart.
struct grouping_sweep {
  using operand = groupings::operand;
  using valued = std::pair<operand, double>;

  // Every bracketing of ops in their order, each with its C value.
  static std::vector<valued> bracketings(std::span<valued const> ops, char op) {
    if (ops.size() == 1)
      return {ops.front()};
    std::vector<valued> out;
    for (std::size_t k = 1; k < ops.size(); ++k)
      for (auto const &[l, lv] : bracketings(ops.first(k), op))
        for (auto const &[r, rv] : bracketings(ops.subspan(k), op))
          out.emplace_back(groupings::apply(op, l, r),
                           op == '+' ? lv + rv : lv * rv);
    return out;
  }

  // The value at x = 2 and A = I (tr(A) = 3).
  scalar_holder x;
  tensor_holder A;
  std::optional<double> value(operand const &e) const {
    if (auto const *s = std::get_if<scalar_holder>(&e))
      return eval(*s, x, 2.0);
    if (auto const *t = std::get_if<t2s_holder>(&e)) {
      tensor_to_scalar_evaluator<double> ev;
      ev.set(A, identity_data());
      ev.set_scalar(x, 2.0);
      return ev.apply(*t);
    }
    // the entry (0,0) of a tensor, where A is 1
    tensor_evaluator<double> ev;
    ev.set(A, identity_data());
    ev.set_scalar(x, 2.0);
    auto const value = ev.apply(std::get<tensor_holder>(e));
    if (!value)
      return std::nullopt;
    return value->raw_data()[0];
  }

  // NaN where C gives NaN, the same inf, else the value up to the rounding
  // that an exact number avoids.
  static bool same_value(double got, double want, double scale) {
    if (std::isnan(want) || std::isinf(want))
      return std::isnan(want) ? std::isnan(got) : got == want;
    return std::abs(got - want) <= 1e-12 * std::max(std::abs(want), scale);
  }

  static std::string listed(std::vector<valued> const &ops) {
    std::string set;
    for (auto const &o : ops)
      set += std::visit([](auto e) { return str(e); }, o.first) + ", ";
    return set;
  }

  int differing = 0, out_of_range = 0, sets = 0, wrong_values = 0;
  std::map<std::string, int> by_family;
  std::vector<std::string> first, wrong;

  // One set: its forms over every order and bracketing, and its C values.
  void check(std::string const &what, std::vector<valued> const &ops, char op,
             auto const &wrap) {
    std::vector<std::size_t> order(ops.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::set<std::string> forms;
    std::set<std::string> c_values;
    std::vector<valued> built;
    do {
      std::vector<valued> ordered;
      for (auto const i : order)
        ordered.push_back(ops[i]);
      for (auto &b : bracketings(ordered, op)) {
        forms.insert(groupings::form(wrap(b.first)));
        c_values.insert(std::isnan(b.second) ? "nan"
                                             : std::to_string(b.second));
        built.push_back(std::move(b));
      }
    } while (std::ranges::next_permutation(order).found);
    ++sets;
    if (c_values.size() > 1) {
      out_of_range += forms.size() > 1;
      return;
    }
    if (forms.size() > 1) {
      ++differing;
      ++by_family[what];
      if (first.size() < 6)
        first.push_back(what + " of " + listed(ops) + *forms.begin() + " | " +
                        *forms.rbegin());
    }
    double scale = 0.0;
    for (auto const &o : ops)
      if (std::isfinite(o.second))
        scale = std::max(scale, std::abs(o.second));
    for (auto const &[e, want] : built)
      if (auto const got = value(e); got && !same_value(*got, want, scale)) {
        ++wrong_values;
        if (wrong.size() < 6)
          wrong.push_back(what + " of " + listed(ops) + groupings::form(e) +
                          " is " + std::to_string(*got) + ", not " +
                          std::to_string(want));
      }
  }

  // count sets of three operands from pool, each lifted into its operand,
  // and the symbol if it is valid. The draw takes the raw output of the
  // engine, so it is one on every platform.
  void run(std::string const &what, char op,
           std::vector<scalar_holder> const &pool, operand const &symbol,
           double symbol_value, int count, auto const &wrap, auto const &lift) {
    std::mt19937 draw(741);
    for (int s = 0; s < count; ++s) {
      std::vector<valued> ops;
      for (int i = 0; i < 3; ++i) {
        auto const &n = pool[draw() % pool.size()];
        ops.emplace_back(lift(n), eval(n));
      }
      if (std::visit([](auto const &e) { return e.is_valid(); }, symbol))
        ops.emplace_back(symbol, symbol_value);
      check(what, ops, op, wrap);
    }
  }
};

} // namespace nonfinite_test

// Numbers, inf, NaN and zeros beside them have one form whatever the order
// and bracketing they come in, in a sum and a product of each domain, and
// that form has the value C computes. Only where C itself gives values that
// depend on the grouping may the forms differ (#772 policy, out of range).
TEST(NonFiniteNumber, NumbersHaveOneFormInEveryGrouping) {
  using namespace nonfinite_test;
  using operand = grouping_sweep::operand;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  // 3*2^61: its sums and products leave the 64-bit range in both signs.
  std::int64_t const big = std::int64_t{3} << 61;
  std::vector<scalar_holder> const products{
      c(inf),   c(-inf), c(nan), c(1e308), c(-1e308),
      c(1e300), c(2),    c(-2),  c(-1),    c(big)};
  std::vector<scalar_holder> const sums{c(inf), c(-inf), c(nan), c(1e308),
                                        c(big), c(-big), c(2),   c(-2),
                                        c(3),   c(-1)};
  // A zero next to a power that is not real is kept, and so is its product.
  auto const root = pow(c(-0.5), c(rational_t{1, 2}));
  std::vector<scalar_holder> const zeros{c(0),  c(0.0), root,   c(2),
                                         c(-2), c(inf), c(nan), c(1e308)};
  // Small values that do not round or underflow (powers of two), a zero of
  // each sign, and exact rationals whose sums can leave the 64-bit range.
  double const tiny = std::ldexp(1.0, -340);
  std::vector<scalar_holder> const tiny_products{
      c(tiny), c(-tiny), c(-0.0), c(inf), c(nan), c(2), c(-1)};
  std::vector<scalar_holder> const tiny_sums{c(tiny), c(-tiny), c(-0.0),
                                             c(inf),  c(nan),   c(1e308)};
  std::int64_t const p31 = std::int64_t{1} << 31;
  std::vector<scalar_holder> const rationals{c(rational_t{-1, p31}),
                                             c(rational_t{-1, 4 * p31 + 1}),
                                             c(rational_t{1, p31})};
  // Numbers for tensor sums n*A.
  std::vector<scalar_holder> const tensor_sums{
      c(inf), c(-inf), c(nan), c(1e308), c(big), c(2), c(-3), c(tiny)};
  // Negated zero products, kept or not, and the -1 that negates them.
  std::vector<scalar_holder> const negated_zeros{
      -(c(0.0) * root), -(c(0) * c(inf)), c(0), root, c(-1), c(inf)};
  auto const same = [](operand const &e) { return e; };
  auto const of_sign = [](operand const &e) -> operand {
    return sign(std::get<scalar_holder>(e));
  };
  auto const as_is = [](scalar_holder const &n) -> operand { return n; };
  auto const times_A = [&A](scalar_holder const &n) -> operand {
    return n * A;
  };
  auto const wx = domain_traits<tensor_to_scalar_expression>::from_scalar(x);
  grouping_sweep g;
  g.x = x;
  g.A = A;
  for (auto const &[what, pool, op] :
       {std::tuple{"product", products, '*'}, std::tuple{"sum", sums, '+'},
        std::tuple{"zero product", zeros, '*'},
        std::tuple{"tiny product", tiny_products, '*'},
        std::tuple{"tiny sum", tiny_sums, '+'},
        std::tuple{"rational sum", rationals, '+'},
        std::tuple{"negated zero product", negated_zeros, '*'}}) {
    std::string const w = what;
    g.run("scalar " + w, op, pool, scalar_holder{}, 0.0, 40, same, as_is);
    g.run("scalar " + w + " with x", op, pool, x, 2.0, 40, same, as_is);
    g.run("t2s " + w, op, pool, trace(A), 3.0, 40, same, as_is);
    g.run("t2s " + w + " with wrapped x", op, pool, wx, 2.0, 40, same, as_is);
    if (op == '*')
      g.run("tensor " + w, op, pool, A, 1.0, 40, same, as_is);
  }
  g.run("tensor sum", '+', tensor_sums, tensor_holder{}, 0.0, 40, same,
        times_A);
  g.run("sign of a zero product", '*', zeros, x, 2.0, 40, of_sign, as_is);
  auto const report = [](std::vector<std::string> const &lines) {
    std::string s;
    for (auto const &l : lines)
      s += l + "\n";
    return s;
  };
  // No set has forms that differ though C gives one value: a kept zero keeps
  // the same factors in every grouping, 0*sqrt(-0.5) for 0*x*sqrt(-0.5).
  EXPECT_EQ(g.differing, 0) << "of " << g.sets << " sets, first:\n"
                            << report(g.first) << [&g] {
                                 std::string s;
                                 for (auto const &[w, n] : g.by_family)
                                   s += w + ": " + std::to_string(n) + "\n";
                                 return s;
                               }();
  // Sets whose C values depend on the grouping and whose forms differ (#772
  // policy, out of range); the bound only goes down.
  EXPECT_LE(g.out_of_range, 0) << "out of range";
  EXPECT_EQ(g.wrong_values, 0) << report(g.wrong);
}

// A base that underflows as a double keeps its sign, and an exponent that
// underflows or passes 2^53 is not read as an integer: a power of numbers
// that is not real keeps the zero beside it in every domain.
TEST(NonFiniteNumber, ZeroKeepsAPowerOfNumbersPastTheRangeOfADouble) {
  using namespace nonfinite_test;
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const tiny = pow(c(3), c(-100000));
  auto const other = pow(c(2), c(-100000));
  auto const huge = pow(c(2), c(60));
  using t2s = domain_traits<tensor_to_scalar_expression>;
  auto const dropped = [&](scalar_holder const &p) {
    bool const scalar = is_number(c(0) * p) && is_number(p - p);
    bool const t2s_ = t2s::try_numeric(c(0) * (t * p)).has_value() &&
                      t2s::try_numeric(t * p - t * p).has_value();
    bool const tensor_ = is_same<tensor_zero>(c(0) * (p * A)) &&
                         is_same<tensor_zero>(p * A - p * A);
    EXPECT_EQ(scalar, t2s_) << str(p);
    EXPECT_EQ(scalar, tensor_) << str(p);
    return scalar || t2s_ || tensor_;
  };
  auto const one = c(1);
  auto const r2 = sqrt(c(2));
  auto const r3 = sqrt(c(3));
  auto const p53 = pow(c(2), c(53));
  auto const p3 = pow(c(3), huge);
  for (auto const &p :
       {pow(tiny - other, c(0.5)), sqrt(c(-1e-200) * tiny),
        pow(c(-2), (huge + one) / c(2)), pow(c(-2), tiny), pow(-tiny, c(0.5)),
        pow(c(-2), r2 * tiny), pow(c(-2), r2 * huge),
        // an exponent is an integer by its structure, not by its double
        pow(c(-2), one + tiny), pow(c(-2), c(2) - tiny),
        pow(c(-2), -one - tiny), pow(c(-2), c(3) * (one + tiny)),
        pow(c(-2), one + tiny * tiny), pow(c(-2), p53 - one + tiny),
        pow(-r3, one + tiny), pow(one - r3, one + tiny),
        pow(c(-2), one + r2 * tiny), pow(c(-2), one + r2 * pow(c(2), c(-2000))),
        pow(c(-2), one + r2 / huge), pow(c(-2), one + c(1e-200) * tiny),
        // the sign of a sum of underflowed parts is not known
        sqrt(c(1e-200) * tiny + c(1e-200) * other)})
    EXPECT_FALSE(dropped(p)) << str(p);
  // the sign of an odd power past 2^53 comes from the exact exponent
  EXPECT_FALSE(dropped(sqrt(pow(-r3 / c(2), huge + one))));
  // real powers still drop
  auto const half = c(scalar_number{1, 2});
  for (auto const &p :
       {sqrt(c(2)), pow(c(2), half), tiny, pow(c(2), tiny), pow(c(-2), huge),
        pow(c(2), (huge + one) / c(2)), sqrt(r2 * tiny),
        sqrt(pow(-r3 / c(2), huge)), sqrt(pow(one - r3, p53 + c(2))),
        sqrt(pow(one - r3, huge)),
        // unfolded powers of integers are integers
        pow(c(-2), pow(c(2), huge)), pow(c(-2), p3), pow(c(-2), p53 * p3),
        pow(c(-2), pow(c(2), c(100)) + p3), pow(c(-2), pow(c(-2), p53 + one))})
    EXPECT_TRUE(dropped(p)) << str(p);
}

// A function of inf or NaN is a number: the C result where the function has a
// value at inf, NaN for NaN. Outside the real domain it stays.
TEST(NonFiniteNumber, FunctionsOfInfOrNaNAreTheirCResult) {
  using namespace nonfinite_test;
  using t2s_traits = domain_traits<tensor_to_scalar_expression>;
  auto const value = [](scalar_holder const &e) {
    auto const v = domain_traits<scalar_expression>::try_numeric(e);
    EXPECT_TRUE(v && !is_exact(*v)) << str(e);
    auto const *d = v ? std::get_if<double>(&v->raw()) : nullptr;
    return d ? *d : 0.0;
  };
  auto const same = [](double got, double want, std::string const &what) {
    EXPECT_TRUE(std::bit_cast<std::uint64_t>(got) ==
                    std::bit_cast<std::uint64_t>(want) ||
                (std::isnan(got) && std::isnan(want)))
        << what << ": " << got << " against " << want;
  };
  same(value(sin(c(inf))), std::sin(inf), "sin(inf)");
  same(value(cos(c(-inf))), std::cos(-inf), "cos(-inf)");
  same(value(tan(c(inf))), std::tan(inf), "tan(inf)");
  same(value(exp(c(inf))), inf, "exp(inf)");
  same(value(exp(c(-inf))), 0.0, "exp(-inf)");
  same(value(atan(c(inf))), std::atan(inf), "atan(inf)");
  same(value(atan(c(-inf))), std::atan(-inf), "atan(-inf)");
  same(value(log(c(inf))), inf, "log(inf)");
  same(value(sqrt(c(inf))), inf, "sqrt(inf)");
  same(value(sinh(c(-inf))), -inf, "sinh(-inf)");
  same(value(cosh(c(-inf))), inf, "cosh(-inf)");
  same(value(tanh(c(inf))), 1.0, "tanh(inf)");
  same(value(asinh(c(-inf))), -inf, "asinh(-inf)");
  same(value(acosh(c(inf))), inf, "acosh(inf)");
  same(value(hypot1(c(-inf))), inf, "hypot1(-inf)");
  for (auto const &e : {sin(c(nan)), exp(c(nan)), log(c(nan)), sqrt(c(nan)),
                        asin(c(nan)), acosh(c(nan)), atanh(c(nan))}) {
    EXPECT_EQ(str(e), "nan");
    EXPECT_EQ(e, c(nan));
  }
  EXPECT_EQ(str(c(0.0) / pow(sin(c(inf)), c(3))), "nan");
  // outside the real domain there is no value: these stay
  for (auto const &e : {asin(c(inf)), acos(c(-inf)), log(c(-inf)),
                        sqrt(c(-inf)), acosh(c(-inf)), atanh(c(inf))})
    EXPECT_FALSE(is_number(e)) << str(e);
  EXPECT_EQ(str(asin(c(inf))), "asin(inf)");
  // the tensor-to-scalar functions alike
  auto const tc = [](double v) { return t2s_traits::make_constant(v); };
  EXPECT_EQ(exp(tc(inf)), tc(inf));
  EXPECT_EQ(exp(tc(-inf)), tc(0.0));
  EXPECT_EQ(str(sinh(tc(nan))), "nan");
  EXPECT_EQ(tanh(tc(-inf)), tc(-1.0));
  EXPECT_FALSE(t2s_traits::try_numeric(log(tc(-inf))));
  EXPECT_FALSE(t2s_traits::try_numeric(atanh(tc(-inf))));
}

} // namespace numsim::cas

#endif // NONFINITENUMBERTEST_H
