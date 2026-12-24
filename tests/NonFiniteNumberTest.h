#ifndef NONFINITENUMBERTEST_H
#define NONFINITENUMBERTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "numsim_cas/tensor/visitors/tensor_evaluator.h"
#include "numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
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

// A fold whose result is not finite is not done; the kept operation has the
// IEEE value of the expression.
TEST(NonFiniteNumber, OverflowingFoldsStaySymbolic) {
  using namespace nonfinite_test;
  auto const power = pow(c(10), c(400));
  auto const square = c(1e300) * c(1e300);
  auto const cancelled = c(1e300) * c(1e300) - c(1e300) * c(1e300);
  auto const quotient = c(1e300) / c(1e-300);
  auto const sum = c(1e308) + c(1e308);
  auto const dropped = c(0.0) * asin(pow(c(-1), c(-1) / c(2)));
  for (auto const &[name, e, want] :
       std::vector<std::tuple<std::string, scalar_holder, double>>{
           {"pow(10,400)", power, std::pow(10.0, 400.0)},
           {"1e300*1e300", square, 1e300 * 1e300},
           {"1e300*1e300-1e300*1e300", cancelled,
            1e300 * 1e300 - 1e300 * 1e300},
           {"1e300/1e-300", quotient, 1e300 / 1e-300},
           {"1e308+1e308", sum, 1e308 + 1e308},
           {"0.0*asin(pow(-1,-1/2))", dropped,
            0.0 * std::asin(std::pow(-1.0, -0.5))}}) {
    EXPECT_FALSE(is_number(e)) << name << " gave " << str(e);
    EXPECT_FALSE(shows_nonfinite(e)) << name;
    expect_ieee(eval(e), want, name);
  }
}

// An exact value that a double cannot hold is not folded to 0 or inf.
TEST(NonFiniteNumber, ExactValuesAreNotLostToADouble) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  EXPECT_TRUE(is_same<scalar_one>(pow(c(10), c(400)) * pow(c(10), c(-400))));
  auto const small = pow(c(10), c(-400)) * x;
  EXPECT_TRUE(contains_expression(small, x)) << str(small);
  EXPECT_FALSE(is_same<scalar_zero>(small));
  std::int64_t const big = std::int64_t{1} << 62;
  auto const difference = c(rational_t{1, big}) - c(rational_t{1, big + 1});
  EXPECT_FALSE(is_number(difference)) << str(difference);
  // 3*2^61: its sums and products leave the 64-bit range in both signs.
  std::int64_t const big3 = std::int64_t{3} << 61;
  auto const difference3 = c(rational_t{1, big3}) - c(rational_t{1, big3 + 1});
  EXPECT_FALSE(is_number(difference3)) << str(difference3);

  // A kept exact fold is the real number it stands for.
  auto const p = pow(c(10), c(400));
  EXPECT_TRUE(is_same<scalar_zero>(c(0) * p)) << str(c(0) * p);
  EXPECT_TRUE(is_same<scalar_zero>(p - p)) << str(p - p);
  EXPECT_EQ((x + p) - p, x) << str((x + p) - p);
  EXPECT_EQ((x + p) + (-p), x) << str((x + p) + (-p));
  EXPECT_TRUE(is_same<scalar_one>(p / p)) << str(p / p);

  // A double times a kept exact fold is judged by its real value, 1e100.
  auto const q = c(1e-300) * p;
  EXPECT_TRUE(is_same<scalar_zero>(c(0) * q)) << str(c(0) * q);
  EXPECT_TRUE(is_same<scalar_zero>(q - q)) << str(q - q);

  // An exact product past the 64-bit range stays exact, so a + 1 - a is 1.
  auto const a = c(std::int64_t{1} << 62) * c(4);
  EXPECT_FALSE(is_number(a)) << str(a);
  EXPECT_TRUE(is_same<scalar_one>((a + c(1)) - a)) << str((a + c(1)) - a);
  EXPECT_EQ(((a + c(1)) - a) * x, x) << str(((a + c(1)) - a) * x);
}

// (1e300*1e300)*T keeps its factors in the scalar, the tensor-to-scalar and
// the tensor domain.
TEST(NonFiniteNumber, OverflowingCoefficientsStaySymbolic) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  auto const k = c(1e300) * c(1e300);
  double const kv = 1e300 * 1e300;

  auto const s = k * x;
  EXPECT_FALSE(shows_nonfinite(s)) << str(s);
  expect_ieee(eval(s, x, 2.0), kv * 2.0, "k*x");
  auto const s2 = c(1e200) * (c(1e200) * x);
  EXPECT_FALSE(shows_nonfinite(s2)) << str(s2);

  auto const t = k * trace(A);
  EXPECT_FALSE(shows_nonfinite(t)) << str(t);
  expect_ieee(eval(t, A), kv * 3.0, "k*tr(A)");
  auto const t2 = (c(1e200) * trace(A)) * c(1e200);
  EXPECT_FALSE(shows_nonfinite(t2)) << str(t2);
  expect_ieee(eval(t2, A), 1e200 * 3.0 * 1e200, "(1e200*tr(A))*1e200");

  auto const T = k * A;
  EXPECT_FALSE(shows_nonfinite(T)) << str(T);
  expect_ieee(T, A, [&](double a) { return kv * a; }, "k*A");

  // Kept number terms join again once they fold.
  auto const joined = (((x + c(1e308)) + c(1e308)) - c(1e308)) - c(1e308);
  EXPECT_EQ(joined, x) << str(joined);

  // The kept factor is not cancelled either.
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
        [&](double) { return v * 0.0; }, "c*0{2}" + at);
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

// A sum counts its number terms on every path that changes its children, so
// the count is exact; hash and == do not read it.
TEST(NonFiniteNumber, SumsCountTheirNumberTerms) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto const a = c(rational_t{-1, std::int64_t{1} << 31});
  auto const b = -c(inf);
  auto const n = std::make_shared<scalar_add>();
  n->push_back(x);
  n->push_back(a);
  EXPECT_EQ(n->number_terms(), 1u);
  n->emplace_term(b, b);
  EXPECT_EQ(n->number_terms(), 2u);
  n->emplace_term(b, b); // already there: not inserted
  EXPECT_EQ(n->number_terms(), 2u);
  n->merge_or_insert(y);
  n->merge_or_insert(c(2) * x); // combines with x
  EXPECT_EQ(n->number_terms(), 2u);
  n->erase_term(a);
  EXPECT_EQ(n->number_terms(), 1u);
  n->erase_term(a); // not there
  EXPECT_EQ(n->number_terms(), 1u);
  n->erase_term(n->symbol_map().find(b));
  EXPECT_EQ(n->number_terms(), 0u);
  n->push_back(a);
  n->push_back(b);

  // A copy counts as its source; a move takes the count from an unsealed
  // source, and a sealed one keeps its children and count.
  scalar_add copy{std::as_const(*n)};
  EXPECT_EQ(copy.number_terms(), 2u);
  scalar_add moved{std::move(copy)};
  EXPECT_EQ(moved.number_terms(), 2u);
  EXPECT_EQ(copy.number_terms(), 0u); // NOLINT(bugprone-use-after-move)
  auto h = make_expression<scalar_add>(std::as_const(*n));
  detail::mark_operand(h);
  scalar_add from_sealed{std::move(h.get<scalar_add>())};
  EXPECT_EQ(from_sealed.number_terms(), 2u);
  EXPECT_EQ(h.get<scalar_add>().number_terms(), 2u);

  auto terms = n->symbol_map();
  n->clear_terms();
  EXPECT_EQ(n->number_terms(), 0u);
  n->set_terms(terms);
  EXPECT_EQ(n->number_terms(), 2u);

  // A product does not count; a t2s sum counts wrapped and negated numbers.
  auto const m = std::make_shared<scalar_mul>();
  m->push_back(c(inf));
  EXPECT_EQ(m->number_terms(), 0u);
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = std::make_shared<tensor_to_scalar_add>();
  t->push_back(trace(A));
  t->push_back(domain_traits<tensor_to_scalar_expression>::from_scalar(a));
  t->push_back(-domain_traits<tensor_to_scalar_expression>::from_scalar(
      c(rational_t{1, 3}) * c(inf)));
  EXPECT_EQ(t->number_terms(), 1u);
  t->push_back(make_expression<tensor_to_scalar_negative>(
      domain_traits<tensor_to_scalar_expression>::from_scalar(c(1e300))));
  EXPECT_EQ(t->number_terms(), 2u);

  // The count is not part of the form.
  auto const with = make_expression<scalar_add>(std::as_const(*n));
  auto plain = make_expression<scalar_add>();
  plain.get<scalar_add>().set_terms(terms);
  EXPECT_EQ(with, plain);
  EXPECT_EQ(with.get().hash_value(), plain.get().hash_value());
}

// The number terms a sum holds are found exactly, also for rationals, whose
// sum can leave the 64-bit range in the denominator where twice one of them
// does not: (x + a) + t holds the term t.
TEST(NonFiniteNumber, RationalNumberTermsAreFound) {
  using namespace nonfinite_test;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 3, 2);
  std::int64_t const p31 = std::int64_t{1} << 31;
  auto const a = c(rational_t{-1, p31});
  auto const t = c(rational_t{-1, 4 * p31 + 1});
  auto const s = (x + a) + t;
  ASSERT_TRUE(is_same<scalar_add>(s)) << str(s);
  EXPECT_EQ(s.get<scalar_add>().number_terms(), 1u) << str(s);
  EXPECT_EQ(s + (-a), x + t) << str(s + (-a)) << " | " << str(x + t);
  EXPECT_EQ((s + (-a)).get().hash_value(), (x + t).get().hash_value());
  auto const u = trace(A);
  EXPECT_EQ(((u + a) + t) + (-a), u + t);
}

// A sum whose coefficient does not fold with itself, such as -1e308, and that
// holds negated terms is not searched for a number term on `sum + 1`, so
// building it takes linear time. Counted, not timed.
TEST(NonFiniteNumber, ALargeCoefficientDoesNotOpenTheSearch) {
  using namespace nonfinite_test;
  constexpr int n = 2000;
  scalar_holder s = c(-1e308);
  for (int i = 0; i < n; ++i) {
    auto const xi = make_expression<scalar>("x" + std::to_string(i));
    s = i % 3 == 0 ? std::move(s) - xi : std::move(s) + xi;
  }
  ASSERT_TRUE(is_same<scalar_add>(s)) << str(s);
  EXPECT_TRUE(s.get<scalar_add>().may_hold<scalar_negative>());
  counting_scalar_traits::lookups = 0;
  for (int i = 0; i < n; ++i)
    s = detail::fold_constant_into_add_coeff<counting_scalar_traits>(
        std::move(s), scalar_number{1});
  EXPECT_EQ(s.get<scalar_add>().size(), std::size_t(n));
  EXPECT_LE(counting_scalar_traits::lookups, std::size_t(4 * n));
}

// Kept numbers that come one at a time join with a number of tries linear in
// how many are kept, not quadratic: the kept ones do not join with each other.
// Counted, not timed.
TEST(NonFiniteNumber, ManyKeptNumbersJoinInQuadraticTotal) {
  using namespace nonfinite_test;
  constexpr std::size_t n = 800;
  std::size_t tries = 0;
  auto const counted = [&tries](auto join) {
    return [&tries, join](scalar_number const &a, scalar_number const &b) {
      ++tries;
      return join(a, b);
    };
  };
  // Distinct exact integers past 2^62, whose sums leave the 64-bit range.
  detail::counted_numbers sum;
  for (std::size_t i = 0; i < n; ++i) {
    auto const clean = sum.size();
    sum.emplace_back(scalar_number{(std::int64_t{1} << 62) + std::int64_t(i)},
                     1);
    detail::join_all(sum, counted(detail::sum_join{}), clean);
  }
  EXPECT_EQ(sum.size(), n);
  EXPECT_LE(tries, n * n);
  // Distinct magnitudes near 1e200, whose products overflow.
  tries = 0;
  detail::counted_numbers product;
  for (std::size_t i = 0; i < n; ++i) {
    auto const clean = product.size();
    product.emplace_back(scalar_number{1e200 * (1.0 + double(i) / n)}, 1);
    detail::join_all(product, counted(detail::product_join{}), clean);
  }
  EXPECT_EQ(product.size(), n);
  EXPECT_LE(tries, n * n);

  // The same sum built by the operators, as a check of the result.
  scalar_holder e = c((std::int64_t{1} << 62));
  for (std::size_t i = 1; i < 200; ++i)
    e = std::move(e) + c((std::int64_t{1} << 62) + std::int64_t(i));
  ASSERT_TRUE(is_same<scalar_add>(e)) << str(e);
  EXPECT_EQ(e.get<scalar_add>().number_terms(), 199u);
}

// A kept zero product has no sign: unary minus leaves it as the product with
// a negated operand does, in every domain.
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

namespace nonfinite_test {

// Sums and products of a few numbers that do not all fold, with at most one
// symbol, built in every order and every bracketing.
struct grouping_sweep {
  using operand = std::variant<scalar_holder, t2s_holder, tensor_holder>;

  static operand apply(char op, operand const &a, operand const &b) {
    return std::visit(
        [op](auto const &l, auto const &r) -> operand {
          using L = std::decay_t<decltype(l)>;
          using R = std::decay_t<decltype(r)>;
          constexpr int tensors = std::is_same_v<L, tensor_holder> +
                                  std::is_same_v<R, tensor_holder>;
          if constexpr (tensors != 1) {
            if (op == '+')
              return l + r;
          }
          if constexpr (tensors < 2)
            if (op == '*')
              return l * r;
          throw std::logic_error("no such operation of these operands");
        },
        a, b);
  }

  // A double with an exponent of its own, so a value past the double range
  // in a partial product or sum is still the real number it stands for.
  struct wide {
    double m = 0.0;
    long e = 0;
    static wide of(double v) {
      wide w{v, 0};
      if (std::isfinite(v) && v != 0.0) {
        int k = 0;
        w.m = std::frexp(v, &k);
        w.e = k;
      }
      return w;
    }
    [[nodiscard]] bool plain() const { return !std::isfinite(m) || m == 0.0; }
    [[nodiscard]] double value() const {
      return plain() ? m : std::ldexp(m, int(std::clamp(e, -5000L, 5000L)));
    }
    [[nodiscard]] wide scaled(long k) const {
      auto w = of(m);
      w.e += e + k;
      return w;
    }
    friend wide operator*(wide const &a, wide const &b) {
      if (!std::isfinite(a.m) || !std::isfinite(b.m))
        return of(a.value() * b.value());
      return of(a.m * b.m).scaled(a.e + b.e);
    }
    friend wide operator+(wide const &a, wide const &b) {
      if (a.m == 0.0 && std::isfinite(b.m))
        return b;
      if (b.m == 0.0 && std::isfinite(a.m))
        return a;
      if (a.plain() || b.plain())
        return of(a.value() + b.value());
      auto const top = std::max(a.e, b.e);
      auto const at = [top](wide const &w) {
        return std::ldexp(w.m, int(std::max(w.e - top, -2000L)));
      };
      return of(at(a) + at(b)).scaled(top);
    }
  };

  // An operand with the real value of the expression it was built as.
  using valued = std::pair<operand, wide>;

  // Every bracketing of ops in their order.
  static std::vector<valued> bracketings(std::vector<valued> const &ops,
                                         char op) {
    if (ops.size() == 1)
      return ops;
    std::vector<valued> out;
    for (std::size_t k = 1; k < ops.size(); ++k) {
      auto const left = bracketings({ops.begin(), ops.begin() + long(k)}, op);
      auto const right = bracketings({ops.begin() + long(k), ops.end()}, op);
      for (auto const &[l, lv] : left)
        for (auto const &[r, rv] : right)
          out.emplace_back(apply(op, l, r), op == '+' ? lv + rv : lv * rv);
    }
    return out;
  }

  // The value at x = 2 and A = I, so tr(A) = 3; a tensor is not evaluated.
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
    return std::nullopt;
  }

  // The value of the direct double evaluation, up to rounding that a kept
  // exact number avoids: NaN where it is NaN, the same inf, else close to
  // the value or, in a sum, to the largest operand.
  static bool same_value(double got, double want, double scale) {
    if (std::isnan(want) || std::isinf(want))
      return std::isnan(want) ? std::isnan(got) : got == want;
    return std::abs(got - want) <= 1e-12 * std::max(std::abs(want), scale);
  }

  // NaN is not == to itself, so a form is its print and its hash.
  static std::string form(operand const &e) {
    return std::visit(
        [](auto e) {
          return str(e) + " #" + std::to_string(e.get().hash_value());
        },
        e);
  }

  static std::string listed(std::vector<valued> const &ops) {
    std::string set;
    for (auto const &o : ops)
      set += std::visit([](auto e) { return str(e); }, o.first) + ", ";
    return set;
  }

  // The forms of one set of operands over every order and bracketing; each
  // built expression has its value when values is set.
  std::vector<std::string> forms(std::vector<valued> ops, char op,
                                 auto const &wrap, bool values) {
    double scale = 0.0;
    if (op == '+')
      for (auto const &o : ops)
        if (std::isfinite(o.second.value()))
          scale = std::max(scale, std::abs(o.second.value()));
    std::vector<std::size_t> order(ops.size());
    for (std::size_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::vector<std::string> out;
    do {
      std::vector<valued> ordered;
      for (auto const i : order)
        ordered.push_back(ops[i]);
      std::vector<valued> built;
      try {
        built = bracketings(ordered, op);
      } catch (std::exception const &ex) {
        built.clear();
        out.push_back(std::string{"throws "} + ex.what());
      }
      for (auto const &[e, want] : built) {
        if (auto const got = values ? value(e) : std::nullopt;
            got && !same_value(*got, want.value(), scale)) {
          ++wrong_values;
          if (wrong.size() < 6)
            wrong.push_back(family + " of " + listed(ops) + form(e) + " is " +
                            std::to_string(*got) + ", not " +
                            std::to_string(want.value()));
        }
        if (auto const f = form(wrap(e));
            std::ranges::find(out, f) == out.end())
          out.push_back(f);
      }
    } while (std::ranges::next_permutation(order).found);
    return out;
  }

  // sets of n operands drawn from pool, plus the symbol if it is valid; the
  // draw takes the raw output of the engine, so it is one on every platform.
  int differing = 0, sets = 0, wrong_values = 0;
  std::string family;
  std::map<std::string, int> by_family;
  std::vector<std::string> first, wrong;

  // A pool entry is lifted into the operand it stands for, n*A for a tensor
  // sum; symbol_value is the value of the symbol.
  void run(std::string const &what, char op,
           std::vector<scalar_holder> const &pool, operand const &symbol,
           double symbol_value, int count, auto const &wrap, auto const &lift,
           bool values) {
    std::mt19937 draw(741);
    family = what;
    for (int s = 0; s < count; ++s) {
      std::vector<valued> ops;
      for (int i = 0; i < 3; ++i) {
        auto const &n = pool[draw() % pool.size()];
        ops.emplace_back(lift(n), wide::of(eval(n)));
      }
      if (std::visit([](auto const &e) { return e.is_valid(); }, symbol))
        ops.emplace_back(symbol, wide::of(symbol_value));
      auto const f = forms(ops, op, wrap, values);
      ++sets;
      if (f.size() > 1) {
        ++differing;
        ++by_family[what];
        if (first.size() < 6) {
          std::string set;
          for (auto const &o : ops)
            set += std::visit([](auto e) { return str(e); }, o.first) + ", ";
          first.push_back(what + " of " + set + f[0] + " | " + f[1]);
        }
      }
    }
  }
};

} // namespace nonfinite_test

// Kept numbers have one form whatever the order and bracketing they come in,
// in a sum and in a product of each domain. The pools leave out sets whose
// partial folds differ in value (rounding, or two large numbers that each
// fold with a third but not with each other): their forms differ by value.
TEST(NonFiniteNumber, KeptFormsDoNotDependOnGrouping) {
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
  std::vector<scalar_holder> const zeros{c(0),  c(0.0), root,    c(2),
                                         c(-2), c(inf), c(1e308)};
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
  // Positive numbers for tensor sums n*A: the sign of a kept sum that a
  // negated term brings is the sign rule's (#742).
  std::vector<scalar_holder> const positive_sums{
      c(inf), c(nan), c(1e308), c(big), c(2), c(3), c(tiny)};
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
    g.run("scalar " + w, op, pool, scalar_holder{}, 0.0, 40, same, as_is, true);
    g.run("scalar " + w + " with x", op, pool, x, 2.0, 40, same, as_is, true);
    g.run("t2s " + w, op, pool, trace(A), 3.0, 40, same, as_is, true);
    g.run("t2s " + w + " with wrapped x", op, pool, wx, 2.0, 40, same, as_is,
          true);
    if (op == '*')
      g.run("tensor " + w, op, pool, A, 0.0, 40, same, as_is, false);
  }
  g.run("tensor sum", '+', positive_sums, tensor_holder{}, 0.0, 40, same,
        times_A, false);
  g.run("sign of a zero product", '*', zeros, x, 2.0, 40, of_sign, as_is,
        false);
  auto const report = [&g] {
    std::string s;
    for (auto const &[w, n] : g.by_family)
      s += w + ": " + std::to_string(n) + "\n";
    for (auto const &f : g.first)
      s += f + "\n";
    return s;
  };
  EXPECT_EQ(g.differing, 0) << "of " << g.sets << " sets, first:\n" << report();
  EXPECT_EQ(g.wrong_values, 0) << [&g] {
    std::string s;
    for (auto const &f : g.wrong)
      s += f + "\n";
    return s;
  }();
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

} // namespace numsim::cas

#endif // NONFINITENUMBERTEST_H
