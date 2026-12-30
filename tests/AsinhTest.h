#ifndef ASINHTEST_H
#define ASINHTEST_H

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <numsim_tenscas/scalar/scalar_diff.h>
#include <numsim_tenscas/scalar/scalar_operands.h>
#include <numsim_tenscas/scalar/scalar_program.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/scalar/visitors/scalar_limit_visitor.h>
#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#endif

namespace numsim::tenscas {

namespace asinh_test {
inline double at(expression_holder<scalar_expression> const &e,
                 expression_holder<scalar_expression> const &x, double v) {
  scalar_evaluator<double> ev;
  ev.set(x, v);
  return ev.apply(e);
}

// The points of #487: both signs of small, moderate, large and huge
// arguments, the infinities and NaN.
inline std::vector<double> asinh_points() {
  constexpr double inf = std::numeric_limits<double>::infinity();
  std::vector<double> v;
  for (double m : {1e-8, 1.0, 1e3, 1e8, 1e154, inf}) {
    v.push_back(m);
    v.push_back(-m);
  }
  v.push_back(std::numeric_limits<double>::quiet_NaN());
  return v;
}

inline double asinh_slope(double v) { return 1.0 / std::sqrt(v * v + 1.0); }

// got equals want to a few ulps; NaN matches NaN and infinities match exactly.
inline ::testing::AssertionResult same_value(double got, double want) {
  if (std::isnan(want) ? std::isnan(got)
      : std::isinf(want)
          ? got == want
          : std::abs(got - want) <=
                4 * std::numeric_limits<double>::epsilon() * std::abs(want))
    return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure() << got << " != " << want;
}

// mpmath at 60 digits, rounded to double:
// {x, 1/sqrt(x^2 + 1), x/sqrt(x^2 + 1), sqrt(x^2 + 1)}. The rows from 1.5e154
// on lie above sqrt(DBL_MAX), where x^2 overflows.
struct hypot1_row {
  double x, inv, ratio, value;
};
inline std::vector<hypot1_row> const &hypot1_rows() {
  static std::vector<hypot1_row> const rows{
      {1e-08, 1.0, 1e-08, 1.0},
      {0.5, 0.8944271909999159, 0.4472135954999579, 1.118033988749895},
      {1.0, 0.7071067811865476, 0.7071067811865476, 1.4142135623730951},
      {1000.0, 0.000999999500000375, 0.999999500000375, 1000.000499999875},
      {100000000.0, 1e-08, 1.0, 100000000.0},
      {1e+154, 1e-154, 1.0, 1e+154},
      {1.5e+154, 6.6666666666666665e-155, 1.0, 1.5e+154},
      {3e+170, 3.3333333333333334e-171, 1.0, 3e+170},
      {1e+200, 1e-200, 1.0, 1e+200},
      {7e+250, 1.4285714285714286e-251, 1.0, 7e+250},
      {1e+300, 1e-300, 1.0, 1e+300},
      {1.7976931348623157e+308, 5.562684646268003e-309, 1.0,
       1.7976931348623157e+308}};
  return rows;
}

// got is within 4 ulps of want, also for a subnormal want.
inline ::testing::AssertionResult near_ulps(double got, double want) {
  double const ulp =
      std::nextafter(std::abs(want), std::numeric_limits<double>::infinity()) -
      std::abs(want);
  if (std::abs(got - want) <= 4 * ulp)
    return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure() << got << " != " << want;
}
} // namespace asinh_test

TEST(ScalarAsinh, IsANode) {
  auto x = make_expression<scalar>("x");
  EXPECT_TRUE(is_same<scalar_asinh>(asinh(x)));
  EXPECT_EQ(operands(asinh(x)), std::vector{x});
  EXPECT_EQ(to_string(asinh(x)), "asinh(x)");
  EXPECT_NE(to_latex(asinh(x)).find("\\operatorname{arsinh}"),
            std::string::npos);
  EXPECT_EQ(asinh(-x), -asinh(x));
  EXPECT_TRUE(is_same<scalar_zero>(asinh(get_scalar_zero())));
  auto const dbl = asinh(make_scalar_constant(0.0));
  ASSERT_TRUE(is_same<scalar_constant>(dbl));
  EXPECT_FALSE(is_exact(dbl.get<scalar_constant>().value()));
  EXPECT_EQ(dbl.get<scalar_constant>().value(), scalar_number{0.0});
  auto y = make_expression<scalar>("y");
  EXPECT_EQ(substitute(asinh(x) + x, x, y), asinh(y) + y);
}

// log(x + sqrt(x^2 + 1)) cancels for x < 0: -inf from x = -1e8 on. The slope
// above sqrt(DBL_MAX) is checked in SlopeAboveTheSquareRootOfDblMax.
TEST(ScalarAsinh, ValueAndDerivativeOnTheWholeLine) {
  using namespace asinh_test;
  auto x = make_expression<scalar>("x");
  auto const f = asinh(x);
  auto const df = diff(f, x);
  for (double v : asinh_points()) {
    EXPECT_TRUE(same_value(at(f, x, v), std::asinh(v))) << v;
    EXPECT_TRUE(same_value(at(df, x, v), asinh_slope(v))) << v;
    // Chain rule: d asinh(2x)/dx = 2 / sqrt(4x^2 + 1).
    EXPECT_TRUE(
        same_value(at(diff(asinh(2 * x), x), x, v / 2), 2 * asinh_slope(v)))
        << v;
  }
}

// 1/sqrt(x^2 + 1) was 0 above sqrt(DBL_MAX); 1/hypot1(x) is not.
TEST(ScalarAsinh, SlopeAboveTheSquareRootOfDblMax) {
  using namespace asinh_test;
  auto x = make_expression<scalar>("x");
  auto const df = diff(asinh(x), x);
  EXPECT_EQ(to_string(df), "pow(hypot1(x),-1)");
  auto const df2 = diff(asinh(2 * x), x);
  const scalar_program program({df}, {x});
  for (auto const &r : hypot1_rows()) {
    for (double s : {1.0, -1.0}) {
      double const v = s * r.x;
      EXPECT_TRUE(near_ulps(at(df, x, v), r.inv)) << v;
      EXPECT_TRUE(near_ulps(at(df2, x, v / 2), 2 * r.inv)) << v;
      EXPECT_TRUE(near_ulps(program(std::vector<double>{v})[0], r.inv)) << v;
    }
  }
}

TEST(ScalarAsinh, OfAConstant) {
  for (double v : asinh_test::asinh_points()) {
    scalar_evaluator<double> ev;
    EXPECT_TRUE(asinh_test::same_value(ev.apply(asinh(make_scalar_constant(v))),
                                       std::asinh(v)))
        << v;
  }
}

TEST(ScalarAsinh, ProgramEqualsTheStandardLibrary) {
  using namespace asinh_test;
  auto x = make_expression<scalar>("x");
  const scalar_program program({asinh(x), diff(asinh(x), x)}, {x});
  for (double v : asinh_points()) {
    const auto out = program(std::vector<double>{v});
    EXPECT_TRUE(same_value(out[0], std::asinh(v))) << v;
    EXPECT_TRUE(same_value(out[1], asinh_slope(v))) << v;
  }
}

TEST(ScalarAsinh, AssumptionsAndLimits) {
  using dir = limit_result::direction;
  using pt = limit_target::point;
  auto x = make_expression<scalar>("x");
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  EXPECT_TRUE(is_positive(asinh(p)));
  EXPECT_TRUE(is_negative(asinh(-p)));
  EXPECT_FALSE(is_positive(asinh(x)));
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(asinh(pow(x, -1))).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(asinh(-pow(x, -1))).dir, dir::neg_infinity);
  EXPECT_EQ(v.apply(asinh(x)).dir, dir::zero);
}

// trace(diag(v, 0, 0)) is v exactly, also for the infinities and NaN.
TEST(TensorToScalarAsinh, ValueAndDerivativesOnTheWholeLine) {
  using namespace asinh_test;
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [s] = make_scalar_variable("s");
  auto const f = asinh(trace(A));
  EXPECT_TRUE(is_same<tensor_to_scalar_asinh>(f));
  auto const g = asinh(s * trace(A));
  auto const dg_ds = diff(g, s);
  auto const df_dA = diff(f, A);
  for (double v : asinh_points()) {
    tmech::tensor<double, 3, 2> A_t = tmech::zeros<double, 3, 2>();
    A_t(0, 0) = v;
    auto data = std::make_shared<tensor_data<double, 3, 2>>(A_t);
    tensor_to_scalar_evaluator<double> ev;
    ev.set(A, data);
    ev.set_scalar(s, 1.0);
    EXPECT_TRUE(same_value(ev.apply(f), std::asinh(v))) << v;
    EXPECT_TRUE(same_value(ev.apply(dg_ds), v * asinh_slope(v))) << v;
    tensor_evaluator<double> tev;
    tev.set(A, data);
    auto const grad = tev.apply(df_dA);
    auto const &G =
        static_cast<tensor_data<double, 3, 2> const &>(*grad).data();
    EXPECT_TRUE(same_value(G(1, 1), asinh_slope(v))) << v;
  }
}

TEST(TensorToScalarAsinh, SlopeAboveTheSquareRootOfDblMax) {
  using namespace asinh_test;
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [s] = make_scalar_variable("s");
  auto const df_dA = diff(asinh(trace(A)), A);
  auto const dg_ds = diff(asinh(s * trace(A)), s);
  for (auto const &r : hypot1_rows()) {
    for (double sign : {1.0, -1.0}) {
      tmech::tensor<double, 3, 2> A_t = tmech::zeros<double, 3, 2>();
      A_t(0, 0) = sign * r.x;
      auto data = std::make_shared<tensor_data<double, 3, 2>>(A_t);
      tensor_to_scalar_evaluator<double> ev;
      ev.set(A, data);
      ev.set_scalar(s, 1.0);
      EXPECT_TRUE(near_ulps(ev.apply(dg_ds), sign * r.ratio)) << r.x;
      tensor_evaluator<double> tev;
      tev.set(A, data);
      auto const grad = tev.apply(df_dA);
      auto const &G =
          static_cast<tensor_data<double, 3, 2> const &>(*grad).data();
      EXPECT_TRUE(near_ulps(G(1, 1), r.inv)) << r.x;
    }
  }
}

TEST(TensorToScalarAsinh, FoldsAndPrinting) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto const tr = trace(A);
  EXPECT_EQ(asinh(-tr), -asinh(tr));
  EXPECT_TRUE(is_same<tensor_to_scalar_zero>(
      asinh(make_expression<tensor_to_scalar_zero>())));
  EXPECT_EQ(to_string(asinh(tr)), "asinh(tr(A))");
  EXPECT_NE(to_latex(asinh(tr)).find("\\operatorname{arsinh}"),
            std::string::npos);
  auto [B] = make_tensor_variable(std::tuple{"B", 3, 2});
  EXPECT_EQ(substitute(asinh(tr), A, B), asinh(trace(B)));
}

TEST(ScalarHypot1, IsANode) {
  auto x = make_expression<scalar>("x");
  auto const h = hypot1(x);
  EXPECT_TRUE(is_same<scalar_hypot1>(h));
  EXPECT_EQ(operands(h), std::vector{x});
  EXPECT_EQ(to_string(h), "hypot1(x)");
  EXPECT_NE(to_latex(h).find("\\operatorname{hypot}"), std::string::npos);
  EXPECT_EQ(hypot1(-x), h);
  EXPECT_TRUE(is_same<scalar_one>(hypot1(get_scalar_zero())));
  auto const dbl = hypot1(make_scalar_constant(0.0));
  ASSERT_TRUE(is_same<scalar_constant>(dbl));
  EXPECT_EQ(dbl.get<scalar_constant>().value(), scalar_number{1.0});
  auto y = make_expression<scalar>("y");
  EXPECT_EQ(substitute(h + x, x, y), hypot1(y) + y);
  EXPECT_EQ(diff(h, x), x / h);
}

// Both forms stay: sqrt(x^2 + 1) is not rewritten into hypot1(x).
TEST(ScalarHypot1, IsNotTheSquareRootForm) {
  auto x = make_expression<scalar>("x");
  EXPECT_NE(hypot1(x), sqrt(pow(x, 2) + 1));
}

// pow(hypot1(b), 2k) = pow(1 + b^2, k) for k >= 1; negative and odd powers
// stay, so pow(hypot1(x), -2) keeps the values pow(1 + x^2, -1) underflows.
TEST(ScalarHypot1, EvenPowersFold) {
  auto x = make_expression<scalar>("x");
  auto const h = hypot1(x);
  auto const one_plus_sq = 1 + pow(x, 2);
  EXPECT_EQ(pow(h, 2), one_plus_sq);
  EXPECT_EQ(pow(h, 4), pow(one_plus_sq, 2));
  EXPECT_EQ(pow(diff(asinh(x), x), -2), one_plus_sq);
  EXPECT_EQ(to_string(pow(h, -2)), "pow(hypot1(x),-2)");
  EXPECT_EQ(to_string(pow(h, 3)), "pow(hypot1(x),3)");
  EXPECT_EQ(to_string(pow(h, -4)), "pow(hypot1(x),-4)");
  EXPECT_TRUE(asinh_test::near_ulps(asinh_test::at(pow(h, -2), x, 1.5e154),
                                    4.444444444444445e-309));
}

TEST(ScalarHypot1, ValueAndSlopeOnTheWholeLine) {
  using namespace asinh_test;
  constexpr double inf = std::numeric_limits<double>::infinity();
  auto x = make_expression<scalar>("x");
  auto const h = hypot1(x);
  auto const dh = diff(h, x);
  const scalar_program program({h, dh}, {x});
  for (auto const &r : hypot1_rows()) {
    for (double s : {1.0, -1.0}) {
      double const v = s * r.x;
      EXPECT_TRUE(near_ulps(at(h, x, v), r.value)) << v;
      EXPECT_TRUE(near_ulps(at(dh, x, v), s * r.ratio)) << v;
      auto const out = program(std::vector<double>{v});
      EXPECT_TRUE(near_ulps(out[0], r.value)) << v;
      EXPECT_TRUE(near_ulps(out[1], s * r.ratio)) << v;
      scalar_evaluator<double> ev;
      EXPECT_TRUE(near_ulps(ev.apply(hypot1(make_scalar_constant(v))), r.value))
          << v;
    }
  }
  EXPECT_EQ(at(h, x, inf), inf);
  EXPECT_EQ(at(h, x, -inf), inf);
  EXPECT_TRUE(std::isnan(at(h, x, std::numeric_limits<double>::quiet_NaN())));
}

TEST(ScalarHypot1, AssumptionsAndLimits) {
  using dir = limit_result::direction;
  using pt = limit_target::point;
  auto x = make_expression<scalar>("x");
  EXPECT_TRUE(is_positive(hypot1(x)));
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(hypot1(x)).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(hypot1(pow(x, -1))).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(hypot1(-pow(x, -1))).dir, dir::pos_infinity);
}

TEST(TensorToScalarHypot1, ValueDerivativesAndPrinting) {
  using namespace asinh_test;
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [s] = make_scalar_variable("s");
  auto const tr = trace(A);
  auto const h = hypot1(tr);
  EXPECT_TRUE(is_same<tensor_to_scalar_hypot1>(h));
  EXPECT_EQ(hypot1(-tr), h);
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(
      hypot1(make_expression<tensor_to_scalar_zero>())));
  EXPECT_EQ(to_string(h), "hypot1(tr(A))");
  EXPECT_NE(to_latex(h).find("\\operatorname{hypot}"), std::string::npos);
  auto [B] = make_tensor_variable(std::tuple{"B", 3, 2});
  EXPECT_EQ(substitute(h, A, B), hypot1(trace(B)));
  auto const dh_ds = diff(hypot1(s + tr), s);
  auto const dh_dA = diff(h, A);
  for (auto const &r : hypot1_rows()) {
    for (double sign : {1.0, -1.0}) {
      tmech::tensor<double, 3, 2> A_t = tmech::zeros<double, 3, 2>();
      A_t(0, 0) = sign * r.x;
      auto data = std::make_shared<tensor_data<double, 3, 2>>(A_t);
      tensor_to_scalar_evaluator<double> ev;
      ev.set(A, data);
      ev.set_scalar(s, 0.0);
      EXPECT_TRUE(near_ulps(ev.apply(h), r.value)) << r.x;
      EXPECT_TRUE(near_ulps(ev.apply(dh_ds), sign * r.ratio)) << r.x;
      tensor_evaluator<double> tev;
      tev.set(A, data);
      auto const grad = tev.apply(dh_dA);
      auto const &G =
          static_cast<tensor_data<double, 3, 2> const &>(*grad).data();
      EXPECT_TRUE(near_ulps(G(1, 1), sign * r.ratio)) << r.x;
    }
  }
}

// The derivative of hypot1(s t) by s is t s t/hypot1(s t), about |t| sign(s)
// for large t, where s t^2/hypot1(s t) overflows.
TEST(ScalarHypot1, ChainRuleDerivativeDoesNotOverflow) {
  using namespace asinh_test;
  constexpr double inf = std::numeric_limits<double>::infinity();
  // {t, t/hypot1(t)}, mpmath at 60 digits, rounded to double.
  std::vector<std::pair<double, double>> const rows{
      {0.0, 0.0},  {1e-300, 1e-300}, {0.5, 0.4472135954999579},
      {1e10, 1.0}, {1e300, 1.0},     {inf, 1.0}};
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [s, x] = make_scalar_variable("s", "x");
  auto const tr = trace(A);
  auto const scalar_ds = diff(hypot1(s * x), s);
  auto const t2s_ds = diff(hypot1(s * tr), s);
  auto const t2s_dA = diff(hypot1(s * tr), A);
  for (auto const &[m, ratio] : rows) {
    for (double t : {m, -m}) {
      for (double sv : {1.0, -1.0}) {
        double const r = std::copysign(ratio, t); // ratio at t
        double const want_ds = sv * t * r;        // t * ratio at s t
        scalar_evaluator<double> ev;
        ev.set(s, sv);
        ev.set(x, t);
        EXPECT_TRUE(same_value(ev.apply(scalar_ds), want_ds)) << sv << ' ' << t;
        tmech::tensor<double, 3, 2> A_t = tmech::zeros<double, 3, 2>();
        A_t(0, 0) = t;
        auto data = std::make_shared<tensor_data<double, 3, 2>>(A_t);
        tensor_to_scalar_evaluator<double> t2s_ev;
        t2s_ev.set(A, data);
        t2s_ev.set_scalar(s, sv);
        EXPECT_TRUE(same_value(t2s_ev.apply(t2s_ds), want_ds))
            << sv << ' ' << t;
        tensor_evaluator<double> tev;
        tev.set(A, data);
        tev.set_scalar(s, sv);
        auto const grad = tev.apply(t2s_dA);
        auto const &G =
            static_cast<tensor_data<double, 3, 2> const &>(*grad).data();
        EXPECT_TRUE(same_value(G(1, 1), r)) << sv << ' ' << t;
      }
    }
  }
}

// The factors of the inner derivative do not merge into the ratio: neither
// t^3 for d hypot1(t^2) nor s^2 for d hypot1(s t) by t is formed.
TEST(ScalarHypot1, InnerDerivativeStaysOutOfTheRatio) {
  using namespace asinh_test;
  auto [s, x] = make_scalar_variable("s", "x");
  EXPECT_TRUE(same_value(at(diff(hypot1(x * x), x), x, 1e150), 2e150));
  scalar_evaluator<double> ev;
  ev.set(s, 1e200);
  ev.set(x, 1e-200);
  EXPECT_TRUE(
      same_value(ev.apply(diff(hypot1(s * x), x)), 1e200 / std::sqrt(2.0)));
}

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
TEST(ScalarAsinh, ParsedFunctionIsANode) {
  parser::symbol_table st;
  EXPECT_TRUE(is_same<scalar_asinh>(parser::parse_scalar("asinh(x)", st)));
}

// The printed form reads back in both domains.
TEST(ScalarAsinh, PrintedFormRoundTrips) {
  parser::symbol_table st;
  auto x = st.get_or_declare_scalar("x");
  auto const f = asinh(x);
  EXPECT_TRUE(*parser::parse_scalar(to_string(f), st) == *f);
  auto C = st.get_or_declare_tensor("C", 2, 3);
  auto const g = asinh(trace(C));
  auto const parsed = parser::parse_t2s(to_string(g), st);
  EXPECT_TRUE(is_same<tensor_to_scalar_asinh>(parsed));
  EXPECT_TRUE(*parsed == *g);
}

// The printed derivative, with hypot1, reads back in both domains.
TEST(ScalarHypot1, PrintedFormRoundTrips) {
  parser::symbol_table st;
  auto x = st.get_or_declare_scalar("x");
  EXPECT_TRUE(is_same<scalar_hypot1>(parser::parse_scalar("hypot1(x)", st)));
  auto const df = diff(asinh(x), x);
  EXPECT_TRUE(*parser::parse_scalar(to_string(df), st) == *df);
  auto C = st.get_or_declare_tensor("C", 2, 3);
  auto const h = hypot1(trace(C));
  auto const parsed = parser::parse_t2s(to_string(h), st);
  EXPECT_TRUE(is_same<tensor_to_scalar_hypot1>(parsed));
  EXPECT_TRUE(*parsed == *h);
}
#endif

} // namespace numsim::tenscas

#endif // ASINHTEST_H
