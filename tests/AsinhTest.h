#ifndef ASINHTEST_H
#define ASINHTEST_H

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/scalar/scalar_diff.h>
#include <numsim_cas/scalar/scalar_operands.h>
#include <numsim_cas/scalar/scalar_program.h>
#include <numsim_cas/scalar/visitors/scalar_evaluator.h>
#include <numsim_cas/scalar/visitors/scalar_limit_visitor.h>
#include <numsim_cas/tensor/tensor_diff.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#ifdef NUMSIM_CAS_PARSER_ENABLED
#include <numsim_cas/parser/parser.h>
#include <numsim_cas/parser/symbol_table.h>
#endif

namespace numsim::cas {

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

// log(x + sqrt(x^2 + 1)) cancels for x < 0: -inf from x = -1e8 on. The grid
// stops at 1e154: above sqrt(DBL_MAX) x^2 overflows and the derivative is 0.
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
  assume(p, positive{});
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

#ifdef NUMSIM_CAS_PARSER_ENABLED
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
#endif

} // namespace numsim::cas

#endif // ASINHTEST_H
