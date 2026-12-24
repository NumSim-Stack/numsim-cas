#ifndef HYPERBOLICACCURACYTEST_H
#define HYPERBOLICACCURACYTEST_H

#include <cmath>
#include <functional>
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
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_limit_visitor.h>

#ifdef NUMSIM_CAS_PARSER_ENABLED
#include <numsim_cas/parser/parser.h>
#include <numsim_cas/parser/symbol_table.h>
#endif

namespace numsim::cas {

// acosh, atanh and, in tensor-to-scalar, sinh, cosh and tanh are nodes
// evaluated with std::; the compositions of log, exp and sqrt they replace
// lost digits near the zero of each function and overflowed early.
namespace hyperbolic_accuracy {
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();

// got equals want to ulps relative error; NaN matches NaN, infinities and
// zeros match exactly.
inline ::testing::AssertionResult near(double got, double want,
                                       double ulps = 4) {
  bool const ok = std::isnan(want) ? std::isnan(got)
                  : std::isinf(want)
                      ? got == want
                      : std::abs(got - want) <= ulps * eps * std::abs(want);
  if (ok)
    return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << got << " != " << want << ", relative error "
         << std::abs(got - want) / std::abs(want);
}

// The exact derivatives, from factors that are exact or rounded once.
inline double acosh_slope(double v) {
  return 1.0 / (std::sqrt(v - 1.0) * std::sqrt(v + 1.0));
}
inline double atanh_slope(double v) { return 1.0 / ((1.0 - v) * (1.0 + v)); }
inline double tanh_slope(double v) {
  return 1.0 / (std::cosh(v) * std::cosh(v));
}
inline double sinh_slope(double v) { return std::cosh(v); }
inline double cosh_slope(double v) { return std::sinh(v); }

// Near the zero, moderate, near the poles of atanh and huge arguments.
inline std::vector<double> both_signs(std::vector<double> magnitudes) {
  std::vector<double> v;
  for (double m : magnitudes) {
    v.push_back(m);
    v.push_back(-m);
  }
  return v;
}
inline std::vector<double> acosh_points() {
  return {1.0 + 1e-4, 1.0 + 1e-8, 1.0 + 1e-12, 1.0 + 0x1p-52, 2.5,
          1e8,        1e154,      1e200,       1e300,         inf};
}
inline std::vector<double> atanh_points() {
  return both_signs({1e-17, 1e-12, 1e-8, 1e-4, 0.5, 1.0 - 1e-8, 1.0 - 0x1p-40});
}

inline double at(expression_holder<scalar_expression> const &e,
                 expression_holder<scalar_expression> const &x, double v) {
  scalar_evaluator<double> ev;
  ev.set(x, v);
  return ev.apply(e);
}
} // namespace hyperbolic_accuracy

TEST(HyperbolicAccuracy, ScalarAcoshAndAtanhAreNodes) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  EXPECT_TRUE(is_same<scalar_acosh>(acosh(x)));
  EXPECT_TRUE(is_same<scalar_atanh>(atanh(x)));
  EXPECT_EQ(operands(acosh(x)), std::vector{x});
  EXPECT_EQ(operands(atanh(x)), std::vector{x});
  EXPECT_EQ(to_string(acosh(x)), "acosh(x)");
  EXPECT_EQ(to_string(atanh(x)), "atanh(x)");
  EXPECT_NE(to_latex(acosh(x)).find("\\operatorname{arcosh}"),
            std::string::npos);
  EXPECT_NE(to_latex(atanh(x)).find("\\operatorname{artanh}"),
            std::string::npos);
  EXPECT_EQ(atanh(-x), -atanh(x));
  EXPECT_TRUE(is_same<scalar_zero>(acosh(get_scalar_one())));
  EXPECT_TRUE(is_same<scalar_zero>(atanh(get_scalar_zero())));
  EXPECT_EQ(substitute(acosh(x) + atanh(x), x, y), acosh(y) + atanh(y));
}

// log(x + sqrt(x^2 - 1)) lost up to 3e-9 near 1 and was inf above 1.34e154;
// its derivative followed. The chain rule is checked through acosh(2x).
TEST(HyperbolicAccuracy, ScalarAcoshNearOneAndForLargeArguments) {
  using namespace hyperbolic_accuracy;
  auto x = make_expression<scalar>("x");
  auto const f = acosh(x);
  auto const df = diff(f, x);
  auto const df2 = diff(acosh(2 * x), x);
  EXPECT_EQ(at(f, x, 1.0), 0.0);
  for (double v : acosh_points()) {
    EXPECT_TRUE(near(at(f, x, v), std::acosh(v))) << v;
    EXPECT_TRUE(near(at(df, x, v), acosh_slope(v))) << v;
    EXPECT_TRUE(near(at(df2, x, v / 2), 2 * acosh_slope(v))) << v;
  }
}

// log((1 + x)/(1 - x))/2 lost up to all digits near 0 (0 at 1e-17); 1 - x^2
// in the derivative lost digits near ±1.
TEST(HyperbolicAccuracy, ScalarAtanhNearZeroAndNearOne) {
  using namespace hyperbolic_accuracy;
  auto x = make_expression<scalar>("x");
  auto const f = atanh(x);
  auto const df = diff(f, x);
  for (double v : atanh_points()) {
    EXPECT_TRUE(near(at(f, x, v), std::atanh(v))) << v;
    EXPECT_TRUE(near(at(df, x, v), atanh_slope(v))) << v;
  }
  EXPECT_EQ(at(f, x, 1.0), inf);
  EXPECT_EQ(at(f, x, -1.0), -inf);
}

TEST(HyperbolicAccuracy, ScalarProgramAndConstants) {
  using namespace hyperbolic_accuracy;
  auto x = make_expression<scalar>("x");
  const scalar_program acosh_program({acosh(x), diff(acosh(x), x)}, {x});
  for (double v : acosh_points()) {
    const auto out = acosh_program(std::vector<double>{v});
    EXPECT_TRUE(near(out[0], std::acosh(v))) << v;
    EXPECT_TRUE(near(out[1], acosh_slope(v))) << v;
    EXPECT_TRUE(
        near(scalar_evaluator<double>{}.apply(acosh(make_scalar_constant(v))),
             std::acosh(v)))
        << v;
  }
  const scalar_program atanh_program({atanh(x), diff(atanh(x), x)}, {x});
  for (double v : atanh_points()) {
    const auto out = atanh_program(std::vector<double>{v});
    EXPECT_TRUE(near(out[0], std::atanh(v))) << v;
    EXPECT_TRUE(near(out[1], atanh_slope(v))) << v;
    EXPECT_TRUE(
        near(scalar_evaluator<double>{}.apply(atanh(make_scalar_constant(v))),
             std::atanh(v)))
        << v;
  }
}

TEST(HyperbolicAccuracy, ScalarAssumptionsAndLimits) {
  using dir = limit_result::direction;
  using pt = limit_target::point;
  auto x = make_expression<scalar>("x");
  auto p = make_expression<scalar>("p");
  p.assumption(positive{});
  EXPECT_TRUE(is_nonnegative(acosh(x)));
  EXPECT_TRUE(is_positive(atanh(p)));
  EXPECT_TRUE(is_negative(atanh(-p)));
  EXPECT_FALSE(is_positive(atanh(x)));
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(acosh(pow(x, -1))).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(acosh(x)).dir, dir::unknown);
  EXPECT_EQ(v.apply(atanh(x)).dir, dir::zero);
  EXPECT_EQ(v.apply(atanh(pow(x, -1))).dir, dir::unknown);
}

namespace hyperbolic_accuracy {
using t2s_fn = std::function<expression_holder<tensor_to_scalar_expression>(
    expression_holder<tensor_to_scalar_expression> const &)>;

// f(trace(A)) with trace(A) = v exactly, against std:: and the exact slope,
// for the value, d/ds f(s tr(A)) at s = 1 and d/dA f(tr(A)).
inline void check_t2s(t2s_fn const &f, double (*value)(double),
                      double (*slope)(double),
                      std::vector<double> const &points) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [s] = make_scalar_variable("s");
  auto const fx = f(trace(A));
  auto const ds = diff(f(s * trace(A)), s);
  auto const dA = diff(fx, A);
  for (double v : points) {
    tmech::tensor<double, 3, 2> A_t = tmech::zeros<double, 3, 2>();
    A_t(0, 0) = v;
    auto data = std::make_shared<tensor_data<double, 3, 2>>(A_t);
    tensor_to_scalar_evaluator<double> ev;
    ev.set(A, data);
    ev.set_scalar(s, 1.0);
    EXPECT_TRUE(near(ev.apply(fx), value(v))) << v;
    EXPECT_TRUE(near(ev.apply(ds), v * slope(v))) << v;
    tensor_evaluator<double> tev;
    tev.set(A, data);
    auto const grad = tev.apply(dA);
    auto const &G =
        static_cast<tensor_data<double, 3, 2> const &>(*grad).data();
    EXPECT_TRUE(near(G(1, 1), slope(v))) << v;
  }
}
} // namespace hyperbolic_accuracy

// (exp(x) - exp(-x))/2 was 0 at 1e-17 and inf above 709.78.
TEST(HyperbolicAccuracy, TensorToScalarSinhAndCosh) {
  using namespace hyperbolic_accuracy;
  auto const points = both_signs({1e-17, 1e-12, 1e-8, 1e-4, 1.0, 20.0, 710.0});
  check_t2s([](auto const &g) { return sinh(g); },
            [](double v) { return std::sinh(v); }, sinh_slope, points);
  check_t2s([](auto const &g) { return cosh(g); },
            [](double v) { return std::cosh(v); }, cosh_slope, points);
}

// 2/(1 + exp(-2x)) - 1 was 0 at 1e-17; its derivative was NaN below -354.
TEST(HyperbolicAccuracy, TensorToScalarTanh) {
  using namespace hyperbolic_accuracy;
  check_t2s([](auto const &g) { return tanh(g); },
            [](double v) { return std::tanh(v); }, tanh_slope,
            both_signs({1e-17, 1e-12, 1e-8, 1e-4, 1.0, 20.0, 300.0}));
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  tensor_to_scalar_evaluator<double> ev;
  for (double v : {400.0, -400.0, inf, -inf}) {
    tmech::tensor<double, 3, 2> A_t = tmech::zeros<double, 3, 2>();
    A_t(0, 0) = v;
    ev.set(A, std::make_shared<tensor_data<double, 3, 2>>(A_t));
    EXPECT_EQ(ev.apply(tanh(trace(A))), std::tanh(v)) << v;
  }
}

TEST(HyperbolicAccuracy, TensorToScalarAcoshAndAtanh) {
  using namespace hyperbolic_accuracy;
  check_t2s([](auto const &g) { return acosh(g); },
            [](double v) { return std::acosh(v); }, acosh_slope,
            acosh_points());
  check_t2s([](auto const &g) { return atanh(g); },
            [](double v) { return std::atanh(v); }, atanh_slope,
            atanh_points());
}

TEST(HyperbolicAccuracy, TensorToScalarNodesFoldsAndPrinting) {
  using dir = limit_result::direction;
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [B] = make_tensor_variable(std::tuple{"B", 3, 2});
  auto const tr = trace(A);
  EXPECT_TRUE(is_same<tensor_to_scalar_sinh>(sinh(tr)));
  EXPECT_TRUE(is_same<tensor_to_scalar_cosh>(cosh(tr)));
  EXPECT_TRUE(is_same<tensor_to_scalar_tanh>(tanh(tr)));
  EXPECT_TRUE(is_same<tensor_to_scalar_acosh>(acosh(tr)));
  EXPECT_TRUE(is_same<tensor_to_scalar_atanh>(atanh(tr)));
  EXPECT_EQ(sinh(-tr), -sinh(tr));
  EXPECT_EQ(cosh(-tr), cosh(tr));
  EXPECT_EQ(tanh(-tr), -tanh(tr));
  EXPECT_EQ(atanh(-tr), -atanh(tr));
  EXPECT_EQ(to_string(sinh(tr)), "sinh(tr(A))");
  EXPECT_EQ(to_string(cosh(tr)), "cosh(tr(A))");
  EXPECT_EQ(to_string(tanh(tr)), "tanh(tr(A))");
  EXPECT_EQ(to_string(acosh(tr)), "acosh(tr(A))");
  EXPECT_EQ(to_string(atanh(tr)), "atanh(tr(A))");
  EXPECT_NE(to_latex(sinh(tr)).find("\\sinh"), std::string::npos);
  EXPECT_NE(to_latex(acosh(tr)).find("\\operatorname{arcosh}"),
            std::string::npos);
  EXPECT_NE(to_latex(atanh(tr)).find("\\operatorname{artanh}"),
            std::string::npos);
  EXPECT_EQ(substitute(sinh(tr) + acosh(tr), A, B),
            sinh(trace(B)) + acosh(trace(B)));
  tensor_to_scalar_limit_visitor v(tr, {limit_target::point::pos_infinity});
  EXPECT_EQ(v.apply(cosh(tr)).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(tanh(tr)).dir, dir::finite_positive);
  EXPECT_EQ(v.apply(acosh(tr)).dir, dir::pos_infinity);
}

#ifdef NUMSIM_CAS_PARSER_ENABLED
// The printed forms read back as the nodes in both domains.
TEST(HyperbolicAccuracy, PrintedFormsRoundTrip) {
  parser::symbol_table st;
  auto x = st.get_or_declare_scalar("x");
  for (auto const &f : {acosh(x), atanh(x)})
    EXPECT_TRUE(*parser::parse_scalar(to_string(f), st) == *f) << f;
  auto C = st.get_or_declare_tensor("C", 2, 3);
  auto const tr = trace(C);
  for (auto const &g : {sinh(tr), cosh(tr), tanh(tr), acosh(tr), atanh(tr)}) {
    auto const parsed = parser::parse_t2s(to_string(g), st);
    EXPECT_TRUE(*parsed == *g) << to_string(g);
  }
}
#endif

} // namespace numsim::cas

#endif // HYPERBOLICACCURACYTEST_H
