#ifndef ACOSHATANHTEST_H
#define ACOSHATANHTEST_H

#include <cmath>
#include <functional>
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
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_limit_visitor.h>

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#endif

namespace numsim::tenscas {

// acosh and atanh are nodes evaluated with std::. The compositions
// log(x + sqrt(x^2 - 1)) and log((1 + x)/(1 - x))/2 lost digits near 1 and
// near 0, acosh overflowed above 1.34e154, and the derivatives followed.
namespace acosh_atanh_test {
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double eps = std::numeric_limits<double>::epsilon();

// got equals want to 4 ulps; NaN matches NaN, infinities and zeros exactly.
inline ::testing::AssertionResult near(double got, double want) {
  bool const ok = std::isnan(want) ? std::isnan(got)
                  : std::isinf(want)
                      ? got == want
                      : std::abs(got - want) <= 4 * eps * std::abs(want);
  if (ok)
    return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << got << " != " << want << ", relative error "
         << std::abs(got - want) / std::abs(want);
}

// x, f(x) and f'(x). The values are std::; the slopes are 60-digit
// references (mpmath), independent of the formulas the derivatives use.
struct point {
  double x, value, slope;
};

// Near 1, moderate, huge; then the edges: the pole of the slope at 1, no
// value below 1 (the slope is NaN there too, also for x < -1) and NaN.
inline std::vector<point> acosh_points() {
  std::vector<point> p{{1.0 + 1e-4, 0, 70.70891041799418},
                       {1.0 + 1e-8, 0, 7071.067815674911},
                       {1.0 + 1e-12, 0, 707075.3521795856},
                       {1.0 + 0x1p-52, 0, 47453132.81212577},
                       {2.5, 0, 0.4364357804719848},
                       {1e8, 0, 1e-8},
                       {1e154, 0, 1e-154},
                       {1e200, 0, 1e-200},
                       {1e300, 0, 1e-300},
                       {inf, 0, 0.0},
                       {1.0, 0, inf},
                       {0.5, 0, nan},
                       {-2.0, 0, nan},
                       {nan, 0, nan}};
  for (auto &q : p)
    q.value = std::acosh(q.x);
  return p;
}

// Both signs of: near 0, moderate, near the poles at ±1; then the poles, the
// outside of (-1, 1), where atanh has no value but its slope -1/(x^2 - 1) is
// finite, and NaN.
inline std::vector<point> atanh_points() {
  std::vector<point> const half{{1e-17, 0, 1.0},
                                {1e-12, 0, 1.0},
                                {1e-8, 0, 1.0},
                                {1e-4, 0, 1.0000000100000002},
                                {0.5, 0, 1.3333333333333333},
                                {1.0 - 1e-8, 0, 49999999.99876204},
                                {1.0 - 0x1p-40, 0, 549755813888.25},
                                {1.0, 0, inf},
                                {2.0, 0, -0.3333333333333333},
                                {nan, 0, nan}};
  std::vector<point> p;
  for (auto const &q : half) {
    p.push_back({q.x, std::atanh(q.x), q.slope});
    p.push_back({-q.x, std::atanh(-q.x), q.slope});
  }
  return p;
}

inline double at(expression_holder<scalar_expression> const &e,
                 expression_holder<scalar_expression> const &x, double v) {
  scalar_evaluator<double> ev;
  ev.set(x, v);
  return ev.apply(e);
}

using scalar_fn = std::function<expression_holder<scalar_expression>(
    expression_holder<scalar_expression> const &)>;

// The evaluator, the chain rule through f(2x), scalar_program and a constant.
inline void check_scalar(scalar_fn const &f, std::vector<point> const &points) {
  auto x = make_expression<scalar>("x");
  auto const fx = f(x);
  auto const df = diff(fx, x);
  auto const df2 = diff(f(2 * x), x);
  const scalar_program program({fx, df}, {x});
  for (auto const &[v, value, slope] : points) {
    EXPECT_TRUE(near(at(fx, x, v), value)) << v;
    EXPECT_TRUE(near(at(df, x, v), slope)) << v;
    EXPECT_TRUE(near(at(df2, x, v / 2), 2 * slope)) << v;
    const auto out = program(std::vector<double>{v});
    EXPECT_TRUE(near(out[0], value)) << v;
    EXPECT_TRUE(near(out[1], slope)) << v;
    EXPECT_TRUE(near(
        scalar_evaluator<double>{}.apply(f(make_scalar_constant(v))), value))
        << v;
  }
}

using t2s_fn = std::function<expression_holder<tensor_to_scalar_expression>(
    expression_holder<tensor_to_scalar_expression> const &)>;

// f(tr(A)) with tr(A) = v exactly: the value, d/ds f(s tr(A)) at s = 1 and
// d/dA f(tr(A)), whose (1, 1) entry is f'(v).
inline void check_t2s(t2s_fn const &f, std::vector<point> const &points) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [s] = make_scalar_variable("s");
  auto const fx = f(trace(A));
  auto const ds = diff(f(s * trace(A)), s);
  auto const dA = diff(fx, A);
  for (auto const &[v, value, slope] : points) {
    tmech::tensor<double, 3, 2> A_t = tmech::zeros<double, 3, 2>();
    A_t(0, 0) = v;
    auto data = std::make_shared<tensor_data<double, 3, 2>>(A_t);
    tensor_to_scalar_evaluator<double> ev;
    ev.set(A, data);
    ev.set_scalar(s, 1.0);
    EXPECT_TRUE(near(ev.apply(fx), value)) << v;
    EXPECT_TRUE(near(ev.apply(ds), v * slope)) << v;
    tensor_evaluator<double> tev;
    tev.set(A, data);
    auto const grad = tev.apply(dA);
    auto const &G =
        static_cast<tensor_data<double, 3, 2> const &>(*grad).data();
    EXPECT_TRUE(near(G(1, 1), slope)) << v;
  }
}
} // namespace acosh_atanh_test

TEST(AcoshAtanh, ScalarNodes) {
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

TEST(AcoshAtanh, ScalarAcoshOnItsDomainAndAtTheEdges) {
  acosh_atanh_test::check_scalar([](auto const &e) { return acosh(e); },
                                 acosh_atanh_test::acosh_points());
}

TEST(AcoshAtanh, ScalarAtanhOnItsDomainAndAtTheEdges) {
  acosh_atanh_test::check_scalar([](auto const &e) { return atanh(e); },
                                 acosh_atanh_test::atanh_points());
}

TEST(AcoshAtanh, ScalarAssumptionsAndLimits) {
  using dir = limit_result::direction;
  using pt = limit_target::point;
  auto x = make_expression<scalar>("x");
  auto p = make_expression<scalar>("p");
  auto n = make_expression<scalar>("n");
  p.assumption(positive{});
  n.assumption(nonpositive{});
  EXPECT_TRUE(is_nonnegative(acosh(x)));
  // acosh has no value for x <= 0, so such an argument gives no facts
  EXPECT_FALSE(is_nonnegative(acosh(n)));
  EXPECT_FALSE(is_nonnegative(acosh(-p)));
  EXPECT_TRUE(is_positive(atanh(p)));
  EXPECT_TRUE(is_negative(atanh(-p)));
  EXPECT_FALSE(is_positive(atanh(x)));
  scalar_limit_visitor v(x, {pt::zero_plus});
  EXPECT_EQ(v.apply(acosh(pow(x, -1))).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(acosh(x)).dir, dir::unknown);
  EXPECT_EQ(v.apply(atanh(x)).dir, dir::zero);
  EXPECT_EQ(v.apply(atanh(pow(x, -1))).dir, dir::unknown);
}

TEST(AcoshAtanh, TensorToScalarOnTheDomainAndAtTheEdges) {
  using namespace acosh_atanh_test;
  check_t2s([](auto const &g) { return acosh(g); }, acosh_points());
  check_t2s([](auto const &g) { return atanh(g); }, atanh_points());
}

TEST(AcoshAtanh, TensorToScalarNodesFoldsAndPrinting) {
  using dir = limit_result::direction;
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [B] = make_tensor_variable(std::tuple{"B", 3, 2});
  auto const tr = trace(A);
  EXPECT_TRUE(is_same<tensor_to_scalar_acosh>(acosh(tr)));
  EXPECT_TRUE(is_same<tensor_to_scalar_atanh>(atanh(tr)));
  EXPECT_EQ(atanh(-tr), -atanh(tr));
  EXPECT_EQ(to_string(acosh(tr)), "acosh(tr(A))");
  EXPECT_EQ(to_string(atanh(tr)), "atanh(tr(A))");
  EXPECT_NE(to_latex(acosh(tr)).find("\\operatorname{arcosh}"),
            std::string::npos);
  EXPECT_NE(to_latex(atanh(tr)).find("\\operatorname{artanh}"),
            std::string::npos);
  EXPECT_EQ(substitute(atanh(tr) + acosh(tr), A, B),
            atanh(trace(B)) + acosh(trace(B)));
  tensor_to_scalar_limit_visitor v(tr, {limit_target::point::pos_infinity});
  EXPECT_EQ(v.apply(acosh(tr)).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(atanh(tr)).dir, dir::unknown);
}

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
// The printed forms read back as the nodes in both domains.
TEST(AcoshAtanh, PrintedFormsRoundTrip) {
  parser::symbol_table st;
  auto x = st.get_or_declare_scalar("x");
  for (auto const &f : {acosh(x), atanh(x)})
    EXPECT_TRUE(*parser::parse_scalar(to_string(f), st) == *f) << f;
  auto C = st.get_or_declare_tensor("C", 2, 3);
  auto const tr = trace(C);
  for (auto const &g : {acosh(tr), atanh(tr)}) {
    auto const parsed = parser::parse_t2s(to_string(g), st);
    EXPECT_TRUE(*parsed == *g) << to_string(g);
  }
}
#endif

} // namespace numsim::tenscas

#endif // ACOSHATANHTEST_H
