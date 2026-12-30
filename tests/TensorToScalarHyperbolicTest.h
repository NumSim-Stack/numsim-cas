#ifndef TENSORTOSCALARHYPERBOLICTEST_H
#define TENSORTOSCALARHYPERBOLICTEST_H

#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <numsim_tenscas/numsim_tenscas.h>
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

// The tensor-to-scalar sinh, cosh and tanh are nodes evaluated with std::;
// the compositions of exp they replace lost digits near 0 and overflowed early.
namespace hyperbolic_accuracy {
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

// x and f'(x) from a 60-digit reference (mpmath), independent of the
// formulas the derivatives use; f(x) is std::.
struct point {
  double x, slope;
};

// The points for x > 0 and x = ±inf and NaN; the negative ones follow from
// the parity of the slope (+1 even, -1 odd).
inline std::vector<point> mirrored(std::vector<point> const &half,
                                   int slope_parity) {
  std::vector<point> p;
  for (auto const &q : half) {
    p.push_back(q);
    p.push_back({-q.x, slope_parity * q.slope});
  }
  p.push_back({nan, nan});
  return p;
}

// Near 0, moderate, the last finite values below ln(2 DBL_MAX) ~ 710.4758
// and the first overflow above it.
inline std::vector<point> sinh_points() {
  return mirrored({{1e-17, 1.0},
                   {1e-12, 1.0},
                   {1e-8, 1.0},
                   {1e-4, 1.000000005},
                   {1.0, 1.5430806348152437},
                   {20.0, 242582597.70489514},
                   {300.0, 9.712131976206279e+129},
                   {710.0, 1.1169973830808555e+308},
                   {710.47, 1.7871893267684048e+308},
                   {710.48, inf},
                   {inf, inf}},
                  1);
}
inline std::vector<point> cosh_points() {
  return mirrored({{1e-17, 1e-17},
                   {1e-12, 1e-12},
                   {1e-8, 1e-8},
                   {1e-4, 0.00010000000016666667},
                   {1.0, 1.1752011936438014},
                   {20.0, 242582597.70489514},
                   {300.0, 9.712131976206279e+129},
                   {710.0, 1.1169973830808555e+308},
                   {710.47, 1.7871893267684048e+308},
                   {710.48, inf},
                   {inf, inf}},
                  -1);
}
// sech^2 is subnormal at 355 and 0 in double at 400.
inline std::vector<point> tanh_points() {
  return mirrored({{1e-17, 1.0},
                   {1e-12, 1.0},
                   {1e-8, 0.9999999999999999},
                   {1e-4, 0.9999999900000001},
                   {1.0, 0.4199743416140261},
                   {20.0, 1.6993417021166355e-17},
                   {300.0, 1.0601586212017243e-260},
                   {355.0, 1.7905144902700519e-308},
                   {400.0, 0.0},
                   {inf, 0.0}},
                  1);
}

using t2s_fn = std::function<expression_holder<tensor_to_scalar_expression>(
    expression_holder<tensor_to_scalar_expression> const &)>;

// f(tr(A)) with tr(A) = v exactly: the value against std::, d/ds f(s tr(A))
// at s = 1 and d/dA f(tr(A)), whose (1, 1) entry is f'(v).
inline void check_t2s(t2s_fn const &f, double (*value)(double),
                      std::vector<point> const &points) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [s] = make_scalar_variable("s");
  auto const fx = f(trace(A));
  auto const ds = diff(f(s * trace(A)), s);
  auto const dA = diff(fx, A);
  for (auto const &[v, slope] : points) {
    tmech::tensor<double, 3, 2> A_t = tmech::zeros<double, 3, 2>();
    A_t(0, 0) = v;
    auto data = std::make_shared<tensor_data<double, 3, 2>>(A_t);
    tensor_to_scalar_evaluator<double> ev;
    ev.set(A, data);
    ev.set_scalar(s, 1.0);
    EXPECT_TRUE(near(ev.apply(fx), value(v))) << v;
    EXPECT_TRUE(near(ev.apply(ds), v * slope)) << v;
    tensor_evaluator<double> tev;
    tev.set(A, data);
    auto const grad = tev.apply(dA);
    auto const &G =
        static_cast<tensor_data<double, 3, 2> const &>(*grad).data();
    EXPECT_TRUE(near(G(1, 1), slope)) << v;
  }
}
} // namespace hyperbolic_accuracy

// (exp(x) -+ exp(-x))/2 lost all digits of sinh at 1e-17 and overflowed
// above 709.78; std::sinh and std::cosh are finite up to 710.4758.
TEST(TensorToScalarHyperbolic, SinhAndCoshOnTheWholeLine) {
  using namespace hyperbolic_accuracy;
  check_t2s([](auto const &g) { return sinh(g); },
            [](double v) { return std::sinh(v); }, sinh_points());
  check_t2s([](auto const &g) { return cosh(g); },
            [](double v) { return std::cosh(v); }, cosh_points());
}

// 2/(1 + exp(-2x)) - 1 was 0 at 1e-17, and its derivative NaN below -354.
TEST(TensorToScalarHyperbolic, TanhOnTheWholeLine) {
  using namespace hyperbolic_accuracy;
  check_t2s([](auto const &g) { return tanh(g); },
            [](double v) { return std::tanh(v); }, tanh_points());
}

TEST(TensorToScalarHyperbolic, NodesFoldsAndPrinting) {
  using dir = limit_result::direction;
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [B] = make_tensor_variable(std::tuple{"B", 3, 2});
  auto const tr = trace(A);
  EXPECT_TRUE(is_same<tensor_to_scalar_sinh>(sinh(tr)));
  EXPECT_TRUE(is_same<tensor_to_scalar_cosh>(cosh(tr)));
  EXPECT_TRUE(is_same<tensor_to_scalar_tanh>(tanh(tr)));
  EXPECT_EQ(sinh(-tr), -sinh(tr));
  EXPECT_EQ(cosh(-tr), cosh(tr));
  EXPECT_EQ(tanh(-tr), -tanh(tr));
  EXPECT_EQ(to_string(sinh(tr)), "sinh(tr(A))");
  EXPECT_EQ(to_string(cosh(tr)), "cosh(tr(A))");
  EXPECT_EQ(to_string(tanh(tr)), "tanh(tr(A))");
  EXPECT_NE(to_latex(sinh(tr)).find("\\sinh"), std::string::npos);
  EXPECT_NE(to_latex(cosh(tr)).find("\\cosh"), std::string::npos);
  EXPECT_NE(to_latex(tanh(tr)).find("\\tanh"), std::string::npos);
  EXPECT_EQ(substitute(sinh(tr) + tanh(tr), A, B),
            sinh(trace(B)) + tanh(trace(B)));
  tensor_to_scalar_limit_visitor v(tr, {limit_target::point::pos_infinity});
  EXPECT_EQ(v.apply(sinh(tr)).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(cosh(tr)).dir, dir::pos_infinity);
  EXPECT_EQ(v.apply(tanh(tr)).dir, dir::finite_positive);
  // sinh and cosh grow exponentially only for an argument growing like x^1
  using gtype = growth_rate::type;
  EXPECT_EQ(v.apply(sinh(tr)).rate.rate, gtype::exponential);
  EXPECT_EQ(v.apply(cosh(tr)).rate.rate, gtype::exponential);
  EXPECT_EQ(v.apply(sinh(sqrt(tr))).rate.rate, gtype::unknown);
  EXPECT_EQ(v.apply(cosh(tr * sqrt(tr))).rate.rate, gtype::unknown);
}

#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
// The printed forms read back as the nodes.
TEST(TensorToScalarHyperbolic, PrintedFormsRoundTrip) {
  parser::symbol_table st;
  auto C = st.get_or_declare_tensor("C", 2, 3);
  auto const tr = trace(C);
  for (auto const &g : {sinh(tr), cosh(tr), tanh(tr)}) {
    auto const parsed = parser::parse_t2s(to_string(g), st);
    EXPECT_TRUE(*parsed == *g) << to_string(g);
  }
}
#endif

} // namespace numsim::tenscas

#endif // TENSORTOSCALARHYPERBOLICTEST_H
