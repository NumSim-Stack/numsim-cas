#ifndef SCALARPROGRAMTEST_H
#define SCALARPROGRAMTEST_H

#include <bit>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_diff.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_program.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/scalar/visitors/scalar_evaluator.h>

namespace numsim::cas {

namespace program_test {

using expr_t = expression_holder<scalar_expression>;

// Equal values, NaN equal to NaN, and the sign of zero kept.
inline bool same(double a, double b) {
  if (std::isnan(a) || std::isnan(b))
    return std::isnan(a) && std::isnan(b);
  return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

// Values of `outputs` at the points, by scalar_evaluator, column-major.
inline std::vector<double> reference(std::vector<expr_t> const &outputs,
                                     std::vector<expr_t> const &inputs,
                                     std::vector<double> const &in,
                                     std::size_t n) {
  std::vector<double> out(outputs.size() * n);
  for (std::size_t i = 0; i < n; ++i) {
    scalar_evaluator<double> ev;
    for (std::size_t k = 0; k < inputs.size(); ++k)
      ev.set(inputs[k], in[k * n + i]);
    for (std::size_t j = 0; j < outputs.size(); ++j)
      out[j * n + i] = ev.apply(outputs[j]);
  }
  return out;
}

inline std::vector<double> points(std::size_t inputs, std::size_t n,
                                  unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> d(-3.0, 3.0);
  std::vector<double> in(inputs * n);
  for (auto &v : in)
    v = d(rng);
  // Exact zeros and ties exercise sign, comparisons and if_then_else.
  for (std::size_t k = 0; k < inputs; ++k)
    if (n > 0)
      in[k * n] = 0.0;
  if (inputs > 1 && n > 1)
    in[n + 1] = in[1];
  return in;
}

inline void expect_same_as_evaluator(std::vector<expr_t> const &outputs,
                                     std::vector<expr_t> const &inputs,
                                     std::size_t n, unsigned seed = 7) {
  const auto in = points(inputs.size(), n, seed);
  const scalar_program program(outputs, inputs);
  std::vector<double> out(outputs.size() * n);
  program.evaluate(in, n, out);
  const auto ref = reference(outputs, inputs, in, n);
  for (std::size_t j = 0; j < outputs.size(); ++j)
    for (std::size_t i = 0; i < n; ++i)
      ASSERT_TRUE(same(out[j * n + i], ref[j * n + i]))
          << "output " << j << " = " << to_string(outputs[j]) << " at point "
          << i << ": " << out[j * n + i] << " vs " << ref[j * n + i];
}

// Random expressions over every node type.
class generator {
public:
  generator(unsigned seed, std::vector<expr_t> vars)
      : m_rng(seed), m_vars(std::move(vars)) {}

  expr_t operator()(int depth) {
    std::uniform_int_distribution<int> pick(0, depth <= 0 ? 1 : 30);
    switch (pick(m_rng)) {
    case 0:
      return var();
    case 1:
      return make_scalar_constant(constant());
    case 2:
      return (*this)(depth - 1) + (*this)(depth - 1);
    case 3:
      return (*this)(depth - 1) * (*this)(depth - 1);
    case 4:
      return (*this)(depth - 1) - (*this)(depth - 1);
    case 5:
      return -(*this)(depth - 1);
    case 6:
      return pow((*this)(depth - 1), (*this)(depth - 1));
    case 7:
      return pow((*this)(depth - 1), make_scalar_constant(2));
    case 8:
      return sin((*this)(depth - 1));
    case 9:
      return cos((*this)(depth - 1));
    case 10:
      return tan((*this)(depth - 1));
    case 11:
      return asin((*this)(depth - 1));
    case 12:
      return acos((*this)(depth - 1));
    case 13:
      return atan((*this)(depth - 1));
    case 14:
      return sqrt((*this)(depth - 1));
    case 15:
      return log((*this)(depth - 1));
    case 16:
      return exp((*this)(depth - 1));
    case 17:
      return sign((*this)(depth - 1));
    case 18:
      return abs((*this)(depth - 1));
    case 19:
      return lt((*this)(depth - 1), (*this)(depth - 1));
    case 20:
      return gt((*this)(depth - 1), (*this)(depth - 1));
    case 21:
      return le((*this)(depth - 1), (*this)(depth - 1));
    case 22:
      return ge((*this)(depth - 1), (*this)(depth - 1));
    case 23:
      return eq((*this)(depth - 1), (*this)(depth - 1));
    case 24:
      return ne((*this)(depth - 1), (*this)(depth - 1));
    case 25:
      return max((*this)(depth - 1), (*this)(depth - 1));
    case 26:
      return min((*this)(depth - 1), (*this)(depth - 1));
    case 27:
      return sinh((*this)(depth - 1));
    case 28:
      return cosh((*this)(depth - 1));
    case 29:
      return tanh((*this)(depth - 1));
    default:
      return if_then_else((*this)(depth - 1), (*this)(depth - 1),
                          (*this)(depth - 1));
    }
  }

private:
  expr_t var() {
    std::uniform_int_distribution<std::size_t> d(0, m_vars.size() - 1);
    return m_vars[d(m_rng)];
  }
  int constant() {
    std::uniform_int_distribution<int> d(-3, 3);
    return d(m_rng);
  }
  std::mt19937 m_rng;
  std::vector<expr_t> m_vars;
};

} // namespace program_test

TEST(ScalarProgram, EveryNodeTypeEqualsTheEvaluator) {
  using namespace program_test;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto c = make_scalar_constant(2);
  const std::vector<expr_t> outputs{x + y + c,
                                    x * y * c,
                                    -x,
                                    pow(x, y),
                                    sin(x),
                                    cos(x),
                                    tan(x),
                                    asin(x),
                                    acos(x),
                                    atan(x),
                                    sqrt(x),
                                    log(x),
                                    exp(x),
                                    sign(x),
                                    abs(x),
                                    lt(x, y),
                                    gt(x, y),
                                    le(x, y),
                                    ge(x, y),
                                    eq(x, y),
                                    ne(x, y),
                                    max(x, y),
                                    min(x, y),
                                    if_then_else(lt(x, y), x, y),
                                    sinh(x),
                                    cosh(x),
                                    tanh(x),
                                    make_scalar_named_expression("n", x * y),
                                    make_scalar_constant(3) / 4,
                                    get_scalar_zero(),
                                    get_scalar_one(),
                                    x};
  expect_same_as_evaluator(outputs, {x, y}, 40);
}

TEST(ScalarProgram, RandomExpressionsEqualTheEvaluator) {
  using namespace program_test;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto z = make_expression<scalar>("z");
  for (unsigned seed = 1; seed <= 200; ++seed) {
    generator gen(seed, {x, y, z});
    const std::vector<expr_t> outputs{gen(4), gen(3), gen(2)};
    expect_same_as_evaluator(outputs, {x, y, z}, 17, seed);
  }
}

TEST(ScalarProgram, DerivativesOfAnEnergyEqualTheEvaluator) {
  using namespace program_test;
  auto I = make_expression<scalar>("I");
  auto J = make_expression<scalar>("J");
  auto psi = make_scalar_constant(3) * (I - 3) / 10 +
             make_scalar_constant(1) / 20 * (J - 3) -
             log(make_scalar_constant(40) - I) +
             exp(pow(I - 3, make_scalar_constant(2)) / 100);
  expect_same_as_evaluator({diff(psi, I), diff(psi, J), psi}, {I, J}, 1000);
}

TEST(ScalarProgram, ManyPointsAcrossBlocksAndNone) {
  using namespace program_test;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  for (std::size_t n : {0u, 1u, 255u, 256u, 257u, 1000u})
    expect_same_as_evaluator({sin(x) * y + exp(y)}, {x, y}, n);
}

TEST(ScalarProgram, EqualSubexpressionsAreComputedOnce) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto s = sin(exp(x) * y);
  const scalar_program one({s}, {x, y});
  const scalar_program both({s + y, s * x}, {x, y});
  // exp, mul, sin, then one add (from 0) twice and one mul for the outputs.
  EXPECT_EQ(one.size(), 3u);
  EXPECT_EQ(both.size(), one.size() + 3u);
}

TEST(ScalarProgram, UntakenBranchDoesNotLeak) {
  using namespace program_test;
  auto x = make_expression<scalar>("x");
  auto e =
      if_then_else(gt(x, get_scalar_zero()), log(x), make_scalar_constant(-1));
  const scalar_program program({e}, {x});
  const std::vector<double> in{-2.0, 0.0, std::exp(1.0)};
  std::vector<double> out(3);
  program.evaluate(in, 3, out);
  EXPECT_EQ(out[0], -1.0);
  EXPECT_EQ(out[1], -1.0);
  EXPECT_DOUBLE_EQ(out[2], 1.0);
}

TEST(ScalarProgram, OnePoint) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  const scalar_program program({x * y, x + y}, {x, y});
  const std::vector<double> p{2.0, 5.0};
  EXPECT_EQ(program(p), (std::vector<double>{10.0, 7.0}));
  EXPECT_EQ(program.inputs(), 2u);
  EXPECT_EQ(program.outputs(), 2u);
}

TEST(ScalarProgram, Errors) {
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  EXPECT_THROW(scalar_program({x * y}, {x}), evaluation_error);
  EXPECT_THROW(scalar_program({x}, {x, x}), evaluation_error);
  EXPECT_THROW(scalar_program({x}, {x + y}), evaluation_error);
  EXPECT_THROW(scalar_program({x}, {expression_holder<scalar_expression>{}}),
               evaluation_error);
  EXPECT_THROW(scalar_program({expression_holder<scalar_expression>{}}, {x}),
               invalid_expression_error);
  const scalar_program program({x * y}, {x, y});
  std::vector<double> in(4), out(2), wrong(3);
  EXPECT_NO_THROW(program.evaluate(in, 2, out));
  EXPECT_THROW(program.evaluate(wrong, 2, out), std::invalid_argument);
  EXPECT_THROW(program.evaluate(in, 2, wrong), std::invalid_argument);
}

TEST(ScalarProgram, ParametersHoldForAllPoints) {
  using namespace program_test;
  auto x = make_expression<scalar>("x");
  auto a = make_expression<scalar>("a");
  auto b = make_expression<scalar>("b");
  auto e = a * exp(b * x);
  const scalar_program program({e, diff(e, b)}, {x}, {a, b});
  EXPECT_EQ(program.parameters(), 2u);
  const std::vector<double> in{0.0, 0.5, 1.0};
  for (auto [av, bv] : {std::pair{2.0, -1.0}, std::pair{0.5, 3.0}}) {
    std::vector<double> out(6);
    program.evaluate(in, 3, out, std::vector<double>{av, bv});
    for (std::size_t i = 0; i < 3; ++i) {
      scalar_evaluator<double> ev;
      ev.set(x, in[i]);
      ev.set(a, av);
      ev.set(b, bv);
      EXPECT_TRUE(same(out[i], ev.apply(e)));
      EXPECT_TRUE(same(out[3 + i], ev.apply(diff(e, b))));
    }
  }
  std::vector<double> out(6);
  EXPECT_THROW(program.evaluate(in, 3, out), std::invalid_argument);
  EXPECT_THROW(scalar_program({e}, {x, a}, {a}), evaluation_error);
}

TEST(ScalarProgram, ConcurrentEvaluationGivesTheSameValues) {
  using namespace program_test;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  const scalar_program program({exp(sin(x) * y) + pow(x, y)}, {x, y});
  const std::size_t n = 600;
  const auto in = points(2, n, 3);
  std::vector<double> ref(n);
  program.evaluate(in, n, ref);
  std::vector<std::vector<double>> out(4, std::vector<double>(n));
  std::vector<std::thread> threads;
  for (auto &o : out)
    threads.emplace_back(
        [&program, &in, &o] { program.evaluate(in, o.size(), o); });
  for (auto &t : threads)
    t.join();
  for (auto const &o : out)
    for (std::size_t i = 0; i < n; ++i)
      ASSERT_TRUE(same(o[i], ref[i]));
}

} // namespace numsim::cas

#endif // SCALARPROGRAMTEST_H
