#ifndef UNDEFINEDPOLICYTEST_H
#define UNDEFINEDPOLICYTEST_H

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <numsim_tenscas/core/piecewise_kernel.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/core/undefined_policy.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/scalar_program.h>
#include <numsim_tenscas/tensor/data/tensor_data_isotropic.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_divided_difference.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#include "ScalarProgramHelpers.h"

namespace numsim::tenscas {

namespace undefined_test {

using expr_t = expression_holder<scalar_expression>;
using program_test::same;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double inf = std::numeric_limits<double>::infinity();

// A value, or nothing if the evaluation threw evaluation_error.
using outcome = std::optional<double>;

inline bool same(outcome const &a, outcome const &b) {
  return a.has_value() == b.has_value() && (!a || same(*a, *b));
}

template <typename Evaluate> outcome guarded(Evaluate &&evaluate) {
  try {
    return evaluate();
  } catch (evaluation_error const &) {
    return std::nullopt;
  }
}

// One expression over `inputs` at one point, by each evaluation path.
struct paths {
  std::vector<expr_t> inputs;
  std::vector<double> point;

  [[nodiscard]] outcome evaluator(expr_t const &e,
                                  undefined_policy<double> const &p) const {
    return guarded([&] {
      scalar_evaluator<double> ev(p);
      for (std::size_t k = 0; k < inputs.size(); ++k)
        ev.set(inputs[k], point[k]);
      return ev.apply(e);
    });
  }
  [[nodiscard]] outcome program(expr_t const &e,
                                undefined_policy<double> const &p) const {
    return guarded(
        [&] { return scalar_program({e}, inputs, {}, p)(point)[0]; });
  }
  [[nodiscard]] outcome t2s(expr_t const &e,
                            undefined_policy<double> const &p) const {
    return guarded([&] {
      tensor_to_scalar_evaluator<double> ev(p);
      for (std::size_t k = 0; k < inputs.size(); ++k)
        ev.set_scalar(inputs[k], point[k]);
      return ev.apply(make_expression<tensor_to_scalar_scalar_wrapper>(e));
    });
  }
};

// Propagates like propagate_undefined and counts how often it was asked.
class counting_policy final : public undefined_policy<double> {
public:
  [[nodiscard]] double
  on_unordered([[maybe_unused]] std::string_view node) const override {
    ++m_calls;
    return nan;
  }
  [[nodiscard]] std::size_t calls() const noexcept { return m_calls; }

private:
  mutable std::size_t m_calls{0};
};

// Every piecewise node with `u` in each operand position that decides it.
inline std::vector<expr_t> piecewise_nodes(expr_t const &u, expr_t const &a,
                                           expr_t const &b) {
  return {sign(u),
          abs(u),
          lt(u, a),
          lt(a, u),
          gt(u, a),
          gt(a, u),
          le(u, a),
          le(a, u),
          ge(u, a),
          ge(a, u),
          eq(u, a),
          eq(a, u),
          ne(u, a),
          ne(a, u),
          max(u, a),
          max(a, u),
          min(u, a),
          min(a, u),
          if_then_else(u, a, b)};
}

} // namespace undefined_test

TEST(UndefinedPolicy, PoliciesReturnNaNOrThrowNamingTheNode) {
  EXPECT_TRUE(std::isnan(propagate_undefined<double>{}.on_unordered("max")));
  EXPECT_TRUE(std::isnan(default_undefined_policy<double>().on_unordered("x")));
  try {
    [[maybe_unused]] const auto v =
        throw_on_undefined<double>{}.on_unordered("max");
    FAIL() << "throw_on_undefined returned";
  } catch (evaluation_error const &e) {
    EXPECT_NE(std::string(e.what()).find("max"), std::string::npos);
  }
}

TEST(UndefinedPolicy, KernelKeepsOrderedValuesAndAsksThePolicyOtherwise) {
  using undefined_test::nan;
  const piecewise_kernel<double> k;
  EXPECT_EQ(k.sign(-2.0), -1.0);
  EXPECT_EQ(k.sign(0.0), 0.0);
  EXPECT_EQ(k.sign(3.0), 1.0);
  EXPECT_EQ(k.abs(-2.0), 2.0);
  EXPECT_EQ(k.lt(1.0, 2.0), 1.0);
  EXPECT_EQ(k.lt(2.0, 1.0), 0.0);
  EXPECT_EQ(k.max(1.0, 2.0), 2.0);
  EXPECT_EQ(k.min(1.0, 2.0), 1.0);
  EXPECT_EQ(k.select(1.0, [] { return 5.0; }, [] { return 6.0; }), 5.0);
  EXPECT_EQ(k.select(0.0, [] { return 5.0; }, [] { return 6.0; }), 6.0);
  EXPECT_TRUE(std::isnan(k.sign(nan)));
  EXPECT_TRUE(std::isnan(k.abs(nan)));
  EXPECT_TRUE(std::isnan(k.ne(nan, 1.0)));
  EXPECT_TRUE(std::isnan(k.max(1.0, nan)));
  EXPECT_TRUE(std::isnan(k.min(nan, 1.0)));
  EXPECT_TRUE(
      std::isnan(k.select(nan, [] { return 5.0; }, [] { return 6.0; })));

  const throw_on_undefined<double> strict;
  const piecewise_kernel<double> s(strict);
  EXPECT_EQ(s.max(1.0, 2.0), 2.0);
  EXPECT_THROW(
      { [[maybe_unused]] const auto v = s.sign(nan); }, evaluation_error);
  EXPECT_THROW(
      {
        [[maybe_unused]] const auto v =
            s.select(nan, [] { return 5.0; }, [] { return 6.0; });
      },
      evaluation_error);
  // The selected arm alone is called.
  EXPECT_EQ(s.select(
                1.0, [] { return 5.0; },
                []() -> double { throw evaluation_error("unselected"); }),
            5.0);
}

// The expressions of the report: sqrt(x) is undefined at x = -1.
TEST(UndefinedPolicy, UndefinedOperandReachesTheResult) {
  using namespace undefined_test;
  auto [x, y] = make_scalar_variable("x", "y");
  const std::vector<expr_t> exprs{
      sign(sqrt(x)), max(sqrt(x), y), min(sqrt(x), y), macauley_plus(sqrt(x)),
      lt(sqrt(x), y), ne(sqrt(x), y),
      if_then_else(lt(sqrt(x), y), y, make_scalar_constant(7)),
      // abs(sqrt(x)) as a node: the factory folds it to sqrt(x) from the sign
      // of sqrt before any evaluation.
      make_expression<scalar_ge>(sqrt(x), get_scalar_zero()),
      make_expression<scalar_abs>(sqrt(x))};
  // heaviside(sqrt(x)) folds from the sign of sqrt and reads no operand
  EXPECT_EQ(heaviside(sqrt(x)), get_scalar_one());
  const paths at{{x, y}, {-1.0, 2.0}};
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  for (auto const &e : exprs) {
    SCOPED_TRACE(to_string(e));
    scalar_evaluator<double> ev;
    ev.set(x, -1.0);
    ev.set(y, 2.0);
    EXPECT_TRUE(std::isnan(ev.apply(e)));
    for (auto const &value : {at.evaluator(e, propagate),
                              at.program(e, propagate), at.t2s(e, propagate)}) {
      ASSERT_TRUE(value.has_value());
      EXPECT_TRUE(std::isnan(*value));
    }
    EXPECT_FALSE(at.evaluator(e, strict).has_value());
    EXPECT_FALSE(at.program(e, strict).has_value());
    EXPECT_FALSE(at.t2s(e, strict).has_value());
    // Defined operands are untouched by either policy.
    const paths defined{{x, y}, {4.0, 2.0}};
    EXPECT_TRUE(
        same(defined.evaluator(e, strict), defined.evaluator(e, propagate)));
    EXPECT_TRUE(std::isfinite(*defined.evaluator(e, strict)));
  }
}

TEST(UndefinedPolicy, MaxAndMinDoNotDependOnOperandOrder) {
  using namespace undefined_test;
  auto [a, b] = make_scalar_variable("a", "b");
  const std::vector<double> values{nan, -inf, -1.5, -0.0, 0.0, 2.0, inf};
  const propagate_undefined<double> propagate;
  for (const double va : values)
    for (const double vb : values) {
      const paths ab{{a, b}, {va, vb}};
      for (auto const &[fwd, rev] :
           {std::pair{max(a, b), max(b, a)}, std::pair{min(a, b), min(b, a)}}) {
        const double f = *ab.evaluator(fwd, propagate);
        const double r = *ab.evaluator(rev, propagate);
        EXPECT_EQ(std::isnan(f), std::isnan(va) || std::isnan(vb));
        EXPECT_EQ(std::isnan(f), std::isnan(r));
        EXPECT_TRUE(same(f, r)) << va << ", " << vb;
        EXPECT_TRUE(same(ab.program(fwd, propagate), outcome{f}));
        EXPECT_TRUE(same(ab.t2s(fwd, propagate), outcome{f}));
      }
    }
}

// A tie of signed zeros: max gives +0 and min -0 whatever the operand order,
// so 1 / max(a, b) does not flip between -inf and +inf.
TEST(UndefinedPolicy, MaxAndMinBreakSignedZeroTiesBySign) {
  using namespace undefined_test;
  const piecewise_kernel<double> k;
  EXPECT_FALSE(std::signbit(k.max(-0.0, 0.0)));
  EXPECT_FALSE(std::signbit(k.max(0.0, -0.0)));
  EXPECT_TRUE(std::signbit(k.min(-0.0, 0.0)));
  EXPECT_TRUE(std::signbit(k.min(0.0, -0.0)));
  EXPECT_TRUE(std::signbit(k.max(-0.0, -0.0)));
  EXPECT_FALSE(std::signbit(k.min(0.0, 0.0)));

  auto [a, b] = make_scalar_variable("a", "b");
  const propagate_undefined<double> propagate;
  for (auto const &point : {std::vector{-0.0, 0.0}, std::vector{0.0, -0.0}}) {
    const paths at{{a, b}, point};
    for (auto const &[e, negative] :
         {std::pair{max(a, b), false}, std::pair{min(a, b), true}}) {
      SCOPED_TRACE(to_string(e));
      for (auto const &value :
           {at.evaluator(e, propagate), at.program(e, propagate),
            at.t2s(e, propagate)}) {
        ASSERT_TRUE(value.has_value());
        EXPECT_EQ(*value, 0.0);
        EXPECT_EQ(std::signbit(*value), negative);
      }
    }
  }
}

// IEEE gives pow(-inf, 1.5) = inf and pow(-inf, -1.5) = 0, although a
// negative base with a non-integer exponent has no value.
TEST(UndefinedPolicy, NonIntegerPowOfMinusInfinityIsOutsideTheDomain) {
  using namespace undefined_test;
  auto [x, y] = make_scalar_variable("x", "y");
  const auto half = make_scalar_constant(1) / make_scalar_constant(2);
  const auto three_halves = make_scalar_constant(3) / make_scalar_constant(2);
  const std::vector<expr_t> exprs{pow(x, three_halves), pow(x, -three_halves),
                                  pow(pow(x, half), make_scalar_constant(-3)),
                                  diff(pow(x, three_halves), x), pow(x, y)};
  const paths at{{x, y}, {-inf, 1.5}};
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  for (auto const &e : exprs) {
    SCOPED_TRACE(to_string(e));
    for (auto const &value : {at.evaluator(e, propagate),
                              at.program(e, propagate), at.t2s(e, propagate)}) {
      ASSERT_TRUE(value.has_value());
      EXPECT_TRUE(std::isnan(*value));
    }
    EXPECT_FALSE(at.evaluator(e, strict).has_value());
    EXPECT_FALSE(at.program(e, strict).has_value());
    EXPECT_FALSE(at.t2s(e, strict).has_value());
  }

  for (const double n : {2.0, 3.0, -2.0, -3.0}) {
    const paths integer{{x, y}, {-inf, n}};
    const auto e = pow(x, y);
    for (auto const &value :
         {integer.evaluator(e, strict), integer.program(e, strict),
          integer.t2s(e, strict)}) {
      ASSERT_TRUE(value.has_value()) << n;
      EXPECT_EQ(*value, std::pow(-inf, n)) << n;
      EXPECT_EQ(std::signbit(*value), std::signbit(std::pow(-inf, n))) << n;
    }
  }
}

// The same for the tensor-to-scalar pow node, with tr(A) = -inf.
TEST(UndefinedPolicy, NonIntegerPowOfAMinusInfiniteTraceIsOutsideTheDomain) {
  using namespace undefined_test;
  auto const A = make_expression<tensor>("A", 2, 2);
  auto data = std::make_shared<tensor_data<double, 2, 2>>();
  std::fill_n(data->raw_data(), 4, -inf);
  const auto three_halves = make_scalar_constant(3) / make_scalar_constant(2);
  const throw_on_undefined<double> strict;
  tensor_to_scalar_evaluator<double> ev;
  tensor_to_scalar_evaluator<double> strict_ev(strict);
  ev.set(A, data);
  strict_ev.set(A, data);
  for (auto const &c : {three_halves, -three_halves}) {
    const auto e = pow(trace(A), c);
    SCOPED_TRACE(to_string(e));
    EXPECT_TRUE(std::isnan(ev.apply(e)));
    EXPECT_THROW(strict_ev.apply(e), evaluation_error);
  }
  EXPECT_EQ(strict_ev.apply(pow(trace(A), make_scalar_constant(2))), inf);
}

// A function of a NaN operand is NaN in every evaluator and under every
// policy, also where C gives a number: pow(1, NaN) and pow(NaN, 0) are 1 in C.
// pow(inf, 0) and pow(1, inf) stay 1.
TEST(UndefinedPolicy, FunctionOfANaNOperandIsNaNInEveryEvaluator) {
  using namespace undefined_test;
  auto [x, y] = make_scalar_variable("x", "y");
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  // x, y, and whether f(x, y) is NaN
  const std::vector<std::tuple<double, double, bool>> points{
      {1.0, nan, true},  {nan, 0.0, true},  {nan, -0.0, true},
      {nan, 2.0, true},  {inf, 0.0, false}, {-inf, 0.0, false},
      {1.0, inf, false}, {2.0, 0.0, false}};
  for (auto const &[a, b, undefined] : points) {
    SCOPED_TRACE(std::to_string(a) + ", " + std::to_string(b));
    const paths at{{x, y}, {a, b}};
    for (auto const *policy :
         std::initializer_list<undefined_policy<double> const *>{&propagate,
                                                                 &strict}) {
      const auto e = pow(x, y);
      for (auto const &value : {at.evaluator(e, *policy),
                                at.program(e, *policy), at.t2s(e, *policy)}) {
        ASSERT_TRUE(value.has_value());
        if (undefined)
          EXPECT_TRUE(std::isnan(*value));
        else
          EXPECT_EQ(*value, std::pow(a, b));
      }
      for (auto const &value :
           {at.evaluator(exp(x), *policy), at.program(exp(x), *policy),
            at.t2s(exp(x), *policy)}) {
        ASSERT_TRUE(value.has_value());
        EXPECT_EQ(std::isnan(*value), std::isnan(a));
      }
    }
  }

  // tensor-to-scalar pow(tr(A), tr(B)) and the tensor evaluator: pow(x, y)*C,
  // and pow(A, y) at y = 0, NaN in every entry if A has a NaN entry
  auto const A = make_expression<tensor>("A", 2, 2);
  auto const B = make_expression<tensor>("B", 2, 2);
  auto const C = make_expression<tensor>("C", 2, 2);
  auto data = [](double first) {
    auto d = std::make_shared<tensor_data<double, 2, 2>>();
    std::fill_n(d->raw_data(), 4, 0.0);
    d->raw_data()[0] = first;
    return d;
  };
  for (auto const &[a, b, undefined] : points) {
    SCOPED_TRACE(std::to_string(a) + ", " + std::to_string(b));
    for (auto const *policy :
         std::initializer_list<undefined_policy<double> const *>{&propagate,
                                                                 &strict}) {
      tensor_to_scalar_evaluator<double> t2s(*policy);
      t2s.set(A, data(a));
      t2s.set(B, data(b));
      const double t2s_value = t2s.apply(pow(trace(A), trace(B)));
      EXPECT_EQ(std::isnan(t2s_value), undefined);
      EXPECT_EQ(std::isnan(t2s.apply(exp(trace(A)))), std::isnan(a));

      tensor_evaluator<double> ev(*policy);
      ev.set(C, data(1.0));
      ev.set(A, data(a));
      ev.set_scalar(x, a);
      ev.set_scalar(y, b);
      const auto scaled = ev.apply(pow(x, y) * C);
      EXPECT_EQ(std::isnan(scaled->raw_data()[0]), undefined);
      const auto scaled_exp = ev.apply(exp(x) * C);
      EXPECT_EQ(std::isnan(scaled_exp->raw_data()[0]), std::isnan(a));
      if (b == 0.0) {
        const auto power = ev.apply(pow(A, y));
        for (std::size_t i = 0; i < 4; ++i)
          if (std::isnan(a))
            EXPECT_TRUE(std::isnan(power->raw_data()[i])) << i;
          else
            EXPECT_EQ(power->raw_data()[i], i == 0 || i == 3 ? 1.0 : 0.0) << i;
      }
    }
  }
}

// A policy that does not outlive its evaluator cannot be given as a temporary.
TEST(UndefinedPolicy, TemporaryPolicyIsRejected) {
  using strict = throw_on_undefined<double>;
  using expr_list = std::vector<scalar_program::expr_t>;
  static_assert(!std::is_constructible_v<piecewise_kernel<double>, strict>);
  static_assert(!std::is_constructible_v<scalar_evaluator<double>, strict>);
  static_assert(!std::is_constructible_v<tensor_evaluator<double>, strict>);
  static_assert(
      !std::is_constructible_v<tensor_to_scalar_evaluator<double>, strict>);
  static_assert(!std::is_constructible_v<scalar_program, expr_list, expr_list,
                                         expr_list, strict>);
  static_assert(
      std::is_constructible_v<piecewise_kernel<double>, strict const &>);
  static_assert(
      std::is_constructible_v<scalar_evaluator<double>, strict const &>);
  static_assert(
      std::is_constructible_v<tensor_evaluator<double>, strict const &>);
  static_assert(std::is_constructible_v<tensor_to_scalar_evaluator<double>,
                                        strict const &>);
  static_assert(std::is_constructible_v<scalar_program, expr_list, expr_list,
                                        expr_list, strict const &>);
  SUCCEED();
}

// The program computes both arms of if_then_else, but under a throwing policy
// it throws only where the evaluator, which applies the selected arm, does.
TEST(UndefinedPolicy, ProgramIgnoresTheUnselectedArmUnderAThrowingPolicy) {
  using namespace undefined_test;
  auto x = make_expression<scalar>("x");
  const auto zero = get_scalar_zero();
  const auto e =
      if_then_else(gt(x, zero), max(log(x), make_scalar_constant(1)), zero);
  const throw_on_undefined<double> strict;
  const std::vector<double> guarded{2.0, 3.0, -1.0, 0.0, 0.5};
  for (const double v : guarded) {
    const paths at{{x}, {v}};
    const auto ref = at.evaluator(e, strict);
    ASSERT_TRUE(ref.has_value()) << v;
    EXPECT_TRUE(same(at.program(e, strict), ref)) << v;
    EXPECT_TRUE(same(at.t2s(e, strict), ref)) << v;
  }

  // A batch over several blocks: the guarded points do not abort it.
  const scalar_program program({e}, {x}, {}, strict);
  std::vector<double> in(600), out(600);
  for (std::size_t i = 0; i < in.size(); ++i)
    in[i] = guarded[i % guarded.size()];
  program.evaluate(in, in.size(), out);
  for (std::size_t i = 0; i < in.size(); ++i)
    ASSERT_TRUE(same(out[i], *paths{{x}, {in[i]}}.evaluator(e, strict))) << i;

  // An undefined operand that the evaluator does reach still throws.
  in[400] = nan;
  EXPECT_THROW(program.evaluate(in, in.size(), out), evaluation_error);
  const auto reached =
      if_then_else(gt(x, zero), log(x), max(sqrt(x), make_scalar_constant(1)));
  const paths negative{{x}, {-1.0}};
  EXPECT_FALSE(negative.evaluator(reached, strict).has_value());
  EXPECT_FALSE(negative.program(reached, strict).has_value());
}

// A piecewise node never turns an undefined operand it depends on into a
// finite value; an undefined arm that is not selected does not matter.
TEST(UndefinedPolicy, NoPiecewiseNodeHidesAnUndefinedOperand) {
  using namespace undefined_test;
  auto [u, a, b] = make_scalar_variable("u", "a", "b");
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  for (const double va : {-2.0, 0.0, 3.0, inf, -inf}) {
    const paths at{{u, a, b}, {nan, va, 1.0}};
    for (auto const &e : piecewise_nodes(u, a, b)) {
      SCOPED_TRACE(to_string(e));
      for (auto const &value :
           {at.evaluator(e, propagate), at.program(e, propagate),
            at.t2s(e, propagate)}) {
        ASSERT_TRUE(value.has_value());
        EXPECT_TRUE(std::isnan(*value));
      }
      EXPECT_FALSE(at.evaluator(e, strict).has_value());
      EXPECT_FALSE(at.program(e, strict).has_value());
      EXPECT_FALSE(at.t2s(e, strict).has_value());
    }
    // Defined condition a, undefined arm u: lazy in the unselected arm.
    for (auto const &[e, selects_u] :
         {std::pair{if_then_else(a, u, b), va != 0.0},
          std::pair{if_then_else(a, b, u), va == 0.0}}) {
      SCOPED_TRACE(to_string(e));
      for (auto const *policy :
           {static_cast<undefined_policy<double> const *>(&propagate),
            static_cast<undefined_policy<double> const *>(&strict)}) {
        for (auto const &value : {at.evaluator(e, *policy),
                                  at.program(e, *policy), at.t2s(e, *policy)}) {
          ASSERT_TRUE(value.has_value());
          EXPECT_EQ(std::isnan(*value), selects_u);
          if (!selects_u) {
            EXPECT_EQ(*value, 1.0);
          }
        }
      }
    }
  }
}

// Random expressions over every node type at points that make operands
// undefined: NaN and infinite inputs, negative arguments of sqrt and log.
TEST(UndefinedPolicy, EvaluationPathsAgreeOnUndefinedPoints) {
  using namespace undefined_test;
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  const std::vector<expr_t> inputs{x, y, z};
  const std::vector<std::vector<double>> points{
      {0.5, 1.5, 2.5},  {-1.0, 2.0, 0.0}, {nan, 1.0, -2.0}, {1.0, nan, 0.0},
      {2.0, -3.0, nan}, {inf, -1.0, 0.5}, {-0.5, -inf, 1.0}};
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  std::size_t undefined{0}, thrown{0}, guarded{0};
  for (unsigned seed = 1; seed <= 300; ++seed) {
    program_test::generator gen(seed, inputs);
    const auto e = gen(4);
    for (auto const &point : points) {
      const paths at{inputs, point};
      const auto ref = at.evaluator(e, propagate);
      ASSERT_TRUE(ref.has_value());
      ASSERT_TRUE(same(at.program(e, propagate), ref)) << to_string(e);
      ASSERT_TRUE(same(at.t2s(e, propagate), ref)) << to_string(e);
      undefined += std::isnan(*ref) ? 1u : 0u;

      const auto strict_ref = at.evaluator(e, strict);
      ASSERT_TRUE(same(at.t2s(e, strict), strict_ref)) << to_string(e);
      ASSERT_TRUE(same(at.program(e, strict), strict_ref)) << to_string(e);
      // Points where the policy is asked only about an unselected arm: the
      // eager pass of the program asks it, the evaluator does not.
      const counting_policy eager, lazy;
      [[maybe_unused]] const auto eager_value = at.program(e, eager);
      [[maybe_unused]] const auto lazy_value = at.evaluator(e, lazy);
      guarded += eager.calls() > 0 && lazy.calls() == 0 ? 1u : 0u;
      // A strict evaluation that returns saw no undefined operand in a
      // piecewise node, so it is the propagating result.
      if (strict_ref) {
        ASSERT_TRUE(same(strict_ref, ref)) << to_string(e);
      }
      thrown += strict_ref ? 0u : 1u;
    }
    // All points in one call: the values of the evaluator, or a throw if it
    // throws at any of them.
    const scalar_program program({e}, inputs, {}, strict);
    std::vector<double> in(inputs.size() * points.size());
    std::vector<double> out(points.size());
    for (std::size_t i = 0; i < points.size(); ++i)
      for (std::size_t k = 0; k < inputs.size(); ++k)
        in[k * points.size() + i] = points[i][k];
    bool batch = true;
    try {
      program.evaluate(in, points.size(), out);
    } catch (evaluation_error const &) {
      batch = false;
    }
    bool any_throws = false;
    for (std::size_t i = 0; i < points.size(); ++i) {
      const auto ref = paths{inputs, points[i]}.evaluator(e, strict);
      any_throws = any_throws || !ref;
      if (batch && ref) {
        ASSERT_TRUE(same(out[i], *ref)) << to_string(e);
      }
    }
    ASSERT_EQ(batch, !any_throws) << to_string(e);
  }
  EXPECT_GT(undefined, 100u);
  EXPECT_GT(thrown, 100u);
  EXPECT_GT(guarded, 0u);
}

TEST(UndefinedPolicy, TensorToScalarIfThenElseWithUndefinedCondition) {
  using undefined_test::nan;
  auto x = make_expression<scalar>("x");
  auto wrap = [](double v) {
    return make_expression<tensor_to_scalar_scalar_wrapper>(
        make_expression<scalar_constant>(v));
  };
  auto cond = make_expression<tensor_to_scalar_scalar_wrapper>(sqrt(x));
  auto e = if_then_else(cond, wrap(5.0), wrap(6.0));

  tensor_to_scalar_evaluator<double> ev;
  ev.set_scalar(x, -1.0);
  EXPECT_TRUE(std::isnan(ev.apply(e)));
  ev.set_scalar(x, 4.0);
  EXPECT_EQ(ev.apply(e), 5.0);

  const throw_on_undefined<double> strict;
  tensor_to_scalar_evaluator<double> strict_ev(strict);
  strict_ev.set_scalar(x, -1.0);
  EXPECT_THROW(strict_ev.apply(e), evaluation_error);
  strict_ev.set_scalar(x, 0.0);
  EXPECT_EQ(strict_ev.apply(e), 6.0);
}

TEST(UndefinedPolicy, TensorIfThenElseWithUndefinedCondition) {
  using undefined_test::nan;
  auto x = make_expression<scalar>("x");
  auto A = make_expression<tensor>("A", 2, 2);
  auto B = make_expression<tensor>("B", 2, 2);
  auto data = [](double v) {
    auto d = std::make_shared<tensor_data<double, 2, 2>>();
    std::fill_n(d->raw_data(), 4, v);
    return d;
  };
  const std::vector<expression_holder<tensor_expression>> exprs{
      if_then_else(sqrt(x), A, B),
      if_then_else(make_expression<tensor_to_scalar_scalar_wrapper>(sqrt(x)), A,
                   B)};
  const throw_on_undefined<double> strict;
  for (std::size_t n = 0; n < exprs.size(); ++n) {
    SCOPED_TRACE(n == 0 ? "scalar condition" : "tensor-to-scalar condition");
    auto const &e = exprs[n];
    tensor_evaluator<double> ev;
    tensor_evaluator<double> strict_ev(strict);
    for (auto *target : {&ev, &strict_ev}) {
      target->set(A, data(1.0));
      target->set(B, data(2.0));
      target->set_scalar(x, -1.0);
    }
    const auto undefined = ev.apply(e);
    ASSERT_NE(undefined, nullptr);
    EXPECT_EQ(undefined->dim(), 2u);
    EXPECT_EQ(undefined->rank(), 2u);
    for (std::size_t i = 0; i < 4; ++i)
      EXPECT_TRUE(std::isnan(undefined->raw_data()[i]));
    EXPECT_THROW(strict_ev.apply(e), evaluation_error);

    for (auto *target : {&ev, &strict_ev}) {
      target->set_scalar(x, 4.0);
      EXPECT_EQ(target->apply(e)->raw_data()[0], 1.0);
      target->set_scalar(x, 0.0);
      EXPECT_EQ(target->apply(e)->raw_data()[3], 2.0);
    }
  }
}

namespace undefined_test {

// A dim x dim rank-2 tensor with the given row-major entries.
template <std::size_t Dim>
std::shared_ptr<tensor_data<double, Dim, 2>>
matrix(std::array<double, Dim * Dim> const &entries) {
  auto d = std::make_shared<tensor_data<double, Dim, 2>>();
  std::copy(entries.begin(), entries.end(), d->raw_data());
  return d;
}

// Singular points (zero, a nonzero one of rank dim-1 with determinant exactly
// 0, and in 2D one whose determinant is -0.0), one invertible point, and a
// just-invertible one (determinant 1e-300, inverse diag(1/eps)), per dimension.
template <std::size_t Dim> struct inverse_points;
template <> struct inverse_points<2> {
  static auto singular() {
    return std::vector{matrix<2>({0, 0, 0, 0}), matrix<2>({1, 2, 2, 4}),
                       matrix<2>({0, 1, 0, -1})};
  }
  static auto invertible() { return matrix<2>({2, 1, -1, 3}); }
  static constexpr double eps = 1e-150;
  static auto just_invertible() { return matrix<2>({eps, 0, 0, eps}); }
};
template <> struct inverse_points<3> {
  static auto singular() {
    return std::vector{matrix<3>({0, 0, 0, 0, 0, 0, 0, 0, 0}),
                       matrix<3>({1, 2, 3, 2, 4, 6, 0, 0, 1})};
  }
  static auto invertible() { return matrix<3>({2, 1, 0, -1, 3, 1, 0, 1, 4}); }
  static constexpr double eps = 1e-100;
  static auto just_invertible() {
    return matrix<3>({eps, 0, 0, 0, eps, 0, 0, 0, eps});
  }
};

template <std::size_t Dim> void check_singular_inverse() {
  auto const A = make_expression<tensor>("A", Dim, 2);
  const std::vector<expression_holder<tensor_expression>> exprs{
      inv(A), pow(A, -1), pow(A, -2), trans(inv(A)) + A};
  const throw_on_undefined<double> strict;
  for (auto e : exprs) {
    SCOPED_TRACE(to_string(e));
    for (auto const &point : inverse_points<Dim>::singular()) {
      tensor_evaluator<double> ev;
      ev.set(A, point);
      const auto value = ev.apply(e);
      ASSERT_NE(value, nullptr);
      EXPECT_EQ(value->dim(), Dim);
      EXPECT_EQ(value->rank(), 2u);
      for (std::size_t i = 0; i < Dim * Dim; ++i)
        EXPECT_TRUE(std::isnan(value->raw_data()[i])) << "entry " << i;

      tensor_evaluator<double> strict_ev(strict);
      strict_ev.set(A, point);
      try {
        [[maybe_unused]] const auto v = strict_ev.apply(e);
        ADD_FAILURE() << "throw_on_undefined returned";
      } catch (evaluation_error const &error) {
        EXPECT_NE(std::string(error.what()).find("inv"), std::string::npos)
            << error.what();
      }
    }

    // At an invertible point both policies give the plain value.
    tensor_evaluator<double> ev;
    tensor_evaluator<double> strict_ev(strict);
    ev.set(A, inverse_points<Dim>::invertible());
    strict_ev.set(A, inverse_points<Dim>::invertible());
    const auto value = ev.apply(e);
    const auto strict_value = strict_ev.apply(e);
    for (std::size_t i = 0; i < Dim * Dim; ++i) {
      EXPECT_TRUE(std::isfinite(value->raw_data()[i]));
      EXPECT_TRUE(same(value->raw_data()[i], strict_value->raw_data()[i]));
    }
  }

  // The plain value is tmech's inverse.
  tensor_evaluator<double> ev;
  auto const point = inverse_points<Dim>::invertible();
  ev.set(A, point);
  const auto value = ev.apply(inv(A));
  const auto expected = tmech::eval(tmech::inv(point->data()));
  for (std::size_t i = 0; i < Dim * Dim; ++i)
    EXPECT_DOUBLE_EQ(value->raw_data()[i], expected.raw_data()[i]);

  // A tiny nonzero determinant is not singular: no policy value, no throw.
  // (pow(A,-2) is left out: det(A^2) underflows to 0 there.)
  constexpr double big = 1 / inverse_points<Dim>::eps;
  for (auto e : {inv(A), pow(A, -1)}) {
    SCOPED_TRACE(to_string(e));
    tensor_evaluator<double> strict_ev(strict);
    strict_ev.set(A, inverse_points<Dim>::just_invertible());
    const auto tiny = strict_ev.apply(e);
    for (std::size_t i = 0; i < Dim * Dim; ++i)
      EXPECT_NEAR(tiny->raw_data()[i], i % (Dim + 1) == 0 ? big : 0.0,
                  1e-14 * big)
          << "entry " << i;
  }
}

} // namespace undefined_test

// inv of a singular tensor has no value: the policy decides it, in Debug and
// Release alike, instead of a tmech assertion (Debug) or inf/NaN (Release).
TEST(UndefinedPolicy, SingularInverseGivesThePolicyValue) {
  undefined_test::check_singular_inverse<2>();
  undefined_test::check_singular_inverse<3>();
}

// diff(det(A), A) is cof(A): finite at a singular A, where it is the cofactor
// (0 at the zero matrix) under both policies, and the cofactor elsewhere.
namespace undefined_test {
template <std::size_t Dim> void check_determinant_derivative() {
  auto const A = make_expression<tensor>("A", Dim, 2);
  auto const derivative = diff(det(A), A);
  const throw_on_undefined<double> strict;
  auto points = inverse_points<Dim>::singular();
  points.push_back(inverse_points<Dim>::invertible());
  for (auto const &point : points) {
    auto const cofactor = tmech::eval(tmech::cof(point->data()));
    tensor_evaluator<double> ev;
    tensor_evaluator<double> strict_ev(strict);
    ev.set(A, point);
    strict_ev.set(A, point);
    const auto value = ev.apply(derivative);
    const auto strict_value = strict_ev.apply(derivative);
    for (std::size_t i = 0; i < Dim * Dim; ++i) {
      EXPECT_NEAR(value->raw_data()[i], cofactor.raw_data()[i], 1e-12) << i;
      EXPECT_TRUE(same(value->raw_data()[i], strict_value->raw_data()[i]));
    }
  }
}
} // namespace undefined_test

TEST(UndefinedPolicy, DeterminantDerivativeAtASingularOperandIsTheCofactor) {
  undefined_test::check_determinant_derivative<2>();
  undefined_test::check_determinant_derivative<3>();
}

// A policy that only decides undefined operands decides a singular inverse
// the same way, and is asked once per inverse.
TEST(UndefinedPolicy, SingularInverseAsksAnOperandOnlyPolicy) {
  auto const A = make_expression<tensor>("A", 3, 2);
  const undefined_test::counting_policy counting;
  tensor_evaluator<double> ev(counting);
  ev.set(A, undefined_test::inverse_points<3>::singular().front());
  const auto value = ev.apply(inv(A));
  EXPECT_TRUE(std::isnan(value->raw_data()[0]));
  EXPECT_EQ(counting.calls(), 1u);
}

// The policy reaches a singular inverse below a tensor-to-scalar node, and an
// unselected arm with a singular inverse is not evaluated.
TEST(UndefinedPolicy, SingularInverseInTensorToScalarAndUnselectedArm) {
  auto const x = make_expression<scalar>("x");
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  auto const zero = undefined_test::inverse_points<3>::singular().front();
  auto const regular = undefined_test::inverse_points<3>::invertible();
  const throw_on_undefined<double> strict;

  tensor_to_scalar_evaluator<double> t2s;
  tensor_to_scalar_evaluator<double> strict_t2s(strict);
  for (auto *target : {&t2s, &strict_t2s})
    target->set(A, zero);
  EXPECT_TRUE(std::isnan(t2s.apply(trace(inv(A)))));
  EXPECT_THROW(strict_t2s.apply(trace(inv(A))), evaluation_error);

  auto const e =
      if_then_else(gt(x, make_expression<scalar_constant>(0)), inv(A), B);
  tensor_evaluator<double> strict_ev(strict);
  strict_ev.set(A, zero);
  strict_ev.set(B, regular);
  strict_ev.set_scalar(x, -1.0);
  const auto value = strict_ev.apply(e);
  for (std::size_t i = 0; i < 9; ++i)
    EXPECT_EQ(value->raw_data()[i], regular->raw_data()[i]);
  strict_ev.set_scalar(x, 1.0);
  EXPECT_THROW(strict_ev.apply(e), evaluation_error);
}

namespace undefined_test {

// Decides a singular inverse with a fixed number; an undefined operand is NaN.
class constant_singular_policy final : public undefined_policy<double> {
public:
  static constexpr double value = 7.0;
  [[nodiscard]] double
  on_unordered([[maybe_unused]] std::string_view node) const override {
    return nan;
  }
  [[nodiscard]] double
  on_singular([[maybe_unused]] std::string_view node) const override {
    return value;
  }
};

template <std::size_t Dim>
std::shared_ptr<tensor_data<double, Dim, 4>>
rank4(tmech::tensor<double, Dim, 4> const &t) {
  auto d = std::make_shared<tensor_data<double, Dim, 4>>();
  d->data() = t;
  return d;
}

// An annotation of a rank-4 symbol, the points at which its inverse is
// singular, and invertible points with the value tmech gives there.
template <std::size_t Dim> struct rank4_inverse_case {
  using tensor4 = tmech::tensor<double, Dim, 4>;
  std::string name;
  std::function<void(expression_holder<tensor_expression> const &)> annotate;
  std::vector<tensor4> singular;
  std::vector<std::pair<tensor4, tensor4>> invertible;
};

// MinorMajor operands go through tmech::inv (Voigt), all others through
// tmech::invf (full matrix). I⊗I has rank one in both; I_sym and a stiffness
// with a minor-symmetric, not major-symmetric perturbation are singular as a
// full matrix only. A subnormal-scaled identity has a pivot whose reciprocal
// overflows. An eps-scaled identity is invertible although the product of its
// pivots underflows.
template <std::size_t Dim> std::vector<rank4_inverse_case<Dim>> rank4_cases() {
  using tensor4 = tmech::tensor<double, Dim, 4>;
  const tmech::tensor<double, Dim, 2> I = tmech::eye<double, Dim, 2>();
  const tensor4 zero{};
  const tensor4 IxI = tmech::otimes(I, I);
  const tensor4 Iu = tmech::otimesu(I, I);
  const tensor4 Isym = 0.5 * (tmech::otimesu(I, I) + tmech::otimesl(I, I));
  constexpr double eps = 1e-150;
  auto with_inv = [](tensor4 const &t) {
    return std::pair<tensor4, tensor4>{t, tmech::inv(t)};
  };
  auto with_invf = [](tensor4 const &t) {
    return std::pair<tensor4, tensor4>{t, tmech::invf(t)};
  };
  const tensor4 stiffness = 2.0 * Isym + IxI;
  const tensor4 tiny_sym = eps * Isym;
  const tensor4 general = Iu + IxI;
  const tensor4 tiny_general = eps * Iu;
  constexpr double subnormal = 1e-310;
  tensor4 perturbed = stiffness;
  perturbed(0, 0, 1, 1) += 0.1;
  const tensor4 scaled_IxI = 0.1 * IxI;
  const tensor4 scaled_Isym = 0.3 * Isym;
  const tensor4 subnormal_sym = subnormal * Isym;
  const tensor4 subnormal_general = subnormal * Iu;
  const std::vector<tensor4> full_singular{
      zero, IxI, Isym, scaled_Isym, perturbed, subnormal_general};
  return {
      {"MinorMajor",
       [](auto C) { C.assumption(MinorMajor{}); },
       {zero, IxI, scaled_IxI, subnormal_sym},
       {with_inv(stiffness), with_inv(tiny_sym)}},
      {"Minor", [](auto C) { C.assumption(Minor{}); }, full_singular, {}},
      {"Major",
       [](auto C) { C.assumption(Major{}); },
       full_singular,
       {with_invf(general), with_invf(tiny_general)}},
      {"none",
       [](auto const &) {},
       full_singular,
       {with_invf(general), with_invf(tiny_general)}},
  };
}

template <std::size_t Dim> void check_singular_rank4_inverse() {
  constexpr std::size_t size = Dim * Dim * Dim * Dim;
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  const constant_singular_policy constant;
  for (auto const &c : rank4_cases<Dim>()) {
    SCOPED_TRACE(c.name);
    auto const C = make_expression<tensor>("C", Dim, 4);
    c.annotate(C);
    const std::vector<expression_holder<tensor_expression>> exprs{
        inv(C), inv(C) + C,
        inner_product(inv(C), sequence{3, 4}, C, sequence{1, 2})};
    for (std::size_t p = 0; p < c.singular.size(); ++p) {
      SCOPED_TRACE("singular point " + std::to_string(p));
      for (auto e : exprs) {
        SCOPED_TRACE(to_string(e));
        for (auto const *policy :
             {static_cast<undefined_policy<double> const *>(
                  &default_undefined_policy<double>()),
              static_cast<undefined_policy<double> const *>(&propagate)}) {
          tensor_evaluator<double> ev(*policy);
          ev.set(C, rank4<Dim>(c.singular[p]));
          const auto value = ev.apply(e);
          ASSERT_NE(value, nullptr);
          for (std::size_t i = 0; i < size; ++i)
            EXPECT_TRUE(std::isnan(value->raw_data()[i])) << "entry " << i;
        }
        tensor_evaluator<double> strict_ev(strict);
        strict_ev.set(C, rank4<Dim>(c.singular[p]));
        try {
          [[maybe_unused]] const auto v = strict_ev.apply(e);
          ADD_FAILURE() << "throw_on_undefined returned";
        } catch (evaluation_error const &error) {
          EXPECT_NE(std::string(error.what()).find("inv"), std::string::npos)
              << error.what();
        }
      }
      tensor_evaluator<double> constant_ev(constant);
      constant_ev.set(C, rank4<Dim>(c.singular[p]));
      const auto value = constant_ev.apply(inv(C));
      for (std::size_t i = 0; i < size; ++i)
        EXPECT_EQ(value->raw_data()[i], constant_singular_policy::value)
            << "entry " << i;
    }

    // At an invertible point every policy gives tmech's inverse.
    for (std::size_t p = 0; p < c.invertible.size(); ++p) {
      SCOPED_TRACE("invertible point " + std::to_string(p));
      auto const &[point, expected] = c.invertible[p];
      for (auto const *policy :
           {static_cast<undefined_policy<double> const *>(&propagate),
            static_cast<undefined_policy<double> const *>(&strict),
            static_cast<undefined_policy<double> const *>(&constant)}) {
        tensor_evaluator<double> ev(*policy);
        ev.set(C, rank4<Dim>(point));
        const auto value = ev.apply(inv(C));
        for (std::size_t i = 0; i < size; ++i) {
          EXPECT_TRUE(std::isfinite(value->raw_data()[i])) << "entry " << i;
          EXPECT_TRUE(same(value->raw_data()[i], expected.raw_data()[i]))
              << "entry " << i;
        }
      }
    }
  }
}

} // namespace undefined_test

// A singular rank-4 operand has no inverse either: every policy decides it as
// for rank 2, on the tmech::inv (MinorMajor) and the tmech::invf path alike.
TEST(UndefinedPolicy, SingularRank4InverseGivesThePolicyValue) {
  undefined_test::check_singular_rank4_inverse<2>();
  undefined_test::check_singular_rank4_inverse<3>();
}

namespace undefined_test {

// Seeded, exactly minor-symmetric rank-4 values, not major-symmetric; entries
// from the raw mt19937 output, so they are the same on every platform.
template <std::size_t Dim>
std::vector<tmech::tensor<double, Dim, 4>> minor_symmetric_draws() {
  std::mt19937 rng(669);
  std::vector<tmech::tensor<double, Dim, 4>> draws(50);
  for (auto &t : draws)
    for (std::size_t i = 0; i < Dim; ++i)
      for (std::size_t j = i; j < Dim; ++j)
        for (std::size_t k = 0; k < Dim; ++k)
          for (std::size_t l = k; l < Dim; ++l) {
            const double v = static_cast<double>(rng() % 2001) / 100.0 - 10.0;
            t(i, j, k, l) = t(j, i, k, l) = t(i, j, l, k) = t(j, i, l, k) = v;
          }
  return draws;
}

template <std::size_t Dim> void check_minor_symmetric_inverse() {
  constexpr std::size_t n = Dim * Dim;
  auto C = make_expression<tensor>("C", Dim, 4);
  C.assumption(Minor{});
  const throw_on_undefined<double> strict;
  std::size_t nonzero_pivots = 0;
  for (auto const &draw : minor_symmetric_draws<Dim>()) {
    std::array<double, n * n> matrix{};
    std::copy_n(draw.raw_data(), n * n, matrix.begin());
    nonzero_pivots += !tmech_ops::detail::lu_has_zero_pivot<n>(matrix);
    tensor_evaluator<double> ev;
    ev.set(C, rank4<Dim>(draw));
    const auto value = ev.apply(inv(C));
    for (std::size_t i = 0; i < n * n; ++i)
      EXPECT_TRUE(std::isnan(value->raw_data()[i])) << "entry " << i;
    tensor_evaluator<double> strict_ev(strict);
    strict_ev.set(C, rank4<Dim>(draw));
    EXPECT_THROW(strict_ev.apply(inv(C)), evaluation_error);
  }
  if constexpr (Dim == 2) {
    EXPECT_GT(nonzero_pivots, 0u) << "no draw where rounding hides the zero "
                                     "pivot; the test does not discriminate";
  }
}

} // namespace undefined_test

// An exactly minor-symmetric operand is singular as a full matrix by
// construction, also where rounding in the factorization leaves no zero pivot.
TEST(UndefinedPolicy, ExactlyMinorSymmetricRank4InverseIsSingular) {
  undefined_test::check_minor_symmetric_inverse<2>();
  undefined_test::check_minor_symmetric_inverse<3>();
}

namespace undefined_test {

// Decides a function outside its domain with a fixed number and records the
// function's name; an undefined operand is NaN.
class constant_domain_policy final : public undefined_policy<double> {
public:
  static constexpr double value = 7.0;
  [[nodiscard]] double
  on_unordered([[maybe_unused]] std::string_view node) const override {
    return nan;
  }
  [[nodiscard]] double on_domain_error(std::string_view node) const override {
    names.emplace_back(node);
    return value;
  }
  mutable std::vector<std::string> names;
};

// The message of the evaluation_error that `evaluate` throws, or "" if it
// returns.
template <typename Evaluate> std::string error_of(Evaluate &&evaluate) {
  try {
    [[maybe_unused]] const auto v = evaluate();
  } catch (evaluation_error const &e) {
    return e.what();
  }
  return "";
}

inline bool names_node(std::string const &message, std::string const &node) {
  return message.find(node) != std::string::npos;
}

} // namespace undefined_test

// NaN from ordered operands is outside the domain and goes to the policy; NaN
// from a NaN operand propagates. Integer powers are not domain errors; poles
// are not either, but throw_on_undefined throws at them too.
TEST(UndefinedPolicy, KernelAsksThePolicyOutsideTheDomain) {
  using undefined_test::inf;
  using undefined_test::nan;
  const piecewise_kernel<double> k;
  EXPECT_TRUE(std::isnan(k.log(-1.0)));
  EXPECT_EQ(k.log(0.0), -inf);
  EXPECT_EQ(k.log(1.0), 0.0);
  EXPECT_TRUE(std::isnan(k.sqrt(-1.0)));
  EXPECT_TRUE(std::signbit(k.sqrt(-0.0)));
  EXPECT_TRUE(std::isnan(k.asin(1.5)));
  EXPECT_TRUE(std::isnan(k.acos(-1.5)));
  EXPECT_TRUE(std::isnan(k.pow(-8.0, 0.5)));
  EXPECT_EQ(k.pow(-2.0, 3.0), -8.0);

  const throw_on_undefined<double> strict;
  const piecewise_kernel<double> s(strict);
  for (auto const &[node, f] :
       std::vector<std::pair<std::string, std::function<double()>>>{
           {"log", [&] { return s.log(-1.0); }},
           {"log", [&] { return s.log(-inf); }},
           {"sqrt", [&] { return s.sqrt(-1e-300); }},
           {"asin", [&] { return s.asin(1.5); }},
           {"acos", [&] { return s.acos(-inf); }},
           {"pow", [&] { return s.pow(-8.0, 1.0 / 3.0); }},
           {"pow", [&] { return s.pow(-inf, 0.5); }}}) {
    const auto message = undefined_test::error_of(f);
    EXPECT_TRUE(undefined_test::names_node(message, node))
        << node << ": " << message;
  }
  // The domain boundaries are inside it; a negative subnormal is outside.
  EXPECT_EQ(s.asin(1.0), std::asin(1.0));
  EXPECT_EQ(s.asin(-1.0), std::asin(-1.0));
  EXPECT_EQ(s.acos(1.0), 0.0);
  EXPECT_EQ(s.acos(-1.0), std::acos(-1.0));
  EXPECT_EQ(s.acosh(1.0), 0.0);
  EXPECT_TRUE(std::signbit(s.sqrt(-0.0)));
  EXPECT_TRUE(undefined_test::names_node(
      undefined_test::error_of([&] { return s.log(-0.0); }), "log"));
  EXPECT_TRUE(undefined_test::names_node(
      undefined_test::error_of([&] { return s.pow(-0.0, -0.5); }), "pow"));
  EXPECT_EQ(s.pow(-2.0, inf), inf);
  EXPECT_TRUE(undefined_test::names_node(
      undefined_test::error_of([&] { return s.sqrt(-5e-324); }), "sqrt"));
  EXPECT_TRUE(undefined_test::names_node(
      undefined_test::error_of([&] { return s.log(-5e-324); }), "log"));
  EXPECT_TRUE(undefined_test::names_node(
      undefined_test::error_of([&] { return s.log(0.0); }), "log"));
  EXPECT_TRUE(undefined_test::names_node(
      undefined_test::error_of([&] { return s.pow(0.0, -1.0); }), "pow"));
  EXPECT_EQ(s.pow(-2.0, 3.0), -8.0);
  EXPECT_TRUE(std::isnan(k.pow(-inf, 0.5)));
  EXPECT_TRUE(std::isnan(s.pow(nan, 0.0)));
  EXPECT_TRUE(std::isnan(s.log(nan)));
  EXPECT_TRUE(std::isnan(s.pow(-8.0, nan)));

  const undefined_test::constant_domain_policy constant;
  const piecewise_kernel<double> c(constant);
  EXPECT_EQ(c.sqrt(-4.0), undefined_test::constant_domain_policy::value);
  EXPECT_EQ(c.sqrt(4.0), 2.0);
  EXPECT_TRUE(std::isnan(c.sqrt(nan)));
  EXPECT_EQ(constant.names, std::vector<std::string>{"sqrt"});
  EXPECT_TRUE(std::isnan(propagate_undefined<double>{}.on_domain_error("log")));
}

// log, sqrt, asin, acos and pow outside their real domain ask the policy on
// every scalar evaluation path; inside it every policy gives the plain value.
TEST(UndefinedPolicy, ScalarFunctionOutsideItsDomainGivesThePolicyValue) {
  using namespace undefined_test;
  auto [x, y] = make_scalar_variable("x", "y");
  const std::vector<std::pair<std::string, expr_t>> functions{
      {"log", log(x)},
      {"sqrt", sqrt(x)},
      {"asin", asin(x)},
      {"acos", acos(x)},
      {"pow", pow(x, y)}};
  const paths outside{{x, y}, {-2.0, 0.5}};
  const paths inside{{x, y}, {0.25, 0.5}};
  const paths undefined{{x, y}, {nan, 0.5}};
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  for (auto const &[node, e] : functions) {
    SCOPED_TRACE(to_string(e));
    const constant_domain_policy constant;
    const counting_policy counting;
    for (auto const &value :
         {outside.evaluator(e, propagate), outside.program(e, propagate),
          outside.t2s(e, propagate), outside.evaluator(e, counting)}) {
      ASSERT_TRUE(value.has_value());
      EXPECT_TRUE(std::isnan(*value));
    }
    EXPECT_EQ(counting.calls(), 1u);
    for (auto const &value :
         {outside.evaluator(e, strict), outside.program(e, strict),
          outside.t2s(e, strict)})
      EXPECT_FALSE(value.has_value());
    const std::vector<std::string> messages{
        error_of([&] {
          scalar_evaluator<double> ev(strict);
          ev.set(x, -2.0);
          ev.set(y, 0.5);
          return ev.apply(e);
        }),
        error_of([&] {
          return scalar_program({e}, {x, y}, {}, strict)(outside.point)[0];
        })};
    for (auto const &message : messages)
      EXPECT_TRUE(names_node(message, node)) << message;
    for (auto const &value :
         {outside.evaluator(e, constant), outside.program(e, constant),
          outside.t2s(e, constant)})
      EXPECT_TRUE(same(value, outcome{constant_domain_policy::value}));
    EXPECT_EQ(constant.names, std::vector<std::string>(3, node));

    // Inside the domain every policy gives the plain value; an undefined
    // operand propagates under every policy.
    const auto plain = inside.evaluator(e, propagate);
    ASSERT_TRUE(plain.has_value());
    EXPECT_TRUE(std::isfinite(*plain));
    for (auto const *policy :
         {static_cast<undefined_policy<double> const *>(&strict),
          static_cast<undefined_policy<double> const *>(&constant)}) {
      EXPECT_TRUE(same(inside.evaluator(e, *policy), plain));
      EXPECT_TRUE(same(inside.program(e, *policy), plain));
      EXPECT_TRUE(same(inside.t2s(e, *policy), plain));
      const auto value = undefined.evaluator(e, *policy);
      ASSERT_TRUE(value.has_value());
      EXPECT_TRUE(std::isnan(*value));
    }
  }
}

namespace undefined_test {

// A policy written before on_domain_error: an undefined operand of a piecewise
// node is 0. With `keep_nan`, a domain error is NaN as before #728.
class zero_policy final : public undefined_policy<double> {
public:
  explicit zero_policy(bool keep_nan) : m_keep_nan(keep_nan) {}
  [[nodiscard]] double
  on_unordered([[maybe_unused]] std::string_view node) const override {
    return 0.0;
  }
  [[nodiscard]] double on_domain_error(std::string_view node) const override {
    return m_keep_nan ? nan : on_unordered(node);
  }

private:
  bool m_keep_nan;
};

} // namespace undefined_test

// A policy that decides only undefined operands is asked at domain errors too;
// overriding on_domain_error to return NaN keeps its former values.
TEST(UndefinedPolicy, OnUnorderedOnlyPolicyCanKeepNaNAtDomainErrors) {
  using namespace undefined_test;
  auto [x, y] = make_scalar_variable("x", "y");
  const auto e = max(sqrt(x), y);
  const paths at{{x, y}, {-1.0, 2.0}};
  const zero_policy asked(false);
  const zero_policy opted_out(true);
  for (auto const &value :
       {at.evaluator(e, asked), at.program(e, asked), at.t2s(e, asked)})
    EXPECT_TRUE(same(value, outcome{2.0}));
  for (auto const &value : {at.evaluator(e, opted_out),
                            at.program(e, opted_out), at.t2s(e, opted_out)})
    EXPECT_TRUE(same(value, outcome{0.0}));
  const auto plain = at.evaluator(sqrt(x), opted_out);
  ASSERT_TRUE(plain.has_value());
  EXPECT_TRUE(std::isnan(*plain));
}

// acosh and atanh outside their domain ask the policy on every scalar path
// and as tensor-to-scalar nodes; the poles of atanh are not domain errors,
// but throw_on_undefined throws at them too.
TEST(UndefinedPolicy, InverseHyperbolicFunctionOutsideItsDomainIsUndefined) {
  using namespace undefined_test;
  auto x = make_expression<scalar>("x");
  auto const A = make_expression<tensor>("A", 2, 2);
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  struct function_case {
    std::string node;
    expr_t scalar_form;
    expression_holder<tensor_to_scalar_expression> t2s_form;
    double outside, inside;
  };
  for (auto const &c : std::vector<function_case>{
           {"acosh", acosh(x), acosh(trace(A)), 0.5, 2.0},
           {"atanh", atanh(x), atanh(trace(A)), 2.0, 0.5}}) {
    SCOPED_TRACE(c.node);
    const constant_domain_policy constant;
    const paths at{{x}, {c.outside}};
    for (auto const &value : {at.evaluator(c.scalar_form, propagate),
                              at.program(c.scalar_form, propagate),
                              at.t2s(c.scalar_form, propagate)}) {
      ASSERT_TRUE(value.has_value());
      EXPECT_TRUE(std::isnan(*value));
    }
    const std::vector<std::string> messages{
        error_of([&] {
          scalar_evaluator<double> ev(strict);
          ev.set(x, c.outside);
          return ev.apply(c.scalar_form);
        }),
        error_of([&] {
          return scalar_program({c.scalar_form}, {x}, {}, strict)(at.point)[0];
        })};
    for (auto const &message : messages)
      EXPECT_TRUE(names_node(message, c.node)) << message;
    EXPECT_FALSE(at.t2s(c.scalar_form, strict).has_value());
    for (auto const &value :
         {at.evaluator(c.scalar_form, constant),
          at.program(c.scalar_form, constant), at.t2s(c.scalar_form, constant)})
      EXPECT_TRUE(same(value, outcome{constant_domain_policy::value}));

    // The tensor-to-scalar node: trace(A) is the argument.
    auto value_at = [&](double argument, undefined_policy<double> const &p) {
      tensor_to_scalar_evaluator<double> ev(p);
      ev.set(A, matrix<2>({argument / 2, 0, 0, argument / 2}));
      return ev.apply(c.t2s_form);
    };
    EXPECT_TRUE(std::isnan(value_at(c.outside, propagate)));
    const auto message = error_of([&] { return value_at(c.outside, strict); });
    EXPECT_TRUE(names_node(message, c.node)) << message;
    EXPECT_EQ(value_at(c.outside, constant), constant_domain_policy::value);
    EXPECT_EQ(constant.names, std::vector<std::string>(4, c.node));
    const double plain = value_at(c.inside, propagate);
    EXPECT_TRUE(std::isfinite(plain));
    EXPECT_EQ(value_at(c.inside, strict), plain);
    EXPECT_TRUE(
        same(*paths{{x}, {c.inside}}.program(c.scalar_form, strict),
             *paths{{x}, {c.inside}}.evaluator(c.scalar_form, propagate)));
  }
  const piecewise_kernel<double> s(strict);
  EXPECT_TRUE(undefined_test::names_node(
      undefined_test::error_of([&] { return s.atanh(1.0); }), "atanh"));
  EXPECT_TRUE(undefined_test::names_node(
      undefined_test::error_of([&] { return s.atanh(-1.0); }), "atanh"));
  EXPECT_EQ(s.acosh(1.0), 0.0);
}

// Tensor-to-scalar log, sqrt and pow outside their domain ask the policy.
TEST(UndefinedPolicy,
     TensorToScalarFunctionOutsideItsDomainGivesThePolicyValue) {
  using namespace undefined_test;
  auto const A = make_expression<tensor>("A", 2, 2);
  auto const y = make_expression<scalar>("y");
  const std::vector<
      std::pair<std::string, expression_holder<tensor_to_scalar_expression>>>
      functions{{"log", log(trace(A))},
                {"sqrt", sqrt(trace(A))},
                {"pow", pow(trace(A), y)}};
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  for (auto const &[node, e] : functions) {
    SCOPED_TRACE(to_string(e));
    const constant_domain_policy constant;
    auto value_at = [&](double diagonal, undefined_policy<double> const &p) {
      tensor_to_scalar_evaluator<double> ev(p);
      ev.set(A, matrix<2>({diagonal, 0, 0, diagonal}));
      ev.set_scalar(y, 0.5);
      return ev.apply(e);
    };
    EXPECT_TRUE(std::isnan(value_at(-1.0, propagate)));
    const auto message = error_of([&] { return value_at(-1.0, strict); });
    EXPECT_TRUE(names_node(message, node)) << message;
    EXPECT_EQ(value_at(-1.0, constant), constant_domain_policy::value);
    EXPECT_EQ(constant.names, std::vector<std::string>{node});
    const double plain = value_at(2.0, propagate);
    EXPECT_TRUE(std::isfinite(plain));
    EXPECT_EQ(value_at(2.0, strict), plain);
    EXPECT_EQ(value_at(2.0, constant), plain);
  }
}

namespace undefined_test {

// diag(-1, 2[, 3]) has an eigenvalue outside the domain of log and sqrt,
// diag(1, 2[, 3]) none.
template <std::size_t Dim>
std::shared_ptr<tensor_data<double, Dim, 2>> diagonal(double first) {
  auto d = std::make_shared<tensor_data<double, Dim, 2>>();
  for (std::size_t i = 0; i < Dim; ++i)
    d->data()(i, i) = i == 0 ? first : static_cast<double>(i + 1);
  return d;
}

template <std::size_t Dim> void check_tensor_function_domain() {
  constexpr std::size_t size = Dim * Dim;
  auto A = make_expression<tensor>("A", Dim, 2);
  A.assumption(Symmetric{});
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  for (auto const &[node, e] : std::vector<
           std::pair<std::string, expression_holder<tensor_expression>>>{
           {"log", log(A)}, {"sqrt", sqrt(A)}}) {
    SCOPED_TRACE(node);
    const constant_domain_policy constant;
    auto value_at = [&](double first, undefined_policy<double> const &p) {
      tensor_evaluator<double> ev(p);
      ev.set(A, diagonal<Dim>(first));
      return ev.apply(e);
    };
    const auto undefined = value_at(-1.0, propagate);
    for (std::size_t i = 0; i < size; ++i)
      EXPECT_TRUE(std::isnan(undefined->raw_data()[i])) << "entry " << i;
    const auto message = error_of([&] { return value_at(-1.0, strict); });
    EXPECT_TRUE(names_node(message, node)) << message;
    const auto decided = value_at(-1.0, constant);
    for (std::size_t i = 0; i < size; ++i)
      EXPECT_EQ(decided->raw_data()[i], constant_domain_policy::value)
          << "entry " << i;
    EXPECT_EQ(constant.names, std::vector<std::string>{node});

    // Below a tensor-to-scalar node.
    tensor_to_scalar_evaluator<double> strict_t2s(strict);
    strict_t2s.set(A, diagonal<Dim>(-1.0));
    EXPECT_THROW(strict_t2s.apply(trace(e)), evaluation_error);

    const auto plain = value_at(1.0, propagate);
    for (auto const *policy :
         {static_cast<undefined_policy<double> const *>(&strict),
          static_cast<undefined_policy<double> const *>(&constant)}) {
      const auto value = value_at(1.0, *policy);
      for (std::size_t i = 0; i < size; ++i) {
        EXPECT_TRUE(std::isfinite(value->raw_data()[i])) << "entry " << i;
        EXPECT_TRUE(same(value->raw_data()[i], plain->raw_data()[i]))
            << "entry " << i;
      }
    }
  }
  // A NaN entry propagates through log(A) without asking the policy.
  {
    const constant_domain_policy constant;
    tensor_evaluator<double> ev(constant);
    auto point = diagonal<Dim>(1.0);
    point->data()(0, 0) = nan;
    ev.set(A, point);
    const auto value = ev.apply(log(A));
    EXPECT_TRUE(std::isnan(value->raw_data()[0]));
    EXPECT_TRUE(constant.names.empty());
  }
  // exp has no restricted domain.
  tensor_evaluator<double> strict_ev(strict);
  strict_ev.set(A, diagonal<Dim>(-1.0));
  EXPECT_TRUE(std::isfinite(strict_ev.apply(exp(A))->raw_data()[0]));
}

} // namespace undefined_test

// A tensor log or sqrt with an eigenvalue outside the domain has the policy's
// value in every entry, as a singular inverse.
TEST(UndefinedPolicy, TensorFunctionOutsideItsDomainGivesThePolicyValue) {
  undefined_test::check_tensor_function_domain<2>();
  undefined_test::check_tensor_function_domain<3>();
}

// A pole keeps its IEEE value under the default policy and throws under
// throw_on_undefined, naming the function, on every evaluation path.
TEST(UndefinedPolicy, PoleAsksThePolicyOnEveryPath) {
  using namespace undefined_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const A = make_expression<tensor>("A", 2, 2);
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  struct pole_case {
    std::string node;
    expr_t e;
    std::vector<double> point;
    double value;
  };
  for (auto const &c :
       std::vector<pole_case>{{"log", log(x), {0.0, 0.0}, -inf},
                              {"log", log(x), {-0.0, 0.0}, -inf},
                              {"atanh", atanh(x), {1.0, 0.0}, inf},
                              {"atanh", atanh(x), {-1.0, 0.0}, -inf},
                              {"pow", pow(x, y), {0.0, -1.0}, inf},
                              {"pow", pow(x, y), {-0.0, -0.5}, inf}}) {
    SCOPED_TRACE(to_string(c.e));
    const paths at{{x, y}, c.point};
    for (auto const &value :
         {at.evaluator(c.e, propagate), at.program(c.e, propagate),
          at.t2s(c.e, propagate)})
      EXPECT_TRUE(same(value, outcome{c.value}));
    EXPECT_FALSE(at.evaluator(c.e, strict).has_value());
    EXPECT_FALSE(at.program(c.e, strict).has_value());
    EXPECT_FALSE(at.t2s(c.e, strict).has_value());
    const auto message = error_of([&] {
      scalar_evaluator<double> ev(strict);
      ev.set(x, c.point[0]);
      ev.set(y, c.point[1]);
      return ev.apply(c.e);
    });
    EXPECT_TRUE(names_node(message, c.node)) << message;
    EXPECT_TRUE(names_node(message, "pole")) << message;
  }

  // Tensor-to-scalar nodes, with tr(A) the argument.
  for (auto const &[e, argument, value] :
       std::vector<std::tuple<expression_holder<tensor_to_scalar_expression>,
                              double, double>>{{log(trace(A)), 0.0, -inf},
                                               {atanh(trace(A)), 1.0, inf}}) {
    SCOPED_TRACE(to_string(e));
    tensor_to_scalar_evaluator<double> ev;
    tensor_to_scalar_evaluator<double> strict_ev(strict);
    ev.set(A, matrix<2>({argument / 2, 0, 0, argument / 2}));
    strict_ev.set(A, matrix<2>({argument / 2, 0, 0, argument / 2}));
    EXPECT_EQ(ev.apply(e), value);
    EXPECT_THROW(strict_ev.apply(e), evaluation_error);
  }

  // The tensor log at a zero eigenvalue.
  auto S = make_expression<tensor>("S", 2, 2);
  S.assumption(Symmetric{});
  tensor_evaluator<double> ev;
  tensor_evaluator<double> strict_ev(strict);
  ev.set(S, matrix<2>({0, 0, 0, 1}));
  strict_ev.set(S, matrix<2>({0, 0, 0, 1}));
  EXPECT_EQ(ev.apply(log(S))->raw_data()[0], -inf);
  const auto message = error_of([&] { return strict_ev.apply(log(S)); });
  EXPECT_TRUE(names_node(message, "pole")) << message;
}

namespace undefined_test {

// Decides outside the domain with 7 and at a pole with 9, recording each call.
class deciding_policy final : public undefined_policy<double> {
public:
  [[nodiscard]] double
  on_unordered([[maybe_unused]] std::string_view node) const override {
    return nan;
  }
  [[nodiscard]] double on_domain_error(std::string_view node) const override {
    calls.push_back("domain:" + std::string(node));
    return 7.0;
  }
  [[nodiscard]] double on_pole(std::string_view node,
                               double const &) const override {
    calls.push_back("pole:" + std::string(node));
    return 9.0;
  }
  mutable std::vector<std::string> calls;
};

inline std::string kind_name(isotropic_kind kind) {
  return kind == isotropic_kind::log ? "log" : "sqrt";
}

// [f; λ_i...] of the symmetric A at `point`, under `policy`.
template <std::size_t Dim>
double divided_difference_at(isotropic_kind kind,
                             std::vector<std::size_t> const &indices,
                             std::array<double, Dim * Dim> const &point,
                             undefined_policy<double> const &policy) {
  auto A = make_expression<tensor>("A", Dim, 2);
  A.assumption(Symmetric{});
  tensor_to_scalar_evaluator<double> ev(policy);
  ev.set(A, matrix<Dim>(point));
  return ev.apply(
      make_expression<tensor_to_scalar_divided_difference>(A, kind, indices));
}

// The IEEE divided difference at the eigenvalues of a diagonal point.
inline double ieee_divided_difference(isotropic_kind kind,
                                      std::vector<double> points) {
  return iso_detail::confluent_dd(kind, std::move(points));
}

struct divided_difference_case {
  isotropic_kind kind;
  std::vector<std::size_t> indices;
  std::array<double, 4> point;
};

} // namespace undefined_test

// A divided difference with a point outside dom f has the policy's value:
// NaN by default (the log tangent [log; -1, -1] was -1 before), an error
// under throw_on_undefined, the decided value otherwise.
TEST(UndefinedPolicy, DividedDifferenceOutsideTheDomainGivesThePolicyValue) {
  using namespace undefined_test;
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  for (auto const &c : std::vector<divided_difference_case>{
           // A repeated negative eigenvalue: confluent points.
           {isotropic_kind::log, {0, 0}, {-1, 0, 0, -1}},
           {isotropic_kind::log, {0, 0, 0}, {-1, 0, 0, -1}},
           {isotropic_kind::log, {0, 1, 1}, {-1, 0, 0, -1}},
           {isotropic_kind::sqrt, {0, 0}, {-1, 0, 0, -1}},
           {isotropic_kind::sqrt, {0, 0, 1}, {-1, 0, 0, -1}},
           // A negative and a positive eigenvalue.
           {isotropic_kind::log, {0, 1}, {-1, 0, 0, 2}},
           {isotropic_kind::sqrt, {0, 1}, {-1, 0, 0, 2}},
           // Just outside the domain, repeated.
           {isotropic_kind::log, {0, 0}, {-5e-324, 0, 0, -5e-324}},
           {isotropic_kind::sqrt, {0, 0}, {-5e-324, 0, 0, -5e-324}},
           // Outside the domain wins over the pole of log at 0.
           {isotropic_kind::log, {0, 1}, {-1, 0, 0, 0}}}) {
    const auto node = kind_name(c.kind);
    SCOPED_TRACE(node + " at diag(" + std::to_string(c.point[0]) + ", " +
                 std::to_string(c.point[3]) + "), " +
                 std::to_string(c.indices.size()) + " points");
    EXPECT_TRUE(std::isnan(
        divided_difference_at<2>(c.kind, c.indices, c.point, propagate)));
    const auto message = error_of([&] {
      return divided_difference_at<2>(c.kind, c.indices, c.point, strict);
    });
    EXPECT_TRUE(names_node(message, node)) << message;
    EXPECT_TRUE(names_node(message, "domain")) << message;
    const deciding_policy deciding;
    EXPECT_EQ(divided_difference_at<2>(c.kind, c.indices, c.point, deciding),
              7.0);
    EXPECT_EQ(deciding.calls, std::vector<std::string>{"domain:" + node});
  }

  // A triple negative eigenvalue in 3D.
  const std::array<double, 9> triple{-2, 0, 0, 0, -2, 0, 0, 0, -2};
  for (auto const kind : {isotropic_kind::log, isotropic_kind::sqrt}) {
    SCOPED_TRACE(kind_name(kind));
    EXPECT_TRUE(std::isnan(
        divided_difference_at<3>(kind, {0, 1, 2}, triple, propagate)));
    EXPECT_THROW([[maybe_unused]] auto v =
                     divided_difference_at<3>(kind, {0, 1, 2}, triple, strict),
                 evaluation_error);
  }

  // Inside the domain no policy is asked, whatever it is.
  for (auto const kind : {isotropic_kind::log, isotropic_kind::sqrt}) {
    SCOPED_TRACE(kind_name(kind));
    for (auto const &indices :
         std::vector<std::vector<std::size_t>>{{0, 0}, {0, 1}, {0, 0, 1}}) {
      const std::array<double, 4> point{1, 0, 0, 2};
      const double plain =
          divided_difference_at<2>(kind, indices, point, propagate);
      EXPECT_TRUE(std::isfinite(plain));
      const deciding_policy deciding;
      EXPECT_TRUE(same(divided_difference_at<2>(kind, indices, point, deciding),
                       plain));
      EXPECT_TRUE(
          same(divided_difference_at<2>(kind, indices, point, strict), plain));
      EXPECT_TRUE(deciding.calls.empty());
    }
  }
}

// A divided difference with a point at a pole of f (log at a zero
// eigenvalue) asks on_pole: the IEEE value by default, an error under
// throw_on_undefined. sqrt has no pole at the edge of its domain: there the
// IEEE value holds under every policy.
TEST(UndefinedPolicy, DividedDifferenceAtAPoleAsksOnPole) {
  using namespace undefined_test;
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  struct pole_case {
    std::vector<std::size_t> indices;
    std::array<double, 4> point;
    std::vector<double> eigenvalues;
  };
  for (auto const &c :
       std::vector<pole_case>{{{0, 0}, {0, 0, 0, 0}, {0, 0}},
                              {{0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0}},
                              {{0, 1}, {0, 0, 0, 2}, {0, 2}}}) {
    SCOPED_TRACE(std::to_string(c.indices.size()) + " points at diag(" +
                 std::to_string(c.point[0]) + ", " +
                 std::to_string(c.point[3]) + ")");
    const double ieee =
        ieee_divided_difference(isotropic_kind::log, c.eigenvalues);
    EXPECT_FALSE(std::isfinite(ieee));
    EXPECT_TRUE(same(divided_difference_at<2>(isotropic_kind::log, c.indices,
                                              c.point, propagate),
                     ieee));
    const auto message = error_of([&] {
      return divided_difference_at<2>(isotropic_kind::log, c.indices, c.point,
                                      strict);
    });
    EXPECT_TRUE(names_node(message, "log")) << message;
    EXPECT_TRUE(names_node(message, "pole")) << message;
    const deciding_policy deciding;
    EXPECT_EQ(divided_difference_at<2>(isotropic_kind::log, c.indices, c.point,
                                       deciding),
              9.0);
    EXPECT_EQ(deciding.calls, std::vector<std::string>{"pole:log"});
  }

  // sqrt at a repeated zero eigenvalue: sqrt'(0) = inf and sqrt''(0)/2 = -inf
  // are its IEEE values; 0 is in the domain and no pole.
  for (auto const &indices :
       std::vector<std::vector<std::size_t>>{{0, 0}, {0, 0, 0}, {0, 0, 1}}) {
    SCOPED_TRACE(std::to_string(indices.size()) + " points");
    const std::array<double, 4> zero{0, 0, 0, 0};
    const double ieee = ieee_divided_difference(
        isotropic_kind::sqrt, std::vector<double>(indices.size(), 0.0));
    EXPECT_TRUE(std::isinf(ieee));
    const deciding_policy deciding;
    for (auto const *policy :
         {static_cast<undefined_policy<double> const *>(&propagate),
          static_cast<undefined_policy<double> const *>(&strict),
          static_cast<undefined_policy<double> const *>(&deciding)})
      EXPECT_TRUE(same(divided_difference_at<2>(isotropic_kind::sqrt, indices,
                                                zero, *policy),
                       ieee));
    EXPECT_TRUE(deciding.calls.empty());
  }
}

namespace undefined_test {

// The spectral tangent d f(A)/dA of the symmetric A at `point`, under
// `policy`.
template <std::size_t Dim>
std::vector<double> tangent_at(isotropic_kind kind,
                               std::array<double, Dim * Dim> const &point,
                               undefined_policy<double> const &policy) {
  auto A = make_expression<tensor>("A", Dim, 2);
  A.assumption(Symmetric{});
  const auto f = kind == isotropic_kind::log ? log(A) : sqrt(A);
  tensor_evaluator<double> ev(policy);
  ev.set(A, matrix<Dim>(point));
  const auto value = ev.apply(diff(f, A));
  const auto *entries = value->raw_data();
  return {entries, entries + Dim * Dim * Dim * Dim};
}

template <std::size_t Dim> void check_tangent_policy() {
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  std::array<double, Dim * Dim> negative{}, zero{}, positive{};
  for (std::size_t i = 0; i < Dim; ++i) {
    negative[i * Dim + i] = -1.0;
    positive[i * Dim + i] = static_cast<double>(i + 1);
  }
  for (auto const kind : {isotropic_kind::log, isotropic_kind::sqrt}) {
    const auto node = kind_name(kind);
    SCOPED_TRACE(node);
    // A repeated negative eigenvalue: every entry is the policy's NaN (the
    // log tangent was -1 on the symmetric identity before).
    for (double entry : tangent_at<Dim>(kind, negative, propagate))
      EXPECT_TRUE(std::isnan(entry));
    const auto message =
        error_of([&] { return tangent_at<Dim>(kind, negative, strict); });
    EXPECT_TRUE(names_node(message, node)) << message;
    EXPECT_TRUE(names_node(message, "domain")) << message;
    const deciding_policy deciding;
    [[maybe_unused]] const auto decided =
        tangent_at<Dim>(kind, negative, deciding);
    EXPECT_FALSE(deciding.calls.empty());
    for (auto const &call : deciding.calls)
      EXPECT_EQ(call, "domain:" + node);

    // Inside the domain every policy gives the same finite tangent.
    const auto plain = tangent_at<Dim>(kind, positive, propagate);
    const auto checked = tangent_at<Dim>(kind, positive, strict);
    ASSERT_EQ(plain.size(), checked.size());
    for (std::size_t i = 0; i < plain.size(); ++i) {
      EXPECT_TRUE(std::isfinite(plain[i])) << "entry " << i;
      EXPECT_TRUE(same(plain[i], checked[i])) << "entry " << i;
    }
  }
  // A repeated zero eigenvalue: a pole of log, and the edge of the domain of
  // sqrt, where sqrt' is unbounded: a pole of its tangent.
  for (auto const kind : {isotropic_kind::log, isotropic_kind::sqrt}) {
    SCOPED_TRACE(kind_name(kind));
    EXPECT_TRUE(names_node(
        error_of([&] { return tangent_at<Dim>(kind, zero, strict); }), "pole"));
    for (double entry : tangent_at<Dim>(kind, zero, propagate))
      EXPECT_TRUE(std::isnan(entry));
  }
}

} // namespace undefined_test

// The log and sqrt tangents built from divided differences take the policy
// at negative and zero eigenvalues as the divided differences do.
TEST(UndefinedPolicy, SpectralTangentOutsideTheDomainGivesThePolicyValue) {
  undefined_test::check_tangent_policy<2>();
  undefined_test::check_tangent_policy<3>();
}

namespace undefined_test {

// The order-th derivative of f(A) by the symmetric A at `point`, under
// `policy`, in all its entries.
template <std::size_t Dim>
std::vector<double>
spectral_derivative_at(isotropic_kind kind, std::size_t order,
                       std::array<double, Dim * Dim> const &point,
                       undefined_policy<double> const &policy) {
  auto A = make_expression<tensor>("A", Dim, 2);
  A.assumption(Symmetric{});
  auto d = kind == isotropic_kind::log ? log(A) : sqrt(A);
  for (std::size_t k = 0; k < order; ++k)
    d = diff(d, A);
  tensor_evaluator<double> ev(policy);
  ev.set(A, matrix<Dim>(point));
  const auto value = ev.apply(d);
  const auto *entries = value->raw_data();
  std::size_t size = Dim * Dim;
  for (std::size_t k = 0; k < order; ++k)
    size *= Dim * Dim;
  return {entries, entries + size};
}

// diag(first, 2, 3, ...).
template <std::size_t Dim>
std::array<double, Dim * Dim> diagonal_point(double first) {
  std::array<double, Dim * Dim> point{};
  point[0] = first;
  for (std::size_t i = 1; i < Dim; ++i)
    point[i * Dim + i] = static_cast<double>(i + 1);
  return point;
}

template <std::size_t Dim> void check_guarded_derivatives() {
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;
  struct guard_case {
    isotropic_kind kind;
    double first;
    std::string call;
    double decided;
  };
  for (auto const &c :
       std::vector<guard_case>{{isotropic_kind::log, -1.0, "domain:log", 7.0},
                               {isotropic_kind::sqrt, -1.0, "domain:sqrt", 7.0},
                               {isotropic_kind::log, 0.0, "pole:log", 9.0},
                               {isotropic_kind::sqrt, 0.0, "pole:sqrt", 9.0}}) {
    const auto point = diagonal_point<Dim>(c.first);
    for (std::size_t order : {1u, 2u}) {
      SCOPED_TRACE(c.call + ", order " + std::to_string(order));
      for (double entry :
           spectral_derivative_at<Dim>(c.kind, order, point, propagate))
        EXPECT_TRUE(std::isnan(entry));
      const counting_policy counting;
      [[maybe_unused]] const auto counted =
          spectral_derivative_at<Dim>(c.kind, order, point, counting);
      EXPECT_EQ(counting.calls(), c.first < 0 ? 1u : 0u);
      EXPECT_THROW([[maybe_unused]] auto v = spectral_derivative_at<Dim>(
                       c.kind, order, point, strict),
                   evaluation_error);
      const deciding_policy deciding;
      for (double entry :
           spectral_derivative_at<Dim>(c.kind, order, point, deciding))
        EXPECT_EQ(entry, c.decided);
      EXPECT_EQ(deciding.calls, std::vector<std::string>{c.call});
    }
  }
  // Only the derivative is guarded: sqrt(A) itself has its value at a zero
  // eigenvalue under every policy.
  {
    auto A = make_expression<tensor>("A", Dim, 2);
    A.assumption(Symmetric{});
    tensor_evaluator<double> ev(strict);
    ev.set(A, matrix<Dim>(diagonal_point<Dim>(0.0)));
    const auto value = ev.apply(sqrt(A));
    const auto *entries = value->raw_data();
    EXPECT_EQ(entries[0], 0.0);
    EXPECT_DOUBLE_EQ(entries[Dim + 1], std::sqrt(2.0));
  }
  // Inside the domain the second derivative is finite under every policy.
  for (auto const kind : {isotropic_kind::log, isotropic_kind::sqrt}) {
    SCOPED_TRACE(kind_name(kind));
    const auto plain = spectral_derivative_at<Dim>(
        kind, 2, diagonal_point<Dim>(1.0), propagate);
    const auto checked =
        spectral_derivative_at<Dim>(kind, 2, diagonal_point<Dim>(1.0), strict);
    for (std::size_t i = 0; i < plain.size(); ++i) {
      EXPECT_TRUE(std::isfinite(plain[i])) << "entry " << i;
      EXPECT_TRUE(same(plain[i], checked[i])) << "entry " << i;
    }
  }
}

} // namespace undefined_test

// Where an eigenvalue is outside dom f, or at a pole of f or the edge of dom
// f (sqrt at 0), the first and second derivatives of log(A) and sqrt(A) are
// the policy value in every entry, asked once: no entry keeps a finite value
// from the in-domain eigenvalues.
TEST(UndefinedPolicy, SpectralDerivativeIsThePolicyValueInEveryEntry) {
  undefined_test::check_guarded_derivatives<2>();
  undefined_test::check_guarded_derivatives<3>();
}

// A NaN eigenvalue makes every entry NaN without asking the policy, as a NaN
// operand of log(x) does, also beside a negative eigenvalue; the derivative
// is not evaluated there.
TEST(UndefinedPolicy, SpectralDerivativeAtANaNEigenvalueIsNaN) {
  using namespace undefined_test;
  auto A = make_expression<tensor>("A", 3, 2);
  A.assumption(Symmetric{});
  const auto entries = [&](expression_holder<tensor_expression> const &e,
                           std::array<double, 9> const &point,
                           undefined_policy<double> const &policy) {
    tensor_evaluator<double> ev(policy);
    ev.set(A, matrix<3>(point));
    const auto value = ev.apply(e);
    const auto *data = value->raw_data();
    return std::vector<double>(data, data + 81);
  };
  const propagate_undefined<double> propagate;
  const throw_on_undefined<double> strict;

  // NaN beside a negative eigenvalue: NaN under every policy, none asked.
  const std::array<double, 9> nan_point{nan, 0, 0, 0, -1, 0, 0, 0, 3};
  const auto d_log = diff(log(A), A);
  const deciding_policy deciding;
  for (auto const *policy :
       {static_cast<undefined_policy<double> const *>(&propagate),
        static_cast<undefined_policy<double> const *>(&strict),
        static_cast<undefined_policy<double> const *>(&deciding)})
    for (double entry : entries(d_log, nan_point, *policy))
      EXPECT_TRUE(std::isnan(entry));
  EXPECT_TRUE(deciding.calls.empty());

  // sqrt(A) at a negative eigenvalue is NaN in every entry, so log sees NaN
  // eigenvalues: NaN, no throw from the derivative.
  const std::array<double, 9> negative{-1, 0, 0, 0, 2, 0, 0, 0, 3};
  const auto d_log_sqrt = diff(log(sqrt(A)), A);
  for (double entry : entries(d_log_sqrt, negative, propagate))
    EXPECT_TRUE(std::isnan(entry));
  const counting_policy counting;
  for (double entry : entries(d_log_sqrt, negative, counting))
    EXPECT_TRUE(std::isnan(entry));
  EXPECT_GE(counting.calls(), 1u);
}

} // namespace numsim::tenscas

#endif // UNDEFINEDPOLICYTEST_H
