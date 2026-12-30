#ifndef DIFFVARIABLETEST_H
#define DIFFVARIABLETEST_H

#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/tensor/tensor_assume.h"
#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tmech/tmech.h>
#include <type_traits>

namespace numsim::tenscas {

namespace diff_variable_test {

// The message of the invalid_expression_error thrown by fn, or a marker.
template <class Fn> std::string rejection_message(Fn &&fn) {
  try {
    fn();
  } catch (invalid_expression_error const &e) {
    return e.what();
  } catch (std::exception const &e) {
    return std::string("<other exception> ") + e.what();
  }
  return "<no exception>";
}

inline bool contains(std::string const &text, std::string const &part) {
  return text.find(part) != std::string::npos;
}

} // namespace diff_variable_test

struct DiffVariableFixture : ::testing::Test {
  using scalar_t = expression_holder<scalar_expression>;
  using tensor_t = expression_holder<tensor_expression>;

  scalar_t x = make_expression<scalar>("x");
  scalar_t y = make_expression<scalar>("y");
  scalar_t n = make_expression<scalar>("n");
  tensor_t A = make_expression<tensor>("A", std::size_t{3}, std::size_t{2});
  tensor_t B = make_expression<tensor>("B", std::size_t{3}, std::size_t{2});
};

// A derivative with respect to a compound is not defined: an error, not 0.
TEST_F(DiffVariableFixture, ScalarCompoundVariableThrows) {
  using diff_variable_test::contains;
  using diff_variable_test::rejection_message;
  auto const product = rejection_message([&] { (void)diff(x * y, x * y); });
  EXPECT_TRUE(contains(product, testcas::S(x * y))) << product;
  auto const sum = rejection_message([&] { (void)diff(x, y + n); });
  EXPECT_TRUE(contains(sum, testcas::S(y + n))) << sum;
}

TEST_F(DiffVariableFixture, ScalarConstantVariableThrows) {
  scalar_t two = make_expression<scalar_constant>(2);
  EXPECT_THROW((void)diff(x, two), invalid_expression_error);
  EXPECT_THROW((void)diff(x, sin(x)), invalid_expression_error);
}

TEST_F(DiffVariableFixture, TensorCompoundVariableThrows) {
  using diff_variable_test::contains;
  using diff_variable_test::rejection_message;
  tensor_t sum = A + B;
  tensor_t transposed = trans(A);
  auto const tensor_tensor = rejection_message([&] { (void)diff(A, sum); });
  EXPECT_TRUE(contains(tensor_tensor, testcas::S(sum))) << tensor_tensor;
  auto const t2s_tensor =
      rejection_message([&] { (void)diff(trace(A), transposed); });
  EXPECT_TRUE(contains(t2s_tensor, testcas::S(transposed))) << t2s_tensor;
  EXPECT_THROW((void)diff(A * B, A * B), invalid_expression_error);
}

TEST_F(DiffVariableFixture, ScalarCompoundVariableOfTensorDomainsThrows) {
  using diff_variable_test::contains;
  using diff_variable_test::rejection_message;
  auto const tensor_scalar =
      rejection_message([&] { (void)diff(x * A, x * y); });
  EXPECT_TRUE(contains(tensor_scalar, testcas::S(x * y))) << tensor_scalar;
  auto const t2s_scalar =
      rejection_message([&] { (void)diff(x * trace(A), y + n); });
  EXPECT_TRUE(contains(t2s_scalar, testcas::S(y + n))) << t2s_scalar;
}

TEST_F(DiffVariableFixture, SymbolVariablesAreAccepted) {
  EXPECT_TRUE(is_same<scalar_one>(diff(x, x)));
  EXPECT_TRUE(is_same<scalar_zero>(diff(x, y)));
  EXPECT_NO_THROW((void)diff(A * B, A));
  EXPECT_NO_THROW((void)diff(trace(A * B), B));
  EXPECT_NO_THROW((void)diff(x * A, x));
  EXPECT_NO_THROW((void)diff(x * trace(A), x));
}

TEST_F(DiffVariableFixture, VariableClassHoldsTheSymbol) {
  differentiation_variable<scalar_expression> const variable(x);
  EXPECT_EQ(variable.holder(), x);
  EXPECT_THROW(differentiation_variable<scalar_expression>{x * y},
               invalid_expression_error);
  EXPECT_THROW(differentiation_variable<tensor_expression>{tensor_t{}},
               invalid_expression_error);
}

// The visitors take only the checked variable, so constructing one directly
// cannot skip the symbol check.
TEST_F(DiffVariableFixture, VisitorsTakeOnlyTheCheckedVariable) {
  using scalar_variable = differentiation_variable<scalar_expression>;
  using tensor_variable = differentiation_variable<tensor_expression>;
  static_assert(!std::is_constructible_v<scalar_differentiation, scalar_t>);
  static_assert(!std::is_constructible_v<tensor_differentiation, tensor_t>);
  static_assert(
      !std::is_constructible_v<tensor_differentiation_wrt_scalar, scalar_t>);
  static_assert(
      !std::is_constructible_v<tensor_to_scalar_differentiation, tensor_t>);
  static_assert(
      !std::is_constructible_v<tensor_to_scalar_differentiation_wrt_scalar,
                               scalar_t>);
  static_assert(
      std::is_constructible_v<scalar_differentiation, scalar_variable>);
  static_assert(
      std::is_constructible_v<tensor_differentiation, tensor_variable>);

  tensor_variable const variable(A);
  tensor_differentiation visitor(variable);
  EXPECT_EQ(visitor.apply(A * B), diff(A * B, A));
}

// Negative tensor powers against central differences, for a non-symmetric
// and well-conditioned X.
struct NegativeTensorPowerDiff : ::testing::Test {
  using tensor_t = expression_holder<tensor_expression>;
  using data_t = tensor_data<double, 3, 2>;
  static constexpr double step = 1e-5;
  static constexpr double tolerance = 1e-8;

  NegativeTensorPowerDiff() {
    double const x[9] = {2.0, 0.3, -0.2, 0.1, 2.5, 0.4, -0.3, 0.2, 3.0};
    double const y[9] = {0.5, -1.0, 0.7, 0.2, 0.9, -0.4, 1.1, 0.3, -0.6};
    for (std::size_t i = 0; i < 9; ++i) {
      X_ptr->raw_data()[i] = x[i];
      Y_ptr->raw_data()[i] = y[i];
    }
  }

  // Largest deviation from the central differences, kept in the test report.
  void observe(double symbolic, double numeric) {
    EXPECT_NEAR(symbolic, numeric, tolerance);
    max_error = std::max(max_error, std::abs(symbolic - numeric));
  }
  void TearDown() override {
    std::ostringstream text;
    text << std::scientific << max_error;
    RecordProperty("max_abs_error", text.str());
  }

  // Central difference of f with respect to entry kl of X.
  template <class F> auto central(F const &f, std::size_t kl) {
    double const x0 = X_ptr->raw_data()[kl];
    X_ptr->raw_data()[kl] = x0 + step;
    auto const plus = f();
    X_ptr->raw_data()[kl] = x0 - step;
    auto const minus = f();
    X_ptr->raw_data()[kl] = x0;
    auto result = plus;
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = (plus[i] - minus[i]) / (2.0 * step);
    return result;
  }

  // Compares diff(f, X) with central differences of f, entry by entry.
  void expect_gradient_matches(tensor_t const &f) {
    auto const df = diff(f, X);
    ASSERT_TRUE(df.is_valid());
    tensor_evaluator<double> ev;
    ev.set(X, X_ptr);
    ev.set(Y, Y_ptr);
    auto const symbolic = ev.apply(df);
    ASSERT_EQ(symbolic->rank(), 4u);
    for (std::size_t kl = 0; kl < 9; ++kl) {
      auto const numeric = central(
          [&] {
            auto const v = ev.apply(f);
            std::array<double, 9> out{};
            for (std::size_t ij = 0; ij < 9; ++ij)
              out[ij] = v->raw_data()[ij];
            return out;
          },
          kl);
      for (std::size_t ij = 0; ij < 9; ++ij)
        observe(symbolic->raw_data()[ij * 9 + kl], numeric[ij]);
    }
  }

  tensor_t X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  tensor_t Y = make_expression<tensor>("Y", std::size_t{3}, std::size_t{2});
  std::shared_ptr<data_t> X_ptr = std::make_shared<data_t>();
  std::shared_ptr<data_t> Y_ptr = std::make_shared<data_t>();
  double max_error = 0.0;
};

TEST_F(NegativeTensorPowerDiff, TraceOfInverseSquareTimesY) {
  auto f = trace(pow(X, -2) * Y);
  auto df = diff(f, X);
  ASSERT_TRUE(df.is_valid());

  tensor_to_scalar_evaluator<double> value;
  value.set(X, X_ptr);
  value.set(Y, Y_ptr);
  tensor_evaluator<double> gradient;
  gradient.set(X, X_ptr);
  gradient.set(Y, Y_ptr);
  auto const symbolic = gradient.apply(df);
  ASSERT_EQ(symbolic->rank(), 2u);

  for (std::size_t kl = 0; kl < 9; ++kl) {
    auto const numeric =
        central([&] { return std::array<double, 1>{value.apply(f)}; }, kl);
    observe(symbolic->raw_data()[kl], numeric[0]);
  }
}

TEST_F(NegativeTensorPowerDiff, InversePowerWrtTensor) {
  for (int exponent : {-1, -2, -3}) {
    auto f = pow(X, exponent);
    auto df = diff(f, X);
    ASSERT_TRUE(df.is_valid());

    tensor_evaluator<double> ev;
    ev.set(X, X_ptr);
    auto const symbolic = ev.apply(df);
    ASSERT_EQ(symbolic->rank(), 4u);

    for (std::size_t kl = 0; kl < 9; ++kl) {
      auto const numeric = central(
          [&] {
            auto const v = ev.apply(f);
            std::array<double, 9> out{};
            for (std::size_t ij = 0; ij < 9; ++ij)
              out[ij] = v->raw_data()[ij];
            return out;
          },
          kl);
      for (std::size_t ij = 0; ij < 9; ++ij)
        observe(symbolic->raw_data()[ij * 9 + kl], numeric[ij]);
    }
  }
}

// d/ds (s X)^-2 = -2 s^-3 X^-2
TEST_F(NegativeTensorPowerDiff, InversePowerWrtScalar) {
  auto s = make_expression<scalar>("s");
  auto f = pow(s * X, -2);
  auto df = diff(f, s);
  ASSERT_TRUE(df.is_valid());

  double const s0 = 1.3;
  tensor_evaluator<double> ev;
  ev.set(X, X_ptr);
  ev.set_scalar(s, s0);
  auto const symbolic = ev.apply(df);
  auto const expected = ev.apply(pow(X, -2));
  for (std::size_t ij = 0; ij < 9; ++ij)
    observe(symbolic->raw_data()[ij],
            -2.0 / (s0 * s0 * s0) * expected->raw_data()[ij]);
}

// The base is a compound of the variable: the chain rule runs through the
// inverse rule and the product rule of pow(A, -n).
TEST_F(NegativeTensorPowerDiff, CompoundBaseWrtTensor) {
  expect_gradient_matches(pow(X * Y, -2));
  expect_gradient_matches(pow(trans(X) * X + Y, -1));
}

// -LLONG_MIN overflows, so the rewrite refuses that exponent.
TEST_F(NegativeTensorPowerDiff, MostNegativeExponentIsRefused) {
  auto const s = make_expression<scalar>("s");
  auto const exponent = make_expression<scalar_constant>(
      std::numeric_limits<std::int64_t>::min());
  auto const f = pow(X, exponent);
  ASSERT_TRUE(is_same<tensor_pow>(f));
  EXPECT_THROW(
      { [[maybe_unused]] auto const d = diff(f, X); },
      invalid_expression_error);
  auto const g = pow(s * X, exponent);
  ASSERT_TRUE(is_same<tensor_pow>(g));
  EXPECT_THROW(
      { [[maybe_unused]] auto const d = diff(g, s); },
      invalid_expression_error);
}

// Negative powers of an annotated X reach the symmetric and skew kernels of
// the inverse rule; the reference perturbs X only inside its space.
namespace diff_variable_test {

template <std::size_t Dim, std::size_t Rank>
auto const &as_tmech(tensor_data_base<double> const &data) {
  return static_cast<tensor_data<double, Dim, Rank> const &>(data).data();
}

} // namespace diff_variable_test

TEST(NegativeTensorPowerKernels, SymmetricBase) {
  using diff_variable_test::as_tmech;
  auto X = make_expression<tensor>("X", std::size_t{3}, std::size_t{2});
  X.assumption(Symmetric{});
  tmech::tensor<double, 3, 2> X_t{2.0, 0.3,  -0.2, 0.3, 2.5,
                                  0.4, -0.2, 0.4,  3.0};
  auto X_ptr = std::make_shared<tensor_data<double, 3, 2>>(X_t);
  tensor_evaluator<double> ev;
  ev.set(X, X_ptr);

  for (int exponent : {-1, -2}) {
    // the operand of the inverse rule is symmetric
    ASSERT_TRUE(is_symmetric(pow(X, -exponent))) << exponent;
    auto const f = pow(X, exponent);
    auto const d = diff(f, X);
    auto const symbolic = ev.apply(d);
    ASSERT_EQ(symbolic->rank(), 4u);
    auto const numeric = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(
        [&](auto const &x) {
          X_ptr->data() = tmech::eval(tmech::sym(x));
          auto const value = ev.apply(f);
          return as_tmech<3, 2>(*value);
        },
        X_t);
    X_ptr->data() = X_t;
    EXPECT_TRUE(tmech::almost_equal(as_tmech<3, 4>(*symbolic), numeric, 1e-6))
        << exponent;
  }
}

TEST(NegativeTensorPowerKernels, SkewBase) {
  using diff_variable_test::as_tmech;
  auto X = make_expression<tensor>("X", std::size_t{2}, std::size_t{2});
  X.assumption(Skew{});
  tmech::tensor<double, 2, 2> X_t{0.0, 2.5, -2.5, 0.0};
  auto X_ptr = std::make_shared<tensor_data<double, 2, 2>>(X_t);
  tensor_evaluator<double> ev;
  ev.set(X, X_ptr);

  // pow(X, 1) folds to X, so the operand of the inverse rule is skew
  ASSERT_TRUE(is_skew(pow(X, 1)));
  auto const f = pow(X, -1);
  auto const d = diff(f, X);
  auto const symbolic = ev.apply(d);
  ASSERT_EQ(symbolic->rank(), 4u);
  auto const numeric = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(
      [&](auto const &x) {
        X_ptr->data() = tmech::eval(tmech::skew(x));
        auto const value = ev.apply(f);
        return as_tmech<2, 2>(*value);
      },
      X_t);
  X_ptr->data() = X_t;
  EXPECT_TRUE(tmech::almost_equal(as_tmech<2, 4>(*symbolic), numeric, 1e-6));
}

} // namespace numsim::tenscas

#endif // DIFFVARIABLETEST_H
