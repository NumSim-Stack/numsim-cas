#ifndef NUMBERKINDTEST_H
#define NUMBERKINDTEST_H

#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace numsim::cas {

namespace {

using scalar_holder = expression_holder<scalar_expression>;

// "int", "double", "rational" for a constant, with a leading "-" for a
// negated one; "" for anything else.
std::string number_kind(scalar_holder const &expr) {
  if (is_same<scalar_negative>(expr)) {
    auto const inner = number_kind(expr.get<scalar_negative>().expr());
    return inner.empty() ? "" : "-" + inner;
  }
  if (!is_same<scalar_constant>(expr))
    return "";
  switch (expr.get<scalar_constant>().value().raw().index()) {
  case 0:
    return "int";
  case 1:
    return "double";
  case 3:
    return "rational";
  default:
    return "complex";
  }
}

std::string coefficient_kind(scalar_holder const &expr) {
  return is_same<scalar_mul>(expr) ? number_kind(expr.get<scalar_mul>().coeff())
                                   : "";
}

std::string exponent_kind(scalar_holder const &expr) {
  return is_same<scalar_pow>(expr)
             ? number_kind(expr.get<scalar_pow>().expr_rhs())
             : "";
}

} // namespace

// A zero of any kind drops from a sum; only the exact 1 drops from a
// product or an exponent, a double 1.0 is kept.
TEST(NumberKind, ADoubleOneIsKeptAndAZeroOfAnyKindDrops) {
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(coefficient_kind(c(1.0) * x), "double");
  EXPECT_EQ(coefficient_kind(x * c(1.0)), "double");
  EXPECT_EQ(coefficient_kind(x / c(1.0)), "double");
  EXPECT_EQ(c(1) * x, x);
  EXPECT_EQ(x + c(0.0), x);
  EXPECT_EQ(exponent_kind(pow(x, c(1.0))), "double");
  EXPECT_EQ(pow(x, c(1)), x);
  EXPECT_EQ(number_kind(c(0.0) * x), "double");
  EXPECT_EQ(coefficient_kind(c(0.5) * x + c(0.5) * x), "double");
  EXPECT_TRUE(is_same<scalar_zero>(x - x));
}

TEST(NumberKind, ArithmeticPromotesTheKind) {
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(coefficient_kind(x + x), "int");
  EXPECT_EQ(coefficient_kind(c(2.0) * x + x), "double");
  EXPECT_EQ(coefficient_kind(x + c(2.0) * x), "double");
  EXPECT_EQ(exponent_kind(x * x), "int");
  EXPECT_EQ(exponent_kind(pow(x, c(2.0)) * x), "double");
  EXPECT_EQ(number_kind(c(2) * c(3)), "int");
  EXPECT_EQ(number_kind(c(2.0) * c(3)), "double");
  EXPECT_EQ(number_kind(c(2) / c(4)), "rational");
}

// Like terms meet across kinds: the structural hash leaves out coefficients.
TEST(NumberKind, LikeTermsMergeAcrossKinds) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  auto const sum = c(2) * x + c(2.0) * x;
  ASSERT_TRUE(is_same<scalar_mul>(sum));
  EXPECT_EQ(coefficient_kind(sum), "double");
  EXPECT_EQ(sum.get<scalar_mul>().coeff().get<scalar_constant>().value(), 4);
  EXPECT_TRUE(is_same<scalar_zero>(c(2) * x - c(2.0) * x));
  EXPECT_TRUE(is_same<scalar_zero>(c(2.0) * x * y - c(2) * x * y));
}

TEST(NumberKind, TensorKeepsADoubleOneAndDropsAZeroOfAnyKind) {
  auto [X] =
      make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_NE(c(1.0) * X, X);
  EXPECT_EQ(c(1) * X, X);
  EXPECT_NE(pow(X, c(1.0)), X);
  EXPECT_EQ(pow(X, c(1)), X);
  EXPECT_TRUE(is_same<tensor_zero>(c(0.0) * X));
  EXPECT_TRUE(is_same<tensor_zero>(c(2) * X - c(2.0) * X));
}

// A double 0 of a sum never changes the kind of the other operand, and a
// double 1 of a product spreads, so the bracketing does not decide the kind;
// a zero factor keeps its own kind.
TEST(NumberKind, ADoubleZeroDropsAndADoubleOneSpreads) {
  auto [y] = make_scalar_variable("y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(number_kind(c(0.0) + c(3)), "int");
  EXPECT_EQ(number_kind(c(3) + c(0.0)), "int");
  EXPECT_EQ(number_kind(c(3) - c(0.0)), "int");
  EXPECT_EQ(number_kind(c(0.0) - c(3)), "-int");
  EXPECT_EQ(number_kind(c(1.0) * c(3)), "double");
  EXPECT_EQ(number_kind(c(3) * c(1.0)), "double");
  EXPECT_EQ(number_kind(c(3) / c(1.0)), "double");
  EXPECT_EQ(number_kind(c(0) + c(0.0)), "double");
  EXPECT_EQ(number_kind(c(0.0) + c(0)), "double");
  EXPECT_EQ(number_kind(c(1) * c(1.0)), "double");
  EXPECT_EQ(number_kind(c(1.0) * c(1)), "double");
  EXPECT_EQ(number_kind(c(0.0) * c(3)), "double");
  EXPECT_EQ(number_kind(c(3) * c(0.0)), "double");
  EXPECT_EQ(number_kind(y * c(0.0)), "double");
  EXPECT_TRUE(is_same<scalar_zero>(c(0) * c(3.0)));
  EXPECT_EQ(number_kind(c(0) * c(0.0)), "double");
  EXPECT_EQ(number_kind(c(0.0) * c(0)), "double");
  EXPECT_EQ(y + (c(0.0) + c(3)), (y + c(0.0)) + c(3));
  EXPECT_EQ(y + (c(0.0) + c(3)), c(3) + y);
  EXPECT_EQ((c(3) + y) + c(0.0), c(3) + y);
  EXPECT_EQ((c(3) * y) * c(1.0), c(3.0) * y);
  EXPECT_EQ(y * (c(1.0) * c(3)), (y * c(1.0)) * c(3));
  auto [X] =
      make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}});
  auto const tr = trace(X);
  EXPECT_EQ(tr + (c(0.0) + c(3)), (tr + c(0.0)) + c(3));
  EXPECT_EQ((c(3) + tr) + c(0.0), c(3) + tr);
  EXPECT_EQ((c(3) * tr) * c(1.0), c(3.0) * tr);
  EXPECT_EQ((c(0.0) + c(3)) * X, c(3) * X);
  EXPECT_EQ(c(1.0) * (c(3) * X), c(3.0) * X);
}

TEST(NumberKind, ExactNumbersAndDoublesAreDifferentConstants) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_NE(c(2), c(2.0));
  EXPECT_NE(c(rational_t{1, 2}), c(0.5));
  EXPECT_EQ(c(rational_t{4, 2}), c(2));
  EXPECT_EQ(c(0.0), c(-0.0));
  EXPECT_NE(c(2).get().hash_value(), c(2.0).get().hash_value());
  EXPECT_EQ(c(0.0).get().hash_value(), c(-0.0).get().hash_value());
  // the order of constants is strict and agrees with ==
  auto const node = [&](auto v) {
    return c(v).template get<scalar_constant>();
  };
  EXPECT_TRUE(node(2) < node(2.0));
  EXPECT_FALSE(node(2.0) < node(2));
  EXPECT_TRUE(node(2.0) < node(3));
  EXPECT_FALSE(node(2) < node(2));
}

TEST(NumberKind, ExpressionsDifferingInTheKindOfANumberDiffer) {
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_NE(c(2) * x, c(2.0) * x);
  EXPECT_NE(x + c(2), x + c(2.0));
  EXPECT_NE(pow(x, c(2)), pow(x, c(2.0)));
  EXPECT_NE(std::hash<scalar_holder>{}(c(2) * x),
            std::hash<scalar_holder>{}(c(2.0) * x));
  auto const rest = sin(c(2) * x) - sin(c(2.0) * x);
  EXPECT_FALSE(is_same<scalar_zero>(rest));
  EXPECT_EQ(sin(c(2) * x) - sin(c(2) * x), get_scalar_zero());
}

// One exactness rule on every path: only exact 0, 1 and -1 are singletons.
TEST(NumberKind, OnlyExactNumbersBecomeSingletons) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(number_kind(c(1.0)), "double");
  EXPECT_EQ(number_kind(c(0.0)), "double");
  EXPECT_EQ(number_kind(c(0.5) + c(0.5)), "double");
  EXPECT_EQ(number_kind(c(0.5) - c(0.5)), "double");
  EXPECT_EQ(number_kind(c(2.0) * c(0.5)), "double");
  EXPECT_EQ((c(1) + c(0.5)) + c(0.5), c(1) + (c(0.5) + c(0.5)));
  EXPECT_TRUE(is_same<scalar_zero>(c(scalar_number{0})));
  EXPECT_TRUE(is_same<scalar_one>(c(rational_t{2, 2})));
  EXPECT_EQ(c(scalar_number{-2}), c(-2));
  auto const half =
      domain_traits<tensor_to_scalar_expression>::make_constant(0.5);
  EXPECT_TRUE(is_same<tensor_to_scalar_scalar_wrapper>(half + half));
  EXPECT_TRUE(is_same<tensor_to_scalar_one>(
      domain_traits<tensor_to_scalar_expression>::make_constant(1)));
}

TEST(NumberKind, NegativeNumbersHaveOneForm) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(pow(c(-1), c(2)) * pow(c(-1), c(-1)), c(-1));
  EXPECT_TRUE(is_same<scalar_one>(c(-1) * pow(c(-1), c(3))));
  EXPECT_EQ(pow(c(-2), c(3)), c(-8));
  EXPECT_EQ(c(scalar_number{-1, 2}), -c(rational_t{1, 2}));
}

TEST(NumberKind, PowerWithANumberFoldsLikeWithAConstant) {
  auto [x] = make_scalar_variable("x");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(pow(c(2), -1), pow(c(2), c(-1)));
  EXPECT_TRUE(is_same<scalar_one>(pow(c(1), -1)));
  EXPECT_EQ(x * pow(c(1), -1), x);
  EXPECT_EQ(pow(x, 0), get_scalar_one());
}

TEST(NumberKind, WholeDoubleExponentFoldsLikeAnIntegerExponent) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  struct row {
    scalar_holder base, exp;
    std::string kind;
    scalar_holder value;
  };
  // The result is a double whenever either operand is one; a negative double
  // is a negation.
  std::vector<row> const rows{
      {c(2.0), c(-1.0), "double", c(0.5)},
      {c(2.0), c(-1), "double", c(0.5)},
      {c(2), c(-1.0), "double", c(0.5)},
      {c(2), c(3.0), "double", c(8.0)},
      {c(-2), c(3.0), "-double", c(-8.0)},
      {c(-2.0), c(2.0), "double", c(4.0)},
      {c(rational_t{1, 2}), c(-2.0), "double", c(4.0)},
      {c(5), c(0.0), "double", c(1.0)},
      {c(0), c(2.0), "double", c(0.0)},
      {c(0.0), c(0.0), "double", c(1.0)},
      {c(0), c(0.0), "double", c(1.0)},
      {c(2), c(1.0), "double", c(2.0)},
      {c(1), c(3.0), "double", c(1.0)},
      {c(1.0), c(3), "double", c(1.0)},
      {c(2), c(1000.0), "double", c(std::ldexp(1.0, 1000))},
      {c(-2), c(63.0), "-double", c(-9223372036854775808.0)},
      {c(-1), c(9223372036854774784.0), "double", c(1.0)},
      {c(rational_t{-1, 2}), c(-3.0), "-double", c(-8.0)},
      {c(rational_t{1, 10}), c(-3.0), "double", c(1000.0)},
      {c(rational_t{1, 10}), c(3.0), "double", c(0.001)},
      {c(2), c(-1), "rational", c(rational_t{1, 2})},
  };
  for (auto const &r : rows) {
    auto const p = pow(r.base, r.exp);
    EXPECT_EQ(number_kind(p), r.kind);
    EXPECT_EQ(p, r.value);
  }
}

TEST(NumberKind, OtherDoubleExponentsAreLeftAlone) {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(2), c(0.5))));
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(2.0), c(-1.5))));
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(0.0), c(-1.0))));
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(2), c(1e30))));
  EXPECT_TRUE(is_same<scalar_pow>(pow(c(2), c(-9223372036854775808.0))));
  EXPECT_TRUE(is_same<scalar_pow>(
      pow(c(2), c(std::numeric_limits<double>::infinity()))));
  EXPECT_EQ(exponent_kind(pow(c(2), c(0.5))), "double");
}

TEST(NumberKind, ACoefficientFoldingToOneIsDropped) {
  auto [x, y] = make_scalar_variable("x", "y");
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_EQ(c(2) * (c(rational_t{1, 2}) * x), x);
  EXPECT_EQ((c(rational_t{1, 2}) * x) * c(2), x);
  EXPECT_EQ(c(2) * (c(rational_t{-1, 2}) * x), -x);
  EXPECT_EQ(c(2) * (c(rational_t{1, 2}) * x * y), x * y);
  EXPECT_EQ((c(rational_t{1, 2}) * x * y) * c(2), x * y);
  EXPECT_EQ(c(0.5) * (c(2) * x), c(1.0) * x);
  auto [X] =
      make_tensor_variable(std::tuple{"X", std::size_t{3}, std::size_t{2}});
  auto const tr = trace(X);
  EXPECT_EQ(c(2) * (c(rational_t{1, 2}) * tr), tr);
  EXPECT_EQ((c(rational_t{1, 2}) * tr) * c(2), tr);
}

// Elementary functions at a zero of any kind give a number of the argument's
// kind; a tiny nonzero double folds to the double value of the function.
TEST(NumberKind, ScalarFunctionsAtZeroKeepTheArgumentKind) {
  using fn_t = scalar_holder (*)(scalar_holder const &);
  struct entry {
    char const *name;
    fn_t f;
    int value;
  };
  entry const table[] = {
      {"sin", [](scalar_holder const &e) -> scalar_holder { return sin(e); },
       0},
      {"tan", [](scalar_holder const &e) -> scalar_holder { return tan(e); },
       0},
      {"asin", [](scalar_holder const &e) -> scalar_holder { return asin(e); },
       0},
      {"atan", [](scalar_holder const &e) -> scalar_holder { return atan(e); },
       0},
      {"sinh", [](scalar_holder const &e) -> scalar_holder { return sinh(e); },
       0},
      {"tanh", [](scalar_holder const &e) -> scalar_holder { return tanh(e); },
       0},
      {"asinh",
       [](scalar_holder const &e) -> scalar_holder { return asinh(e); }, 0},
      {"atanh",
       [](scalar_holder const &e) -> scalar_holder { return atanh(e); }, 0},
      {"hypot1",
       [](scalar_holder const &e) -> scalar_holder { return hypot1(e); }, 1},
      {"sqrt", [](scalar_holder const &e) -> scalar_holder { return sqrt(e); },
       0},
      {"sign", [](scalar_holder const &e) -> scalar_holder { return sign(e); },
       0},
      {"cos", [](scalar_holder const &e) -> scalar_holder { return cos(e); },
       1},
      {"cosh", [](scalar_holder const &e) -> scalar_holder { return cosh(e); },
       1},
      {"exp", [](scalar_holder const &e) -> scalar_holder { return exp(e); },
       1},
  };
  for (auto const &[name, f, value] : table) {
    SCOPED_TRACE(name);
    auto const exact = f(make_scalar_constant(0));
    EXPECT_FALSE(is_same<scalar_constant>(exact) &&
                 !is_exact(exact.get<scalar_constant>().value()));
    EXPECT_EQ(domain_traits<scalar_expression>::try_numeric(exact),
              scalar_number{value});
    EXPECT_TRUE(value == 0 ? is_same<scalar_zero>(exact)
                           : is_same<scalar_one>(exact));
    auto const dbl = f(make_scalar_constant(0.0));
    EXPECT_EQ(number_kind(dbl), "double");
    EXPECT_EQ(dbl.get<scalar_constant>().value(), scalar_number{double(value)});
    auto const neg = f(-make_scalar_constant(0.0));
    ASSERT_EQ(number_kind(neg), "double");
    EXPECT_EQ(neg.get<scalar_constant>().value(), scalar_number{double(value)});
    // sign decides by sign and gives the exact 1
    auto const tiny = domain_traits<scalar_expression>::try_numeric(
        f(make_scalar_constant(1e-300)));
    ASSERT_TRUE(tiny.has_value());
    EXPECT_EQ(is_exact(*tiny), name == std::string{"sign"});
  }
}

TEST(NumberKind, TensorToScalarFunctionsAtZeroKeepTheArgumentKind) {
  using t2s = expression_holder<tensor_to_scalar_expression>;
  using traits = domain_traits<tensor_to_scalar_expression>;
  using fn_t = t2s (*)(t2s const &);
  struct entry {
    char const *name;
    fn_t f;
    int value;
  };
  entry const table[] = {
      {"sinh", [](t2s const &e) -> t2s { return sinh(e); }, 0},
      {"tanh", [](t2s const &e) -> t2s { return tanh(e); }, 0},
      {"asinh", [](t2s const &e) -> t2s { return asinh(e); }, 0},
      {"atanh", [](t2s const &e) -> t2s { return atanh(e); }, 0},
      {"hypot1", [](t2s const &e) -> t2s { return hypot1(e); }, 1},
      {"sqrt", [](t2s const &e) -> t2s { return sqrt(e); }, 0},
      {"cosh", [](t2s const &e) -> t2s { return cosh(e); }, 1},
      {"exp", [](t2s const &e) -> t2s { return exp(e); }, 1},
  };
  for (auto const &[name, f, value] : table) {
    SCOPED_TRACE(name);
    auto const folded = f(traits::make_constant(0));
    EXPECT_TRUE(value == 0 ? is_same<tensor_to_scalar_zero>(folded)
                           : is_same<tensor_to_scalar_one>(folded));
    auto const exact = traits::try_numeric(f(traits::make_constant(0)));
    ASSERT_TRUE(exact.has_value());
    EXPECT_TRUE(is_exact(*exact));
    EXPECT_EQ(*exact, scalar_number{value});
    auto const dbl = traits::try_numeric(f(traits::make_constant(0.0)));
    ASSERT_TRUE(dbl.has_value());
    EXPECT_FALSE(is_exact(*dbl));
    EXPECT_EQ(*dbl, scalar_number{double(value)});
    // operator- normalizes the sign away, so build the negated node directly
    auto const neg_zero =
        make_expression<tensor_to_scalar_negative>(traits::make_constant(0.0));
    auto const neg = traits::try_numeric(f(neg_zero));
    ASSERT_TRUE(neg.has_value());
    EXPECT_FALSE(is_exact(*neg));
    EXPECT_EQ(*neg, scalar_number{double(value)});
    auto const tiny = traits::try_numeric(f(traits::make_constant(1e-300)));
    ASSERT_TRUE(tiny.has_value());
    EXPECT_FALSE(is_exact(*tiny));
  }
}

namespace double_fold_test {

inline std::uint64_t double_bits(double v) {
  return std::bit_cast<std::uint64_t>(v);
}

// Fn at the double u in the domain of Traits: it folds to a double equal to
// the evaluator's value of the node bit for bit, or it stays a function (an
// odd one of -u as the negation of its value at u).
template <typename Traits, typename Evaluator, typename Fn>
void expect_double_fold(double u, bool folds) {
  std::ostringstream at;
  at << Fn::name << "(" << std::setprecision(17) << u << ")";
  SCOPED_TRACE(at.str());
  using node_type = detail::function_node<Traits, Fn>;
  auto const arg = Traits::make_constant(scalar_number{u});
  auto const built = Fn::call(arg);
  if (!folds) {
    EXPECT_FALSE(Traits::try_numeric(built)) << to_string(built);
    return;
  }
  auto const v = Traits::try_numeric(built);
  ASSERT_TRUE(v.has_value()) << to_string(built);
  auto const *d = std::get_if<double>(&v->raw());
  ASSERT_NE(d, nullptr) << to_string(built);
  Evaluator ev;
  EXPECT_EQ(double_bits(*d),
            double_bits(ev.apply(make_expression<node_type>(arg))));
}

// The arguments of each function: those that fold, then those outside its
// real domain or at a pole, which stay.
struct double_fold_row {
  std::vector<double> folds;
  std::vector<double> stays;
};

template <typename Traits, typename Evaluator, typename Fn>
void expect_double_folds(double_fold_row const &row) {
  for (double const u : row.folds)
    expect_double_fold<Traits, Evaluator, Fn>(u, true);
  for (double const u : row.stays)
    expect_double_fold<Traits, Evaluator, Fn>(u, false);
}

constexpr double above_one = 1.0000000000000002;
constexpr double below_one = 0.9999999999999999;

inline double_fold_row const everywhere{{1.0, -2.5, 1e-300, 1e300}, {}};
inline double_fold_row const sqrt_row{{1.0, 2.0, 4.0, 1e-300}, {-2.0, -1e-300}};
inline double_fold_row const log_row{{1.0, 2.0, 1e-300, 1e300},
                                     {-1.0, -1e-300}};
inline double_fold_row const unit_row{{1.0, -1.0, 0.5, below_one},
                                      {above_one, -above_one, 2.0}};
inline double_fold_row const acosh_row{{1.0, above_one, 2.0, 1e300},
                                       {below_one, 0.5, -1.0}};
inline double_fold_row const atanh_row{{0.5, -0.5, below_one, -below_one},
                                       {1.0, -1.0, above_one, 2.0}};

// Fn at 0.0 and at -0.0 (a negated 0.0): a double equal to the evaluator's
// value of the node, or, at a pole or outside the domain, no number.
template <typename Traits, typename Evaluator, typename Fn>
void expect_zero_folds(bool folds) {
  using node_type = detail::function_node<Traits, Fn>;
  auto const zero = Traits::make_constant(scalar_number{0.0});
  for (auto const &arg :
       {zero, make_expression<typename Traits::negative_type>(zero)}) {
    SCOPED_TRACE(std::string{Fn::name} + "(" + to_string(arg) + ")");
    auto const built = Fn::call(arg);
    auto const v = Traits::try_numeric(built);
    if (!folds) {
      EXPECT_FALSE(v) << to_string(built);
      continue;
    }
    ASSERT_TRUE(v.has_value()) << to_string(built);
    auto const *d = std::get_if<double>(&v->raw());
    ASSERT_NE(d, nullptr) << to_string(built);
    Evaluator ev;
    EXPECT_EQ(*d, ev.apply(make_expression<node_type>(arg)));
  }
}

} // namespace double_fold_test

// A function of a double folds to the double the evaluator gives where the
// function has a real value and no pole; elsewhere it stays.
TEST(NumberKind, ScalarFunctionsOfADoubleFoldInsideTheirDomain) {
  using T = domain_traits<scalar_expression>;
  using E = scalar_evaluator<double>;
  using namespace detail;
  using namespace double_fold_test;
  expect_double_folds<T, E, fn_exp>(everywhere);
  expect_double_folds<T, E, fn_sin>(everywhere);
  expect_double_folds<T, E, fn_cos>(everywhere);
  expect_double_folds<T, E, fn_tan>(everywhere);
  expect_double_folds<T, E, fn_atan>(everywhere);
  expect_double_folds<T, E, fn_sinh>(everywhere);
  expect_double_folds<T, E, fn_cosh>(everywhere);
  expect_double_folds<T, E, fn_tanh>(everywhere);
  expect_double_folds<T, E, fn_asinh>(everywhere);
  expect_double_folds<T, E, fn_hypot1>(everywhere);
  expect_double_folds<T, E, fn_sqrt>(sqrt_row);
  expect_double_folds<T, E, fn_log>(log_row);
  expect_double_folds<T, E, fn_asin>(unit_row);
  expect_double_folds<T, E, fn_acos>(unit_row);
  expect_double_folds<T, E, fn_acosh>(acosh_row);
  expect_double_folds<T, E, fn_atanh>(atanh_row);
  // at a zero of either sign alike; log has its pole there
  expect_zero_folds<T, E, fn_exp>(true);
  expect_zero_folds<T, E, fn_sin>(true);
  expect_zero_folds<T, E, fn_cos>(true);
  expect_zero_folds<T, E, fn_tan>(true);
  expect_zero_folds<T, E, fn_atan>(true);
  expect_zero_folds<T, E, fn_sinh>(true);
  expect_zero_folds<T, E, fn_cosh>(true);
  expect_zero_folds<T, E, fn_tanh>(true);
  expect_zero_folds<T, E, fn_asinh>(true);
  expect_zero_folds<T, E, fn_hypot1>(true);
  expect_zero_folds<T, E, fn_sqrt>(true);
  expect_zero_folds<T, E, fn_asin>(true);
  expect_zero_folds<T, E, fn_acos>(true);
  expect_zero_folds<T, E, fn_atanh>(true);
  expect_zero_folds<T, E, fn_log>(false);
  expect_zero_folds<T, E, fn_acosh>(false);
  EXPECT_TRUE(is_same<scalar_log>(log(make_scalar_constant(0.0))));
  EXPECT_TRUE(is_same<scalar_log>(log(-make_scalar_constant(0.0))));
  // #602: a double 1 gives a double
  auto const one = make_scalar_constant(1.0);
  EXPECT_EQ(number_kind(log(one)), "double");
  EXPECT_EQ(log(one), make_scalar_constant(0.0));
  EXPECT_EQ(acos(one), make_scalar_constant(0.0));
  EXPECT_EQ(acosh(one), make_scalar_constant(0.0));
  EXPECT_EQ(sqrt(one), make_scalar_constant(1.0));
  EXPECT_EQ(number_kind(sqrt(make_scalar_constant(4.0))), "double");
  // one form next to a tiny argument with the same value
  auto const a0 = acos(make_scalar_constant(0.0));
  EXPECT_EQ(a0, make_scalar_constant(1.5707963267948966));
  EXPECT_EQ(to_string(a0 - acos(make_scalar_constant(1e-310))), "0.0");
  // sign takes no value: it stays the exact -1, 0 or 1
  EXPECT_TRUE(is_same<scalar_one>(sign(make_scalar_constant(2.5))));
}

TEST(NumberKind, TensorToScalarFunctionsOfADoubleFoldInsideTheirDomain) {
  using T = domain_traits<tensor_to_scalar_expression>;
  using E = tensor_to_scalar_evaluator<double>;
  using namespace detail;
  using namespace double_fold_test;
  expect_double_folds<T, E, fn_exp>(everywhere);
  expect_double_folds<T, E, fn_sinh>(everywhere);
  expect_double_folds<T, E, fn_cosh>(everywhere);
  expect_double_folds<T, E, fn_tanh>(everywhere);
  expect_double_folds<T, E, fn_asinh>(everywhere);
  expect_double_folds<T, E, fn_hypot1>(everywhere);
  expect_double_folds<T, E, fn_sqrt>(sqrt_row);
  expect_double_folds<T, E, fn_log>(log_row);
  expect_double_folds<T, E, fn_acosh>(acosh_row);
  expect_double_folds<T, E, fn_atanh>(atanh_row);
  expect_zero_folds<T, E, fn_exp>(true);
  expect_zero_folds<T, E, fn_sinh>(true);
  expect_zero_folds<T, E, fn_cosh>(true);
  expect_zero_folds<T, E, fn_tanh>(true);
  expect_zero_folds<T, E, fn_asinh>(true);
  expect_zero_folds<T, E, fn_hypot1>(true);
  expect_zero_folds<T, E, fn_sqrt>(true);
  expect_zero_folds<T, E, fn_atanh>(true);
  expect_zero_folds<T, E, fn_log>(false);
  expect_zero_folds<T, E, fn_acosh>(false);
  EXPECT_EQ(log(T::make_constant(1.0)), T::make_constant(0.0));
  EXPECT_EQ(sqrt(T::make_constant(1.0)), T::make_constant(1.0));
}

} // namespace numsim::cas

#endif // NUMBERKINDTEST_H
