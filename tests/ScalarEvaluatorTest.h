#ifndef SCALAREVALUATORTEST_H
#define SCALAREVALUATORTEST_H

#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <utility>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/scalar/visitors/scalar_evaluator.h>

namespace numsim::cas {

namespace {
using expr_t = expression_holder<scalar_expression>;
} // namespace

// ---------------------------------------------------------------------------
// Audit #44 (2026-05-17): scalar_evaluator overload coverage verified.
// All 20 node types in NUMSIM_CAS_SCALAR_NODE_LIST have explicit operator()
// overrides in scalar_evaluator (header-only, see scalar/visitors/
// scalar_evaluator.h). Fallback uses static_assert(sizeof(T) == 0, ...) so
// adding a new node type without an override is a compile error.
// All 20 nodes have explicit EvalScalar* lock-in tests below. The audit's
// concern about "empty stubs" mentioned in the issue body is not present
// — every visitor produces a value via std::* primitives or recurses into
// children. No code changes required.
// ---------------------------------------------------------------------------

// --- Individual operator() tests ---

TEST(ScalarEval, EvalScalarSymbol) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 3.0);
  EXPECT_NEAR(ev.apply(x), 3.0, 1e-12);
}

TEST(ScalarEval, EvalScalarZero) {
  scalar_evaluator<double> ev;
  EXPECT_NEAR(ev.apply(get_scalar_zero()), 0.0, 1e-12);
}

TEST(ScalarEval, EvalScalarOne) {
  scalar_evaluator<double> ev;
  EXPECT_NEAR(ev.apply(get_scalar_one()), 1.0, 1e-12);
}

TEST(ScalarEval, EvalScalarConstant) {
  scalar_evaluator<double> ev;
  auto c = make_expression<scalar_constant>(42.0);
  EXPECT_NEAR(ev.apply(c), 42.0, 1e-12);
}

TEST(ScalarEval, EvalScalarAdd) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 3.0);
  auto result = ev.apply(x + make_scalar_constant(2));
  EXPECT_NEAR(result, 5.0, 1e-12);
}

TEST(ScalarEval, EvalScalarMul) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 3.0);
  auto result = ev.apply(x * make_scalar_constant(4));
  EXPECT_NEAR(result, 12.0, 1e-12);
}

TEST(ScalarEval, EvalScalarNegative) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 3.0);
  EXPECT_NEAR(ev.apply(-x), -3.0, 1e-12);
}

TEST(ScalarEval, EvalScalarPow) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 2.0);
  auto result = ev.apply(pow(x, make_scalar_constant(3)));
  EXPECT_NEAR(result, 8.0, 1e-12);
}

TEST(ScalarEval, EvalScalarRational) {
  scalar_evaluator<double> ev;
  auto _1 = make_scalar_constant(1);
  auto _3 = make_scalar_constant(3);
  auto r = _1 / _3;
  EXPECT_NEAR(ev.apply(r), 1.0 / 3.0, 1e-12);
}

TEST(ScalarEval, EvalScalarSin) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, std::numbers::pi / 6.0);
  EXPECT_NEAR(ev.apply(sin(x)), 0.5, 1e-12);
}

TEST(ScalarEval, EvalScalarCos) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, std::numbers::pi / 3.0);
  EXPECT_NEAR(ev.apply(cos(x)), 0.5, 1e-12);
}

TEST(ScalarEval, EvalScalarTan) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, std::numbers::pi / 4.0);
  EXPECT_NEAR(ev.apply(tan(x)), 1.0, 1e-12);
}

TEST(ScalarEval, EvalScalarAsin) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 0.5);
  EXPECT_NEAR(ev.apply(asin(x)), std::asin(0.5), 1e-12);
}

TEST(ScalarEval, EvalScalarAcos) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 0.5);
  EXPECT_NEAR(ev.apply(acos(x)), std::acos(0.5), 1e-12);
}

TEST(ScalarEval, EvalScalarAtan) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 1.0);
  EXPECT_NEAR(ev.apply(atan(x)), std::numbers::pi / 4.0, 1e-12);
}

TEST(ScalarEval, EvalScalarSqrt) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 4.0);
  EXPECT_NEAR(ev.apply(sqrt(x)), 2.0, 1e-12);
}

TEST(ScalarEval, EvalScalarLog) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, std::numbers::e);
  EXPECT_NEAR(ev.apply(log(x)), 1.0, 1e-12);
}

TEST(ScalarEval, EvalScalarExp) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 1.0);
  EXPECT_NEAR(ev.apply(exp(x)), std::numbers::e, 1e-12);
}

TEST(ScalarEval, EvalScalarSign) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 5.0);
  EXPECT_NEAR(ev.apply(sign(x)), 1.0, 1e-12);
  EXPECT_NEAR(ev.apply(sign(-x)), -1.0, 1e-12);

  scalar_evaluator<double> ev2;
  auto z = make_expression<scalar>("z");
  ev2.set(z, 0.0);
  EXPECT_NEAR(ev2.apply(sign(z)), 0.0, 1e-12);
}

TEST(ScalarEval, EvalScalarAbs) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 3.0);
  EXPECT_NEAR(ev.apply(abs(-x)), 3.0, 1e-12);
}

TEST(ScalarEval, EvalScalarFunction) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 3.0);
  auto f = make_scalar_named_expression("f", x * x);
  EXPECT_NEAR(ev.apply(f), 9.0, 1e-12);
}

// --- Combination tests ---

TEST(ScalarEval, EvalPolynomial) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 3.0);
  auto expr = x * x + 2 * x + 1;
  EXPECT_NEAR(ev.apply(expr), 16.0, 1e-12);
}

TEST(ScalarEval, EvalMultiVariable) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, 2.0);
  ev.set(y, 3.0);
  auto expr = x * y + y;
  EXPECT_NEAR(ev.apply(expr), 9.0, 1e-12);
}

TEST(ScalarEval, EvalNestedTrig) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 0.0);
  EXPECT_NEAR(ev.apply(sin(cos(x))), std::sin(1.0), 1e-12);
}

TEST(ScalarEval, EvalChainPowExp) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 1.0);
  auto expr = exp(pow(x, make_scalar_constant(2)));
  EXPECT_NEAR(ev.apply(expr), std::numbers::e, 1e-12);
}

TEST(ScalarEval, EvalComplexArithmetic) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, 5.0);
  ev.set(y, 3.0);
  auto expr = (x + y) * (x - y);
  EXPECT_NEAR(ev.apply(expr), 16.0, 1e-12);
}

TEST(ScalarEval, EvalNegativeChain) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, 2.0);
  ev.set(y, 3.0);
  auto expr = -(x * -y);
  EXPECT_NEAR(ev.apply(expr), 6.0, 1e-12);
}

TEST(ScalarEval, EvalAddWithCoeff) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, 1.0);
  ev.set(y, 2.0);
  auto expr = 3 * x + 2 * y + 1;
  EXPECT_NEAR(ev.apply(expr), 8.0, 1e-12);
}

TEST(ScalarEval, EvalMulWithCoeff) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, 3.0);
  ev.set(y, 4.0);
  auto expr = 2 * (x * y);
  EXPECT_NEAR(ev.apply(expr), 24.0, 1e-12);
}

TEST(ScalarEval, EvalDivisionViaReciprocal) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, 6.0);
  ev.set(y, 3.0);
  auto expr = x / y;
  EXPECT_NEAR(ev.apply(expr), 2.0, 1e-12);
}

TEST(ScalarEval, EvalTrigIdentity) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 1.23);
  auto expr = sin(x) * sin(x) + cos(x) * cos(x);
  EXPECT_NEAR(ev.apply(expr), 1.0, 1e-12);
}

TEST(ScalarEval, EvalLogExpInverse) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 2.5);
  EXPECT_NEAR(ev.apply(log(exp(x))), 2.5, 1e-12);
}

TEST(ScalarEval, EvalSqrtOfSquare) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, 7.0);
  EXPECT_NEAR(ev.apply(sqrt(x * x)), 7.0, 1e-12);
}

// (x^a)^b = x^(a*b) needs integer exponents or a nonnegative base: (x^2)^(1/2)
// is |x|, and x^(1/2) is not real for x < 0.
TEST(ScalarEval, PowOfPowKeepsRealDomain) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  ev.set(x, -4.0);
  auto half = make_expression<scalar_constant>(scalar_number{1, 2});
  auto two = make_expression<scalar_constant>(2);
  auto three = make_expression<scalar_constant>(3);

  auto squared_root = pow(pow(x, two), half);
  EXPECT_NEAR(ev.apply(squared_root), 4.0, 1e-12) << to_string(squared_root);
  // the sqrt spelling of the same expression must agree
  EXPECT_NEAR(ev.apply(sqrt(pow(x, two))), 4.0, 1e-12);

  auto root_squared = pow(pow(x, half), two);
  EXPECT_TRUE(std::isnan(ev.apply(root_squared))) << to_string(root_squared);

  // integer exponents compose for any real base
  EXPECT_NEAR(ev.apply(pow(pow(x, two), three)), 4096.0, 1e-12);
  EXPECT_NEAR(ev.apply(pow(pow(x, three), two)), 4096.0, 1e-12);

  // odd inner exponent does not rescue a fractional outer one
  auto cube = make_expression<scalar_constant>(scalar_number{1, 3});
  auto cube_root = pow(pow(x, three), cube);
  EXPECT_TRUE(std::isnan(ev.apply(cube_root))) << to_string(cube_root);
}

// Extracting pow(z,c) out of pow(x*pow(z,c), n) composes c with n, so it
// needs the same real-domain check.
TEST(ScalarEval, PowOfMulKeepsRealDomain) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, -4.0);
  ev.set(y, 2.0);
  auto half = make_expression<scalar_constant>(scalar_number{1, 2});
  auto two = make_expression<scalar_constant>(2);

  auto e = pow(pow(x, half) * y, two);
  EXPECT_TRUE(std::isnan(ev.apply(e))) << to_string(e);

  // integer inner exponents still extract: (x^2*y)^2 = x^4*y^2 = 1024
  auto ok = pow(pow(x, two) * y, two);
  EXPECT_NEAR(ev.apply(ok), 1024.0, 1e-12) << to_string(ok);
}

// sqrt(x) is real only for x >= 0, so pow(sqrt(x), n) may only become
// pow(x, n/2) once that is known.
TEST(ScalarEval, PowOfSqrtKeepsRealDomain) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto p = make_expression<scalar>("p");
  p.assumption(nonnegative{});
  ev.set(x, -4.0);
  ev.set(p, 4.0);
  auto two = make_expression<scalar_constant>(2);
  auto three = make_expression<scalar_constant>(3);

  auto e = pow(sqrt(x), two);
  EXPECT_TRUE(std::isnan(ev.apply(e))) << to_string(e);
  EXPECT_TRUE(std::isnan(ev.apply(pow(sqrt(x), three))));

  EXPECT_NEAR(ev.apply(pow(sqrt(p), two)), 4.0, 1e-12);
  EXPECT_NEAR(ev.apply(pow(sqrt(p), three)), 8.0, 1e-12);
}

// An odd n keeps a denominator of 2 in n/2, so pow(x, n/2) leaves the reals
// exactly where sqrt(x) does. An even n would make it finite for x < 0, so
// that case still needs a nonnegative radicand.
TEST(ScalarEval, PowOfSqrtFoldsForOddExponents) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto two = make_expression<scalar_constant>(2);
  auto three = make_expression<scalar_constant>(3);
  auto half = make_expression<scalar_constant>(scalar_number{1, 2});

  auto odd = pow(sqrt(x), three);
  EXPECT_TRUE(*odd == *pow(x, three * half)) << to_string(odd);

  auto even = pow(sqrt(x), two);
  ASSERT_TRUE(is_same<scalar_pow>(even)) << to_string(even);
  EXPECT_TRUE(is_same<scalar_sqrt>(even.get<scalar_pow>().expr_lhs()))
      << to_string(even);

  // every spelling of the same odd exponent folds; the exponent's
  // representation still differs (3/2 vs 1.5), so compare by value
  ev.set(x, 4.0);
  for (auto const &spelled :
       {make_expression<scalar_constant>(3.0),
        make_expression<scalar_constant>(scalar_number{6, 2})}) {
    auto folded = pow(sqrt(x), spelled);
    ASSERT_TRUE(is_same<scalar_pow>(folded)) << to_string(folded);
    EXPECT_FALSE(is_same<scalar_sqrt>(folded.get<scalar_pow>().expr_lhs()))
        << to_string(folded);
    EXPECT_NEAR(ev.apply(folded), ev.apply(odd), 1e-12) << to_string(folded);
  }

  for (double v : {-4.0, -0.5, 0.0, 0.5, 4.0}) {
    ev.set(x, v);
    const double expected = std::pow(std::sqrt(v), 3.0);
    const double folded = ev.apply(odd);
    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(folded)) << "x=" << v << " " << to_string(odd);
    } else {
      EXPECT_NEAR(folded, expected, 1e-12) << "x=" << v;
    }
    const double even_expected = std::pow(std::sqrt(v), 2.0);
    const double even_value = ev.apply(even);
    if (std::isnan(even_expected)) {
      EXPECT_TRUE(std::isnan(even_value)) << "x=" << v;
    } else {
      EXPECT_NEAR(even_value, even_expected, 1e-12) << "x=" << v;
    }
  }
}

// Two fractional powers of one base are undefined for x < 0; their merged
// power must not be finite there.
TEST(ScalarEval, SameBasePowersKeepRealDomain) {
  scalar_evaluator<double> ev;
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  auto k = [](auto v) { return make_expression<scalar_constant>(v); };
  auto half = k(scalar_number{1, 2});
  auto three_half = k(scalar_number{3, 2});
  ev.set(y, 0.5);
  ev.set(z, 3.0);

  for (auto const &[e, at_four] :
       {std::pair{pow(sqrt(x), k(3)) / sqrt(x), 4.0},
        std::pair{pow(x, half) * pow(x, half), 4.0},
        std::pair{pow(x, three_half) * pow(x, -half), 4.0},
        std::pair{pow(x, k(0.5)) * pow(x, k(1.5)), 16.0},
        std::pair{(z * pow(x, half)) * pow(x, half), 12.0},
        std::pair{pow(x, half) * (z * pow(x, half)), 12.0},
        std::pair{(z * pow(x, half)) * (y * pow(x, half)), 6.0},
        std::pair{pow(x, half) * pow(x, half) * pow(x, half), 8.0},
        std::pair{(z * pow(x, half)) * pow(x, half) * pow(x, half), 24.0},
        std::pair{x * pow(x, half) * pow(x, half), 16.0},
        std::pair{pow(x, y) * pow(x, y), 4.0},
        std::pair{pow(x, y) * pow(x, -y), 1.0}}) {
    ev.set(x, 4.0);
    EXPECT_NEAR(ev.apply(e), at_four, 1e-12) << to_string(e);
    ev.set(x, -4.0);
    EXPECT_TRUE(std::isnan(ev.apply(e))) << to_string(e);
  }

  // an integer exponent, a fractional sum or a nonnegative base still merges
  EXPECT_EQ(to_string(pow(x, half) * x), "pow(x,3/2)");
  EXPECT_EQ(to_string(pow(x, half) * pow(x, k(2))), "pow(x,5/2)");
  EXPECT_EQ(to_string(pow(x, half) * pow(x, k(scalar_number{1, 3}))),
            "pow(x,5/6)");
  EXPECT_EQ(to_string(pow(x, y) * pow(x, k(2))), "pow(x,2+y)");
  auto [p, n] = make_scalar_variable("p", "n");
  p.assumption(positive{});
  n.assumption(integer{});
  EXPECT_EQ(to_string(pow(p, half) * pow(p, half)), "p");
  EXPECT_TRUE(is_same<scalar_pow>(pow(x, n) * pow(x, y)));
}

// From 2^53 up n/2 rounds to an integer double, so pow(x, n/2) would be finite
// for x < 0 where sqrt(x) is NaN: those exponents keep the nesting.
TEST(ScalarEval, PowOfSqrtKeepsExponentsBeyondExactHalf) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  const std::int64_t limit = std::int64_t{1} << 53;
  for (std::int64_t n : {limit + 1, limit + 3, std::int64_t{-limit} - 1}) {
    auto e = pow(sqrt(x), make_expression<scalar_constant>(n));
    ASSERT_TRUE(is_same<scalar_pow>(e)) << to_string(e);
    EXPECT_TRUE(is_same<scalar_sqrt>(e.get<scalar_pow>().expr_lhs()))
        << to_string(e);
    ev.set(x, -1.0);
    EXPECT_TRUE(std::isnan(ev.apply(e))) << n;
  }
  // the largest odd exponents below 2^53 still fold
  auto folded = pow(sqrt(x), make_expression<scalar_constant>(limit - 1));
  EXPECT_FALSE(is_same<scalar_sqrt>(folded.get<scalar_pow>().expr_lhs()))
      << to_string(folded);
}

// A symbolic exponent may be fractional at evaluation time, so composing it
// needs a nonnegative base or exponents known to be integers.
TEST(ScalarEval, PowOfPowSymbolicExponentsKeepRealDomain) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto p = make_expression<scalar>("p");
  p.assumption(nonnegative{});
  auto m = make_expression<scalar>("m");
  auto n = make_expression<scalar>("n");
  m.assumption(integer{});
  n.assumption(integer{});
  ev.set(x, -4.0);
  ev.set(p, 4.0);
  ev.set(y, 0.5);
  ev.set(m, 2.0);
  ev.set(n, 3.0);
  auto two = make_expression<scalar_constant>(2);

  // (x^2)^y with x < 0 and y = 1/2 is |x|, not x
  EXPECT_NEAR(ev.apply(pow(pow(x, two), y)), 4.0, 1e-12);
  EXPECT_TRUE(std::isnan(ev.apply(pow(pow(x, y), two))));
  // a nonnegative base composes for any exponent
  EXPECT_NEAR(ev.apply(pow(pow(p, two), y)), 4.0, 1e-12);
  // integer-assumed exponents compose even on a negative base
  EXPECT_NEAR(ev.apply(pow(pow(x, m), n)), 4096.0, 1e-12);
}

// --- Error tests ---

TEST(ScalarEval, EvalMissingSymbolThrows) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  EXPECT_THROW(ev.apply(x), evaluation_error);
}

TEST(ScalarEval, EvalMissingSymbolInCompoundExpr) {
  // Only x is set, y is missing — fails inside compound expression
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, 3.0);
  EXPECT_THROW(ev.apply(x + y), evaluation_error);
}

TEST(ScalarEval, EvalMissingSymbolInNestedExpr) {
  // Missing symbol buried inside sin(x + y)
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  ev.set(x, 1.0);
  EXPECT_THROW(ev.apply(sin(x + y)), evaluation_error);
}

TEST(ScalarEval, EvaluationErrorIsCatchableAsCasError) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  EXPECT_THROW(ev.apply(x), cas_error);
}

TEST(ScalarEval, EvaluationErrorIsCatchableAsRuntimeError) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  EXPECT_THROW(ev.apply(x), std::runtime_error);
}

TEST(ScalarEval, EvaluationErrorCarriesMessage) {
  scalar_evaluator<double> ev;
  auto x = make_expression<scalar>("x");
  try {
    ev.apply(x);
    FAIL() << "Expected evaluation_error";
  } catch (evaluation_error const &e) {
    EXPECT_TRUE(std::string(e.what()).find("symbol not found") !=
                std::string::npos);
  }
}

} // namespace numsim::cas

#endif // SCALAREVALUATORTEST_H
