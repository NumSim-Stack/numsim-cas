#ifndef SCALAREXPRESSIONTEST_H
#define SCALAREXPRESSIONTEST_H

#include "cas_test_helpers.h"
#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/simplifier/scalar_function_simplifier.h"
#include "gtest/gtest.h"

#include <cmath>
#include <sstream>
#include <string_view>
#include <tuple>

//
// Scalar fixture (NON templated)
//
struct ScalarFixture : ::testing::Test {
  using scalar_expr =
      numsim::cas::expression_holder<numsim::cas::scalar_expression>;

  scalar_expr x, y, z;
  scalar_expr a, b, c, d;
  scalar_expr _1, _2, _3;

  scalar_expr _zero{numsim::cas::get_scalar_zero()};
  scalar_expr _one{numsim::cas::get_scalar_one()};

  ScalarFixture() {
    std::tie(x, y, z) = numsim::cas::make_scalar_variable("x", "y", "z");
    std::tie(a, b, c, d) =
        numsim::cas::make_scalar_variable("a", "b", "c", "d");
    std::tie(_1, _2, _3) = numsim::cas::make_scalar_constant(1, 2, 3);
  }
};

// Bring numeric overloads (ADL will pick CAS overloads for expressions)
using std::abs;
using std::acos;
using std::asin;
using std::atan;
using std::cos;
using std::exp;
using std::log;
using std::pow;
using std::sin;
using std::sqrt;
using std::tan;

// NOTE: there is no std::sign; use numsim::cas::sign(...) if you have a free
// function, or test sign via make_expression<scalar_sign>(...).

/*
Nomenclature & conventions
- PRINT_*: checks printed canonical forms (ordering, collection, formatting)
- ADD_*: addition-specific merges
- We compare strings via EXPECT_PRINT(expr, "literal") unless equality up to
  printing is desired → EXPECT_SAME_PRINT(lhs, rhs).
*/

//
// PRINT_FUNDAMENTALS — zeros, ones, identity/annihilator laws
//
TEST_F(ScalarFixture, PRINT_Fundamentals) {
  auto &x = this->x, &y = this->y, &z = this->z;
  auto &_1 = this->_1, &_2 = this->_2, &_3 = this->_3;
  auto &zero = this->_zero, &one = this->_one;

  EXPECT_PRINT(_1, "1");
  EXPECT_PRINT(_1 + _2 + _3, "6");
  EXPECT_PRINT(-_1 + _2 + _3, "4");
  EXPECT_PRINT(-_1 - _2 - _3, "-6");
  EXPECT_PRINT(_1 - _2 - _3, "-4");
  EXPECT_PRINT(-_1 + x + _1, "x");
  EXPECT_PRINT(-_1 + _1 + x, "x");
  EXPECT_PRINT(-_1 + (_1 + x), "x");
  EXPECT_PRINT(_1 + x - _1, "x");
  EXPECT_PRINT((_1 + x) - _1, "x");

  EXPECT_PRINT(-1 + x + 1, "x");
  EXPECT_PRINT(-1 + 1 + x, "x");
  EXPECT_PRINT(-1 + (1 + x), "x");
  EXPECT_PRINT(1 + x - 1, "x");
  EXPECT_PRINT((1 + x) - 1, "x");

  // additive identity
  EXPECT_PRINT(zero + x, "x");
  EXPECT_PRINT(x + zero, "x");
  EXPECT_PRINT(zero + (x + y + z), "x+y+z");
  EXPECT_PRINT((x + y + z) + zero, "x+y+z");

  // multiplicative annihilator
  EXPECT_PRINT(zero * one, "0");
  EXPECT_PRINT(one * zero, "0");
  EXPECT_PRINT(zero * x, "0");
  EXPECT_PRINT(x * zero, "0");
  EXPECT_PRINT(zero * (x + y + z), "0");
  EXPECT_PRINT((x + y + z) * zero, "0");

  // multiplicative identity
  EXPECT_PRINT(one * x, "x");
  EXPECT_PRINT(x * one, "x");
  EXPECT_PRINT(one * (x + y + z), "x+y+z");
  EXPECT_PRINT((x + y + z) * one, "x+y+z");
}

//
// PRINT_ADDITION — constant folding, term collection, canonical ordering
//
TEST_F(ScalarFixture, PRINT_Addition) {
  auto &x = this->x, &y = this->y, &z = this->z;
  auto &_1 = this->_1, &_2 = this->_2, &_3 = this->_3;

  EXPECT_PRINT(_2 + x, "2+x");
  EXPECT_PRINT(x + _2, "2+x");
  EXPECT_PRINT(_1 + x + _3, "4+x");
  EXPECT_PRINT(_1 + x + _3 + y + _2, "6+x+y");

  EXPECT_PRINT(x + x, "2*x");
  EXPECT_PRINT(x + x + _1, "1+2*x");
  EXPECT_PRINT(x + x + _1 + y, "1+2*x+y");
  EXPECT_PRINT((x + y + z) + (x + y + z), "2*x+2*y+2*z");
}

//
// PRINT_MULTIPLICATION_AND_POWERS — product rules and power bumping
//
TEST_F(ScalarFixture, PRINT_MultiplicationAndPowers) {
  auto &x = this->x, &y = this->y;
  auto &_1 = this->_1, &_2 = this->_2, &_3 = this->_3;

  EXPECT_PRINT(_2 * x + x, "3*x");
  EXPECT_PRINT(x + _2 * x, "3*x");
  EXPECT_PRINT(y * x + x, "x+x*y");
  EXPECT_PRINT(y * x + x * y, "2*x*y");
  EXPECT_PRINT(_2 * y * x + _3 * x * y, "5*x*y");
  EXPECT_PRINT(_2 * y * x + _3 * x * y + _1 * x * y, "6*x*y");

  EXPECT_PRINT(x * x, "pow(x,2)");
  EXPECT_PRINT(x * x * x, "pow(x,3)");
  EXPECT_PRINT(pow(x, _2) * x, "pow(x,3)");
  EXPECT_PRINT(x * pow(x, _2), "pow(x,3)");
  EXPECT_PRINT(x * (x * x), "pow(x,3)");
  EXPECT_PRINT((x * x) * x, "pow(x,3)");
  EXPECT_PRINT(pow(x, _2) * pow(x, _2), "pow(x,4)");
  EXPECT_PRINT(pow(x, x) * x, "pow(x,1+x)");
  EXPECT_PRINT(pow(x, _1 + x) * x, "pow(x,2+x)");
}

//
// PRINT_DIVISION_FORMAT — formatting and flattening
//
TEST_F(ScalarFixture, PRINT_DivisionFormat) {
  auto &x = this->x, &y = this->y, &a = this->a, &b = this->b, &c = this->c,
       &d = this->d;
  auto &_1 = this->_1, &_2 = this->_2;

  EXPECT_PRINT(z * pow(x * y, -_2), "z/(pow(x,2)*pow(y,2))");
  EXPECT_PRINT(z * pow(x, -_1) * pow(y, -_1), "z/(x*y)");
  EXPECT_PRINT(z * pow(x, -1) * pow(y, -1), "z/(x*y)");
  EXPECT_PRINT(_1 / _2, "1/2");
  EXPECT_PRINT(pow(y, -_zero), "1");
  // two negative exponents compose only over a base known to be nonzero:
  // pow(pow(y,-1),-1) is undefined at y = 0, y is not
  EXPECT_PRINT(pow(pow(y, -_1), -_1), "pow(pow(y,-1),-1)");
  EXPECT_PRINT(pow(pow(y, -_2), -_2), "pow(pow(y,-2),-2)");
  auto nz = numsim::cas::make_expression<numsim::cas::scalar>("nz");
  numsim::cas::assume(nz, numsim::cas::nonzero{});
  EXPECT_PRINT(pow(pow(nz, -_1), -_1), "nz");
  EXPECT_PRINT(pow(pow(nz, -_2), -_2), "pow(nz,4)");
  EXPECT_PRINT(pow(pow(y, -_2), _2), "pow(y,-4)");
  EXPECT_PRINT(x * pow(y, -_2), "x/pow(y,2)");
  EXPECT_PRINT(pow(x, -_1) * pow(y, -_1), "1/(x*y)");
  EXPECT_PRINT(pow(pow(cos(x), -1), 2), "pow(cos(x),-2)");
  // pow(pow(x, a), -y) composes exponents only where (x^a)^b = x^(a*b) holds:
  // a symbolic exponent may be fractional, so an unknown-sign base stays put.
  EXPECT_PRINT(pow(pow(x, _2), -y), "pow(pow(x,2),-y)");
  EXPECT_PRINT(pow(pow(x, _3), -y), "pow(pow(x,3),-y)");
  EXPECT_PRINT(pow(pow(x, _2), -x), "pow(pow(x,2),-x)");
  EXPECT_PRINT(pow(pow(x, y), -z), "pow(pow(x,y),-z)");
  EXPECT_PRINT(pow(pow(x, y), -x), "pow(pow(x,y),-x)");
  // a nonnegative base composes unless both exponents may be negative (the
  // base may be zero); a positive base composes for any exponents
  auto pd = numsim::cas::make_expression<numsim::cas::scalar>("pd");
  numsim::cas::assume(pd, numsim::cas::nonnegative{});
  EXPECT_PRINT(pow(pow(pd, _2), -y), "pow(pd,-2*y)");
  EXPECT_PRINT(pow(pow(pd, y), -z), "pow(pow(pd,y),-z)");
  auto pp = numsim::cas::make_expression<numsim::cas::scalar>("pp");
  numsim::cas::assume(pp, numsim::cas::positive{});
  EXPECT_PRINT(pow(pow(pp, y), -z), "pow(pp,-y*z)");
  EXPECT_PRINT(x / 1, "x");
  EXPECT_PRINT(x / (-2), "-(1/2)*x");
  EXPECT_PRINT(x / y, "x/y");
  EXPECT_PRINT(a / b / c / d, "a/(b*c*d)");
  EXPECT_PRINT(a / b + c + d, "a/b+c+d");
  EXPECT_PRINT(a / (b + c + d), "a/(b+c+d)");
  // a*pow(b,-1) / (c * pow(d, -1)) --> a*pow(b,-1) * pow(c*pow(d,-1),-1);
  // 1/(1/d) stays, it is undefined at d = 0
  EXPECT_PRINT((a / b) / (c / d), "a/(pow(d,-1)*b*c)");
  EXPECT_PRINT((a / b) / (c / nz), "a*nz/(b*c)");
  EXPECT_PRINT((a + b) / (c + d), "(a+b)/(c+d)");

  // 0/x → 0
  auto &zero = this->_zero;
  EXPECT_PRINT(zero / x, "0");
  EXPECT_PRINT(zero / _2, "0");
}

//
// PRINT_RATIONAL_ARITHMETIC — exact rational constant folding
//
TEST_F(ScalarFixture, PRINT_RationalArithmetic) {
  auto &_1 = this->_1, &_2 = this->_2, &_3 = this->_3;

  // basic fractions
  EXPECT_PRINT(_1 / _3, "1/3");
  EXPECT_PRINT(_2 / _3, "2/3");

  // fraction addition
  EXPECT_PRINT(_1 / _3 + _1 / _3, "2/3");
  EXPECT_PRINT(_1 / _2 + _1 / _3, "5/6");

  // fraction multiplication
  EXPECT_PRINT((_1 / _2) * (_1 / _3), "1/6");

  // integer / integer that reduces
  EXPECT_PRINT(_2 / _2, "1");
  EXPECT_PRINT(_3 / _3, "1");

  // rational in multiplication context: parenthesized
  EXPECT_PRINT(x * (_1 / _3), "(1/3)*x");
}

//
// PRINT_NEGATION_AND_PARENS — canonical parentheses and sign handling
//
TEST_F(ScalarFixture, PRINT_NegationAndParens) {
  auto &x = this->x, &y = this->y, &z = this->z;

  EXPECT_PRINT(-x, "-x");
  EXPECT_PRINT(x - x, "0");
  EXPECT_PRINT(-x - x, "-2*x");
  EXPECT_PRINT(x - x - y - z, "-(y+z)");
  EXPECT_PRINT(-x - x - y - z, "-(2*x+y+z)");
  EXPECT_PRINT(-x - y - z - y, "-(x+2*y+z)");
  EXPECT_PRINT(-x - y - z - z, "-(x+y+2*z)");
  EXPECT_PRINT(-(x + y), "-(x+y)");
  EXPECT_PRINT(-(-x), "x");
  EXPECT_PRINT(x + (-x), "0");
}

//
// PRINT_MIXED — assorted collection & power bump checks
//
TEST_F(ScalarFixture, PRINT_Mixed) {
  auto &x = this->x, &y = this->y, &z = this->z;
  auto &_2 = this->_2, &_3 = this->_3;

  EXPECT_PRINT(x * _2, "2*x");
  EXPECT_PRINT(x * _2 + x, "3*x");
  EXPECT_PRINT((x * _2 + x) + x + _2, "2+4*x");
  EXPECT_PRINT(_2 * (x + y + z), "2*(x+y+z)");
  EXPECT_PRINT(_2 * _3, "6");
  EXPECT_PRINT(_2 * _3 * x, "6*x");
  EXPECT_PRINT(x * _2 * _3, "6*x");
  EXPECT_PRINT(_2 * x * _3, "6*x");
  EXPECT_PRINT((x + y + z) + (x + y + z), "2*x+2*y+2*z");
}

//
// PRINT_FUNCTIONS — trig/exp/log prints
//
TEST_F(ScalarFixture, PRINT_Functions) {
  using namespace numsim::cas;

  auto &x = this->x;

  // Base literals / symbols
  EXPECT_PRINT(x, "x");
  EXPECT_PRINT(make_expression<scalar_zero>(), "0");
  EXPECT_PRINT(make_expression<scalar_one>(), "1");

  auto two = make_expression<scalar_constant>(2);
  EXPECT_PRINT(two, "2");

  // Unary ops
  EXPECT_PRINT(make_expression<scalar_negative>(x), "-x");
  EXPECT_PRINT(make_expression<scalar_abs>(x), "abs(x)");
  EXPECT_PRINT(make_expression<scalar_sign>(x), "sign(x)");

  // Binary ops
  auto add = make_expression<scalar_add>();
  add.template get<scalar_add>().push_back(x);
  add.template get<scalar_add>().push_back(two);
  EXPECT_PRINT(add, "2+x");

  auto mul = make_expression<scalar_mul>();
  mul.template get<scalar_mul>().push_back(x);
  mul.template get<scalar_mul>().push_back(two);
  EXPECT_PRINT(mul, "2*x");

  // Powers / exponentials / logs
  EXPECT_PRINT(pow(z, z) * pow(x, x) * pow(y, y), "pow(x,x)*pow(y,y)*pow(z,z)");
  EXPECT_PRINT(pow(x, two), "pow(x,2)");
  EXPECT_PRINT(sqrt(x), "sqrt(x)");
  EXPECT_PRINT(log(x), "log(x)");
  EXPECT_PRINT(exp(x), "exp(x)");

  // Trig
  EXPECT_PRINT(sin(x), "sin(x)");
  EXPECT_PRINT(cos(x), "cos(x)");
  EXPECT_PRINT(tan(x), "tan(x)");

  // Inverse trig
  EXPECT_PRINT(asin(x), "asin(x)");
  EXPECT_PRINT(acos(x), "acos(x)");
  EXPECT_PRINT(atan(x), "atan(x)");

  // Function wrapper
  EXPECT_PRINT(make_expression<scalar_named_expression>("func", x * x),
               "func = pow(x,2)");

  auto expr = x * sqrt(x) * log(x) * exp(x) * cos(x) * sin(x) * tan(x) *
              acos(x) * asin(x) * atan(x) * abs(x) * sign(x) * pow(x, x) *
              (two / x);

  // the factor 1/x stays: x may be zero; abs(x)*sign(x) is x
  EXPECT_PRINT(expr, "2*pow(x,2+x)*sin(x)*cos(x)*tan(x)*asin(x)*acos(x)*"
                     "atan(x)*sqrt(x)*log(x)*exp(x)/x");
}

//
// PRINT_CANONICAL_ORDERING — ordering for sums/products; constant first in sums
//
TEST_F(ScalarFixture, PRINT_CanonicalOrdering) {
  auto &x = this->x, &y = this->y, &z = this->z;
  EXPECT_PRINT(y * x, "x*y");
  EXPECT_PRINT(y + x + z + y + x, "2*x+2*y+z");
  EXPECT_PRINT(this->_2 + x, "2+x");
  EXPECT_PRINT(x + this->_2, "2+x");
}

//
// PRINT_DIVISION_NO_CANCEL — current behavior (no cross-cancellation yet)
//
TEST_F(ScalarFixture, PRINT_Division_NoCancel) {
  auto &x = this->x, &y = this->y, &a = this->a, &b = this->b;
  // x may be zero, so a product keeps its pole as one factor 1/x
  EXPECT_PRINT(x / x, "x/x");
  EXPECT_PRINT(y * x / x, "x*y/x");
  EXPECT_PRINT(pow(x, numsim::cas::get_scalar_one()) / x, "x/x");
  EXPECT_PRINT(pow(x, numsim::cas::get_scalar_zero()) / x, "pow(x,-1)");
  EXPECT_PRINT(pow(x, this->_1) / x, "x/x");
  EXPECT_PRINT(pow(x, this->_3) / x, "pow(x,3)/x");
  auto nz = numsim::cas::make_expression<numsim::cas::scalar>("nz");
  numsim::cas::assume(nz, numsim::cas::nonzero{});
  EXPECT_PRINT(nz / nz, "1");
  EXPECT_PRINT(y * nz / nz, "y");
  EXPECT_PRINT(pow(nz, this->_3) / nz, "pow(nz,2)");
  EXPECT_PRINT((nz * b) / nz, "b");
  EXPECT_PRINT((x / nz) * nz, "x");
  EXPECT_PRINT(x * pow(x, x), "pow(x,1+x)");
  EXPECT_PRINT(pow(x, x) / x, "pow(x,x)/x");
  EXPECT_PRINT(pow(x, x) * (2 / x), "2*pow(x,x)/x");
  EXPECT_PRINT(x * pow(x, x) * (2 / x), "2*pow(x,1+x)/x");
  EXPECT_PRINT(pow(nz, nz) / nz, "pow(nz,-1+nz)");
  EXPECT_PRINT(nz * pow(nz, nz) * (2 / nz), "2*pow(nz,nz)");
  EXPECT_PRINT(pow(x, _1) * (x * y * z), "pow(x,2)*y*z");
  EXPECT_PRINT(pow(x, _1 + x) / x, "pow(x,1+x)/x");
  EXPECT_PRINT(pow(nz, _1 + nz) / nz, "pow(nz,nz)");
  EXPECT_PRINT((a * b) / a, "a*b/a");
  EXPECT_PRINT((x / y) * y, "x*y/y");
}

//
// ADD_* — targeted add/combine cases
//
//
// POW_Simplification — pow-of-pow flattening, identity/zero exponent,
//                      negative base extraction, mul-pow extraction
//
TEST_F(ScalarFixture, POW_Simplification) {
  auto &x = this->x, &y = this->y, &z = this->z;
  auto &_1 = this->_1, &_2 = this->_2, &_3 = this->_3;
  auto &zero = this->_zero, &one = this->_one;

  // --- Identity / zero exponent ---
  EXPECT_PRINT(pow(x, zero), "1");
  EXPECT_PRINT(pow(x, one), "x");
  EXPECT_PRINT(pow(x, _1), "x");
  EXPECT_PRINT(pow(one, x), "1");
  EXPECT_PRINT(pow(one, _3), "1");

  // --- pow of pow: pow(pow(x,a),b) → pow(x,a*b) for integer a and b ---
  EXPECT_PRINT(pow(pow(x, _2), _3), "pow(x,6)");
  EXPECT_PRINT(pow(pow(x, _3), _2), "pow(x,6)");
  // a symbolic exponent may be fractional — (x^2)^(1/2) is |x|, not x — so an
  // unknown-sign base keeps the nesting
  EXPECT_PRINT(pow(pow(x, y), z), "pow(pow(x,y),z)");
  EXPECT_PRINT(pow(pow(x, y), _2), "pow(pow(x,y),2)");
  EXPECT_PRINT(pow(pow(x, _2), y), "pow(pow(x,2),y)");
  // positive base, or exponents assumed integer over a nonzero base, compose;
  // two exponents that may be negative do not compose over a base that may
  // be zero
  auto pb = numsim::cas::make_expression<numsim::cas::scalar>("pb");
  numsim::cas::assume(pb, numsim::cas::nonnegative{});
  EXPECT_PRINT(pow(pow(pb, y), z), "pow(pow(pb,y),z)");
  auto pq = numsim::cas::make_expression<numsim::cas::scalar>("pq");
  numsim::cas::assume(pq, numsim::cas::positive{});
  EXPECT_PRINT(pow(pow(pq, y), z), "pow(pq,y*z)");
  auto m = numsim::cas::make_expression<numsim::cas::scalar>("m");
  auto n = numsim::cas::make_expression<numsim::cas::scalar>("n");
  numsim::cas::assume(m, numsim::cas::integer{});
  numsim::cas::assume(n, numsim::cas::integer{});
  EXPECT_PRINT(pow(pow(x, m), n), "pow(pow(x,m),n)");
  auto nzb = numsim::cas::make_expression<numsim::cas::scalar>("nzb");
  numsim::cas::assume(nzb, numsim::cas::nonzero{});
  EXPECT_PRINT(pow(pow(nzb, m), n), "pow(nzb,m*n)");

  // --- pow of pow with negation ---
  EXPECT_PRINT(pow(pow(x, -_1), -_1), "pow(pow(x,-1),-1)");
  EXPECT_PRINT(pow(pow(x, -_2), -_2), "pow(pow(x,-2),-2)");
  EXPECT_PRINT(pow(pow(nzb, -_1), -_1), "nzb");
  EXPECT_PRINT(pow(pow(nzb, -_2), -_2), "pow(nzb,4)");
  EXPECT_PRINT(pow(pow(x, -_2), _2), "pow(x,-4)");

  // --- Negative base: sign pull-out only for integer exponents (#344).
  // pow(-x, 2) is +x^2; symbolic exponents stay structural.
  EXPECT_PRINT(pow(-x, _2), "pow(x,2)");
  EXPECT_PRINT(pow(-x, _3), "-pow(x,3)");
  EXPECT_PRINT(pow(-x, y), "pow(-x,y)");

  // --- No division folds: pow(x, -x) is x^(-x), not x/x (#344) ---
  EXPECT_PRINT(pow(x, -x), "pow(x,-x)");
  EXPECT_PRINT(pow(x * y, -y), "pow(x*y,-y)");

  // --- Mul-pow extraction: pow(x*pow(y,a), b) → pow(x,b)*pow(y,a*b) ---
  // Extraction composes a with b, so it needs the same condition.
  EXPECT_PRINT(pow(x * pow(y, _2), _3), "pow(x,3)*pow(y,6)");
  EXPECT_PRINT(pow(x * pow(y, z), _2), "pow(x,2)*pow(pow(y,z),2)");
  auto pe = numsim::cas::make_expression<numsim::cas::scalar>("pe");
  numsim::cas::assume(pe, numsim::cas::nonnegative{});
  EXPECT_PRINT(pow(x * pow(pe, z), _2), "pow(pe,2*z)*pow(x,2)");
}

TEST_F(ScalarFixture, ADD_CombineSameSymbol) {
  auto &x = this->x;
  EXPECT_PRINT(x + x, "2*x");
}

TEST_F(ScalarFixture, ADD_CombineMulAndSymbol_EitherSide) {
  auto &x = this->x;
  auto &_2 = this->_2;
  EXPECT_PRINT(_2 * x + x, "3*x");
  EXPECT_PRINT(x + _2 * x, "3*x");
}

TEST_F(ScalarFixture, ADD_CombineTwoMultiplies) {
  auto &x = this->x;
  auto &_2 = this->_2, &_3 = this->_3;
  EXPECT_PRINT(_2 * x + _3 * x, "5*x");
}

TEST_F(ScalarFixture, ADD_ZeroRules) {
  auto &x = this->x, &y = this->y;
  auto &zero = this->_zero;
  EXPECT_PRINT(x + zero, "x");
  EXPECT_PRINT(zero + (x + y), "x+y");
}

TEST_F(ScalarFixture, ADD_NegationAndInverse) {
  auto &x = this->x, &y = this->y;
  EXPECT_PRINT(x + (-x), "0");
  EXPECT_PRINT((-x) + (-x), "-2*x");
  EXPECT_PRINT((x + y) + (-x), "y");
}

TEST_F(ScalarFixture, ADD_ConstantFoldingIntoNAry_LeftAndRight) {
  auto &x = this->x, &y = this->y;
  auto &_1 = this->_1, &_2 = this->_2;
  EXPECT_PRINT((x + y) + _2, "2+x+y");
  EXPECT_PRINT(_2 + (x + y), "2+x+y");
  EXPECT_PRINT((x + _1) + _2, "3+x");
  EXPECT_PRINT(_2 + (x + _1), "3+x");
}

TEST_F(ScalarFixture, ADD_MergeAcrossNestedAdd) {
  auto &x = this->x, &y = this->y, &z = this->z;
  EXPECT_PRINT((x + y) + x, "2*x+y");
  EXPECT_PRINT((x + y + z) + (y + x), "2*x+2*y+z");
}

TEST_F(ScalarFixture, ADD_CanonicalOrderingAndCoeffFirst) {
  auto &x = this->x, &y = this->y, &z = this->z;
  auto &_2 = this->_2, &_3 = this->_3;
  EXPECT_PRINT(y + x + z + y + x, "2*x+2*y+z");
  EXPECT_PRINT(x + _2, "2+x");
  EXPECT_PRINT(_3 + x + y + _2, "5+x+y");
}

//
// ABS simplification with assumptions
//
TEST_F(ScalarFixture, AbsSimplification) {
  using namespace numsim::cas;

  // abs(positive) → x
  auto px = make_expression<scalar>("px");
  assume(px, positive{});
  EXPECT_PRINT(abs(px), "px");

  // abs(-positive) → positive
  auto py = make_expression<scalar>("py");
  assume(py, positive{});
  auto neg_py = -py;
  EXPECT_PRINT(abs(neg_py), "py");

  // abs(positive constant) → constant. scalar_constant now self-annotates
  // its sign assumptions from the value (SymPy step 4); no user assume()
  // needed. The previous assume() call would now throw because constants
  // aren't Symbols.
  auto c5 = make_expression<scalar_constant>(5);
  EXPECT_PRINT(abs(c5), "5");
}

//
// SIGN simplification with assumptions
//
TEST_F(ScalarFixture, SignSimplification) {
  using namespace numsim::cas;

  // sign(0) → 0
  EXPECT_PRINT(sign(_zero), "0");

  auto px = make_expression<scalar>("spx");
  assume(px, positive{});
  EXPECT_PRINT(sign(px), "1");

  auto ny = make_expression<scalar>("sny");
  assume(ny, negative{});
  EXPECT_PRINT(sign(ny), "-1");
}

//
// TRIG function simplification — sin/cos/tan of zero, inverse pairs
//
TEST_F(ScalarFixture, TrigFunctionSimplification) {
  using namespace numsim::cas;

  auto &x = this->x;
  auto &zero = this->_zero;

  // sin(0) → 0
  EXPECT_PRINT(sin(zero), "0");
  // cos(0) → 1
  EXPECT_PRINT(cos(zero), "1");
  // tan(0) → 0
  EXPECT_PRINT(tan(zero), "0");

  // sin(asin(x)) and cos(acos(x)) are x on [-1,1] only: kept for a symbol,
  // folded for a number in that interval
  EXPECT_PRINT(sin(asin(x)), "sin(asin(x))");
  EXPECT_PRINT(cos(acos(x)), "cos(acos(x))");
  EXPECT_PRINT(sin(asin(_1 / _2)), "1/2");
  EXPECT_PRINT(cos(acos(_1 / _2)), "1/2");
  // tan(atan(x)) → x
  EXPECT_PRINT(tan(atan(x)), "x");
}

//
// EXP/LOG simplification — zero arg, inverse pairs
//
TEST_F(ScalarFixture, ExpLogSimplification) {
  using namespace numsim::cas;

  auto &x = this->x;
  auto &zero = this->_zero;
  auto &one = this->_one;
  auto &_1 = this->_1;

  // exp(0) → 1
  EXPECT_PRINT(exp(zero), "1");
  // log(1) → 0 (scalar_one)
  EXPECT_PRINT(log(one), "0");
  // log(1) → 0 (scalar_constant(1))
  EXPECT_PRINT(log(_1), "0");

  // exp(log(x)) → x for a positive x; log(x) is undefined otherwise
  EXPECT_PRINT(exp(log(x)), "exp(log(x))");
  {
    auto pe = numsim::cas::make_expression<numsim::cas::scalar>("pe");
    numsim::cas::assume(pe, numsim::cas::positive{});
    EXPECT_PRINT(exp(log(pe)), "pe");
  }
  // log(exp(x)) → x
  EXPECT_PRINT(log(exp(x)), "x");
}

//
// INVERSE TRIG simplification — zero/identity arg
//
TEST_F(ScalarFixture, InverseTrigSimplification) {
  using namespace numsim::cas;

  auto &zero = this->_zero;
  auto &one = this->_one;
  auto &_1 = this->_1;

  // asin(0) → 0
  EXPECT_PRINT(asin(zero), "0");
  // atan(0) → 0
  EXPECT_PRINT(atan(zero), "0");
  // acos(1) → 0 (scalar_one)
  EXPECT_PRINT(acos(one), "0");
  // acos(1) → 0 (scalar_constant(1))
  EXPECT_PRINT(acos(_1), "0");
}

//
// SQRT simplification — zero and one
//
TEST_F(ScalarFixture, SqrtSimplification) {
  using namespace numsim::cas;

  auto &zero = this->_zero;
  auto &one = this->_one;
  auto &_1 = this->_1;

  // sqrt(0) → 0
  EXPECT_PRINT(sqrt(zero), "0");
  // sqrt(1) → 1 (scalar_one)
  EXPECT_PRINT(sqrt(one), "1");
  // sqrt(1) → 1 (scalar_constant(1))
  EXPECT_PRINT(sqrt(_1), "1");
}

//
// EXP product simplification — exp(x)*exp(y) → exp(x+y)
//
TEST_F(ScalarFixture, MUL_ExpCombine) {
  EXPECT_PRINT(exp(x) * exp(y), "exp(x+y)");
  EXPECT_PRINT(exp(x) * exp(x), "exp(2*x)");
  EXPECT_PRINT(exp(x + y) * exp(z), "exp(x+y+z)");
  // n_ary: 2*exp(x)*exp(y)
  EXPECT_PRINT(_2 * exp(x) * exp(y), "2*exp(x+y)");
  // exp in mul RHS: exp(x)*(z*exp(y))
  EXPECT_PRINT(exp(x) * (z * exp(y)), "z*exp(x+y)");
}

//
// Pythagorean identity — sin^2 + cos^2 → 1
//
TEST_F(ScalarFixture, ADD_TrigPythagorean) {
  EXPECT_PRINT(pow(sin(x), _2) + pow(cos(x), _2), "1");
  EXPECT_PRINT(pow(cos(x), _2) + pow(sin(x), _2), "1"); // order invariance
  // n_ary: sin^2 + y + cos^2
  EXPECT_PRINT(pow(sin(x), _2) + y + pow(cos(x), _2), "1+y");
}

//
// ODD/EVEN function simplification — sin(-x) → -sin(x), cos(-x) → cos(x)
//
TEST_F(ScalarFixture, Scalar_OddEvenFunctions) {
  EXPECT_PRINT(sin(-x), "-sin(x)");
  EXPECT_PRINT(cos(-x), "cos(x)");
  EXPECT_PRINT(sin(-sin(x)), "-sin(sin(x))");
  EXPECT_PRINT(cos(-cos(x)), "cos(cos(x))");
}

//
// Odd parity of tan / asin / atan
//
TEST_F(ScalarFixture, TrigParitySimplification) {
  using namespace numsim::cas;
  EXPECT_PRINT(tan(-x), "-tan(x)");
  EXPECT_PRINT(asin(-x), "-asin(x)");
  EXPECT_PRINT(atan(-x), "-atan(x)");
}

//
// Mixed inverse-trig stays symbolic at construction
//
TEST_F(ScalarFixture, MixedInverseTrigStaysSymbolicAtConstruction) {
  using namespace numsim::cas;
  EXPECT_PRINT(cos(asin(x)), "cos(asin(x))");
  EXPECT_PRINT(sin(acos(x)), "sin(acos(x))");
  EXPECT_PRINT(tan(asin(x)), "tan(asin(x))");
  EXPECT_PRINT(sin(atan(x)), "sin(atan(x))");
  EXPECT_PRINT(cos(atan(x)), "cos(atan(x))");
}

//
// Mixed inverse-trig folds under the opt-in pass
//
TEST_F(ScalarFixture, MixedInverseTrigFoldsUnderOptInPass) {
  using namespace numsim::cas;
  scalar_function_simplifier pass;
  EXPECT_SAME_PRINT(pass.apply(cos(asin(x))),
                    sqrt(get_scalar_one() - pow(x, 2)));
  EXPECT_SAME_PRINT(pass.apply(sin(acos(x))),
                    sqrt(get_scalar_one() - pow(x, 2)));
  EXPECT_SAME_PRINT(pass.apply(tan(asin(x))),
                    x / sqrt(get_scalar_one() - pow(x, 2)));
  EXPECT_SAME_PRINT(pass.apply(sin(atan(x))),
                    x / sqrt(get_scalar_one() + pow(x, 2)));
  EXPECT_SAME_PRINT(pass.apply(cos(atan(x))),
                    get_scalar_one() / sqrt(get_scalar_one() + pow(x, 2)));
  // reaches nested occurrences; leaves non-matching functions alone
  EXPECT_SAME_PRINT(pass.apply(y + cos(asin(x))),
                    y + sqrt(get_scalar_one() - pow(x, 2)));
  EXPECT_PRINT(pass.apply(sin(x)), "sin(x)");
}

//
// Every function rule fires on its pattern and declines otherwise
//
TEST_F(ScalarFixture, FunctionRulesUnitCoverage) {
  using namespace numsim::cas;
  namespace r = numsim::cas::scalar_rules;
  auto px = make_expression<scalar>("rpx");
  assume(px, positive{});
  auto nx = make_expression<scalar>("rnx");
  assume(nx, negative{});
  auto asinx = asin(x), acosx = acos(x), atanx = atan(x);

  // sin / cos / tan
  EXPECT_TRUE(r::try_sin_zero(_zero));
  EXPECT_FALSE(r::try_sin_zero(x));
  EXPECT_FALSE(r::try_sin_inverse(asinx));
  EXPECT_TRUE(r::try_sin_inverse(asin(_1 / _2)));
  EXPECT_FALSE(r::try_sin_inverse(x));
  EXPECT_TRUE(r::try_sin_odd(-x));
  EXPECT_FALSE(r::try_sin_odd(x));
  EXPECT_TRUE(r::try_cos_zero(_zero));
  EXPECT_FALSE(r::try_cos_zero(x));
  EXPECT_FALSE(r::try_cos_inverse(acosx));
  EXPECT_TRUE(r::try_cos_inverse(acos(_1 / _2)));
  EXPECT_FALSE(r::try_cos_inverse(x));
  EXPECT_TRUE(r::try_cos_even(-x));
  EXPECT_FALSE(r::try_cos_even(x));
  EXPECT_TRUE(r::try_tan_zero(_zero));
  EXPECT_FALSE(r::try_tan_zero(x));
  EXPECT_TRUE(r::try_tan_inverse(atanx));
  EXPECT_FALSE(r::try_tan_inverse(x));
  EXPECT_TRUE(r::try_tan_odd(-x));
  EXPECT_FALSE(r::try_tan_odd(x));

  // inverse trig
  EXPECT_TRUE(r::try_asin_zero(_zero));
  EXPECT_FALSE(r::try_asin_zero(x));
  EXPECT_TRUE(r::try_asin_odd(-x));
  EXPECT_FALSE(r::try_asin_odd(x));
  EXPECT_TRUE(r::try_acos_one(_one));
  EXPECT_FALSE(r::try_acos_one(x));
  EXPECT_TRUE(r::try_atan_zero(_zero));
  EXPECT_FALSE(r::try_atan_zero(x));
  EXPECT_TRUE(r::try_atan_odd(-x));
  EXPECT_FALSE(r::try_atan_odd(x));

  // exp / log
  EXPECT_TRUE(r::try_exp_zero(_zero));
  EXPECT_FALSE(r::try_exp_zero(x));
  EXPECT_FALSE(r::try_exp_of_log(log(x)));
  EXPECT_TRUE(r::try_exp_of_log(log(px)));
  EXPECT_FALSE(r::try_exp_of_log(x));
  EXPECT_TRUE(r::try_log_one(_one));
  EXPECT_FALSE(r::try_log_one(x));
  EXPECT_TRUE(r::try_log_of_exp(exp(x)));
  EXPECT_FALSE(r::try_log_of_exp(x));
  EXPECT_TRUE(r::try_log_of_sqrt(sqrt(x)));
  EXPECT_FALSE(r::try_log_of_sqrt(x));
  EXPECT_TRUE(r::try_log_of_pow(pow(px, _2)));
  EXPECT_FALSE(r::try_log_of_pow(pow(x, _2)));

  // sqrt
  EXPECT_TRUE(r::try_sqrt_zero(_zero));
  EXPECT_FALSE(r::try_sqrt_zero(x));
  EXPECT_TRUE(r::try_sqrt_one(_one));
  EXPECT_FALSE(r::try_sqrt_one(x));
  EXPECT_TRUE(r::try_sqrt_of_square(pow(px, _2)));
  EXPECT_FALSE(r::try_sqrt_of_square(pow(x, _2)));
  EXPECT_TRUE(r::try_sqrt_of_exp(exp(x)));
  EXPECT_FALSE(r::try_sqrt_of_exp(x));

  // abs / sign
  EXPECT_TRUE(r::try_abs_nonneg(px));
  EXPECT_FALSE(r::try_abs_nonneg(x));
  EXPECT_TRUE(r::try_abs_nonpos(nx));
  EXPECT_FALSE(r::try_abs_nonpos(x));
  EXPECT_TRUE(r::try_sign_zero(_zero));
  EXPECT_FALSE(r::try_sign_zero(x));
  EXPECT_TRUE(r::try_sign_positive(px));
  EXPECT_FALSE(r::try_sign_positive(x));
  EXPECT_TRUE(r::try_sign_negative(nx));
  EXPECT_FALSE(r::try_sign_negative(x));

  // opt-in mixed inverse-trig
  EXPECT_TRUE(r::try_cos_of_asin(asinx));
  EXPECT_FALSE(r::try_cos_of_asin(x));
  EXPECT_TRUE(r::try_sin_of_acos(acosx));
  EXPECT_FALSE(r::try_sin_of_acos(x));
  EXPECT_TRUE(r::try_tan_of_asin(asinx));
  EXPECT_FALSE(r::try_tan_of_asin(x));
  EXPECT_TRUE(r::try_sin_of_atan(atanx));
  EXPECT_FALSE(r::try_sin_of_atan(x));
  EXPECT_TRUE(r::try_cos_of_atan(atanx));
  EXPECT_FALSE(r::try_cos_of_atan(x));
}

//
// Construction rules fire through the factories
//
TEST_F(ScalarFixture, FunctionRuleConstructionLockIn) {
  using namespace numsim::cas;
  EXPECT_PRINT(sin(_zero), "0");
  EXPECT_PRINT(tan(-x), "-tan(x)");
  EXPECT_PRINT(tan(atan(x)), "x");
  EXPECT_PRINT(sin(asin(x)), "sin(asin(x))");
}

//
// EXP pow simplification — exp(a)^n → exp(n*a)
//
TEST_F(ScalarFixture, Scalar_ExpPowSimplification) {
  EXPECT_PRINT(pow(exp(x), _2), "exp(2*x)");
  EXPECT_PRINT(pow(exp(x), _3), "exp(3*x)");
  EXPECT_PRINT(pow(exp(x + y), _2), "exp(2*(x+y))");
}

//
// SQRT-EXP composition — sqrt(exp(x)) → exp(x/2)
//
TEST_F(ScalarFixture, Scalar_SqrtExpSimplification) {
  // sqrt(exp(x)) → exp(x/2)
  EXPECT_PRINT(sqrt(exp(x)), "exp((1/2)*x)");
  // sqrt(exp(x+y)) → exp((x+y)/2)
  EXPECT_PRINT(sqrt(exp(x + y)), "exp((1/2)*(x+y))");
  // Chained: log(sqrt(exp(x))) → x/2
  EXPECT_PRINT(log(sqrt(exp(x))), "(1/2)*x");
}

//
// LOG-SQRT composition — log(sqrt(x)) → log(x)/2
//
TEST_F(ScalarFixture, Scalar_LogSqrtSimplification) {
  // log(sqrt(x)) → log(x)/2
  EXPECT_PRINT(log(sqrt(x)), "(1/2)*log(x)");
  // log(sqrt(exp(x))) → x/2 (chains with exp(log(x))=x)
  EXPECT_PRINT(log(sqrt(exp(x))), "(1/2)*x");
}

//
// LOG-POW composition — log(pow(x, n)) → n*log(x) when x > 0
//
TEST_F(ScalarFixture, Scalar_LogPowSimplification) {
  using namespace numsim::cas;
  // Need positive assumption for log(pow(x,n)) → n*log(x)
  auto px = make_expression<scalar>("px");
  assume(px, positive{});
  EXPECT_PRINT(log(pow(px, _2)), "2*log(px)");
  EXPECT_PRINT(log(pow(px, _3)), "3*log(px)");
  // Without positive assumption, should NOT simplify
  EXPECT_PRINT(log(pow(x, _2)), "log(pow(x,2))");
}

//
// POW-SQRT composition — pow(sqrt(x), n) → pow(x, n/2)
//
TEST_F(ScalarFixture, Scalar_PowSqrtSimplification) {
  using namespace numsim::cas;
  // An even exponent keeps the nesting for an unknown-sign radicand:
  // pow(sqrt(x), 2) would otherwise give x where sqrt(x) is NaN.
  EXPECT_PRINT(pow(sqrt(x), _2), "pow(sqrt(x),2)");
  // An odd one folds: pow(x, 3/2) is non-real for x < 0 just as sqrt(x) is.
  EXPECT_PRINT(pow(sqrt(x), _3), "pow(x,3/2)");

  // pow(sqrt(p), n) → pow(p, n/2) once p >= 0 is known
  auto p = make_expression<scalar>("p");
  assume(p, nonnegative{});
  EXPECT_PRINT(pow(sqrt(p), _2), "p");
  EXPECT_PRINT(pow(sqrt(p), _3), "pow(p,3/2)");
}

// Operator early-exit coverage: zero/one identity & annihilator for +, -, *, /
//
TEST_F(ScalarFixture, OperatorEarlyExit_SubZero) {
  using namespace numsim::cas;

  // 0 - x → -x
  EXPECT_PRINT(_zero - x, "-x");
  // x - 0 → x
  EXPECT_PRINT(x - _zero, "x");
  // 0 - 0 → 0
  EXPECT_PRINT(_zero - _zero, "0");
}

//
// PRINT_PowConstantFolding — pow(constant, constant) → constant
//
TEST_F(ScalarFixture, PRINT_PowConstantFolding) {
  EXPECT_PRINT(pow(_2, _3), "8");       // 2^3 = 8
  EXPECT_PRINT(pow(_3, _2), "9");       // 3^2 = 9
  EXPECT_PRINT(pow(_2, -_1), "1/2");    // 2^(-1) = 1/2
  EXPECT_PRINT(pow(_2, -_2), "1/4");    // 2^(-2) = 1/4
  EXPECT_PRINT(pow(_3, -_1), "1/3");    // 3^(-1) = 1/3
  EXPECT_PRINT(_2 * pow(_2, -_1), "1"); // 2 * 1/2 = 1 (the key case)
  EXPECT_PRINT(pow(_1, _3), "1");       // 1^3 = 1
  EXPECT_PRINT(pow(-_1, _2), "1");      // (-1)^2 = 1
  EXPECT_PRINT(pow(-_1, _3), "-1");     // (-1)^3 = -1
}

TEST_F(ScalarFixture, OperatorEarlyExit_NegZero) {
  using namespace numsim::cas;

  // -0 → 0
  EXPECT_PRINT(-_zero, "0");
  // -(-x) → x (already tested but included for completeness)
  EXPECT_PRINT(-(-x), "x");
}

// ---------------------------------------------------------------------------
// #137 — scalar min / max
// ---------------------------------------------------------------------------

TEST_F(ScalarFixture, MaxBasicPrint) {
  using numsim::cas::max;
  EXPECT_PRINT(max(x, y), "max(x,y)");
}

TEST_F(ScalarFixture, MinBasicPrint) {
  using numsim::cas::min;
  EXPECT_PRINT(min(x, y), "min(x,y)");
}

TEST_F(ScalarFixture, MaxIdempotentOnEqualOperands) {
  using numsim::cas::max;
  // max(x, x) → x. Equality is hash-based so equivalent compound
  // expressions fold too — not just literal AST-equal operands.
  EXPECT_PRINT(max(x, x), "x");
  EXPECT_PRINT(max(x + y, x + y), "x+y");
}

TEST_F(ScalarFixture, MinIdempotentOnEqualOperands) {
  using numsim::cas::min;
  EXPECT_PRINT(min(x, x), "x");
  EXPECT_PRINT(min(x + y, x + y), "x+y");
}

TEST_F(ScalarFixture, MaxConstantFolding) {
  using numsim::cas::max;
  EXPECT_PRINT(max(_3, _2), "3");
  EXPECT_PRINT(max(_2, _3), "3");
  EXPECT_PRINT(max(-_2, _2), "2");
  EXPECT_PRINT(max(-_3, -_2), "-2");
}

TEST_F(ScalarFixture, MinConstantFolding) {
  using numsim::cas::min;
  EXPECT_PRINT(min(_3, _2), "2");
  EXPECT_PRINT(min(_2, _3), "2");
  EXPECT_PRINT(min(-_2, _2), "-2");
  EXPECT_PRINT(min(-_3, -_2), "-3");
}

TEST_F(ScalarFixture, MaxMinEvaluator) {
  using numsim::cas::max;
  using numsim::cas::min;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, 1.5);
  ev.set(y, -2.0);
  EXPECT_DOUBLE_EQ(ev.apply(max(x, y)), 1.5);
  EXPECT_DOUBLE_EQ(ev.apply(min(x, y)), -2.0);
  EXPECT_DOUBLE_EQ(ev.apply(max(x, _2)), 2.0); // 1.5 < 2 → max is 2
  EXPECT_DOUBLE_EQ(ev.apply(min(x, _2)), 1.5); // 1.5 < 2 → min is 1.5
}

TEST_F(ScalarFixture, MaxMacauleyPlusEvaluator) {
  // Macauley positive part <x>+ = max(x, 0). Motivating use case for
  // the constitutive-modelling cluster (#139).
  using numsim::cas::max;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, -1.0);
  EXPECT_DOUBLE_EQ(ev.apply(max(x, _zero)), 0.0); // negative → 0
  ev.set(x, 2.5);
  EXPECT_DOUBLE_EQ(ev.apply(max(x, _zero)), 2.5); // positive → x
}

TEST_F(ScalarFixture, MaxMinCommutativeCanonicalForm) {
  // max(x, y) == max(y, x) (and same for min). Without operand
  // canonicalisation at construction these compared unequal under the
  // structural hash. Lock in the canonical-form contract so a later
  // refactor can't silently break it.
  using numsim::cas::max;
  using numsim::cas::min;
  EXPECT_EQ(max(x, y), max(y, x));
  EXPECT_EQ(min(x, y), min(y, x));
  // Compound operands too: the canonicalisation operates on
  // hash_value, which is structure-aware.
  EXPECT_EQ(max(x + y, x - y), max(x - y, x + y));
}

// ---------------------------------------------------------------------------
// #135 — scalar if_then_else
// ---------------------------------------------------------------------------

TEST_F(ScalarFixture, IfThenElseConstFoldsZeroCondToElse) {
  using numsim::cas::if_then_else;
  EXPECT_EQ(if_then_else(_zero, x, y), y);
}

TEST_F(ScalarFixture, IfThenElseConstFoldsOneCondToThen) {
  using numsim::cas::if_then_else;
  EXPECT_EQ(if_then_else(_one, x, y), x);
}

TEST_F(ScalarFixture, IfThenElseConstFoldsNumericNonZeroCondToThen) {
  using numsim::cas::if_then_else;
  // Constant {3} != 0 ⇒ take the `then` arm.
  EXPECT_EQ(if_then_else(_3, x, y), x);
  // Negative constants also count as truthy.
  EXPECT_EQ(if_then_else(-_2, x, y), x);
}

TEST_F(ScalarFixture, IfThenElseEqualBranchesCollapse) {
  using numsim::cas::if_then_else;
  // if_then_else(cond, a, a) → a regardless of cond.
  EXPECT_EQ(if_then_else(x + y, _3, _3), _3);
  EXPECT_EQ(if_then_else(x + y, x + y, x + y), x + y);
}

TEST_F(ScalarFixture, IfThenElseEvaluatorLazyOnUnselectedBranch) {
  // Lock in lazy evaluation: only the selected branch is evaluated.
  // This is the load-bearing property for damage / contact models —
  // the unselected branch may contain expressions that would error at
  // evaluation (e.g. log of a non-positive argument) but never trip
  // when the condition selects the other arm.
  using numsim::cas::if_then_else;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, -1.0); // x < 0 → log(x) would NaN
  // Compose: if x >= 0 use log(x), else use 0. Should give 0 at x=-1
  // without evaluating log(-1).
  auto expr = if_then_else(ge(x, _zero), numsim::cas::log(x), _zero);
  EXPECT_DOUBLE_EQ(ev.apply(expr), 0.0);
  // Sanity: positive x evaluates log normally.
  ev.set(x, std::exp(1.0));
  EXPECT_NEAR(ev.apply(expr), 1.0, 1e-12);
}

TEST_F(ScalarFixture, IfThenElseDiffRecursesIntoBothBranches) {
  // d/dx if_then_else(cond, a(x), b(x)) = if_then_else(cond, da/dx, db/dx)
  // when cond doesn't depend on x. Verified by structural check on the
  // result + evaluator round-trip.
  using numsim::cas::diff;
  using numsim::cas::if_then_else;
  using numsim::cas::scalar_evaluator;
  using numsim::cas::scalar_if_then_else;
  // cond: y > 0 (independent of x); then: x²; else: x³
  auto expr = if_then_else(gt(y, _zero), x * x, x * x * x);
  auto d = diff(expr, x);
  EXPECT_TRUE(numsim::cas::is_same<scalar_if_then_else>(d));
  scalar_evaluator<double> ev;
  ev.set(x, 2.0);
  ev.set(y, 1.0); // y > 0 → take then branch → d(x²)/dx = 2x = 4
  EXPECT_DOUBLE_EQ(ev.apply(d), 4.0);
  ev.set(y, -1.0); // y < 0 → take else branch → d(x³)/dx = 3x² = 12
  EXPECT_DOUBLE_EQ(ev.apply(d), 12.0);
}

TEST_F(ScalarFixture, IfThenElsePrintHasFunctionForm) {
  using numsim::cas::if_then_else;
  using numsim::cas::lt;
  EXPECT_PRINT(if_then_else(lt(x, y), x, y), "if_then_else((x < y),x,y)");
}

TEST_F(ScalarFixture, IfThenElseDiffIgnoresCondDependenceOnX) {
  // Documenting the design choice spelled out in the diff visitor
  // comment: when `cond` depends on `x`, the Dirac contribution at
  // the discontinuity is dropped. Concretely:
  //
  //   if_then_else(gt(x, 0), x, -x)   =  abs(x)
  //   d/dx of that, applied per the rule:
  //     if_then_else(gt(x, 0),  1, -1) = sign(x), Dirac at 0 dropped.
  //
  // At x = 2: cond true → 1.   At x = -2: cond false → -1.
  // (The "true" derivative includes a 2δ(x) term we intentionally
  // ignore — see the diff visitor's lazy-vs-eager rationale.)
  using numsim::cas::diff;
  using numsim::cas::gt;
  using numsim::cas::if_then_else;
  using numsim::cas::scalar_evaluator;
  auto abs_via_ite = if_then_else(gt(x, _zero), x, -x);
  auto d = diff(abs_via_ite, x);
  scalar_evaluator<double> ev;
  ev.set(x, 2.0);
  EXPECT_DOUBLE_EQ(ev.apply(d), 1.0);
  ev.set(x, -2.0);
  EXPECT_DOUBLE_EQ(ev.apply(d), -1.0);
}

TEST_F(ScalarFixture, MaxDiffReturnsIfThenElsePiecewise) {
  // d/dx max(a, b) = if_then_else(a > b, da/dx, db/dx). Pre-#135 this
  // threw not_implemented_error (see commit history); now that #135
  // has landed the piecewise result is symbolic and evaluates
  // correctly on each side of the boundary.
  using numsim::cas::diff;
  using numsim::cas::max;
  using numsim::cas::scalar_evaluator;
  using numsim::cas::scalar_if_then_else;
  auto d = diff(max(x, y), x);
  EXPECT_TRUE(numsim::cas::is_same<scalar_if_then_else>(d));
  scalar_evaluator<double> ev;
  ev.set(x, 1.0);
  ev.set(y, 2.0);
  EXPECT_DOUBLE_EQ(ev.apply(d), 0.0); // x < y → da/dx = 0
  ev.set(x, 3.0);
  ev.set(y, 2.0);
  EXPECT_DOUBLE_EQ(ev.apply(d), 1.0); // x > y → da/dx = 1
}

// ---------------------------------------------------------------------------
// #138 — Macauley bracket / ramp / Heaviside (composed from #137 + #136)
// ---------------------------------------------------------------------------

TEST_F(ScalarFixture, MacauleyPlusEvaluatorPositive) {
  using numsim::cas::macauley_plus;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, 3.0);
  EXPECT_DOUBLE_EQ(ev.apply(macauley_plus(x)), 3.0);
}

TEST_F(ScalarFixture, MacauleyPlusEvaluatorNegative) {
  using numsim::cas::macauley_plus;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, -2.0);
  EXPECT_DOUBLE_EQ(ev.apply(macauley_plus(x)), 0.0);
}

TEST_F(ScalarFixture, MacauleyPlusEvaluatorAtZero) {
  using numsim::cas::macauley_plus;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, 0.0);
  EXPECT_DOUBLE_EQ(ev.apply(macauley_plus(x)), 0.0);
}

TEST_F(ScalarFixture, MacauleyMinusEvaluatorPositive) {
  // <3>- = 0  (positive operand has no negative part)
  using numsim::cas::macauley_minus;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, 3.0);
  EXPECT_DOUBLE_EQ(ev.apply(macauley_minus(x)), 0.0);
}

TEST_F(ScalarFixture, MacauleyMinusEvaluatorNegative) {
  // <-2>- = 2  (magnitude of the negative part)
  using numsim::cas::macauley_minus;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, -2.0);
  EXPECT_DOUBLE_EQ(ev.apply(macauley_minus(x)), 2.0);
}

TEST_F(ScalarFixture, MacauleyPlusIdempotent) {
  // <<x>+>+ = <x>+. The positive part is non-negative by construction;
  // applying the bracket again is a no-op. Listed in #138's
  // construction-time simplifications acceptance criteria.
  using numsim::cas::macauley_plus;
  EXPECT_EQ(macauley_plus(macauley_plus(x)), macauley_plus(x));
}

TEST_F(ScalarFixture, MacauleyPlusOfNegatedFoldsToMacauleyMinus) {
  // <-x>+ = -min(x, 0) = <x>-. The fold is detected via
  // scalar_negative pattern matching in macauley_plus().
  using numsim::cas::macauley_minus;
  using numsim::cas::macauley_plus;
  EXPECT_EQ(macauley_plus(-x), macauley_minus(x));
  EXPECT_EQ(macauley_minus(-x), macauley_plus(x));
}

TEST_F(ScalarFixture, HeavisideEvaluatesAsRightContinuousStep) {
  // Standard right-continuous Heaviside: H(0) = 1, H(eps>0) = 1,
  // H(eps<0) = 0. Implemented via ge(e, 0) so it inherits the
  // comparison node's exact-equality behaviour.
  using numsim::cas::heaviside;
  using numsim::cas::scalar_evaluator;
  scalar_evaluator<double> ev;
  ev.set(x, -0.1);
  EXPECT_DOUBLE_EQ(ev.apply(heaviside(x)), 0.0);
  ev.set(x, 0.0);
  EXPECT_DOUBLE_EQ(ev.apply(heaviside(x)), 1.0);
  ev.set(x, 1.5);
  EXPECT_DOUBLE_EQ(ev.apply(heaviside(x)), 1.0);
}

TEST_F(ScalarFixture, SmoothedMacauleyConvergesToMacauleyPlusAsEpsShrinks) {
  // (x + sqrt(x² + ε²)) / 2 → max(x, 0) as ε → 0.
  // At x = -1 the limit is 0; smoothed values are ε²/(4·|x|) to
  // leading order. Lock in the limit-direction by checking a
  // monotone sequence.
  using numsim::cas::macauley_plus;
  using numsim::cas::scalar_evaluator;
  using numsim::cas::smoothed_macauley;
  scalar_evaluator<double> ev;
  ev.set(x, -1.0);
  double prev = std::numeric_limits<double>::infinity();
  for (double eps : {1.0, 0.1, 0.01, 0.001}) {
    auto eps_const = numsim::cas::make_scalar_constant(eps);
    double smooth = ev.apply(smoothed_macauley(x, eps_const));
    EXPECT_GT(smooth, 0.0);  // smoothed always > non-smooth at x<0
    EXPECT_LT(smooth, prev); // monotone decrease as ε ↓
    prev = smooth;
  }
  // Far below ε the smoothed value is essentially 0.
  EXPECT_NEAR(prev, 0.0, 1e-5);
}

TEST_F(ScalarFixture, SmoothedMacauleyAtPositive) {
  // At x = 1, ε small: smoothed ≈ 1 + ε²/4.
  using numsim::cas::scalar_evaluator;
  using numsim::cas::smoothed_macauley;
  scalar_evaluator<double> ev;
  ev.set(x, 1.0);
  double smooth =
      ev.apply(smoothed_macauley(x, numsim::cas::make_scalar_constant(0.01)));
  EXPECT_NEAR(smooth, 1.0, 1e-3);
}

TEST_F(ScalarFixture, SmoothedMacauleyAtEpsZeroDegeneratesToMacauleyPlus) {
  // When eps is literally scalar_zero, the formula reduces to
  // (e + sqrt(e²)) / 2 = (e + |e|) / 2 = max(e, 0). But sqrt(e²)
  // doesn't auto-fold to abs(e), so without an explicit short-circuit
  // the user gets a more complex symbolic form than expected. The
  // factory detects eps==scalar_zero and delegates to macauley_plus,
  // so the structural result is exactly the non-smooth bracket.
  using numsim::cas::macauley_plus;
  using numsim::cas::smoothed_macauley;
  EXPECT_EQ(smoothed_macauley(x, _zero), macauley_plus(x));
}

// #262 Layer A: is_constant_one / is_constant_zero recognise the numeric
// constant in either form (singleton or scalar_constant) and nothing else.
TEST(ScalarConstantRecognition, OneAndZeroInBothForms) {
  using namespace numsim::cas;
  auto x = std::get<0>(make_scalar_variable("x"));
  // Raw (non-canonicalised) constants exercise the scalar_constant branch —
  // make_scalar_constant(1) would collapse to the scalar_one singleton.
  auto raw_one = make_expression<scalar_constant>(scalar_number{1});
  auto raw_zero = make_expression<scalar_constant>(scalar_number{0});
  auto raw_two = make_expression<scalar_constant>(scalar_number{2});

  EXPECT_TRUE(is_constant_one(get_scalar_one())); // singleton
  EXPECT_TRUE(is_constant_one(raw_one));          // scalar_constant{1}
  EXPECT_FALSE(is_constant_one(raw_two));
  EXPECT_FALSE(is_constant_one(get_scalar_zero()));
  EXPECT_FALSE(is_constant_one(x));

  EXPECT_TRUE(is_constant_zero(get_scalar_zero())); // singleton
  EXPECT_TRUE(is_constant_zero(raw_zero));          // scalar_constant{0}
  EXPECT_FALSE(is_constant_zero(raw_one));
  EXPECT_FALSE(is_constant_zero(x));
}

#endif // SCALAREXPRESSIONTEST_H
