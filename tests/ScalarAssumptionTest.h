#ifndef SCALARASSUMPTIONTEST_H
#define SCALARASSUMPTIONTEST_H

#include "SealTestHelpers.h"
#include "cas_test_helpers.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/scalar_assume.h"
#include "numsim_tenscas/scalar/visitors/scalar_assumption_propagator.h"
#include "gtest/gtest.h"

#include <cmath>
#include <complex>

// ─── Fixture ─────────────────────────────────────────────────────────

struct AssumptionFixture : ::testing::Test {
  using scalar_expr =
      numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;

  scalar_expr x, y, z;

  AssumptionFixture() {
    std::tie(x, y, z) = numsim::tenscas::make_scalar_variable("x", "y", "z");
  }
};

using std::abs;
using std::exp;
using std::pow;
using std::sqrt;

// ═══════════════════════════════════════════════════════════════════════
//  Step 1: API tests
// ═══════════════════════════════════════════════════════════════════════

TEST_F(AssumptionFixture, AssumePositiveSetsImplied) {
  x.assumption(numsim::tenscas::positive{});
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(x));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(x));
  EXPECT_TRUE(numsim::tenscas::is_real(x));
  EXPECT_FALSE(numsim::tenscas::is_negative(x));
}

TEST_F(AssumptionFixture, AssumeNegativeSetsImplied) {
  x.assumption(numsim::tenscas::negative{});
  EXPECT_TRUE(numsim::tenscas::is_negative(x));
  EXPECT_TRUE(numsim::tenscas::is_nonpositive(x));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(x));
  EXPECT_TRUE(numsim::tenscas::is_real(x));
  EXPECT_FALSE(numsim::tenscas::is_positive(x));
}

TEST_F(AssumptionFixture, RemoveAssumptionCannotWithdrawSymbolFacts) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  EXPECT_THROW(remove_assumption(x, positive{}), invalid_assumption_error);
  EXPECT_TRUE(is_positive(x));
  EXPECT_TRUE(is_nonnegative(x));
  EXPECT_TRUE(is_nonzero(x));
}

TEST_F(AssumptionFixture, QueryHelpers) {
  x.assumption(numsim::tenscas::even{});
  EXPECT_TRUE(numsim::tenscas::is_even(x));
  EXPECT_TRUE(numsim::tenscas::is_integer(x));
  EXPECT_TRUE(numsim::tenscas::is_real(x));
}

// ═══════════════════════════════════════════════════════════════════════
//  Step 2: Propagation tests
// ═══════════════════════════════════════════════════════════════════════

TEST_F(AssumptionFixture, PropagateExp) {
  auto e = exp(x);
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::positive{}));
  EXPECT_TRUE(a.contains(numsim::tenscas::nonzero{}));
  EXPECT_TRUE(a.contains(numsim::tenscas::real_tag{}));
}

TEST_F(AssumptionFixture, PropagateAbs) {
  auto e = abs(x);
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::nonnegative{}));
  EXPECT_TRUE(a.contains(numsim::tenscas::real_tag{}));
}

TEST_F(AssumptionFixture, PropagateAbsNonzero) {
  x.assumption(numsim::tenscas::nonzero{});
  auto e = abs(x);
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::positive{}));
}

TEST_F(AssumptionFixture, PropagateAddBothPositive) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::positive{});
  auto e = x + y;
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::positive{}));
}

TEST_F(AssumptionFixture, PropagateMulPosPos) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::positive{});
  auto e = x * y;
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::positive{}));
}

TEST_F(AssumptionFixture, PropagateMulPosNeg) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::negative{});
  auto e = x * y;
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::negative{}));
}

TEST_F(AssumptionFixture, PropagateNegPositive) {
  x.assumption(numsim::tenscas::positive{});
  auto e = -x;
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::negative{}));
}

TEST_F(AssumptionFixture, PropagateConstant) {
  auto c5 =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(5);
  auto a = numsim::tenscas::propagate_assumptions(c5);
  EXPECT_TRUE(a.contains(numsim::tenscas::positive{}));
  EXPECT_TRUE(a.contains(numsim::tenscas::integer{}));
  EXPECT_TRUE(a.contains(numsim::tenscas::real_tag{}));
}

TEST_F(AssumptionFixture, PropagatePowEvenExp) {
  auto e = pow(x, 2);
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::nonnegative{}));
}

// #284a fix lock-in: scalar_zero singleton (literal `0`) is an even
// exponent. The bare `is_same<scalar_constant>(exp)` check this
// replaced returned false for scalar_zero, so x^0 = 1 was NOT being
// classified as nonnegative. The factory's `pow(x, 0) → 1` fold makes
// the public API normally short-circuit before reaching the
// propagator, but a directly-constructed scalar_pow node bypasses the
// fold. After the try_int_constant refactor (#284 architectural rule)
// the singleton is recognised and the propagation fires.
TEST_F(AssumptionFixture, PropagatePowZeroSingletonAsEvenExp) {
  auto zero_singleton = numsim::tenscas::get_scalar_zero();
  auto e = numsim::tenscas::make_expression<numsim::tenscas::scalar_pow>(
      x, zero_singleton);
  ASSERT_TRUE(numsim::tenscas::is_same<numsim::tenscas::scalar_pow>(e));
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::nonnegative{}))
      << "Expected nonnegative for x^0 (even exponent zero singleton)";
}

// Complex is rejected at scalar_constant construction — the single
// boundary that keeps it out of every expression, so pow(positive, 2i)
// can't be built at all (the unsoundness is unrepresentable, not guarded).
TEST_F(AssumptionFixture, ComplexConstantRejectedAtConstruction) {
  EXPECT_THROW(
      numsim::tenscas::make_scalar_constant(
          numsim::tenscas::scalar_number{std::complex<double>{0.0, 2.0}}),
      numsim::tenscas::invalid_expression_error);
  // The low-level make_expression path is the same chokepoint.
  EXPECT_THROW(
      {
        [[maybe_unused]] auto h =
            numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
                numsim::tenscas::scalar_number{std::complex<double>{1.0, 1.0}});
      },
      numsim::tenscas::invalid_expression_error);
}

// Regression guard for the real-by-default convention that the
// no-complex-guard pow rules rely on: pow(x, 2) for unassumed x stays
// nonnegative, and pow(positive, integer) stays positive.
TEST_F(AssumptionFixture, PowRealByDefaultConventionPreserved) {
  y.assumption(numsim::tenscas::positive{});
  EXPECT_TRUE(numsim::tenscas::propagate_assumptions(pow(x, 2)).contains(
      numsim::tenscas::nonnegative{}))
      << "pow(unassumed, 2) must remain nonnegative (real-by-default)";
  EXPECT_TRUE(numsim::tenscas::is_positive(pow(y, 3)))
      << "pow(positive, 3) must remain positive";
}

// An exact exponent past int64 has its parity read: an even one makes the
// power nonnegative, an odd one or a non-whole big rational does not.
TEST_F(AssumptionFixture, BigExactExponentParity) {
  using numsim::tenscas::scalar_number;
  auto constant = [](scalar_number const &v) {
    return numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
        v);
  };
  auto const two_64 =
      *scalar_number::from_decimal_integer("18446744073709551616");
  auto const nonneg = [](auto const &e) {
    return numsim::tenscas::propagate_assumptions(e).contains(
        numsim::tenscas::nonnegative{});
  };
  EXPECT_TRUE(nonneg(pow(x, constant(two_64))));
  EXPECT_FALSE(nonneg(pow(x, constant(two_64 + scalar_number{1}))));
  // a whole big rational: 2^65 / 2 reduces to 2^64
  auto const whole = two_64 * scalar_number{2} / scalar_number{2};
  EXPECT_TRUE(nonneg(pow(x, constant(whole))));
  EXPECT_FALSE(
      nonneg(pow(x, constant((two_64 + scalar_number{1}) / scalar_number{2}))));
}

// sqrt and a fractional power of a provably negative argument are NaN, so
// they carry no nonnegativity or realness.
TEST_F(AssumptionFixture, NoDomainClaimsForNegativeRadicand) {
  x.assumption(numsim::tenscas::negative{});
  y.assumption(numsim::tenscas::positive{});
  auto sn = sqrt(x);
  auto an = numsim::tenscas::propagate_assumptions(sn);
  EXPECT_FALSE(an.contains(numsim::tenscas::nonnegative{}));
  EXPECT_FALSE(an.contains(numsim::tenscas::real_tag{}));
  EXPECT_FALSE(numsim::tenscas::is_nonnegative(sqrt(x)));

  auto sp = sqrt(y);
  auto ap = numsim::tenscas::propagate_assumptions(sp);
  EXPECT_TRUE(ap.contains(numsim::tenscas::nonnegative{}));
  EXPECT_TRUE(ap.contains(numsim::tenscas::real_tag{}));

  auto half =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
          numsim::tenscas::scalar_number{numsim::tenscas::rational_t{1, 2}});
  auto pn = numsim::tenscas::propagate_assumptions(pow(x, half));
  EXPECT_FALSE(pn.contains(numsim::tenscas::real_tag{}));
  // integer exponents stay real on a negative base
  auto pi = numsim::tenscas::propagate_assumptions(pow(x, 3));
  EXPECT_TRUE(pi.contains(numsim::tenscas::real_tag{}));
  auto pe = numsim::tenscas::propagate_assumptions(pow(x, 2));
  EXPECT_TRUE(pe.contains(numsim::tenscas::nonnegative{}));
}

// A sum is negative once every term is nonpositive and one is negative, so
// composed negativity reaches the radicand guard.
TEST_F(AssumptionFixture, ComposedNegativeSumIsNegative) {
  auto minus_square =
      -pow(x, 2) -
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(1);
  auto sa = numsim::tenscas::propagate_assumptions(minus_square);
  EXPECT_TRUE(sa.contains(numsim::tenscas::negative{}));

  auto sn = numsim::tenscas::propagate_assumptions(sqrt(minus_square));
  EXPECT_FALSE(sn.contains(numsim::tenscas::nonnegative{}));
  EXPECT_FALSE(sn.contains(numsim::tenscas::real_tag{}));

  // a nonpositive term with no strictly negative one stays merely nonpositive
  auto only_nonpos = -pow(x, 2);
  auto oa = numsim::tenscas::propagate_assumptions(only_nonpos);
  EXPECT_FALSE(oa.contains(numsim::tenscas::negative{}));
  EXPECT_TRUE(oa.contains(numsim::tenscas::nonpositive{}));
}

TEST_F(AssumptionFixture, PropagateSqrt) {
  auto e = sqrt(x);
  auto a = numsim::tenscas::propagate_assumptions(e);
  EXPECT_TRUE(a.contains(numsim::tenscas::nonnegative{}));
}

// ═══════════════════════════════════════════════════════════════════════
//  Step 3: Construction-time simplification tests
// ═══════════════════════════════════════════════════════════════════════

TEST_F(AssumptionFixture, AbsPositiveReturnsExpr) {
  x.assumption(numsim::tenscas::positive{});
  auto e = abs(x);
  // Should NOT be a scalar_abs node
  EXPECT_FALSE(numsim::tenscas::is_same<numsim::tenscas::scalar_abs>(e));
  EXPECT_PRINT(e, "x");
}

TEST_F(AssumptionFixture, AbsNegativeReturnsNegExpr) {
  x.assumption(numsim::tenscas::negative{});
  auto e = abs(x);
  // Should be a scalar_negative node wrapping x
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::scalar_negative>(e));
  EXPECT_PRINT(e, "-x");
}

TEST_F(AssumptionFixture, SignPositiveReturnsOne) {
  x.assumption(numsim::tenscas::positive{});
  auto e = numsim::tenscas::sign(x);
  EXPECT_TRUE(numsim::tenscas::is_same<numsim::tenscas::scalar_one>(e));
}

TEST_F(AssumptionFixture, SignNegativeReturnsNegOne) {
  x.assumption(numsim::tenscas::negative{});
  auto e = numsim::tenscas::sign(x);
  EXPECT_PRINT(e, "-1");
}

TEST_F(AssumptionFixture, SqrtPow2NonnegReturnsBase) {
  x.assumption(numsim::tenscas::nonnegative{});
  auto e = sqrt(pow(x, 2));
  // sqrt(x^2) with x>=0 should give x directly
  EXPECT_PRINT(e, "x");
}

TEST_F(AssumptionFixture, PowOfPowFoldsForNonnegativeBase) {
  x.assumption(numsim::tenscas::nonnegative{});
  auto half =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
          numsim::tenscas::scalar_number{1, 2});
  // (x^2)^(1/2) = x once x >= 0 is known
  EXPECT_PRINT(numsim::tenscas::pow(numsim::tenscas::pow(x, 2), half), "x");
}

TEST_F(AssumptionFixture, PowOfPowKeepsFractionalExponentsForUnknownSign) {
  auto half =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
          numsim::tenscas::scalar_number{1, 2});
  EXPECT_PRINT(numsim::tenscas::pow(numsim::tenscas::pow(y, 2), half),
               "sqrt(pow(y,2))");
}

// ═══════════════════════════════════════════════════════════════════════
//  Step 4: Automatic inference at binary simplifier level
//  (no manual propagate_assumptions call needed)
// ═══════════════════════════════════════════════════════════════════════

TEST_F(AssumptionFixture, InferAddPositive) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::positive{});
  auto e = x + y;
  // Assumptions inferred automatically at construction time
  EXPECT_TRUE(numsim::tenscas::is_positive(e));
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

TEST_F(AssumptionFixture, InferMulNegative) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::negative{});
  auto e = x * y;
  EXPECT_TRUE(numsim::tenscas::is_negative(e));
}

TEST_F(AssumptionFixture, InferSubPositive) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::negative{});
  // positive - negative = positive + positive
  auto e = x - y;
  EXPECT_TRUE(numsim::tenscas::is_positive(e));
}

TEST_F(AssumptionFixture, InferNegFlipsSign) {
  x.assumption(numsim::tenscas::positive{});
  auto e = -x;
  EXPECT_TRUE(numsim::tenscas::is_negative(e));
  EXPECT_TRUE(numsim::tenscas::is_nonpositive(e));
}

TEST_F(AssumptionFixture, InferPowEvenNonneg) {
  auto e = pow(x, 2);
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

TEST_F(AssumptionFixture, InferExpPositive) {
  auto e = exp(x);
  EXPECT_TRUE(numsim::tenscas::is_positive(e));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(e));
}

TEST_F(AssumptionFixture, InferSqrtNonneg) {
  auto e = sqrt(x);
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

TEST_F(AssumptionFixture, InferChainedOps) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::positive{});
  // exp(x) is positive, x+y is positive, their product should be positive
  auto e = exp(x) * (x + y);
  EXPECT_TRUE(numsim::tenscas::is_positive(e));
}

// ─── max / min sign-monotonicity (#207 review) ───────────────────────
//
// max(a, b) ≥ both, so any positive lower bound propagates upward.
// min(a, b) ≤ both, so any negative upper bound propagates downward.
// Lock in the inference for each predicate so the Macauley-bracket
// downstream (#138) can rely on `max(x, 0)` being known nonnegative
// without the user having to assumption() it manually.

TEST_F(AssumptionFixture, InferMaxNonnegativeWhenEitherOperandNonneg) {
  x.assumption(numsim::tenscas::nonnegative{});
  auto e = numsim::tenscas::max(x, y); // y unknown but max ≥ x ≥ 0
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

TEST_F(AssumptionFixture, InferMaxPositiveWhenEitherOperandPositive) {
  x.assumption(numsim::tenscas::positive{});
  auto e = numsim::tenscas::max(x, y);
  EXPECT_TRUE(numsim::tenscas::is_positive(e));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(e));
}

TEST_F(AssumptionFixture, InferMaxNegativeWhenBothNegative) {
  x.assumption(numsim::tenscas::negative{});
  y.assumption(numsim::tenscas::negative{});
  auto e = numsim::tenscas::max(x, y);
  EXPECT_TRUE(numsim::tenscas::is_negative(e));
}

TEST_F(AssumptionFixture, InferMinNonpositiveWhenEitherOperandNonpos) {
  x.assumption(numsim::tenscas::nonpositive{});
  auto e = numsim::tenscas::min(x, y);
  EXPECT_TRUE(numsim::tenscas::is_nonpositive(e));
}

TEST_F(AssumptionFixture, InferMinNegativeWhenEitherOperandNegative) {
  x.assumption(numsim::tenscas::negative{});
  auto e = numsim::tenscas::min(x, y);
  EXPECT_TRUE(numsim::tenscas::is_negative(e));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(e));
}

TEST_F(AssumptionFixture, InferMinPositiveWhenBothPositive) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::positive{});
  auto e = numsim::tenscas::min(x, y);
  EXPECT_TRUE(numsim::tenscas::is_positive(e));
}

TEST_F(AssumptionFixture, InferMaxOfXAndZeroIsNonnegative) {
  // The canonical Macauley positive part: <x>+ = max(x, 0).
  // Must be inferable as nonnegative without user-side `assumption()`.
  auto zero = numsim::tenscas::get_scalar_zero();
  auto e = numsim::tenscas::max(x, zero);
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

TEST_F(AssumptionFixture, InferMinOfXAndZeroIsNonpositive) {
  // Counterpart to the macauley negative part.
  auto zero = numsim::tenscas::get_scalar_zero();
  auto e = numsim::tenscas::min(x, zero);
  EXPECT_TRUE(numsim::tenscas::is_nonpositive(e));
}

// ─── Macauley brackets sign-propagation (#208 review) ────────────────
//
// macauley_plus(x) = max(x, 0)   should infer nonnegative.
// macauley_minus(x) = -min(x, 0) should infer nonnegative too (because
// min(x, 0) is nonpositive, and -nonpositive = nonnegative). These
// tests cross-validate that the #207 sign-monotonicity fix flows all
// the way through the constitutive-modelling primitives — the user
// shouldn't need to assumption() these manually.

TEST_F(AssumptionFixture, InferMacauleyPlusIsNonnegative) {
  auto e = numsim::tenscas::macauley_plus(x);
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

TEST_F(AssumptionFixture, InferMacauleyMinusIsNonnegative) {
  // <x>- = -min(x, 0). min(x, 0) is nonpositive (one operand is 0),
  // so the negation is nonnegative.
  auto e = numsim::tenscas::macauley_minus(x);
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

// ─── if_then_else branch-intersection assumptions (#209 review) ──────
//
// if_then_else(cond, A, B) returns either A or B, so any assumption
// tag they BOTH carry holds for the result. Concretely: both branches
// nonnegative ⇒ result nonnegative; both real ⇒ real; etc.

TEST_F(AssumptionFixture, InferIfThenElseBothNonnegResultNonneg) {
  x.assumption(numsim::tenscas::nonnegative{});
  y.assumption(numsim::tenscas::nonnegative{});
  auto e = numsim::tenscas::if_then_else(z, x, y);
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

TEST_F(AssumptionFixture, InferIfThenElseBothPositiveResultPositive) {
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::positive{});
  auto e = numsim::tenscas::if_then_else(z, x, y);
  EXPECT_TRUE(numsim::tenscas::is_positive(e));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(e));
}

TEST_F(AssumptionFixture, InferIfThenElseBothNegativeResultNegative) {
  x.assumption(numsim::tenscas::negative{});
  y.assumption(numsim::tenscas::negative{});
  auto e = numsim::tenscas::if_then_else(z, x, y);
  EXPECT_TRUE(numsim::tenscas::is_negative(e));
}

TEST_F(AssumptionFixture, InferIfThenElseMixedBranchesDropsSign) {
  // One positive, one negative — intersection is empty.
  x.assumption(numsim::tenscas::positive{});
  y.assumption(numsim::tenscas::negative{});
  auto e = numsim::tenscas::if_then_else(z, x, y);
  EXPECT_FALSE(numsim::tenscas::is_positive(e));
  EXPECT_FALSE(numsim::tenscas::is_negative(e));
}

TEST_F(AssumptionFixture, InferMaxDiffResultIsNonnegative) {
  // d/dx max(a, b) emits if_then_else(gt(a, b), 1, 0). Both branches
  // (scalar_one, scalar_zero) are nonnegative, so the diff result
  // should be inferable as nonnegative. Cross-validates that #209's
  // intersection rule combines with #207's max-diff path.
  auto e = numsim::tenscas::diff(numsim::tenscas::max(x, y), x);
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(e));
}

// ═══════════════════════════════════════════════════════════════════════
//  Foundational lock-ins: base-ctor m_assumption propagation
// ═══════════════════════════════════════════════════════════════════════
//
// The expression base copy/move ctors propagate m_assumption (the numeric
// assumption manager). Without this, deep-copy of any leaf node silently
// drops user assertions. These tests pin the invariant — a future refactor
// that reverts the propagation would be caught here rather than via
// downstream behavioral regressions.
//
// scalar's copy ctor is `= delete`, but its move ctor chains through
// symbol_base → expression, so move-construction exercises the propagation
// path. Tensor moves were broken pre-fix (chained through by-name ctor
// instead of base move) — the test would have caught that.

TEST_F(AssumptionFixture, ScalarSymbolMovePreservesAssumptions) {
  // Build a scalar leaf node directly, assert on it via the manager
  // API (assumption() goes through the propagator and are tested above;
  // here we want the bare m_assumption mechanics), move-construct a new
  // leaf from it, and confirm the assertion survives.
  numsim::tenscas::scalar src{"x_src"};
  src.assumptions().insert(numsim::tenscas::positive{});
  ASSERT_TRUE(src.assumptions().contains(numsim::tenscas::positive{}));

  numsim::tenscas::scalar moved{std::move(src)};
  EXPECT_TRUE(moved.assumptions().contains(numsim::tenscas::positive{}))
      << "scalar move ctor must propagate m_assumption via the "
         "symbol_base → expression chain";
}

TEST_F(AssumptionFixture, TensorSymbolMovePreservesAssumptions) {
  // Mirror for tensor — this is the bug the β-4 review surfaced. Before
  // the fix, tensor's move ctor routed `base(data.m_name, data.m_dim,
  // data.m_rank)` which goes through symbol_base's by-name ctor and
  // never invokes expression's move ctor, silently dropping m_assumption.
  numsim::tenscas::tensor src{"X_src", std::size_t{3}, std::size_t{2}};
  src.assumptions().insert(numsim::tenscas::positive{});
  ASSERT_TRUE(src.assumptions().contains(numsim::tenscas::positive{}));

  numsim::tenscas::tensor moved{std::move(src)};
  EXPECT_TRUE(moved.assumptions().contains(numsim::tenscas::positive{}))
      << "tensor move ctor must propagate m_assumption via the "
         "symbol_base → expression chain (regression test for the bug "
         "found in the step-1 critical review)";
}

// ─── Step 4: scalar assumption() throws on non-Symbols ────────────────────
// Symmetric to the tensor side. Compounds like x + y can't carry
// user-asserted facts — the user must assert on the leaves and let the
// propagator derive facts for the compound.

TEST_F(AssumptionFixture, AssumePositiveOnCompoundThrows) {
  EXPECT_THROW((x + y).assumption(numsim::tenscas::positive{}),
               numsim::tenscas::invalid_assumption_error);
}

TEST_F(AssumptionFixture, AssumeNegativeOnCompoundThrows) {
  EXPECT_THROW((x * y).assumption(numsim::tenscas::negative{}),
               numsim::tenscas::invalid_assumption_error);
}

TEST_F(AssumptionFixture, AssumeNonzeroOnCompoundThrows) {
  EXPECT_THROW((x - y).assumption(numsim::tenscas::nonzero{}),
               numsim::tenscas::invalid_assumption_error);
}

TEST_F(AssumptionFixture, AssumePositiveOnSymbolSucceeds) {
  // Positive case: same call on a Symbol works. Guards against
  // over-aggressive guards rejecting valid usage.
  EXPECT_NO_THROW(x.assumption(numsim::tenscas::positive{}));
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
}

TEST_F(AssumptionFixture, AssumeEvenOnCompoundThrows) {
  // QA Q2: assumption(even{}) inserts both even AND integer — non-trivial
  // implication chain. Pin the throw separately from sign predicates.
  EXPECT_THROW((x + y).assumption(numsim::tenscas::even{}),
               numsim::tenscas::invalid_assumption_error);
}

// ─── Step 4: scalar_constant self-annotates from value ────────────────
// Direct unit lock-ins for the value-derived assumption logic. Without
// these, the only coverage is indirect via abs/sign simplifications.

TEST(ScalarConstantValueAssumptions, PositiveIntegerCarriesIntegerAndPositive) {
  [[maybe_unused]] auto c =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
          std::int64_t{5});
  EXPECT_TRUE(numsim::tenscas::is_positive(c));
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(c));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(c));
  EXPECT_TRUE(numsim::tenscas::is_integer(c));
  EXPECT_TRUE(numsim::tenscas::is_real(c));
  EXPECT_FALSE(numsim::tenscas::is_negative(c));
}

TEST(ScalarConstantValueAssumptions, NegativeIntegerCarriesNegative) {
  // QA Q3a: no existing test exercised the negative-int branch.
  [[maybe_unused]] auto c =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
          std::int64_t{-5});
  EXPECT_TRUE(numsim::tenscas::is_negative(c));
  EXPECT_TRUE(numsim::tenscas::is_nonpositive(c));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(c));
  EXPECT_TRUE(numsim::tenscas::is_integer(c));
  EXPECT_FALSE(numsim::tenscas::is_positive(c));
}

TEST(ScalarConstantValueAssumptions, IntegerZeroAndDoubleZeroCarrySameFactSet) {
  // Architect b.1: zero-spelling consistency. Pre-fix, scalar_constant(0)
  // got {integer, rational} but scalar_constant(0.0) didn't — divergent
  // contract by storage. SymPy treats S(0), S(0.0), Rational(0)
  // identically (zero is integer regardless of spelling).
  auto c_int =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
          std::int64_t{0});
  auto c_dbl =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(0.0);
  // Both must be nonneg AND nonpos (zero satisfies both vacuously).
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(c_int));
  EXPECT_TRUE(numsim::tenscas::is_nonpositive(c_int));
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(c_dbl));
  EXPECT_TRUE(numsim::tenscas::is_nonpositive(c_dbl));
  // Both must be NOT nonzero (zero is the additive identity).
  EXPECT_FALSE(numsim::tenscas::is_nonzero(c_int));
  EXPECT_FALSE(numsim::tenscas::is_nonzero(c_dbl));
  // Zero is integer + rational + real regardless of spelling. The
  // is_rational query helper was added alongside this test —
  // closes the architect's final gap so a regression stripping the
  // rational tag from either branch surfaces.
  EXPECT_TRUE(numsim::tenscas::is_integer(c_int));
  EXPECT_TRUE(numsim::tenscas::is_integer(c_dbl));
  EXPECT_TRUE(numsim::tenscas::is_rational(c_int));
  EXPECT_TRUE(numsim::tenscas::is_rational(c_dbl));
  EXPECT_TRUE(numsim::tenscas::is_real(c_int));
  EXPECT_TRUE(numsim::tenscas::is_real(c_dbl));
}

TEST(ScalarConstantValueAssumptions, NegativeDoubleCarriesNegative) {
  // QA: the double < 0 branch had no coverage. Structurally symmetric
  // with negative-int but a distinct code path. Negative assertions
  // close the NOT-side (architect/QA: pins against a regression that
  // accidentally inserts nonneg/positive for all non-positive values).
  [[maybe_unused]] auto c =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(-5.0);
  EXPECT_TRUE(numsim::tenscas::is_negative(c));
  EXPECT_TRUE(numsim::tenscas::is_nonpositive(c));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(c));
  EXPECT_TRUE(numsim::tenscas::is_real(c));
  EXPECT_FALSE(numsim::tenscas::is_positive(c));
  EXPECT_FALSE(numsim::tenscas::is_nonnegative(c));
  EXPECT_FALSE(numsim::tenscas::is_integer(c))
      << "non-zero doubles do NOT auto-claim integer";
  EXPECT_FALSE(numsim::tenscas::is_rational(c))
      << "non-zero doubles do NOT auto-claim rational either";
}

TEST(ScalarConstantValueAssumptions, NonzeroDoubleDoesNotClaimInteger) {
  // Counterpart to the zero case: a non-zero double like 5.0 must NOT
  // claim integer or rational. QA: symmetric with negative-double test.
  [[maybe_unused]] auto c =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(5.0);
  EXPECT_TRUE(numsim::tenscas::is_positive(c));
  EXPECT_TRUE(numsim::tenscas::is_real(c));
  EXPECT_FALSE(numsim::tenscas::is_integer(c))
      << "non-zero doubles must not auto-claim integer";
  EXPECT_FALSE(numsim::tenscas::is_rational(c))
      << "non-zero doubles must not auto-claim rational either";
}

TEST(ScalarConstantValueAssumptions, RationalDenomOneNormalizesToInteger) {
  // Architect dead-code-removal lock-in: scalar_number's normalize_rational
  // is documented to collapse rational_t{N, 1} to int64{N} in the variant.
  // The annotate_from_value rational_t branch trusts this invariant — if
  // normalization ever regressed, integer-claiming on a rational_t with
  // unit denominator would silently fail. This test pins the invariant
  // via the constant's observable behavior.
  [[maybe_unused]] auto c =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
          numsim::tenscas::rational_t{7, 1});
  EXPECT_TRUE(numsim::tenscas::is_integer(c))
      << "rational_t{N, 1} must normalize to int64{N} and claim integer";
  EXPECT_TRUE(numsim::tenscas::is_rational(c));
  EXPECT_TRUE(numsim::tenscas::is_positive(c));
}

TEST(ScalarConstantValueAssumptions,
     RationalNontrivialDenomIsRationalNotInteger) {
  // QA Q3c: rational with non-unit denominator — the only live rational_t
  // branch (scalar_number normalizes den==1 to int64). Verify the
  // negation (den != 1 → not integer but still rational + real).
  [[maybe_unused]] auto c =
      numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
          numsim::tenscas::rational_t{1, 3});
  EXPECT_TRUE(numsim::tenscas::is_positive(c));
  EXPECT_TRUE(numsim::tenscas::is_real(c));
  EXPECT_TRUE(numsim::tenscas::is_rational(c));
  EXPECT_FALSE(numsim::tenscas::is_integer(c));
}

TEST(ScalarConstantValueAssumptions, ComplexValueRejectedAtConstruction) {
  // Real-valued CAS: scalar_constant rejects complex. Pins the rejection
  // so re-admitting complex must be deliberate (#267).
  EXPECT_THROW(
      {
        [[maybe_unused]] auto c =
            numsim::tenscas::make_expression<numsim::tenscas::scalar_constant>(
                std::complex<double>{1.0, 1.0});
      },
      numsim::tenscas::invalid_expression_error);
}

// ─── Step 5: expression_holder::assumption() variadic API ─────────────
// SymPy-style fluent assertion. Single-fact, multi-fact, chained,
// 0-fact, and on-non-Symbol error paths all covered.

TEST_F(AssumptionFixture, AssumptionSingleFactSucceeds) {
  // The full implication chain runs.
  x.assumption(numsim::tenscas::positive{});
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
  EXPECT_TRUE(numsim::tenscas::is_nonnegative(x));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(x));
  EXPECT_TRUE(numsim::tenscas::is_real(x));
}

TEST_F(AssumptionFixture, AssumptionMultiFactRunsAllChains) {
  // Both facts' implication chains run, in left-to-right order. positive
  // implies {nonneg, nonzero, real}; integer implies {rational, real}.
  // Union of all derived facts must be present.
  x.assumption(numsim::tenscas::positive{}, numsim::tenscas::integer{});
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
  EXPECT_TRUE(numsim::tenscas::is_integer(x));
  EXPECT_TRUE(numsim::tenscas::is_rational(x));
  EXPECT_TRUE(numsim::tenscas::is_real(x));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(x));
}

TEST_F(AssumptionFixture, AssumptionChainableReturnsSelf) {
  // Fluent chaining: A.assumption(f1).assumption(f2).
  x.assumption(numsim::tenscas::positive{})
      .assumption(numsim::tenscas::integer{});
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
  EXPECT_TRUE(numsim::tenscas::is_integer(x));
}

TEST_F(AssumptionFixture, AssumptionZeroFactsIsNoOp) {
  // 0-fact case must not mutate state and must not throw.
  EXPECT_NO_THROW(x.assumption());
  EXPECT_FALSE(numsim::tenscas::is_positive(x))
      << "0-fact assumption() must not assert anything";
}

TEST_F(AssumptionFixture, AssumptionOnCompoundThrows) {
  // Compound is not a Symbol — variadic API throws at the holder-level
  // guard, before any per-fact dispatch fires.
  auto sum = x + y;
  EXPECT_THROW(sum.assumption(numsim::tenscas::positive{}),
               numsim::tenscas::invalid_assumption_error);
}

TEST_F(AssumptionFixture, AssumptionOnSymbolStateUnchangedOnThrow) {
  // The throw path on a compound must not mutate x's or y's state
  // (require_symbol fires BEFORE the per-fact dispatch loop).
  auto compound = x + y;
  try {
    compound.assumption(numsim::tenscas::positive{},
                        numsim::tenscas::integer{});
  } catch (numsim::tenscas::invalid_assumption_error const &) {
    // expected
  }
  EXPECT_FALSE(numsim::tenscas::is_positive(x));
  EXPECT_FALSE(numsim::tenscas::is_integer(x));
}

TEST_F(AssumptionFixture, AssumptionThreeFactsAllApplied) {
  // QA: fold expansion with arity > 2. Pins all three implication chains
  // fire in left-to-right order; even though C++17+ fold expressions are
  // language-guaranteed to do this, the test catches accidental refactors
  // (e.g. someone writes a manual loop that short-circuits early).
  x.assumption(numsim::tenscas::positive{}, numsim::tenscas::integer{},
               numsim::tenscas::nonzero{});
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
  EXPECT_TRUE(numsim::tenscas::is_integer(x));
  EXPECT_TRUE(numsim::tenscas::is_nonzero(x));
  EXPECT_TRUE(numsim::tenscas::is_real(x));
}

TEST_F(AssumptionFixture, AssumptionAccumulatesAcrossSeparateCalls) {
  // QA: pin that a later assumption() call doesn't clear or overwrite
  // earlier facts. The ChainableReturnsSelf test only queries final state;
  // this checks the intermediate state survives.
  x.assumption(numsim::tenscas::positive{});
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
  x.assumption(numsim::tenscas::integer{});
  EXPECT_TRUE(numsim::tenscas::is_positive(x))
      << "first call must not be cleared";
  EXPECT_TRUE(numsim::tenscas::is_integer(x));
}

TEST_F(AssumptionFixture, AssumptionChainableReturnsSelfByIdentity) {
  // QA: ChainableReturnsSelf passed even if assumption() returned a copy
  // (shared_ptr semantics make all copies see the same node). This test
  // pins the actual contract — returns *this by reference, not a copy.
  auto &ref = x.assumption(numsim::tenscas::positive{});
  EXPECT_EQ(&ref, &x)
      << "assumption() must return *this by reference, not a copy";
}

TEST_F(AssumptionFixture, AssumptionZeroFactsChainable) {
  // QA: x.assumption().assumption() must compile and preserve identity
  // (the if constexpr early-return path also returns *this). Also pins
  // the address identity for the 0-fact branch — a regression that
  // default-constructed the return holder would fail the EXPECT_EQ.
  auto &ref0 = x.assumption();
  EXPECT_EQ(&ref0, &x) << "0-fact assumption() must return *this by reference";
  EXPECT_NO_THROW(ref0.assumption());
  EXPECT_FALSE(numsim::tenscas::is_positive(x));
}

TEST_F(AssumptionFixture, AssumptionOnT2sWrappedScalarSymbol) {
  // A holder<t2s_expression> over a wrapped scalar Symbol accepts
  // assumption(fact) and forwards it to the inner scalar. Wrapping uses
  // x, so only facts x already holds are accepted.
  x.assumption(numsim::tenscas::positive{});
  auto wrapped = numsim::tenscas::make_expression<
      numsim::tenscas::tensor_to_scalar_scalar_wrapper>(x);
  EXPECT_NO_THROW(wrapped.assumption(numsim::tenscas::positive{}));
  EXPECT_SEALED(wrapped.assumption(numsim::tenscas::integer{}));
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
  EXPECT_FALSE(numsim::tenscas::is_integer(x));
}

TEST(ScalarAssumptionConcept, RejectsBogusFactTypes) {
  // Architect Q1: the assumption_fact_for concept gates the variadic
  // pack. Bogus types like int produce a "constraints not satisfied"
  // diagnostic rather than a deep ADL-failure spew.
  static_assert(
      numsim::tenscas::assumption_fact_for<numsim::tenscas::scalar_expression,
                                           numsim::tenscas::positive>,
      "positive must satisfy assumption_fact_for<scalar_expression, ...>");
  static_assert(
      !numsim::tenscas::assumption_fact_for<numsim::tenscas::scalar_expression,
                                            int>,
      "bogus int must NOT satisfy assumption_fact_for<scalar_expression, ...>");
}

TEST(AssumptionConceptCrossDomain, RejectsWrongDomainFactTypes) {
  // QA Q4 / architect: cross-domain rejection. Scalar tags must NOT
  // satisfy the concept on tensor holders, and vice versa. If someone
  // accidentally widens an overload (e.g. catch-all template forwarding)
  // these static_asserts surface the leak.
  using TE = numsim::tenscas::tensor_expression;
  using SE = numsim::tenscas::scalar_expression;

  // Tensor holder must reject scalar-only tags (no apply_assumption
  // overload exists for that pair).
  static_assert(
      !numsim::tenscas::assumption_fact_for<TE, numsim::tenscas::positive>,
      "scalar tag 'positive' must NOT be valid on tensor holders");

  // Tensor holder must accept its own structural tags.
  static_assert(
      numsim::tenscas::assumption_fact_for<TE, numsim::tenscas::Symmetric>,
      "Symmetric must be valid on tensor holders");

  // Scalar holder must reject tensor structural tags.
  static_assert(
      !numsim::tenscas::assumption_fact_for<SE, numsim::tenscas::Symmetric>,
      "tensor tag 'Symmetric' must NOT be valid on scalar holders");

  // Cross-domain algebraic facts (orthogonal lives on tensor only).
  static_assert(
      numsim::tenscas::assumption_fact_for<TE, numsim::tenscas::orthogonal>,
      "orthogonal must be valid on tensor holders");
  static_assert(
      !numsim::tenscas::assumption_fact_for<SE, numsim::tenscas::orthogonal>,
      "orthogonal (tensor-only) must NOT be valid on scalar holders");
}

TEST(ScalarAssumptionConcept, IrrationalAndComplexAreUnsupported) {
  // cpp-pro F1: irrational and complex_tag are part of numeric_assumption
  // but have NO assumption() overloads. The trait deliberately omits them so
  // the concept rejects them up-front instead of admitting them and
  // failing inside the template body. If support is later added (assumption()
  // overload + trait specialization), this test should flip.
  using SE = numsim::tenscas::scalar_expression;
  static_assert(
      !numsim::tenscas::assumption_fact_for<SE, numsim::tenscas::irrational>,
      "irrational has no assumption() overload; concept must reject");
  static_assert(
      !numsim::tenscas::assumption_fact_for<SE, numsim::tenscas::complex_tag>,
      "complex_tag has no assumption() overload; concept must reject");
}

// ─── Step 6: cross-domain consistency sweep ─────────────────────────
// Verification (not new feature) that the step-2/3/4/5 work landed
// consistently across the scalar / tensor / t2s domains. Audits the
// three step-6 invariants spelled out in
// docs/sympy-assumption-redesign.md.

TEST_F(AssumptionFixture, Step6_AssumeOnT2sWrapperRoutesToInnerScalar) {
  // Cross-domain integration: the variadic API on a t2s holder over a
  // wrapped scalar Symbol must apply the fact to the inner scalar's
  // assumption set, observable via the original scalar holder.
  // Wrapping uses x, so the facts are declared first; the wrapper then
  // routes a held fact as a no-op and a new one to x's used-symbol check.
  x.assumption(numsim::tenscas::positive{}, numsim::tenscas::integer{});
  auto wrapped = numsim::tenscas::make_expression<
      numsim::tenscas::tensor_to_scalar_scalar_wrapper>(x);
  EXPECT_NO_THROW(wrapped.assumption(numsim::tenscas::positive{},
                                     numsim::tenscas::integer{}));
  EXPECT_SEALED(wrapped.assumption(numsim::tenscas::even{}));
  EXPECT_TRUE(numsim::tenscas::is_positive(x));
  EXPECT_TRUE(numsim::tenscas::is_integer(x));
  EXPECT_FALSE(numsim::tenscas::is_even(x));
}

TEST_F(AssumptionFixture, Step6_ConceptDispatchT2sParityWithScalar) {
  // The t2s wrapper's apply_assumption overload is constrained by the
  // same is_numeric_assumption_tag trait as the scalar template. Pin
  // that the concept produces the same answer through both routes for
  // the supported tags AND the deliberately-unsupported tags.
  using SE = numsim::tenscas::scalar_expression;
  using TS = numsim::tenscas::tensor_to_scalar_expression;

  // Supported scalar tag: accepted on both scalar and t2s holders.
  static_assert(
      numsim::tenscas::assumption_fact_for<SE, numsim::tenscas::positive>);
  static_assert(
      numsim::tenscas::assumption_fact_for<TS, numsim::tenscas::positive>);

  // Tensor structural tag: rejected on both scalar and t2s holders.
  static_assert(
      !numsim::tenscas::assumption_fact_for<SE, numsim::tenscas::Symmetric>);
  static_assert(
      !numsim::tenscas::assumption_fact_for<TS, numsim::tenscas::Symmetric>);

  // Deliberately unsupported tag: rejected on both.
  static_assert(
      !numsim::tenscas::assumption_fact_for<SE, numsim::tenscas::irrational>);
  static_assert(
      !numsim::tenscas::assumption_fact_for<TS, numsim::tenscas::irrational>);
}

// SFINAE flip-sentinel: detects whether `is_positive(t2s_holder)` is
// callable. Today no such overload exists, so the concept is false.
// When t2s `is_*` forwarders land (open decision #4 in
// docs/sympy-assumption-redesign.md), this concept becomes true.
namespace step6_detail {
template <typename Holder>
concept has_is_positive_query =
    requires(Holder &h) { numsim::tenscas::is_positive(h); };
} // namespace step6_detail

TEST_F(AssumptionFixture, Step6_T2sWrapperQueryRequiresInnerUnwrap) {
  // Mixed-domain sentinel: the propagator and is_* helpers are scalar-only.
  // Querying a t2s holder directly for a numeric assumption is a compile
  // error today (no overload of is_positive for t2s holders). The
  // supported workaround is to unwrap to the inner scalar holder.
  //
  // The static_assert below is the FLIP detector: it pins the absence of
  // the t2s is_* forwarder. When the feature lands, the concept evaluates
  // to true, the static_assert fires, and a developer is forced to
  // convert this sentinel into a forwarded-query test.
  //
  // QA seventh-pass review caught that the previous form (asserting on
  // the wrapper's own m_assumption being empty) would have STAYED green
  // even after the feature landed — a non-catching pin. The SFINAE
  // concept correctly auto-flips.
  static_assert(
      !step6_detail::has_is_positive_query<numsim::tenscas::expression_holder<
          numsim::tenscas::tensor_to_scalar_expression>>,
      "t2s holder has no is_positive overload today. If this "
      "static_assert fires, t2s is_* forwarders have landed — "
      "remove this sentinel and replace with a positive-path "
      "test asserting is_positive(wrapper) returns true.");

  // Workaround demonstration: unwrap and query the inner scalar.
  x.assumption(numsim::tenscas::positive{});
  auto wrapped = numsim::tenscas::make_expression<
      numsim::tenscas::tensor_to_scalar_scalar_wrapper>(x);
  auto inner =
      wrapped.get<numsim::tenscas::tensor_to_scalar_scalar_wrapper>().expr();
  EXPECT_TRUE(numsim::tenscas::is_positive(inner))
      << "unwrap-and-query is the supported path until t2s inference lands";
}

TEST_F(AssumptionFixture, Step6_ScalarAssumeUniformGuardSampling) {
  // Step-4 made every scalar assumption() overload guard on require_symbol.
  // This sweep samples the 11 overloads (positive, negative, nonnegative,
  // nonpositive, nonzero, integer, even, odd, prime, rational, real_tag)
  // on the same compound expression and asserts every one throws — pins
  // the uniformity invariant against any future overload that forgets
  // the guard.
  auto compound = x + y;
  EXPECT_THROW(compound.assumption(numsim::tenscas::positive{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::negative{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::nonnegative{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::nonpositive{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::nonzero{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::integer{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::even{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::odd{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::prime{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::rational{}),
               numsim::tenscas::invalid_assumption_error);
  EXPECT_THROW(compound.assumption(numsim::tenscas::real_tag{}),
               numsim::tenscas::invalid_assumption_error);
}

// relation::set orders by its operands; relations differing only in an
// operand must stay distinct members.
TEST_F(AssumptionFixture, RelationSetKeepsDistinctOperands) {
  using rel_t =
      numsim::tenscas::relation::relation<numsim::tenscas::scalar_expression,
                                          numsim::tenscas::scalar_expression>;
  numsim::tenscas::relation::set<numsim::tenscas::scalar_expression,
                                 numsim::tenscas::scalar_expression>
      set;
  set.insert(rel_t{x, y, numsim::tenscas::relation::equal{}});
  set.insert(rel_t{x, z, numsim::tenscas::relation::equal{}});
  set.insert(rel_t{x, y, numsim::tenscas::relation::less{}});
  set.insert(rel_t{x, y, numsim::tenscas::relation::equal{}});

  EXPECT_EQ(set.size(), 3u);
}

// ═══════════════════════════════════════════════════════════════════════
//  Contradictory facts are rejected at assertion time
// ═══════════════════════════════════════════════════════════════════════

TEST_F(AssumptionFixture, ContradictoryAssumptionsAreRejected) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  EXPECT_THROW(x.assumption(negative{}), invalid_assumption_error);
  EXPECT_THROW(x.assumption(nonpositive{}), invalid_assumption_error);
  // the symbol keeps only the consistent facts
  EXPECT_TRUE(is_positive(x));
  EXPECT_FALSE(is_negative(x));
  EXPECT_FALSE(is_nonpositive(x));
  EXPECT_PRINT(abs(x), "x");
  EXPECT_TRUE(is_same<scalar_one>(sign(x)));

  y.assumption(negative{});
  EXPECT_THROW(y.assumption(positive{}), invalid_assumption_error);
  EXPECT_THROW(y.assumption(nonnegative{}), invalid_assumption_error);
  EXPECT_THROW(y.assumption(prime{}), invalid_assumption_error);

  // nonnegative + nonpositive pins zero, so nonzero contradicts it
  z.assumption(nonnegative{}, nonpositive{});
  EXPECT_THROW(z.assumption(nonzero{}), invalid_assumption_error);
  EXPECT_THROW(z.assumption(positive{}), invalid_assumption_error);
  EXPECT_FALSE(is_nonzero(z));

  auto [w, v] = make_scalar_variable("w", "v");
  w.assumption(nonzero{}, nonpositive{});
  EXPECT_THROW(w.assumption(nonnegative{}), invalid_assumption_error);
  v.assumption(even{});
  EXPECT_THROW(v.assumption(odd{}), invalid_assumption_error);
}

TEST_F(AssumptionFixture, RepeatedAndRefiningAssumptionsAreAccepted) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  EXPECT_NO_THROW(x.assumption(positive{}));
  EXPECT_NO_THROW(x.assumption(nonnegative{}));
  EXPECT_NO_THROW(x.assumption(integer{}));
  y.assumption(nonnegative{});
  EXPECT_NO_THROW(y.assumption(positive{}));
  EXPECT_TRUE(is_positive(y));
  z.assumption(even{});
  EXPECT_NO_THROW(z.assumption(prime{}));
}

TEST_F(AssumptionFixture, ContradictionRejectedAfterSymbolWasUsed) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  auto folded = abs(x);
  EXPECT_PRINT(folded, "x");
  EXPECT_THROW(x.assumption(negative{}), invalid_assumption_error);
  EXPECT_TRUE(is_positive(x));
}

// ═══════════════════════════════════════════════════════════════════════
//  Inferred facts follow the leaves
// ═══════════════════════════════════════════════════════════════════════

TEST_F(AssumptionFixture,
       WithdrawalIsRejectedBeforeDependentsCanBecomeUnsound) {
  using namespace numsim::tenscas;
  z.assumption(positive{});
  auto ez = z + 1;
  ASSERT_TRUE(is_positive(ez));
  auto const before = detail::current_assumption_epoch();
  EXPECT_THROW(remove_assumption(z, positive{}), invalid_assumption_error);
  EXPECT_THROW(z.data()->assumptions().erase(nonnegative{}),
               invalid_assumption_error);
  EXPECT_THROW(z.data()->assumptions().clear(), invalid_assumption_error);
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  EXPECT_TRUE(is_positive(z));
  EXPECT_TRUE(is_positive(ez));
  EXPECT_TRUE(abs(ez) == ez);
}

TEST_F(AssumptionFixture, LateAssumptionOnUsedSymbolThrows) {
  using namespace numsim::tenscas;
  auto e = y + 1;
  EXPECT_FALSE(is_positive(e));
  EXPECT_SEALED(y.assumption(positive{}));
  EXPECT_FALSE(is_positive(y));
  EXPECT_FALSE(is_positive(e));
  EXPECT_FALSE(is_positive(y + 1));

  // a fact on an unused symbol is accepted and changes nothing here
  z.assumption(negative{});
  EXPECT_FALSE(is_positive(e));
}

TEST_F(AssumptionFixture, FactsConsumedByFoldsCannotBeWithdrawn) {
  using namespace numsim::tenscas;
  z.assumption(positive{});
  auto folded = abs(z);
  EXPECT_PRINT(folded, "z");
  EXPECT_THROW(remove_assumption(z, positive{}), invalid_assumption_error);
  EXPECT_THROW(remove_assumption(z, nonnegative{}), invalid_assumption_error);
  EXPECT_PRINT(folded, "z");
  EXPECT_TRUE(abs(z) == folded);
}

// A copy that is then mutated must not inherit facts derived for the source.
TEST_F(AssumptionFixture, MutatedCopyDoesNotInheritDerivedFacts) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  y.assumption(positive{});
  z.assumption(positive{});

  auto prod = x * y;
  ASSERT_TRUE(is_positive(prod));
  auto neg = prod * make_expression<scalar_constant>(-1);
  EXPECT_FALSE(is_positive(neg));
  EXPECT_TRUE(is_negative(neg));
  EXPECT_EQ(to_string(sign(neg)), "-1");

  auto sum = x + y;
  ASSERT_TRUE(is_positive(sum));
  auto diff = sum - z - z - z;
  EXPECT_FALSE(is_positive(diff));
  EXPECT_FALSE(is_negative(diff));
}

TEST_F(AssumptionFixture, ConstructionLeavesTheEpochAlone) {
  using namespace numsim::tenscas;
  auto const before = detail::current_assumption_epoch();
  auto [p, q] = make_scalar_variable("p", "q");
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  [[maybe_unused]] auto constructed_1 = make_expression<scalar_zero>();
  [[maybe_unused]] auto constructed_2 = make_expression<scalar_one>();
  [[maybe_unused]] auto constructed_3 = make_expression<scalar_constant>(3);
  [[maybe_unused]] auto constructed_4 = make_expression<scalar_constant>(-2.5);
  [[maybe_unused]] auto constructed_5 =
      make_expression<scalar_constant>(scalar_number{rational_t{1, 2}});
  [[maybe_unused]] auto constructed_6 = make_expression<identity_tensor>(3, 2);
  [[maybe_unused]] auto constructed_7 = make_expression<identity_tensor>(3, 4);
  [[maybe_unused]] auto constructed_8 = make_expression<tensor_zero>(3, 2);
  [[maybe_unused]] auto constructed_9 = make_expression<levi_civita_tensor>(3);
  [[maybe_unused]] auto constructed_10 =
      make_expression<tensor_to_scalar_zero>();
  [[maybe_unused]] auto constructed_11 =
      make_expression<tensor_to_scalar_one>();
  [[maybe_unused]] auto constructed_12 = P_sym(3);
  [[maybe_unused]] auto constructed_13 = P_vol(3);
  [[maybe_unused]] auto constructed_14 = P_devi(3);
  [[maybe_unused]] auto constructed_15 = trans(A * B);
  [[maybe_unused]] auto constructed_16 = inv(A + B);
  [[maybe_unused]] auto constructed_17 = sym(A) + dev(B);
  [[maybe_unused]] auto constructed_18 = trace(A) * det(B);
  [[maybe_unused]] auto constructed_19 = sin(p) * q + p * p;
  [[maybe_unused]] auto constructed_20 = diff(p * p * q, p);
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  // p and A are in use now: a late assertion throws and leaves the epoch
  EXPECT_SEALED(p.assumption(positive{}));
  EXPECT_SEALED(A.assumption(positive_definite{}));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  // a user assertion on an unused symbol still bumps it
  auto [r] = make_scalar_variable("r");
  r.assumption(positive{});
  EXPECT_NE(detail::current_assumption_epoch(), before);
}

TEST_F(AssumptionFixture, OddRejectedOnSymbolPinnedToZero) {
  using namespace numsim::tenscas;
  x.assumption(nonnegative{}, nonpositive{});
  EXPECT_THROW(x.assumption(odd{}), invalid_assumption_error);
  y.assumption(odd{});
  y.assumption(nonnegative{});
  EXPECT_THROW(y.assumption(nonpositive{}), invalid_assumption_error);
}

TEST_F(AssumptionFixture, OlderDerivedFactsRemainBelieved) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  auto e = x + x * x;
  ASSERT_TRUE(is_positive(e));
  y.assumption(negative{});
  EXPECT_TRUE(e.get().assumptions().contains(positive{}));
  EXPECT_FALSE(e.get().assumptions().data().empty());
  EXPECT_TRUE(is_positive(e));
}

TEST_F(AssumptionFixture, SymbolManagerAssignmentMustPreserveFacts) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  auto const before = detail::current_assumption_epoch();
  EXPECT_THROW(x.data()->assumptions() = numeric_assumption_manager{},
               invalid_assumption_error);
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  EXPECT_TRUE(is_positive(x));
  auto facts = x.get().assumptions();
  facts.insert(integer{});
  x.data()->assumptions() = facts;
  EXPECT_TRUE(is_integer(x));
  EXPECT_NE(detail::current_assumption_epoch(), before);
  auto e = x + 1;
  ASSERT_TRUE(is_positive(e));
  EXPECT_NO_THROW(x.data()->assumptions() = std::move(facts));
  EXPECT_THROW(x.data()->assumptions() = numeric_assumption_manager{},
               invalid_assumption_error);
  EXPECT_TRUE(is_positive(e));
}

TEST_F(AssumptionFixture, RawInsertedSymbolFactsSurviveUnrelatedAssertions) {
  using namespace numsim::tenscas;
  x.data()->assumptions().insert(positive{});
  ASSERT_TRUE(is_positive(x));
  y.assumption(negative{});
  EXPECT_TRUE(is_positive(x));
  EXPECT_TRUE(x.get().assumptions().contains(positive{}));
  EXPECT_TRUE(is_positive(x + 1));
  EXPECT_THROW(x.assumption(negative{}), invalid_assumption_error);
}

// The lazy inference (is_*) must agree with the eager one on sums.
TEST_F(AssumptionFixture, LazySumRuleMatchesEager) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  y.assumption(nonnegative{});
  EXPECT_TRUE(is_positive(x + y));
  EXPECT_TRUE(propagate_assumptions(x + y).contains(positive{}));

  z.assumption(negative{});
  auto w = std::get<0>(make_scalar_variable("w"));
  w.assumption(nonnegative{});
  auto radicand = -pow(z, 2) - w;
  EXPECT_TRUE(is_negative(radicand));
  EXPECT_FALSE(is_nonnegative(sqrt(radicand)));
  EXPECT_FALSE(is_real(sqrt(radicand)));
  EXPECT_TRUE(is_same<scalar_abs>(abs(sqrt(radicand))));
}

// A negative base has a real power only for an integer exponent.
TEST_F(AssumptionFixture, NegativeBaseNeedsProvablyIntegerExponent) {
  using namespace numsim::tenscas;
  x.assumption(negative{});
  y.assumption(real_tag{});
  z.assumption(integer{});
  EXPECT_FALSE(is_real(pow(x, y)));
  EXPECT_TRUE(is_real(pow(x, z)));
  EXPECT_TRUE(is_real(pow(x, make_expression<scalar_constant>(3))));
  EXPECT_FALSE(is_real(pow(x, make_expression<scalar_constant>(1.5))));
  EXPECT_TRUE(is_real(pow(x, make_expression<scalar_constant>(2.0))));
}

TEST_F(AssumptionFixture, EagerDerivedFactsCannotMissALateLeafFact) {
  using namespace numsim::tenscas;
  auto e = x + 1;
  EXPECT_FALSE(propagate_assumptions(e).contains(positive{}));
  EXPECT_SEALED(x.assumption(positive{}));
  EXPECT_FALSE(propagate_assumptions(e).contains(positive{}));
  y.assumption(negative{});
  EXPECT_FALSE(e.get().assumptions().contains(positive{}));
  EXPECT_FALSE(is_positive(e));
}

TEST_F(AssumptionFixture, MutableCoefficientDropsDerivedFacts) {
  using namespace numsim::tenscas;
  x.assumption(positive{});
  y.assumption(positive{});
  auto e = x * y;
  ASSERT_TRUE(is_positive(e));
  e.template get<scalar_mul>().set_coeff(make_expression<scalar_constant>(-1));
  EXPECT_FALSE(is_positive(e));
  EXPECT_TRUE(is_negative(e));
}

// The sign rules close partial operand sets and return closed sets.
TEST(SignRules, PartialOperandsAreClosed) {
  using namespace numsim::tenscas;
  numeric_assumption_manager pos, nonneg, none;
  pos.insert(positive{});
  nonneg.insert(nonnegative{});
  sign_rules::product p;
  p.account(pos);
  p.account(nonneg);
  auto const prod = p.result();
  EXPECT_TRUE(prod.contains(nonnegative{}));
  EXPECT_TRUE(prod.contains(real_tag{}));
  auto const mx = sign_rules::maximum(none, pos);
  EXPECT_TRUE(mx.contains(positive{}));
  EXPECT_TRUE(mx.contains(real_tag{}));
  auto const neg = sign_rules::negated(pos);
  EXPECT_TRUE(neg.contains(negative{}));
  EXPECT_TRUE(neg.contains(nonpositive{}));
  EXPECT_TRUE(neg.contains(real_tag{}));
}

// nonnegative^nonnegative ≥ 0 (0^0 = 1); a negative, unsigned or unknown
// exponent gives no sign.
TEST_F(AssumptionFixture, NonnegativePowerOfNonnegativeBase) {
  using namespace numsim::tenscas;
  auto [b, e, n, r] = make_scalar_variable("b", "e", "n", "r");
  b.assumption(nonnegative{});
  e.assumption(nonnegative{});
  n.assumption(negative{});
  r.assumption(real_tag{});
  EXPECT_TRUE(is_nonnegative(pow(b, e)));
  EXPECT_TRUE(is_real(pow(b, e)));
  EXPECT_FALSE(is_positive(pow(b, e)));
  EXPECT_FALSE(is_nonnegative(pow(b, n)));
  EXPECT_FALSE(is_nonnegative(pow(b, r)));
  EXPECT_FALSE(is_nonnegative(pow(b, x)));
}

// A whole double exponent has its parity: an even one gives a nonnegative
// power of any base, an odd one does not.
TEST_F(AssumptionFixture, WholeDoubleExponentHasItsParity) {
  using namespace numsim::tenscas;
  auto const c = [](double v) { return make_scalar_constant(v); };
  EXPECT_TRUE(is_nonnegative(pow(x, c(2.0))));
  EXPECT_TRUE(is_nonnegative(pow(x, c(-2.0))));
  EXPECT_TRUE(is_nonnegative(pow(x, c(4.0))));
  EXPECT_FALSE(is_nonnegative(pow(x, c(3.0))));
}

// A negative base to an odd integer power is negative.
TEST_F(AssumptionFixture, OddPowerOfNegativeBaseIsNegative) {
  using namespace numsim::tenscas;
  auto [n, m, k] = make_scalar_variable("n", "m", "k");
  n.assumption(negative{});
  m.assumption(nonpositive{});
  k.assumption(odd{});
  auto const c = [](auto v) { return make_scalar_constant(v); };
  EXPECT_TRUE(is_negative(pow(n, c(-1))));
  EXPECT_TRUE(is_negative(pow(n, c(3))));
  EXPECT_TRUE(is_negative(pow(n, c(3.0))));
  EXPECT_TRUE(is_negative(pow(n, k)));
  EXPECT_TRUE(is_positive(-pow(n, c(-1))));
  EXPECT_FALSE(is_negative(pow(n, c(2))));
  // a base that may be zero, an unknown sign or parity gives no strict sign
  EXPECT_FALSE(is_negative(pow(m, c(3))));
  EXPECT_FALSE(is_negative(pow(x, c(3))));
  EXPECT_FALSE(is_negative(pow(n, y)));
  // every double this large is even
  EXPECT_FALSE(is_negative(pow(n, c(1e300))));
}

// -k has the parity of k, so pow(n,-k) is signed like pow(n,k).
TEST_F(AssumptionFixture, NegatedOddExponentKeepsItsParity) {
  using namespace numsim::tenscas;
  auto [n, k] = make_scalar_variable("n", "k");
  n.assumption(negative{});
  k.assumption(odd{});
  auto const p = pow(n, -k);
  EXPECT_TRUE(is_negative(p));
  EXPECT_EQ(abs(p), -p);
  EXPECT_EQ(sign(p), -make_scalar_constant(1));
}

// An inf or nan base gets no sign from an odd exponent: the sum is nan.
TEST_F(AssumptionFixture, NonFiniteBaseOfOddPowerHasNoSign) {
  using namespace numsim::tenscas;
  auto [k] = make_scalar_variable("k");
  k.assumption(odd{});
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  auto const p = pow(-inf, k);
  EXPECT_FALSE(is_negative(p));
  EXPECT_FALSE(is_same<scalar_zero>(p + abs(p)));
}

// An inf or nan base gets no sign from any rule: pow - |pow| is nan.
TEST_F(AssumptionFixture, NonFiniteBaseOfPowerHasNoSign) {
  using namespace numsim::tenscas;
  auto [k] = make_scalar_variable("k");
  k.assumption(even{});
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  auto const nan =
      make_scalar_constant(std::numeric_limits<double>::quiet_NaN());
  for (auto const &p : {pow(inf, y), pow(-inf, k), pow(nan, k),
                        pow(inf + abs(x), y), pow(inf * x, k)}) {
    EXPECT_FALSE(is_positive(p)) << to_string(p);
    EXPECT_FALSE(is_nonnegative(p)) << to_string(p);
    EXPECT_FALSE(is_nonzero(p)) << to_string(p);
    EXPECT_FALSE(is_same<scalar_zero>(p - abs(p))) << to_string(p);
  }
}

// An inf or nan exponent gets no sign either: x^inf is inf for x > 1.
TEST_F(AssumptionFixture, NonFiniteExponentOfPowerHasNoSign) {
  using namespace numsim::tenscas;
  auto [p] = make_scalar_variable("p");
  p.assumption(positive{});
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  auto const nan =
      make_scalar_constant(std::numeric_limits<double>::quiet_NaN());
  for (auto const &q : {pow(p, inf), pow(p, -inf), pow(p, nan), pow(p, inf + y),
                        pow(p, inf * y), pow(abs(y), abs(y) + inf)}) {
    EXPECT_FALSE(is_positive(q)) << to_string(q);
    EXPECT_FALSE(is_nonnegative(q)) << to_string(q);
    EXPECT_FALSE(is_nonzero(q)) << to_string(q);
    EXPECT_FALSE(is_same<scalar_zero>(q - abs(q))) << to_string(q);
  }
}

#endif // SCALARASSUMPTIONTEST_H
