#ifndef INVALIDHOLDERTEST_H
#define INVALIDHOLDERTEST_H

#include "cas_test_helpers.h"
#include "numsim_tenscas/core/contains_expression.h"
#include "numsim_tenscas/core/substitute.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/scalar_latex_io.h"
#include "numsim_tenscas/scalar/simplifier/scalar_function_simplifier.h"
#include "numsim_tenscas/scalar/visitors/scalar_limit_visitor.h"
#include "numsim_tenscas/scalar/visitors/scalar_substitution.h"
#include "numsim_tenscas/tensor/simplifier/tensor_projector_simplifier.h"
#include "numsim_tenscas/tensor/tensor_latex_io.h"
#include "numsim_tenscas/tensor/visitors/tensor_substitution.h"
#include "numsim_tenscas/tensor_to_scalar/tensor_to_scalar_latex_io.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_limit_visitor.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h"
#include "gtest/gtest.h"

namespace numsim::tenscas {

// A default-constructed holder must be rejected by every computational entry
// point, in every domain, instead of yielding a plausible result.
struct InvalidHolderFixture : ::testing::Test {
  expression_holder<scalar_expression> s;
  expression_holder<tensor_expression> t;
  expression_holder<tensor_to_scalar_expression> u;
  expression_holder<scalar_expression> x = make_expression<scalar>("x");
  expression_holder<tensor_expression> A = make_expression<tensor>("A", 3, 2);
};

TEST_F(InvalidHolderFixture, EvaluatorsThrow) {
  scalar_evaluator<double> se;
  tensor_evaluator<double> te;
  tensor_to_scalar_evaluator<double> ue;
  EXPECT_THROW((void)se.apply(s), invalid_expression_error);
  EXPECT_THROW((void)te.apply(t), invalid_expression_error);
  EXPECT_THROW((void)ue.apply(u), invalid_expression_error);
}

TEST_F(InvalidHolderFixture, DiffThrowsOnEitherOperand) {
  EXPECT_THROW((void)diff(s, x), invalid_expression_error);
  EXPECT_THROW((void)diff(t, A), invalid_expression_error);
  EXPECT_THROW((void)diff(u, A), invalid_expression_error);
  EXPECT_THROW((void)diff(t, x), invalid_expression_error);
  EXPECT_THROW((void)diff(u, x), invalid_expression_error);
  EXPECT_THROW((void)diff(x, s), invalid_expression_error);
  EXPECT_THROW((void)diff(A, t), invalid_expression_error);
  EXPECT_THROW((void)diff(trace(A), t), invalid_expression_error);
  EXPECT_THROW((void)diff(A, s), invalid_expression_error);
  EXPECT_THROW((void)diff(trace(A), s), invalid_expression_error);
}

TEST_F(InvalidHolderFixture, SubstituteThrowsOnAnyOperand) {
  EXPECT_THROW((void)substitute(s, x, x), invalid_expression_error);
  EXPECT_THROW((void)substitute(t, A, A), invalid_expression_error);
  EXPECT_THROW((void)substitute(u, A, A), invalid_expression_error);
  EXPECT_THROW((void)substitute(x, s, x), invalid_expression_error);
  EXPECT_THROW((void)substitute(x, x, s), invalid_expression_error);
  EXPECT_THROW((void)substitute(A, t, A), invalid_expression_error);
  EXPECT_THROW((void)substitute(A, A, t), invalid_expression_error);
  EXPECT_THROW((void)substitute(trace(A), t, A), invalid_expression_error);
  EXPECT_THROW((void)substitute(trace(A), A, t), invalid_expression_error);
}

TEST_F(InvalidHolderFixture, RebuildVisitorsThrow) {
  EXPECT_THROW((void)scalar_function_simplifier().apply(s),
               invalid_expression_error);
  EXPECT_THROW((void)tensor_projector_simplifier().apply(t),
               invalid_expression_error);
  EXPECT_THROW((void)scalar_rebuild_visitor().apply(s),
               invalid_expression_error);
  EXPECT_THROW((void)tensor_rebuild_visitor().apply(t),
               invalid_expression_error);
  EXPECT_THROW((void)tensor_to_scalar_rebuild_visitor().apply(u),
               invalid_expression_error);
  EXPECT_THROW((void)scalar_substitution(x, x).apply(s),
               invalid_expression_error);
  EXPECT_THROW((void)tensor_substitution<tensor_expression>(A, A).apply(t),
               invalid_expression_error);
  EXPECT_THROW(
      (void)tensor_to_scalar_substitution<tensor_expression>(A, A).apply(u),
      invalid_expression_error);
}

// Only the outermost call is an entry point: a visitor stays usable after a
// rejected call, and an unset n-ary coefficient is not an error.
TEST_F(InvalidHolderFixture, RebuildVisitorsStillRebuild) {
  scalar_function_simplifier simplifier;
  EXPECT_THROW((void)simplifier.apply(s), invalid_expression_error);
  auto y = make_expression<scalar>("y");
  auto sum = x + y;
  ASSERT_FALSE(sum.get<scalar_add>().coeff().is_valid());
  EXPECT_EQ(simplifier.apply(sum), sum);
  EXPECT_THROW((void)simplifier.apply(s), invalid_expression_error);
  auto B = make_expression<tensor>("B", 3, 2);
  EXPECT_EQ(tensor_projector_simplifier().apply(A + B), A + B);
  EXPECT_EQ(tensor_to_scalar_rebuild_visitor().apply(trace(A) + det(A)),
            trace(A) + det(A));
}

TEST_F(InvalidHolderFixture, LimitsThrow) {
  scalar_limit_visitor sv(x, limit_target{limit_target::point::zero_plus});
  EXPECT_THROW((void)sv.apply(s), invalid_expression_error);
  auto tr = trace(A);
  tensor_to_scalar_limit_visitor uv(
      tr, limit_target{limit_target::point::zero_plus});
  EXPECT_THROW((void)uv.apply(u), invalid_expression_error);
}

TEST_F(InvalidHolderFixture, ContainsThrowsOnInvalidHaystack) {
  EXPECT_THROW((void)contains_symbol(s), invalid_expression_error);
  EXPECT_THROW((void)contains_expression(s, x), invalid_expression_error);
  EXPECT_THROW((void)contains_expression(t, A), invalid_expression_error);
  EXPECT_THROW((void)depends_on_tensor(u, A), invalid_expression_error);
  EXPECT_THROW((void)contains_expression(x, s), invalid_expression_error);
}

TEST_F(InvalidHolderFixture, AssumptionQueriesThrow) {
  EXPECT_THROW((void)is_positive(s), invalid_expression_error);
  EXPECT_THROW((void)is_negative(s), invalid_expression_error);
  EXPECT_THROW((void)is_nonzero(s), invalid_expression_error);
  EXPECT_THROW((void)is_real(s), invalid_expression_error);
  EXPECT_THROW((void)is_symmetric(t), invalid_expression_error);
  EXPECT_THROW((void)is_orthogonal(t), invalid_expression_error);
}

// Printing is a diagnostic path: an invalid holder renders as a marked
// sentinel rather than throwing, so a null child inside a larger expression
// shows up exactly where it is.
TEST_F(InvalidHolderFixture, PrintersRenderSentinel) {
  EXPECT_EQ(to_string(s), "<invalid>");
  EXPECT_EQ(to_string(t), "<invalid>");
  EXPECT_EQ(to_string(u), "<invalid>");
  EXPECT_EQ(to_latex(s), "<invalid>");
  EXPECT_EQ(to_latex(t), "<invalid>");
  EXPECT_EQ(to_latex(u), "<invalid>");
  std::ostringstream os;
  os << s;
  EXPECT_EQ(os.str(), "<invalid>");
  // a null child is reported in place
  auto node = make_expression<scalar_sin>(s);
  EXPECT_EQ(to_string(node), "sin(<invalid>)");
}

// The wrong-type downcast is checked in every build, not only under assert.
TEST_F(InvalidHolderFixture, WrongTypeGetThrows) {
  EXPECT_THROW((void)x.get<scalar_sin>(), internal_error);
  EXPECT_THROW((void)A.get<tensor_negative>(), internal_error);
  EXPECT_NO_THROW((void)x.get<scalar>());
  EXPECT_NO_THROW((void)x.get<scalar_visitable_t>());
}

// Every factory rejects a null operand instead of dereferencing it or building
// a node around it.
TEST_F(InvalidHolderFixture, FactoriesRejectNullHolders) {
  auto trA = trace(A);
  auto const rejected = [](auto &&call) {
    try {
      (void)call();
    } catch (invalid_expression_error const &) {
      return true;
    }
    return false;
  };
  EXPECT_TRUE(rejected([&] { return abs(s); }));
  EXPECT_TRUE(rejected([&] { return sign(s); }));
  EXPECT_TRUE(rejected([&] { return sin(s); }));
  EXPECT_TRUE(rejected([&] { return cos(s); }));
  EXPECT_TRUE(rejected([&] { return tan(s); }));
  EXPECT_TRUE(rejected([&] { return asin(s); }));
  EXPECT_TRUE(rejected([&] { return acos(s); }));
  EXPECT_TRUE(rejected([&] { return atan(s); }));
  EXPECT_TRUE(rejected([&] { return sinh(s); }));
  EXPECT_TRUE(rejected([&] { return cosh(s); }));
  EXPECT_TRUE(rejected([&] { return tanh(s); }));
  EXPECT_TRUE(rejected([&] { return asinh(s); }));
  EXPECT_TRUE(rejected([&] { return acosh(s); }));
  EXPECT_TRUE(rejected([&] { return atanh(s); }));
  EXPECT_TRUE(rejected([&] { return hypot1(s); }));
  EXPECT_TRUE(rejected([&] { return exp(s); }));
  EXPECT_TRUE(rejected([&] { return log(s); }));
  EXPECT_TRUE(rejected([&] { return log10(s); }));
  EXPECT_TRUE(rejected([&] { return sqrt(s); }));
  EXPECT_TRUE(rejected([&] { return make_scalar_named_expression("f", s); }));
  EXPECT_TRUE(rejected([&] { return exp(u); }));
  EXPECT_TRUE(rejected([&] { return log(u); }));
  EXPECT_TRUE(rejected([&] { return sqrt(u); }));
  EXPECT_TRUE(rejected([&] { return trace(t); }));
  EXPECT_TRUE(rejected([&] { return norm(t); }));
  EXPECT_TRUE(rejected([&] { return det(t); }));
  EXPECT_TRUE(rejected([&] { return pow(A, s); }));
  EXPECT_TRUE(rejected([&] { return s * A; }));
  EXPECT_TRUE(rejected([&] { return A * s; }));
  EXPECT_TRUE(rejected([&] { return x * t; }));
  EXPECT_TRUE(rejected([&] { return t * x; }));
  EXPECT_TRUE(rejected([&] { return u * A; }));
  EXPECT_TRUE(rejected([&] { return A * u; }));
  EXPECT_TRUE(rejected([&] { return trA * t; }));
  EXPECT_TRUE(rejected([&] { return s * trA; }));
  EXPECT_TRUE(rejected([&] { return trA * s; }));
  EXPECT_TRUE(rejected([&] { return s / trA; }));
  EXPECT_TRUE(rejected([&] { return trA / s; }));
  EXPECT_TRUE(rejected([&] { return s + trA; }));
  EXPECT_TRUE(rejected([&] { return trA + s; }));
  EXPECT_TRUE(rejected([&] { return s - trA; }));
  EXPECT_TRUE(rejected([&] { return trA - s; }));
  EXPECT_TRUE(rejected([&] { return s * u; }));
  EXPECT_TRUE(rejected([&] { return u * s; }));
  EXPECT_TRUE(rejected([&] { return pow(trA, s); }));
  EXPECT_TRUE(rejected([&] { return pow(u, s); }));
  EXPECT_TRUE(rejected([&] { return pow(u, 2); }));
  // A fold must not hide the invalid operand.
  auto zero = make_expression<tensor_zero>(3, 2);
  auto s_zero = get_scalar_zero();
  auto one = get_scalar_one();
  auto t2s_zero = make_expression<tensor_to_scalar_zero>();
  auto t2s_one = make_expression<tensor_to_scalar_one>();
  EXPECT_TRUE(rejected([&] { return zero * s; }));
  EXPECT_TRUE(rejected([&] { return zero * u; }));
  EXPECT_TRUE(rejected([&] { return zero / s; }));
  EXPECT_TRUE(rejected([&] { return zero / u; }));
  EXPECT_TRUE(rejected([&] { return t / one; }));
  EXPECT_TRUE(rejected([&] { return t / t2s_one; }));
  EXPECT_TRUE(rejected([&] { return A / u; }));
  EXPECT_TRUE(rejected([&] { return s_zero * s; }));
  EXPECT_TRUE(rejected([&] { return s_zero / s; }));
  EXPECT_TRUE(rejected([&] { return s_zero + s; }));
  EXPECT_TRUE(rejected([&] { return one * s; }));
  EXPECT_TRUE(rejected([&] { return s / one; }));
  EXPECT_TRUE(rejected([&] { return t2s_zero * s; }));
  EXPECT_TRUE(rejected([&] { return t2s_zero * u; }));
  EXPECT_TRUE(rejected([&] { return t2s_zero + u; }));
  EXPECT_TRUE(rejected([&] { return t2s_one * s; }));
  EXPECT_TRUE(rejected([&] { return t2s_one * u; }));
  EXPECT_TRUE(rejected([&] { return pow(u, t2s_zero); }));
  EXPECT_TRUE(rejected([&] { return pow(u, t2s_one); }));
  EXPECT_TRUE(rejected([&] { return pow(t2s_one, u); }));
  EXPECT_TRUE(rejected([&] { return pow(t2s_one, s); }));
}

// Unary minus rejects a null operand in every domain, like the binary
// operators; it must not turn it into a zero.
TEST_F(InvalidHolderFixture, NegationRejectsNullHolders) {
  EXPECT_THROW((void)(-s), invalid_expression_error);
  EXPECT_THROW((void)(-t), invalid_expression_error);
  EXPECT_THROW((void)(-u), invalid_expression_error);
}

// det reports a null operand the way trace and norm do, under its own name.
TEST_F(InvalidHolderFixture, DetNamesItselfLikeTraceAndNorm) {
  auto const message = [](auto &&call) -> std::string {
    try {
      (void)call();
    } catch (invalid_expression_error const &e) {
      return e.what();
    }
    return "<no error>";
  };
  std::string const trace_message = message([&] { return trace(t); });
  ASSERT_TRUE(trace_message.starts_with("trace: ")) << trace_message;
  std::string const tail = trace_message.substr(5);
  EXPECT_EQ(message([&] { return norm(t); }), "norm" + tail);
  EXPECT_EQ(message([&] { return det(t); }), "det" + tail);
}

// The scalar factories and the checked downcast reject a null holder.
TEST_F(InvalidHolderFixture, ScalarFactoriesRejectNullHolders) {
  auto y = make_expression<scalar>("y");
  ASSERT_FALSE(s.is_valid());
  EXPECT_THROW((void)pow(s, x), invalid_expression_error);
  EXPECT_THROW((void)pow(x, s), invalid_expression_error);
  EXPECT_THROW((void)max(s, x), invalid_expression_error);
  EXPECT_THROW((void)min(x, s), invalid_expression_error);
  EXPECT_THROW((void)gt(s, x), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(s, x, y), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(x, s, y), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(x, y, s), invalid_expression_error);
  EXPECT_FALSE(is_same_r<scalar>(s).has_value());
}

// if_then_else rejects a null condition or branch in the tensor domains too.
TEST_F(InvalidHolderFixture, IfThenElseRejectsNullHolders) {
  auto B = make_expression<tensor>("B", 3, 2);
  auto trA = trace(A);
  auto detA = det(A);
  EXPECT_THROW((void)if_then_else(s, A, B), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(x, t, B), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(x, A, t), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(u, A, B), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(trA, t, B), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(u, trA, detA), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(trA, u, detA), invalid_expression_error);
  EXPECT_THROW((void)if_then_else(trA, detA, u), invalid_expression_error);
}

// Inserting an invalid holder into a sum throws and names the step, in every
// domain, instead of dropping the term; the sum is left as it was.
TEST_F(InvalidHolderFixture, SignedInsertIntoASumThrows) {
  auto const expect_throw = [](auto sum, auto const &is_zero) {
    auto &tree = sum.template get<
        typename domain_traits<typename decltype(sum)::expr_type>::add_type>();
    auto const before = to_string(sum);
    try {
      add_insert_signed(tree, decltype(sum){}, is_zero);
      ADD_FAILURE() << "no throw for an invalid entry into " << before;
    } catch (invalid_expression_error const &e) {
      EXPECT_NE(std::string(e.what()).find("add_insert_signed"),
                std::string::npos)
          << e.what();
    }
    EXPECT_EQ(to_string(sum), before);
  };
  auto y = make_expression<scalar>("y");
  expect_throw(x + sin(y),
               [](auto const &e) { return is_same<scalar_zero>(e); });
  expect_throw(trace(A) + det(A),
               [](auto const &e) { return is_same<tensor_to_scalar_zero>(e); });
  expect_throw(A + trans(A),
               [](auto const &e) { return is_same<tensor_zero>(e); });
  // the domain-generic entry point of the simplifiers
  auto sum = x + sin(y);
  EXPECT_THROW(detail::insert_signed<domain_traits<scalar_expression>>(
                   sum.get<scalar_add>(), s),
               invalid_expression_error);
}

} // namespace numsim::tenscas

#endif // INVALIDHOLDERTEST_H
