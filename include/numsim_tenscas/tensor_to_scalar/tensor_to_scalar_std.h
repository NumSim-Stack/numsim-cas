#ifndef TENSOR_TO_SCALAR_STD_H
#define TENSOR_TO_SCALAR_STD_H

#include <numsim_tenscas/tensor_to_scalar/simplifier/tensor_to_scalar_function_rules.h>
#include <numsim_tenscas/tensor_to_scalar/simplifier/tensor_to_scalar_simplifier_pow.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_assumption_inference.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_if_then_else.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_printer.h>
#include <optional>
#include <sstream>

namespace numsim::tenscas {

[[nodiscard]] inline auto
to_string(const expression_holder<tensor_to_scalar_expression> &expr) {
  std::stringstream ss;
  tensor_to_scalar_printer<std::stringstream> printer(ss);
  printer.apply(expr);
  return ss.str();
}

/// `expr` printed with the operands of sums and products in `order`.
[[nodiscard]] inline std::string
to_string(expression_holder<tensor_to_scalar_expression> const &expr,
          print_order const &order) {
  std::stringstream ss;
  tensor_to_scalar_printer<std::stringstream> printer(ss, order);
  printer.apply(expr);
  return ss.str();
}

namespace t2s_rules {
template <typename Fn, tensor_to_scalar_expr_holder Expr>
auto make_function(Expr &&expr);
} // namespace t2s_rules

namespace tensor_to_scalar_detail::simplifier {
// pow(lhs, rhs) of two numbers or wrapped scalars as one wrapped scalar;
// nothing for another operand. Declared here because pow below must see it
// and the operators header includes this one.
[[nodiscard]] std::optional<expression_holder<tensor_to_scalar_expression>>
wrapped_power(expression_holder<tensor_to_scalar_expression> const &lhs,
              expression_holder<tensor_to_scalar_expression> const &rhs);
// The scalar a number or a wrapped scalar stands for; invalid for another
// expression.
[[nodiscard]] expression_holder<scalar_expression>
wrapped_scalar(expression_holder<tensor_to_scalar_expression> const &e);
// pow(S, n) of a sum S that gives its sign or numeric content (sum_power of
// the product normal form).
[[nodiscard]] std::optional<expression_holder<tensor_to_scalar_expression>>
sum_power(expression_holder<tensor_to_scalar_expression> const &lhs,
          expression_holder<tensor_to_scalar_expression> const &rhs);
} // namespace tensor_to_scalar_detail::simplifier

// CONTRACT NOTE: `pow(x, -1)` of an operand that is not a wrapped scalar is
// deliberately NOT short-circuited to a dedicated reciprocal node. The
// tensor ÷ tensor_to_scalar operator (tensor_operators.h, see #147)
// implements division as `lhs × pow(rhs, -1)` and relies on the result
// being a regular `tensor_to_scalar_pow` node so the existing pow-of-pow
// flatten (`pow(pow(x, m), n) → pow(x, m*n)`) handles further composition.
// If you add a `pow(x, -1) → reciprocal_node` rule here, also update the
// div operator to construct that node directly, and update the lock-in
// tests in `tests/TensorToScalarDivOperatorTest.h::ResultShapeIsMulPow`
// and `DivByPowFlattensExponent`.
template <tensor_to_scalar_expr_holder ExprLHS,
          tensor_to_scalar_expr_holder ExprRHS>
[[nodiscard]] auto pow(ExprLHS &&expr_lhs, ExprRHS &&expr_rhs) {
  require_valid("pow", expr_lhs, expr_rhs);
  // pow(number, number) is the scalar power, before the identities, as there
  {
    using traits = domain_traits<tensor_to_scalar_expression>;
    if (traits::try_numeric(expr_lhs) && traits::try_numeric(expr_rhs))
      if (auto wrapped = tensor_to_scalar_detail::simplifier::wrapped_power(
              expr_lhs, expr_rhs))
        return std::move(*wrapped);
  }
  // pow(1, x) --> 1
  if (is_same<tensor_to_scalar_one>(expr_lhs))
    return make_expression<tensor_to_scalar_one>();

  // pow(x, 0) --> 1
  if (is_same<tensor_to_scalar_zero>(expr_rhs))
    return make_expression<tensor_to_scalar_one>();

  // pow(x, 1) --> x
  if (is_same<tensor_to_scalar_one>(expr_rhs))
    return std::forward<ExprLHS>(expr_lhs);

  // Check numeric 0/1 via try_numeric (catches scalar_wrapper constants)
  {
    using traits = domain_traits<tensor_to_scalar_expression>;
    auto rhs_val = traits::try_numeric(expr_rhs);
    if (rhs_val) {
      if (*rhs_val == scalar_number{0})
        return traits::make_constant(one_of_kind(*rhs_val));
      if (is_one(*rhs_val))
        return std::forward<ExprLHS>(expr_lhs);
    }
    // pow(1, x) --> 1 for the exact 1; pow(1.0, x) stays
    auto lhs_val = traits::try_numeric(expr_lhs);
    if (lhs_val && is_one(*lhs_val))
      return make_expression<tensor_to_scalar_one>();
    // a power of wrapped scalars is one wrapped scalar, as their sum and
    // product are
    if (auto wrapped = tensor_to_scalar_detail::simplifier::wrapped_power(
            expr_lhs, expr_rhs))
      return std::move(*wrapped);
    // an integer power of a sum takes its sign and numeric content out
    if (auto p =
            tensor_to_scalar_detail::simplifier::sum_power(expr_lhs, expr_rhs))
      return std::move(*p);
  }

  // Full simplification via visitor dispatch
  auto &_lhs{expr_lhs.template get<tensor_to_scalar_visitable_t>()};
  tensor_to_scalar_detail::simplifier::pow_base visitor(
      std::forward<ExprLHS>(expr_lhs), std::forward<ExprRHS>(expr_rhs));
  auto result = _lhs.accept(visitor);
  // pow(e, 1/2) is spelled sqrt(e) (docs/canonical-spellings.md).
  using view = detail::power_view<domain_traits<tensor_to_scalar_expression>>;
  if (is_same<tensor_to_scalar_pow>(result) &&
      view::is_half(result.template get<tensor_to_scalar_pow>().expr_rhs()))
    result = t2s_rules::make_function<detail::fn_sqrt>(
        result.template get<tensor_to_scalar_pow>().expr_lhs());
  // stored for direct reads of the facts; the result may be an operand
  infer_assumptions(result);
  return result;
}

template <tensor_to_scalar_expr_holder ExprLHS, typename ExprRHS>
requires detail::cas_number<ExprRHS>
[[nodiscard]] auto pow(ExprLHS &&expr_lhs, ExprRHS &&expr_rhs) {
  auto constant{domain_traits<tensor_to_scalar_expression>::from_scalar(
      make_scalar_constant(std::remove_cvref_t<ExprRHS>(expr_rhs)))};
  return pow(std::forward<ExprLHS>(expr_lhs), std::move(constant));
}

template <tensor_to_scalar_expr_holder ExprLHS, typename ExprRHS>
requires detail::cas_number<ExprRHS>
[[nodiscard]] auto pow(ExprLHS const &expr_lhs, ExprRHS &&expr_rhs) {
  auto constant{domain_traits<tensor_to_scalar_expression>::from_scalar(
      make_scalar_constant(std::remove_cvref_t<ExprRHS>(expr_rhs)))};
  return pow(expr_lhs, std::move(constant));
}

template <tensor_to_scalar_expr_holder ExprLHS, scalar_expr_holder ExprRHS>
[[nodiscard]] auto pow(ExprLHS &&expr_lhs, ExprRHS &&expr_rhs) {
  require_valid("pow", expr_lhs, expr_rhs);
  return pow(std::forward<ExprLHS>(expr_lhs),
             domain_traits<tensor_to_scalar_expression>::from_scalar(
                 std::forward<ExprRHS>(expr_rhs)));
}

namespace t2s_rules {
// Fn(e): the first rule of Fn that fires, otherwise the node.
template <typename Fn, tensor_to_scalar_expr_holder Expr>
auto make_function(Expr &&expr) {
  require_valid(Fn::name.data(), expr);
  if (auto r = fold<Fn>(expr))
    return *r;
  return make_expression<detail::function_node<traits, Fn>>(
      std::forward<Expr>(expr));
}
} // namespace t2s_rules

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto log(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_log>(std::forward<Expr>(expr));
}

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto exp(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_exp>(std::forward<Expr>(expr));
}

// sqrt(e) is pow(e,1/2): the power is simplified, and a power that stays is
// the sqrt node (docs/canonical-spellings.md). A double radicand takes the
// function rules, which fold it to the double root inside the domain.
template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto sqrt(Expr &&expr) {
  require_valid("sqrt", expr);
  if (auto const v =
          domain_traits<tensor_to_scalar_expression>::try_numeric(expr);
      v && !is_exact(*v))
    return t2s_rules::make_function<detail::fn_sqrt>(std::forward<Expr>(expr));
  return pow(std::forward<Expr>(expr),
             make_scalar_constant(scalar_number{1, 2}));
}

namespace tensor_to_scalar_detail {
[[nodiscard]] inline expression_holder<tensor_to_scalar_expression>
t2s_constant(scalar_number const &v) {
  return domain_traits<tensor_to_scalar_expression>::from_scalar(
      make_scalar_constant(v));
}
} // namespace tensor_to_scalar_detail

// log10 is a composition of log and differentiates through it.
template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto log10(Expr &&expr) {
  auto log_ten = make_expression<tensor_to_scalar_log>(
      tensor_to_scalar_detail::t2s_constant(scalar_number{10}));
  return log(std::forward<Expr>(expr)) / std::move(log_ten);
}

// sinh, cosh and tanh are nodes: the compositions of exp lose digits near
// their zero and overflow early.
template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto sinh(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_sinh>(std::forward<Expr>(expr));
}

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto cosh(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_cosh>(std::forward<Expr>(expr));
}

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto tanh(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_tanh>(std::forward<Expr>(expr));
}

// asinh, acosh and atanh are nodes: the compositions of log and sqrt lose
// digits near their zero, and acosh overflows above 1e154.
template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto asinh(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_asinh>(std::forward<Expr>(expr));
}

// sqrt(g^2 + 1) as a node evaluated by std::hypot(g, 1); see scalar hypot1.
template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto hypot1(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_hypot1>(std::forward<Expr>(expr));
}

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto acosh(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_acosh>(std::forward<Expr>(expr));
}

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto atanh(Expr &&expr) {
  return t2s_rules::make_function<detail::fn_atanh>(std::forward<Expr>(expr));
}

// ─── if_then_else (#135 / #210) ────────────────────────────────────────
// Piecewise t2s selection: cond != 0 ? then : else. The condition lives
// in the t2s domain (typically a comparison built from tensor
// invariants — e.g. `trace(A) > 0`). All three operands are t2s.
//
// Construction-time simplifications (mirroring scalar_if_then_else):
//   if_then_else(t2s_zero, a, b) → b
//   if_then_else(t2s_one, a, b)  → a
//   if_then_else(NaN, a, b) → NaN
//   if_then_else(cond, a, a) → a   (then and else identical)
template <tensor_to_scalar_expr_holder Cond, tensor_to_scalar_expr_holder Then,
          tensor_to_scalar_expr_holder Else>
[[nodiscard]] auto if_then_else(Cond &&cond, Then &&then_expr,
                                Else &&else_expr) {
  require_valid("if_then_else", cond, then_expr, else_expr);
  if (is_same<tensor_to_scalar_zero>(cond))
    return std::forward<Else>(else_expr);
  if (is_same<tensor_to_scalar_one>(cond))
    return std::forward<Then>(then_expr);
  // A NaN condition picks no branch: the result is NaN.
  if (detail::is_nan_form<domain_traits<tensor_to_scalar_expression>>(cond))
    return expression_holder<tensor_to_scalar_expression>{
        std::forward<Cond>(cond)};
  // Identical branches collapse regardless of cond
  if (then_expr == else_expr)
    return std::forward<Then>(then_expr);
  return make_expression<tensor_to_scalar_if_then_else>(
      std::forward<Cond>(cond), std::forward<Then>(then_expr),
      std::forward<Else>(else_expr));
}

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_STD_H
