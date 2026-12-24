#ifndef TENSOR_TO_SCALAR_STD_H
#define TENSOR_TO_SCALAR_STD_H

#include <numsim_cas/tensor_to_scalar/simplifier/tensor_to_scalar_function_rules.h>
#include <numsim_cas/tensor_to_scalar/simplifier/tensor_to_scalar_simplifier_pow.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_expression.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_if_then_else.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_printer.h>
#include <sstream>

namespace numsim::cas {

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

// CONTRACT NOTE: `pow(x, -1)` is deliberately NOT short-circuited to a
// dedicated reciprocal node. The tensor ÷ tensor_to_scalar operator
// (tensor_operators.h, see #147) implements division as
// `lhs × pow(rhs, -1)` and relies on the result being a regular
// `tensor_to_scalar_pow` node so the existing pow-of-pow flatten
// (`pow(pow(x, m), n) → pow(x, m*n)`) handles further composition. If
// you add a `pow(x, -1) → reciprocal_node` rule here, also update the
// div operator to construct that node directly, and update the lock-in
// tests in `tests/TensorToScalarDivOperatorTest.h::ResultShapeIsMulPow`
// and `DivByPowFlattensExponent`.
template <tensor_to_scalar_expr_holder ExprLHS,
          tensor_to_scalar_expr_holder ExprRHS>
[[nodiscard]] auto pow(ExprLHS &&expr_lhs, ExprRHS &&expr_rhs) {
  require_valid("pow", expr_lhs, expr_rhs);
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
        return make_expression<tensor_to_scalar_one>();
      if (*rhs_val == scalar_number{1})
        return std::forward<ExprLHS>(expr_lhs);
    }
    auto lhs_val = traits::try_numeric(expr_lhs);
    if (lhs_val && *lhs_val == scalar_number{1})
      return make_expression<tensor_to_scalar_one>();
    // an integer power is even or odd in a sum whose sign is taken out
    if (auto const n = detail::integer_exponent<traits>(expr_rhs))
      if (auto const s = detail::flipped_sum<traits>(expr_lhs)) {
        auto p = pow(*s, expr_rhs);
        return *n % 2 == 0 ? p : -p;
      }
  }

  // #260 — snapshot sign tags before forwarding (visitor may move them).
  const auto base_tags = positivity::read(expr_lhs);
  const auto exp_tags = positivity::read(expr_rhs);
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
  positivity::propagate_pow(base_tags, exp_tags, result);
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
// the sqrt node (docs/canonical-spellings.md). A double radicand keeps the
// function rules: a double argument gives no exact result.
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
t2s_constant(scalar_number v) {
  return domain_traits<tensor_to_scalar_expression>::from_scalar(
      make_scalar_constant(v));
}
} // namespace tensor_to_scalar_detail

// log10, sinh, cosh and tanh are compositions of log/exp and differentiate
// through them.
template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto log10(Expr &&expr) {
  auto log_ten = make_expression<tensor_to_scalar_log>(
      tensor_to_scalar_detail::t2s_constant(scalar_number{10}));
  return log(std::forward<Expr>(expr)) / std::move(log_ten);
}

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto sinh(Expr const &expr) {
  if (auto r = t2s_rules::try_value_at_zero(expr, 0))
    return *r;
  auto two = tensor_to_scalar_detail::t2s_constant(scalar_number{2});
  return (exp(expr) - exp(-expr)) / std::move(two);
}

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto cosh(Expr const &expr) {
  if (auto r = t2s_rules::try_value_at_zero(expr, 1))
    return *r;
  if (is_same<tensor_to_scalar_negative>(expr))
    return cosh(expr.template get<tensor_to_scalar_negative>().expr());
  auto two = tensor_to_scalar_detail::t2s_constant(scalar_number{2});
  return (exp(expr) + exp(-expr)) / std::move(two);
}

template <tensor_to_scalar_expr_holder Expr>
[[nodiscard]] auto tanh(Expr const &expr) {
  if (auto r = t2s_rules::try_value_at_zero(expr, 0))
    return *r;
  if (is_same<tensor_to_scalar_negative>(expr))
    return -tanh(expr.template get<tensor_to_scalar_negative>().expr());
  // 2 / (1 + exp(-2x)) - 1: a single exp term, so diff() never inserts a
  // shared exp child twice into one add, and the derivative is one product
  // that saturates for large x instead of cancelling two big terms.
  auto two = tensor_to_scalar_detail::t2s_constant(scalar_number{2});
  auto minus_two = tensor_to_scalar_detail::t2s_constant(scalar_number{-2});
  auto den = make_expression<tensor_to_scalar_one>() +
             exp(std::move(minus_two) * expr);
  return std::move(two) / std::move(den) -
         make_expression<tensor_to_scalar_one>();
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
  // Identical branches collapse regardless of cond
  if (then_expr == else_expr)
    return std::forward<Then>(then_expr);
  return make_expression<tensor_to_scalar_if_then_else>(
      std::forward<Cond>(cond), std::forward<Then>(then_expr),
      std::forward<Else>(else_expr));
}

} // namespace numsim::cas

#endif // TENSOR_TO_SCALAR_STD_H
