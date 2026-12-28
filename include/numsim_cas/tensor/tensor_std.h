#ifndef TENSOR_STD_H
#define TENSOR_STD_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/scalar/scalar_constant.h>
#include <numsim_cas/scalar/scalar_constant_recognition.h>
#include <numsim_cas/scalar/scalar_one.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_zero.h>
#include <numsim_cas/tensor/identity_tensor.h>
#include <numsim_cas/tensor/levi_civita_tensor.h>
#include <numsim_cas/tensor/simplifier/tensor_function_rules.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_if_then_else_scalar.h>
#include <numsim_cas/tensor/tensor_if_then_else_t2s.h>
#include <numsim_cas/tensor/tensor_shape_validation.h>
#include <numsim_cas/tensor/tensor_zero.h>
#include <numsim_cas/tensor/visitors/tensor_printer.h>
#include <numsim_cas/tensor/wrappers/tensor_pow.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_one.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_zero.h>
#include <optional>
#include <sstream>

// namespace std {
namespace numsim::cas {

[[nodiscard]] inline auto to_string(
    numsim::cas::expression_holder<numsim::cas::tensor_expression> &&expr) {
  std::stringstream ss;
  numsim::cas::tensor_printer<std::stringstream> printer(ss);
  printer.apply(expr);
  return ss.str();
}

[[nodiscard]] inline auto
to_string(numsim::cas::expression_holder<numsim::cas::tensor_expression> const
              &expr) {
  std::stringstream ss;
  numsim::cas::tensor_printer<std::stringstream> printer(ss);
  printer.apply(expr);
  return ss.str();
}

/// `expr` printed with the operands of sums in `order`.
[[nodiscard]] inline std::string
to_string(expression_holder<tensor_expression> const &expr,
          print_order const &order) {
  std::stringstream ss;
  tensor_printer<std::stringstream> printer(ss, order);
  printer.apply(expr);
  return ss.str();
}

namespace tensor_detail::simplifier {
// pow(B,n) with the sign, scalar and tensor-to-scalar factors of B moved out,
// pow(s*A,n) = pow(s,n)*pow(A,n) and pow(-A,2) = pow(A,2), for an integer
// constant n; nullopt otherwise, if B has none or if pow(s,n) under- or
// overflows.
[[nodiscard]] std::optional<expression_holder<tensor_expression>>
factor_out_of_power(expression_holder<tensor_expression> const &base,
                    expression_holder<scalar_expression> const &exponent);

// pow(S,n) of a sum S holding kept zeros, for an integer constant n:
// pow(R,n) of the rest R plus the kept zeros; nullopt otherwise.
[[nodiscard]] std::optional<expression_holder<tensor_expression>>
kept_zero_terms_of_power(expression_holder<tensor_expression> const &base,
                         expression_holder<scalar_expression> const &exponent);

// pow(A, z) of a zero z, the identity times the one of z's kind (I, or 1.0*I
// for a double zero), plus z*A, which keeps A where it may not be dropped.
[[nodiscard]] expression_holder<tensor_expression>
zero_power(expression_holder<tensor_expression> const &base,
           expression_holder<scalar_expression> const &zero);
} // namespace tensor_detail::simplifier

template <tensor_expr_holder ExprLHS, scalar_expr_holder ExprRHS>
[[nodiscard]] auto pow(ExprLHS &&expr_lhs, ExprRHS &&expr_rhs) {
  require_valid("pow", expr_lhs, expr_rhs);
  // Matrix powers are rank-2 only; the evaluator's repeated contraction
  // and the diff kernels are meaningless for other ranks (#350).
  if (expr_lhs.get().rank() != 2) {
    throw invalid_expression_error(
        "pow: tensor operand must be rank 2 (got rank " +
        std::to_string(expr_lhs.get().rank()) + ")");
  }
  // Non-integer constant exponents have no matrix-power meaning here;
  // isotropic tensor functions (#227) cover fractional powers (#350).
  {
    // strip any depth of negation before the literal check, matching
    // try_int_constant's own recursion (round-2 review on #350)
    expression_holder<scalar_expression> probe{expr_rhs};
    while (is_same<scalar_negative>(probe)) {
      probe = probe.template get<scalar_negative>().expr();
    }
    if (is_same<scalar_constant>(probe) && !try_int_constant(expr_rhs)) {
      throw invalid_expression_error("pow: tensor exponent must be an integer "
                                     "constant whose magnitude fits int64");
    }
  }
  // pow(A, 0) → identity, times 1.0 for pow(A, 0.0); I+0*inv(A) keeps A.
  // First, so that no other rule drops A: pow(pow(A,-1),0) is I+0*pow(A,-1)
  // and pow(0, 0) is I. A power of a symbolic exponent stays a node (#576).
  if (is_constant_zero(expr_rhs) &&
      !(is_same<tensor_pow>(expr_lhs) &&
        !try_int_constant(expr_lhs.template get<tensor_pow>().expr_rhs())))
    return tensor_detail::simplifier::zero_power(expr_lhs, expr_rhs);
  // pow(0, n) → 0
  if (is_same<tensor_zero>(expr_lhs))
    return make_expression<tensor_zero>(expr_lhs.get().dim(),
                                        expr_lhs.get().rank());
  // CONTRACT NOTE (#576): keep symbolic intermediate exponents visible to
  // tensor_evaluator's integer gate. Integer assumptions do not constrain
  // runtime bindings. The same restriction applies to exponent addition in
  // tensor_simplifier_mul.cpp.
  if (is_same<tensor_pow>(expr_lhs) && !is_constant_one(expr_rhs)) {
    auto const &inner = expr_lhs.template get<tensor_pow>();
    auto const a = try_int_constant(inner.expr_rhs());
    auto const n = try_int_constant(expr_rhs);
    if (a && n &&
        detail::rule_permits<tensor_rules::compose_negative_powers,
                             tensor_rules::traits>(inner.expr_lhs(), *a, *n))
      return pow(inner.expr_lhs(), inner.expr_rhs() * expr_rhs);
    return make_expression<tensor_pow>(std::forward<ExprLHS>(expr_lhs),
                                       std::forward<ExprRHS>(expr_rhs));
  }

  // pow(A, 1) → A
  if (is_constant_one(expr_rhs)) {
    return std::forward<ExprLHS>(expr_lhs);
  }

  // pow(R+0*K, n) is pow(R,n)+0*K, as the product of the n factors gives it
  if (auto power = tensor_detail::simplifier::kept_zero_terms_of_power(
          expr_lhs, expr_rhs))
    return std::move(*power);

  // an integer power is even or odd in a sum whose sign is taken out
  if (auto const n = try_int_constant(expr_rhs))
    if (auto const s =
            detail::flipped_sum<domain_traits<tensor_expression>>(expr_lhs)) {
      auto p = pow(*s, expr_rhs);
      return *n % 2 == 0 ? p : expression_holder<tensor_expression>{-p};
    }

  if (auto power =
          tensor_detail::simplifier::factor_out_of_power(expr_lhs, expr_rhs))
    return std::move(*power);

  // pow(I, n) → I. The rank-2 identity is its own n-th power under
  // tensor multiplication for any n. Closes part of #96.
  if (is_same<identity_tensor>(expr_lhs))
    return std::forward<ExprLHS>(expr_lhs);

  // pow(inv(A), n) → inv(pow(A, n)) — pulls the inverse out so the
  // pow(A, n) result can fold further and the evaluator only needs to
  // invert once at the end. Constructed directly via
  // make_expression<tensor_inv> rather than calling inv() to avoid a
  // tensor_std.h → tensor_functions.h include cycle; the inv()
  // construction-time guards (rank-2 / zero / skew, see #187 / #192)
  // were already enforced when the inner tensor_inv we're matching on
  // was first built, so bypassing them here is safe.
  // Closes part of #96.
  if (is_same<tensor_inv>(expr_lhs)) {
    auto const &inv_node = expr_lhs.template get<tensor_inv>();
    return make_expression<tensor_inv>(
        pow(inv_node.expr(), std::forward<ExprRHS>(expr_rhs)));
  }

  return numsim::cas::make_expression<numsim::cas::tensor_pow>(
      std::forward<ExprLHS>(expr_lhs), std::forward<ExprRHS>(expr_rhs));
}

template <tensor_expr_holder ExprLHS, typename ExprRHS>
requires(detail::cas_number<ExprRHS> &&
         std::is_integral_v<std::remove_cvref_t<ExprRHS>>)
[[nodiscard]] auto pow(ExprLHS &&expr_lhs, ExprRHS &&expr_rhs) {
  auto constant{numsim::cas::make_scalar_constant(
      std::remove_cvref_t<ExprRHS>(expr_rhs))};
  return pow(std::forward<ExprLHS>(expr_lhs), std::move(constant));
}

// ─── Levi-Civita symbol factory (#34) ──────────────────────────────
// `levi_civita(dim)` constructs the rank-`dim` permutation symbol
// ε in `dim` spatial dimensions. Only dim ∈ {2, 3, 4} are supported
// (matching `tmech::levi_civita`'s coverage). The 3-D case is the
// usual ε_{ijk} for cross products and curl; 2-D is the rank-2 skew
// unit; 4-D is the rank-4 form used in relativistic and continuum
// constructions.
[[nodiscard]] inline auto levi_civita(std::size_t dim) {
  return make_expression<levi_civita_tensor>(dim);
}

// ─── if_then_else (#135 / #210) ──────────────────────────────────────
// Piecewise tensor selection with a SCALAR condition. The condition
// is a scalar 0/1 indicator (per #136's comparison convention); the
// branches are tensors that must share dim and rank.
//
// Construction-time simplifications:
//   if_then_else(scalar_zero, a, b) → b
//   if_then_else(scalar_one, a, b)  → a
//   if_then_else(cond, a, a) → a   (then and else identical, cond may be
//   dropped)
template <scalar_expr_holder Cond, tensor_expr_holder Then,
          tensor_expr_holder Else>
[[nodiscard]] auto if_then_else(Cond &&cond, Then &&then_expr,
                                Else &&else_expr) {
  require_valid("if_then_else", cond, then_expr, else_expr);
  // Gate before the constant-condition folds, or a fold hides the mismatch.
  detail::validate_same_shape("if_then_else", then_expr.get(), else_expr.get());
  if (is_same<scalar_zero>(cond))
    return std::forward<Else>(else_expr);
  if (is_same<scalar_one>(cond))
    return std::forward<Then>(then_expr);
  if (then_expr == else_expr &&
      detail::may_drop<domain_traits<scalar_expression>>(cond))
    return std::forward<Then>(then_expr);
  return make_expression<tensor_if_then_else_scalar>(
      std::forward<Cond>(cond), std::forward<Then>(then_expr),
      std::forward<Else>(else_expr));
}

// ─── if_then_else (#241) — t2s-conditioned overload ─────────────────
// Piecewise tensor selection with a TENSOR-TO-SCALAR condition. The
// motivating use case is the diff visitor for
// `tensor_to_scalar_if_then_else`, which produces a tensor result
// gated by the original t2s condition. Same factory shape as the
// scalar-cond overload above; differs only in which sibling node is
// produced.
template <tensor_to_scalar_expr_holder Cond, tensor_expr_holder Then,
          tensor_expr_holder Else>
[[nodiscard]] auto if_then_else(Cond &&cond, Then &&then_expr,
                                Else &&else_expr) {
  require_valid("if_then_else", cond, then_expr, else_expr);
  // Gate before the constant-condition folds, or a fold hides the mismatch.
  detail::validate_same_shape("if_then_else", then_expr.get(), else_expr.get());
  if (is_same<tensor_to_scalar_zero>(cond))
    return std::forward<Else>(else_expr);
  if (is_same<tensor_to_scalar_one>(cond))
    return std::forward<Then>(then_expr);
  if (then_expr == else_expr &&
      detail::may_drop<domain_traits<tensor_to_scalar_expression>>(cond))
    return std::forward<Then>(then_expr);
  return make_expression<tensor_if_then_else_t2s>(
      std::forward<Cond>(cond), std::forward<Then>(then_expr),
      std::forward<Else>(else_expr));
}

} // namespace numsim::cas

#endif // TENSOR_STD_H
