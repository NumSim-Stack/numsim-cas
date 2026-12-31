#include <numsim_tenscas/tensor_to_scalar/simplifier/tensor_to_scalar_function_rules.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_assumption_inference.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_shape_validation.h>

#include <ranges>

namespace numsim::tenscas {

expression_holder<tensor_to_scalar_expression> dot_product(
    expression_holder<tensor_expression> const &lhs, sequence &&lhs_indices,
    expression_holder<tensor_expression> const &rhs, sequence &&rhs_indices) {
  detail::validate_full_contraction("dot_product", lhs.get(), lhs_indices,
                                    rhs.get(), rhs_indices);

  if (auto r = t2s_rules::try_dot_product_zero(lhs, rhs))
    return *r;
  if (auto r = t2s_rules::try_dot_product_identity(lhs, rhs))
    return *r;

  return make_expression<tensor_inner_product_to_scalar>(
      lhs, std::move(lhs_indices), rhs, std::move(rhs_indices));
}

expression_holder<tensor_to_scalar_expression>
dot(expression_holder<tensor_expression> const &expr) {
  // The self-contraction evaluator (dcontract_self_op) supports rank 2 only.
  detail::validate_rank("dot", expr.get(), 2);
  if (auto r = t2s_rules::try_dot_zero(expr))
    return *r;
  if (auto r = t2s_rules::try_dot_identity(expr))
    return *r;
  if (auto r = t2s_rules::try_dot_negative(expr))
    return *r;

  return make_expression<tensor_dot>(expr);
}

expression_holder<tensor_to_scalar_expression>
trace(expression_holder<tensor_expression> const &expr) {
  require_valid("trace", expr);
  detail::validate_rank("trace", expr.get(), 2);

  if (auto r = t2s_rules::try_trace_zero(expr))
    return *r;
  if (auto r = t2s_rules::try_trace_identity(expr))
    return *r;
  if (auto r = t2s_rules::try_trace_of_trans(expr))
    return *r;
  if (auto r = t2s_rules::try_trace_contraction(expr))
    return *r;
  if (auto r = t2s_rules::try_trace_scalar_mul(expr))
    return *r;
  if (auto r = t2s_rules::try_trace_add(expr))
    return *r;
  if (auto r = t2s_rules::try_trace_negative(expr))
    return *r;
  if (auto r = t2s_rules::try_trace_outer_product(expr))
    return *r;

  return make_expression<tensor_trace>(expr);
}

expression_holder<tensor_to_scalar_expression>
norm(expression_holder<tensor_expression> const &expr) {
  require_valid("norm", expr);
  detail::validate_rank("norm", expr.get(), 2);

  if (auto r = t2s_rules::try_norm_zero(expr))
    return *r;
  if (auto r = t2s_rules::try_norm_of_trans(expr))
    return *r;
  if (auto r = t2s_rules::try_norm_scalar_mul(expr))
    return *r;
  if (auto r = t2s_rules::try_norm_negative(expr))
    return *r;

  return make_expression<tensor_norm>(expr);
}

expression_holder<tensor_to_scalar_expression>
det(expression_holder<tensor_expression> const &expr) {
  require_valid("det", expr);
  detail::validate_rank("det", expr.get(), 2);

  if (auto r = t2s_rules::try_det_zero(expr))
    return *r;
  if (auto r = t2s_rules::try_det_identity(expr))
    return *r;
  if (auto r = t2s_rules::try_det_singular(expr))
    return *r;
  if (auto r = t2s_rules::try_det_chirality(expr))
    return *r;
  if (auto r = t2s_rules::try_det_inv(expr))
    return *r;
  if (auto r = t2s_rules::try_det_trans(expr))
    return *r;
  if (auto r = t2s_rules::try_det_outer_product(expr))
    return *r;
  if (auto r = t2s_rules::try_det_scalar_mul(expr))
    return *r;
  if (auto r = t2s_rules::try_det_mul(expr))
    return *r;
  if (auto r = t2s_rules::try_det_negative(expr))
    return *r;

  auto result = make_expression<tensor_det>(expr);
  // stored for direct reads of the facts
  infer_assumptions(result);
  return result;
}

// ─── Principal invariants (#226 cheap deliverable) ─────────────────────
// I1(A) = tr(A); I2(A) = (tr(A)^2 - tr(A^2)) / 2; I3(A) = det(A).
// Compositions of existing primitives — no new AST nodes.

expression_holder<tensor_to_scalar_expression>
first_invariant(expression_holder<tensor_expression> const &expr) {
  return trace(expr);
}

expression_holder<tensor_to_scalar_expression>
second_invariant(expression_holder<tensor_expression> const &expr) {
  // For a rank-2 tensor A: I2 = (tr(A)^2 - tr(A·A)) / 2.
  // The A*A product uses the existing single-contraction tensor-tensor
  // mul_fn (rank 2*2 = 2). Zero-short-circuits and trace simplifiers
  // fire through the composition automatically.
  auto tr_A = trace(expr);
  auto tr_AA = trace(expr * expr);
  // (tr_A * tr_A - tr_AA) / 2. Use a scalar_constant(2) wrapped as t2s.
  auto two = domain_traits<tensor_to_scalar_expression>::from_scalar(
      make_expression<scalar_constant>(2));
  return (tr_A * tr_A - tr_AA) / two;
}

expression_holder<tensor_to_scalar_expression>
third_invariant(expression_holder<tensor_expression> const &expr) {
  return det(expr);
}

} // namespace numsim::tenscas
