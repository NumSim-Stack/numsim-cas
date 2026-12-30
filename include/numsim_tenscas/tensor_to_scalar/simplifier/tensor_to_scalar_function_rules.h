#ifndef TENSOR_TO_SCALAR_FUNCTION_RULES_H
#define TENSOR_TO_SCALAR_FUNCTION_RULES_H

#include <optional>

#include <numsim_tenscas/core/domain_traits.h>
#include <numsim_tenscas/core/simplifier/function_rules.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_function_domains.h>

// Fold rules for the t2s functions; nullopt means the rule does not fire.
// Bodies live in the .cpp, where the operators they call resolve.
namespace numsim::tenscas::t2s_rules {

using tensor_holder = expression_holder<tensor_expression>;
using t2s_holder = expression_holder<tensor_to_scalar_expression>;

using traits = domain_traits<tensor_to_scalar_expression>;

// The folds of the function Fn of a t2s argument, tried in the order of its
// rule list in core/simplifier/function_rules.h.
template <typename Fn> std::optional<t2s_holder> fold(t2s_holder const &e);

// The rules as types of the domain, for the definedness tests.
template <typename Inner>
using inverse_pair =
    detail::inverse_pair_rule<traits, Inner,
                              tensor_to_scalar_argument_facts<Inner>>;
using exp_of_log = inverse_pair<tensor_to_scalar_log>;
using log_of_exp = inverse_pair<tensor_to_scalar_exp>;

// ── dot / dot_product [dot] ──────────────────────────────────────────
std::optional<t2s_holder> try_dot_product_identity(tensor_holder const &lhs,
                                                   tensor_holder const &rhs);
std::optional<t2s_holder> try_dot_identity(tensor_holder const &expr);
std::optional<t2s_holder> try_dot_product_zero(tensor_holder const &lhs,
                                               tensor_holder const &rhs);
std::optional<t2s_holder> try_dot_zero(tensor_holder const &e); // dot(0) → 0
std::optional<t2s_holder> try_dot_negative(
    tensor_holder const &e); // dot(-A) → dot(A), also for a sum read as -(S)

// ── trace [trace] ────────────────────────────────────────────────────
std::optional<t2s_holder> try_trace_zero(tensor_holder const &e); // tr(0) → 0
std::optional<t2s_holder>
try_trace_identity(tensor_holder const &e); // tr(I) → dim
std::optional<t2s_holder> try_trace_of_trans(
    tensor_holder const &e); // tr(X) reads X or Xᵀ, fewer transposes first
std::optional<t2s_holder>
try_trace_contraction(tensor_holder const &e); // tr(B:C) → (I:B):C
std::optional<t2s_holder>
try_trace_scalar_mul(tensor_holder const &e); // tr(s·A) → s·tr(A)
std::optional<t2s_holder>
try_trace_add(tensor_holder const &e); // tr(A+B) → tr(A)+tr(B)
std::optional<t2s_holder>
try_trace_negative(tensor_holder const &e); // tr(-A) → -tr(A)
std::optional<t2s_holder>
try_trace_outer_product(tensor_holder const &e); // tr(u⊗v) → u·v

// ── norm [norm] ──────────────────────────────────────────────────────
std::optional<t2s_holder> try_norm_zero(tensor_holder const &e); // ‖0‖ → 0
std::optional<t2s_holder> try_norm_of_trans(
    tensor_holder const &e); // ‖X‖ reads X or Xᵀ, fewer transposes first
std::optional<t2s_holder>
try_norm_scalar_mul(tensor_holder const &e); // ‖s·A‖ → |s|·‖A‖
std::optional<t2s_holder> try_norm_negative(
    tensor_holder const &e); // ‖-A‖ → ‖A‖, also for a sum read as -(S)

// ── det [det] ────────────────────────────────────────────────────────
std::optional<t2s_holder> try_det_zero(tensor_holder const &e); // det(0) → 0
std::optional<t2s_holder>
try_det_identity(tensor_holder const &e); // det(I) → 1
std::optional<t2s_holder>
try_det_singular(tensor_holder const &e); // det(skew factor), odd dim → 0
std::optional<t2s_holder>
try_det_chirality(tensor_holder const &e); // proper→1, improper→-1
std::optional<t2s_holder>
try_det_inv(tensor_holder const &e); // det(A⁻¹) → 1/det(A)
std::optional<t2s_holder> try_det_trans(
    tensor_holder const &e); // det(X) reads X or Xᵀ, fewer transposes first
std::optional<t2s_holder>
try_det_outer_product(tensor_holder const &e); // det(u⊗v) → 0, dim≥2
std::optional<t2s_holder>
try_det_scalar_mul(tensor_holder const &e); // det(s·A) → sᵈ·det(A)
std::optional<t2s_holder>
try_det_mul(tensor_holder const &e); // det(∏Aᵢ) → ∏det(Aᵢ)
std::optional<t2s_holder> try_det_negative(
    tensor_holder const &e); // det(-A) → (-1)ᵈ·det(A), also for -(S)

// f(0) = value at a zero of any kind, as a number of the argument's kind.
std::optional<t2s_holder> try_value_at_zero(t2s_holder const &e, int value);

// ── exp / sqrt [math] ────────────────────────────────────────────────
// Argument is a t2s scalar, not a tensor.
std::optional<t2s_holder> try_exp_zero(t2s_holder const &e);   // exp(0) → 1
std::optional<t2s_holder> try_exp_of_log(t2s_holder const &e); // exp(log x) → x
std::optional<t2s_holder> try_log_of_exp(t2s_holder const &e); // log(exp x) → x
std::optional<t2s_holder> try_sqrt_zero(t2s_holder const &e); // sqrt(0) → 0
std::optional<t2s_holder> try_sqrt_one(t2s_holder const &e);  // sqrt(1) → 1
std::optional<t2s_holder>
try_sqrt_wrapper_one(t2s_holder const &e); // sqrt(⟨1⟩) → 1

} // namespace numsim::tenscas::t2s_rules

#endif // TENSOR_TO_SCALAR_FUNCTION_RULES_H
