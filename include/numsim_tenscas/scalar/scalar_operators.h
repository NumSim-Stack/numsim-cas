#ifndef SCALAR_OPERATORS_H
#define SCALAR_OPERATORS_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/make_constant.h>
#include <numsim_tenscas/core/operators.h>
#include <numsim_tenscas/core/promote_expr.h>
#include <numsim_tenscas/core/simplifier/rule_facts.h>
#include <numsim_tenscas/core/simplifier/simplifier_numbers.h>
#include <numsim_tenscas/core/simplifier/sum_form.h>

#include <numsim_tenscas/scalar/scalar_binary_simplify_fwd.h>
#include <numsim_tenscas/scalar/scalar_constant.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/scalar/scalar_functions_fwd.h>
#include <numsim_tenscas/scalar/scalar_globals.h>
#include <numsim_tenscas/scalar/scalar_negative.h>

#include <numsim_tenscas/scalar/simplifier/scalar_simplifier_mul.h>
#include <numsim_tenscas/scalar/simplifier/scalar_simplifier_pow.h>

namespace numsim::tenscas::detail {

// scalar -> scalar promotion (identity)
inline expression_holder<scalar_expression>
tag_invoke(promote_expr_fn, std::type_identity<scalar_expression>,
           expression_holder<scalar_expression> expr) {
  return expr;
}

// scalar binary ops
template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<scalar_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<scalar_expression>>
inline expression_holder<scalar_expression> tag_invoke(add_fn, L &&lhs,
                                                       R &&rhs) {
  if (auto folded =
          fold_numbers_add<domain_traits<scalar_expression>>(lhs, rhs))
    return *folded;
  // Only a non-const rvalue lhs may be consumed; add_fn never passes one
  // holder as an rvalue and as rhs (x += x).
  if constexpr (std::is_lvalue_reference_v<L> ||
                std::is_const_v<std::remove_reference_t<L>>)
    return binary_scalar_add_simplify(expression_holder<scalar_expression>(lhs),
                                      rhs);
  else
    return binary_scalar_add_simplify(std::forward<L>(lhs), rhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<scalar_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<scalar_expression>>
inline expression_holder<scalar_expression> tag_invoke(sub_fn, L &&lhs,
                                                       R &&rhs) {
  if (auto folded =
          fold_numbers_sub<domain_traits<scalar_expression>>(lhs, rhs))
    return *folded;
  // Only a non-const rvalue lhs may be consumed; sub_fn never passes one
  // holder as an rvalue and as rhs (x -= x).
  if constexpr (std::is_lvalue_reference_v<L> ||
                std::is_const_v<std::remove_reference_t<L>>)
    return binary_scalar_sub_simplify(expression_holder<scalar_expression>(lhs),
                                      rhs);
  else
    return binary_scalar_sub_simplify(std::forward<L>(lhs), rhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<scalar_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<scalar_expression>>
inline expression_holder<scalar_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  if (auto folded =
          fold_numbers_mul<domain_traits<scalar_expression>>(lhs, rhs))
    return *folded;
  if (auto split = simplifier::split_shared_pow_product(lhs, rhs))
    return *split;
  // #310 — positivity is inferred lazily on query (shallow_inference_visitor
  // via is_positive/infer_assumptions), not propagated eagerly here.
  // Only a non-const rvalue lhs may be consumed; mul_fn never passes one
  // holder as an rvalue and as rhs (x *= x).
  if constexpr (std::is_lvalue_reference_v<L> ||
                std::is_const_v<std::remove_reference_t<L>>)
    return binary_scalar_mul_simplify(expression_holder<scalar_expression>(lhs),
                                      rhs);
  else
    return binary_scalar_mul_simplify(std::forward<L>(lhs), rhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<scalar_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<scalar_expression>>
inline expression_holder<scalar_expression> tag_invoke(div_fn, L &&lhs,
                                                       R &&rhs) {
  using traits = domain_traits<scalar_expression>;
  // x / 1 → x for the exact 1; x / 1.0 is 1.0*x
  auto lhs_val = traits::try_numeric(lhs);
  auto rhs_val = traits::try_numeric(rhs);
  if (rhs_val && is_one(*rhs_val)) {
    return std::forward<L>(lhs);
  }
  // 0/c is the exact 0 for a finite number c other than 0
  if (is_same<scalar_zero>(lhs) && rhs_val && !(*rhs_val == scalar_number{0}) &&
      is_finite(*rhs_val))
    return std::forward<L>(lhs);
  // constant / constant → exact rational constant
  if (lhs_val && rhs_val && !(*rhs_val == scalar_number{0}))
    return traits::make_constant(*lhs_val / *rhs_val);
  // General: x / y → x * y^(-1). binary_scalar_pow_simplify bypasses
  // pow()'s folding so pow(c, -1) stays structural (printer shows x/c).
  auto pow_result =
      binary_scalar_pow_simplify(std::forward<R>(rhs), -get_scalar_one());
  return std::forward<L>(lhs) * std::move(pow_result);
}

} // namespace numsim::tenscas::detail

#endif // SCALAR_OPERATORS_H
