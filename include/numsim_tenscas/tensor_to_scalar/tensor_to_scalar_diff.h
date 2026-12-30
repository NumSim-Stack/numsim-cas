#ifndef TENSOR_TO_SCALAR_DIFF_H
#define TENSOR_TO_SCALAR_DIFF_H

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
// differentiation_variable prints a rejected variable with the to_string of
// its domain, found by argument-dependent lookup.
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_differentiation.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_differentiation_wrt_scalar.h>

namespace numsim::tenscas {

inline expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_to_scalar_expression> const &expr,
           differentiation_variable<tensor_expression> const &arg) {
  tensor_to_scalar_differentiation d(arg);
  return d.apply(expr);
}

inline expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_to_scalar_expression> const &expr,
           differentiation_variable<tensor_expression> const &arg,
           detail::derivative_memo &memo) {
  tensor_to_scalar_differentiation d(arg, memo);
  return d.apply(expr);
}

// diff(t2s, scalar) → t2s. Closes #285.
// Implementation in tensor_to_scalar_differentiation_wrt_scalar.cpp.
expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_to_scalar_expression> const &expr,
           differentiation_variable<scalar_expression> const &arg);

expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_to_scalar_expression> const &,
           differentiation_variable<scalar_expression> const &,
           detail::derivative_memo &);

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_DIFF_H
