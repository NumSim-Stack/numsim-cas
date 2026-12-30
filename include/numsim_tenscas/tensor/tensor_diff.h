#ifndef TENSOR_DIFF_H
#define TENSOR_DIFF_H

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor/visitors/tensor_differentiation.h>
#include <numsim_tenscas/tensor/visitors/tensor_differentiation_wrt_scalar.h>

namespace numsim::tenscas {

inline expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &expr,
           differentiation_variable<tensor_expression> const &arg) {
  tensor_differentiation d(arg);
  return d.apply(expr);
}

inline expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &expr,
           differentiation_variable<tensor_expression> const &arg,
           detail::derivative_memo &memo) {
  tensor_differentiation d(arg, memo);
  return d.apply(expr);
}

// diff(tensor T, scalar s) → tensor of same rank as T. Closes #275.
// Implementation in tensor_differentiation_wrt_scalar.cpp.
expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_expression> const &expr,
           differentiation_variable<scalar_expression> const &arg);

expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_expression> const &,
           differentiation_variable<scalar_expression> const &,
           detail::derivative_memo &);

} // namespace numsim::tenscas

#endif // TENSOR_DIFF_H
