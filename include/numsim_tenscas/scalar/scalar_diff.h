#ifndef SCALAR_DIFF_H
#define SCALAR_DIFF_H

#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
// differentiation_variable prints a rejected variable with this to_string
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/scalar/visitors/scalar_differentiation.h>

namespace numsim::tenscas {

inline expression_holder<scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<scalar_expression> const &expr,
           differentiation_variable<scalar_expression> const &arg) {
  scalar_differentiation d(arg);
  return d.apply(expr);
}

inline expression_holder<scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<scalar_expression> const &expr,
           differentiation_variable<scalar_expression> const &arg,
           detail::derivative_memo &memo) {
  scalar_differentiation d(arg, memo);
  return d.apply(expr);
}

} // namespace numsim::tenscas

#endif // SCALAR_DIFF_H
