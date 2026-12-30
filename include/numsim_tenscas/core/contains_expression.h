#ifndef CONTAINS_EXPRESSION_H
#define CONTAINS_EXPRESSION_H

#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/numsim_tenscas_forward.h>

#include <vector>

namespace numsim::tenscas {

// Scalar domain: does haystack contain needle as a sub-expression?
bool contains_expression(expression_holder<scalar_expression> const &haystack,
                         expression_holder<scalar_expression> const &needle);

// Tensor domain: does haystack contain needle as a sub-expression?
bool contains_expression(expression_holder<tensor_expression> const &haystack,
                         expression_holder<tensor_expression> const &needle);

namespace detail {
// T2S domain: does haystack contain needle as a sub-expression?
bool contains_t2s_expression(
    expression_holder<tensor_to_scalar_expression> const &haystack,
    expression_holder<tensor_to_scalar_expression> const &needle);
// Tensor domain: does a t2s needle occur inside the tensor haystack, e.g. as
// the factor of a tensor scaled by it?
bool contains_t2s_expression(
    expression_holder<tensor_expression> const &haystack,
    expression_holder<tensor_to_scalar_expression> const &needle);

// The symbols with asserted facts below expr, in any domain, each once. A
// scalar's `real` alone does not count.
struct assumed_symbols {
  std::vector<expression_holder<scalar_expression>> scalars;
  std::vector<expression_holder<tensor_expression>> tensors;
};
assumed_symbols
find_assumed_symbols(expression_holder<scalar_expression> const &expr);
assumed_symbols
find_assumed_symbols(expression_holder<tensor_expression> const &expr);
assumed_symbols find_assumed_symbols(
    expression_holder<tensor_to_scalar_expression> const &expr);
} // namespace detail

// Cross-domain: does a T2S expression depend on a given tensor variable?
bool depends_on_tensor(
    expression_holder<tensor_to_scalar_expression> const &expr,
    expression_holder<tensor_expression> const &tensor_var);

} // namespace numsim::tenscas

#endif // CONTAINS_EXPRESSION_H
