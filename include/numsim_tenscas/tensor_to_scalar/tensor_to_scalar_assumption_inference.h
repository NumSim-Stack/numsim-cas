#ifndef TENSOR_TO_SCALAR_ASSUMPTION_INFERENCE_H
#define TENSOR_TO_SCALAR_ASSUMPTION_INFERENCE_H

#include <numsim_tenscas/core/assumptions.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

// Derives the sign facts of a node from its type and the inferred facts of
// its operands, with the sign rules, the function table and the tensor facts
// of det, trace, norm and dot. The result is joined into the node's facts and
// stamped with the assumption epoch, as scalar inference does.
void infer_assumptions(
    expression_holder<tensor_to_scalar_expression> const &expr);

namespace detail {
// The same facts, derived afresh down to the leaves without reading or
// writing the facts stored on any tensor-to-scalar node.
numeric_assumption_manager
derived_t2s_facts(expression_holder<tensor_to_scalar_expression> const &expr);
} // namespace detail

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_ASSUMPTION_INFERENCE_H
