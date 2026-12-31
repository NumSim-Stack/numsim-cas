#ifndef TENSOR_TO_SCALAR_POSITIVITY_PROPAGATION_H
#define TENSOR_TO_SCALAR_POSITIVITY_PROPAGATION_H

#include <numsim_tenscas/core/sign_rules.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_assumption_inference.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas::positivity {

// The sign facts of a tensor-to-scalar expression, inferred on first query
// and closed. An invalid holder (a diff accumulator before its first
// assignment) has none.
inline numeric_assumption_manager
read(expression_holder<tensor_to_scalar_expression> const &e) {
  if (!e.is_valid())
    return {};
  infer_assumptions(e);
  auto facts = sign_rules::closed(e.get().assumptions());
#ifndef NDEBUG
  // derived facts never disagree; only a raw write to the fact set can
  if (facts.contains(positive{}) && facts.contains(negative{}))
    throw internal_error("tensor-to-scalar facts hold both signs");
#endif
  return facts;
}

} // namespace numsim::tenscas::positivity

#endif // TENSOR_TO_SCALAR_POSITIVITY_PROPAGATION_H
