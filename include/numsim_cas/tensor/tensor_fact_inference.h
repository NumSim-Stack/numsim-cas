#ifndef TENSOR_FACT_INFERENCE_H
#define TENSOR_FACT_INFERENCE_H

#include <numsim_cas/core/assumptions.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/tensor/tensor_expression.h>

#include <optional>

namespace numsim::cas {

// Derives the space and algebra facts of a compound from its type and the
// inferred facts of its operands, once: operands are sealed, so the result
// is final. Symbols and closed-form constants keep their own facts.
void infer_tensor_facts(expression_holder<tensor_expression> const &expr);

struct tensor_fact_view {
  std::optional<tensor_space> const &space;
  tensor_algebra_assumption_manager const &algebra;
};

// The one accessor for fact reads. It infers, but answers with the facts
// written on the node until the operators stop writing them (G5-b2).
[[nodiscard]] tensor_fact_view
tensor_facts(expression_holder<tensor_expression> const &expr);

namespace detail {
// The inferred facts: a symbol's or constant's own, else the derived ones.
[[nodiscard]] tensor_fact_view
inferred_tensor_facts_of(expression_holder<tensor_expression> const &expr);
} // namespace detail

} // namespace numsim::cas

#endif // TENSOR_FACT_INFERENCE_H
