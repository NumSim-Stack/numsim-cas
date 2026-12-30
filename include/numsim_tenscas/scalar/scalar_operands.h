#ifndef SCALAR_OPERANDS_H
#define SCALAR_OPERANDS_H

#include <span>
#include <vector>

#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

/// Direct operands of a node: the coefficient of a sum or product (if any)
/// followed by its terms or factors; the operands of a function in argument
/// order; none for a symbol or a number.
[[nodiscard]] std::vector<expression_holder<scalar_expression>>
operands(expression_holder<scalar_expression> const &expr);

/// The node of `expr` rebuilt from new operands, in the order of operands(),
/// with the usual construction-time simplification. A sum or product takes
/// any number of operands; other nodes exactly as many as they have.
/// Throws invalid_expression_error on a wrong count.
[[nodiscard]] expression_holder<scalar_expression>
with_operands(expression_holder<scalar_expression> const &expr,
              std::span<expression_holder<scalar_expression> const> ops);

/// A copy of `expr` equal to it that shares no node with it, except the global
/// zero and one, which are fixed when created. A thread may use the copy while
/// others use `expr`: a node caches its hash and inferred assumptions on use.
[[nodiscard]] expression_holder<scalar_expression>
deep_copy(expression_holder<scalar_expression> const &expr);

} // namespace numsim::tenscas

#endif // SCALAR_OPERANDS_H
