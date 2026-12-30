#ifndef TENSOR_TO_SCALAR_SIMPLIFIER_MUL_H
#define TENSOR_TO_SCALAR_SIMPLIFIER_MUL_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

#include <utility>

namespace numsim::tenscas {

using tensor_to_scalar_traits = domain_traits<tensor_to_scalar_expression>;

namespace tensor_to_scalar_detail {
namespace simplifier {

// lhs * rhs in the normal form of products: the sign outside, one wrapped
// scalar, and its number in the coefficient.
[[nodiscard]] expression_holder<tensor_to_scalar_expression>
multiply(expression_holder<tensor_to_scalar_expression> lhs,
         expression_holder<tensor_to_scalar_expression> const &rhs);

// e as its scalar factor and the rest, -(c*w(s)*f) = (-(c*s))*f: the sign,
// the number and the wrapped scalar of a product. No scalar if e has none.
[[nodiscard]] std::pair<expression_holder<scalar_expression>,
                        expression_holder<tensor_to_scalar_expression>>
scalar_factor(expression_holder<tensor_to_scalar_expression> const &e);

} // namespace simplifier
} // namespace tensor_to_scalar_detail
} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_SIMPLIFIER_MUL_H
