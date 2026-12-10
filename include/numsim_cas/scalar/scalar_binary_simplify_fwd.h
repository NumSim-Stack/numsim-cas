#ifndef SCALAR_BINARY_SIMPLIFY_FWD_H
#define SCALAR_BINARY_SIMPLIFY_FWD_H

#include <numsim_cas/numsim_cas_type_traits.h>

namespace numsim::cas {

expression_holder<scalar_expression>
binary_scalar_pow_simplify(expression_holder<scalar_expression> lhs,
                           expression_holder<scalar_expression> rhs);

// lhs * rhs in the normal form of products.
expression_holder<scalar_expression>
binary_scalar_mul_simplify(expression_holder<scalar_expression> const &lhs,
                           expression_holder<scalar_expression> const &rhs);

} // namespace numsim::cas

#endif // SCALAR_BINARY_SIMPLIFY_FWD_H
