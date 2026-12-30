#ifndef SCALAR_BINARY_SIMPLIFY_FWD_H
#define SCALAR_BINARY_SIMPLIFY_FWD_H

#include <numsim_tenscas/numsim_tenscas_type_traits.h>
#include <optional>

namespace numsim::tenscas {

expression_holder<scalar_expression>
binary_scalar_pow_simplify(expression_holder<scalar_expression> lhs,
                           expression_holder<scalar_expression> rhs);

// pow(lhs, rhs) of two numbers in its normal form; nothing if either is not a
// number or the power has no simpler form.
std::optional<expression_holder<scalar_expression>>
fold_scalar_numeric_pow(expression_holder<scalar_expression> const &lhs,
                        expression_holder<scalar_expression> const &rhs);

// lhs * rhs in the normal form of products; a product lhs that no other
// handle holds takes an unmerged factor in place. lhs is moved from only
// when the product is returned, and rhs must not be lhs.
expression_holder<scalar_expression>
binary_scalar_mul_simplify(expression_holder<scalar_expression> &&lhs,
                           expression_holder<scalar_expression> const &rhs);

// lhs + rhs and lhs - rhs in the normal form of sums; a sum lhs that no other
// handle holds is edited in place. rhs must not be lhs.
expression_holder<scalar_expression>
binary_scalar_add_simplify(expression_holder<scalar_expression> &&lhs,
                           expression_holder<scalar_expression> const &rhs);
expression_holder<scalar_expression>
binary_scalar_sub_simplify(expression_holder<scalar_expression> &&lhs,
                           expression_holder<scalar_expression> const &rhs);

} // namespace numsim::tenscas

#endif // SCALAR_BINARY_SIMPLIFY_FWD_H
