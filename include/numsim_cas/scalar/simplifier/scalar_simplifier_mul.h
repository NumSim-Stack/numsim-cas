#ifndef SCALAR_SIMPLIFIER_MUL_H
#define SCALAR_SIMPLIFIER_MUL_H

#include <numsim_cas/core/simplifier/simplifier_mul.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_definitions.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/scalar_std.h>

#include <optional>

namespace numsim::cas {
namespace simplifier {

using scalar_traits = domain_traits<scalar_expression>;

/// lhs * rhs with pow(a*b, n) split where it meets a factor of base a, so
/// x / (c*x) is 1/c; nullopt where nothing is shared.
std::optional<expression_holder<scalar_expression>>
split_shared_pow_product(expression_holder<scalar_expression> const &lhs,
                         expression_holder<scalar_expression> const &rhs);

} // namespace simplifier
} // namespace numsim::cas
#endif // SCALAR_SIMPLIFIER_MUL_H
