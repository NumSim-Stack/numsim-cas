#ifndef SCALAR_FUNCTION_DOMAINS_H
#define SCALAR_FUNCTION_DOMAINS_H

#include <numsim_cas/core/simplifier/function_domains.h>
#include <numsim_cas/scalar/scalar_expression.h>

namespace numsim::cas {

// Where each scalar function has a value. tan has poles and no fact excludes
// them, so it has no entry.
using scalar_function_domains = detail::domain_table<
    detail::argument_domain<scalar_negative>,
    detail::argument_domain<scalar_exp>, detail::argument_domain<scalar_sin>,
    detail::argument_domain<scalar_cos>, detail::argument_domain<scalar_atan>,
    detail::argument_domain<scalar_abs>, detail::argument_domain<scalar_sign>,
    detail::argument_domain<scalar_sinh>, detail::argument_domain<scalar_cosh>,
    detail::argument_domain<scalar_tanh>, detail::argument_domain<scalar_asinh>,
    detail::argument_domain<scalar_hypot1>,
    detail::argument_domain<scalar_log, detail::fact_positive>,
    detail::argument_domain<scalar_sqrt, detail::fact_nonnegative>,
    detail::argument_domain<scalar_asin, detail::fact_unit_interval>,
    detail::argument_domain<scalar_acos, detail::fact_unit_interval>>;

template <typename Node>
using scalar_argument_facts =
    detail::argument_facts<scalar_function_domains, Node>;

// Whether e has a value at every point: a fold that drops e needs it, as
// sign(e) → 1 or a comparison decided by the signs of its operands.
bool defined_everywhere(expression_holder<scalar_expression> const &e);

} // namespace numsim::cas

#endif // SCALAR_FUNCTION_DOMAINS_H
