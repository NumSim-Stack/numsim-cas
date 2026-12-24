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

// Every scalar function node and the function it is.
using scalar_function_table = detail::function_table<
    detail::function_entry<scalar_negative, detail::fn_negative>,
    detail::function_entry<scalar_exp, detail::fn_exp>,
    detail::function_entry<scalar_log, detail::fn_log>,
    detail::function_entry<scalar_sqrt, detail::fn_sqrt>,
    detail::function_entry<scalar_sin, detail::fn_sin>,
    detail::function_entry<scalar_cos, detail::fn_cos>,
    detail::function_entry<scalar_tan, detail::fn_tan>,
    detail::function_entry<scalar_asin, detail::fn_asin>,
    detail::function_entry<scalar_acos, detail::fn_acos>,
    detail::function_entry<scalar_atan, detail::fn_atan>,
    detail::function_entry<scalar_sinh, detail::fn_sinh>,
    detail::function_entry<scalar_cosh, detail::fn_cosh>,
    detail::function_entry<scalar_tanh, detail::fn_tanh>,
    detail::function_entry<scalar_asinh, detail::fn_asinh>,
    detail::function_entry<scalar_acosh, detail::fn_acosh>,
    detail::function_entry<scalar_atanh, detail::fn_atanh>,
    detail::function_entry<scalar_hypot1, detail::fn_hypot1>,
    detail::function_entry<scalar_abs, detail::fn_abs>,
    detail::function_entry<scalar_sign, detail::fn_sign>>;

template <typename Node>
using scalar_argument_facts =
    detail::argument_facts<scalar_function_domains, Node>;

// Whether e has a value at every point: a fold that drops e needs it, as
// sign(e) → 1 or a comparison decided by the signs of its operands.
bool defined_everywhere(expression_holder<scalar_expression> const &e);

} // namespace numsim::cas

#endif // SCALAR_FUNCTION_DOMAINS_H
