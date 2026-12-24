#ifndef TENSOR_TO_SCALAR_FUNCTION_DOMAINS_H
#define TENSOR_TO_SCALAR_FUNCTION_DOMAINS_H

#include <numsim_cas/core/simplifier/function_domains.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::cas {

// Where each tensor-to-scalar function with a guarded rule has a value: the
// same facts as its scalar counterpart.
using tensor_to_scalar_function_domains = detail::domain_table<
    detail::argument_domain<tensor_to_scalar_exp>,
    detail::argument_domain<tensor_to_scalar_log, detail::fact_positive>>;

// Every tensor-to-scalar function of a tensor-to-scalar argument; each has
// the properties of its scalar counterpart.
using tensor_to_scalar_function_table = detail::function_table<
    detail::function_entry<tensor_to_scalar_negative, detail::fn_negative>,
    detail::function_entry<tensor_to_scalar_exp, detail::fn_exp>,
    detail::function_entry<tensor_to_scalar_log, detail::fn_log>,
    detail::function_entry<tensor_to_scalar_sqrt, detail::fn_sqrt>,
    detail::function_entry<tensor_to_scalar_asinh, detail::fn_asinh>,
    detail::function_entry<tensor_to_scalar_acosh, detail::fn_acosh>,
    detail::function_entry<tensor_to_scalar_atanh, detail::fn_atanh>,
    detail::function_entry<tensor_to_scalar_hypot1, detail::fn_hypot1>>;

template <typename Node>
using tensor_to_scalar_argument_facts =
    detail::argument_facts<tensor_to_scalar_function_domains, Node>;

} // namespace numsim::cas

#endif // TENSOR_TO_SCALAR_FUNCTION_DOMAINS_H
