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

template <typename Node>
using tensor_to_scalar_argument_facts =
    detail::argument_facts<tensor_to_scalar_function_domains, Node>;

} // namespace numsim::cas

#endif // TENSOR_TO_SCALAR_FUNCTION_DOMAINS_H
