#include <numsim_cas/scalar/scalar_function_domains.h>

#include <numsim_cas/core/definedness.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>

namespace numsim::cas {

bool defined_everywhere(expression_holder<scalar_expression> const &e) {
  return detail::defined_everywhere<domain_traits<scalar_expression>>(e);
}

} // namespace numsim::cas
