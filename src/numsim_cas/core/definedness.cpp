#include <numsim_cas/core/definedness.h>

#include <numsim_cas/numsim_cas.h>

namespace numsim::cas {

bool domain_traits<tensor_to_scalar_expression>::defined(
    expr_holder_t const &e) {
  return detail::defined_everywhere<domain_traits>(e);
}

bool domain_traits<tensor_expression>::defined(expr_holder_t const &e) {
  return detail::defined_everywhere<domain_traits>(e);
}

} // namespace numsim::cas
