#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/core/simplifier/sum_form.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>

namespace numsim::cas::detail {

template <typename Traits>
typename Traits::expr_holder_t
one_keeping(typename Traits::expr_holder_t const &e,
            typename Traits::expr_holder_t const &zero) {
  return Traits::make_constant(one_of_kind(*Traits::try_numeric(zero))) +
         kept_zero<Traits>(zero, e);
}

template expression_holder<scalar_expression>
one_keeping<domain_traits<scalar_expression>>(
    expression_holder<scalar_expression> const &,
    expression_holder<scalar_expression> const &);
template expression_holder<tensor_to_scalar_expression>
one_keeping<domain_traits<tensor_to_scalar_expression>>(
    expression_holder<tensor_to_scalar_expression> const &,
    expression_holder<tensor_to_scalar_expression> const &);

} // namespace numsim::cas::detail
