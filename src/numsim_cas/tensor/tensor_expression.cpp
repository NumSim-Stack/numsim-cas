#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/holds_nonfinite.h>
#include <numsim_cas/core/tag_invoke.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_mul.h>
#include <numsim_cas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_cas/tensor/operators/tensor/tensor_add.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_negative.h>
#include <numsim_cas/tensor/tensor_zero.h>

namespace numsim::cas {

expression_holder<tensor_expression>
tag_invoke(detail::neg_fn, std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &e) {
  if (is_same<tensor_zero>(e))
    return e;

  // A kept zero product s*T, s zero or a zero product, has no sign.
  if (is_same<tensor_scalar_mul>(e)) {
    using scalar_traits = domain_traits<scalar_expression>;
    auto const &s = e.get<tensor_scalar_mul>().expr_lhs();
    auto const v = scalar_traits::try_numeric(
        is_same<scalar_mul>(s) ? s.template get<scalar_mul>().coeff() : s);
    if (v && *v == scalar_number{0} && detail::holds_nonfinite(e))
      return e;
  }

  // -(-x) = x
  if (is_same<tensor_negative>(e)) {
    return e.get<tensor_negative>().expr();
  }

  // -S is -(S) for a sum S in normal form; a sum whose sign the rule pulls
  // out is flipped term by term instead, so the result is in normal form
  if (is_same<tensor_add>(e) && detail::pulls_sign_out(e.get<tensor_add>())) {
    return detail::negate_terms(e.get<tensor_add>());
  }

  return make_expression<tensor_negative>(e);
}

} // namespace numsim::cas
