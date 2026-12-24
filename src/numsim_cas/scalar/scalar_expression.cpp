#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/tag_invoke.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_add.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/scalar/scalar_constant_recognition.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <numsim_cas/scalar/scalar_globals.h>
#include <numsim_cas/scalar/scalar_negative.h>
#include <numsim_cas/scalar/scalar_zero.h>

namespace numsim::cas {

expression_holder<scalar_expression>
tag_invoke(detail::neg_fn, std::type_identity<scalar_expression>,
           expression_holder<scalar_expression> const &e) {
  // A number negates to its canonical constant.
  if (auto const v = detail::try_extract_scalar_number(e))
    return detail::tag_invoke(detail::make_constant_fn{},
                              std::type_identity<scalar_expression>{}, -*v);

  // -(-x) = x — preserves x's existing assumptions automatically.
  if (is_same<scalar_negative>(e)) {
    return e.get<scalar_negative>().expr();
  }

  // -S is -(S) for a sum S in normal form; a sum whose sign the rule pulls
  // out is flipped term by term instead, so the result is in normal form
  if (is_same<scalar_add>(e) && detail::pulls_sign_out(e.get<scalar_add>()))
    return detail::negate_terms(e.get<scalar_add>());

  // #310 — sign is inferred lazily on query, not propagated here.
  return make_expression<scalar_negative>(e);
}

} // namespace numsim::cas
