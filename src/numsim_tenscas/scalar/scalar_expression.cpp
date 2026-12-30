#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/tag_invoke.h>
#include <numsim_tenscas/functions.h>
#include <numsim_tenscas/scalar/scalar_add.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <numsim_tenscas/scalar/scalar_constant_recognition.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/scalar/scalar_globals.h>
#include <numsim_tenscas/scalar/scalar_negative.h>
#include <numsim_tenscas/scalar/scalar_zero.h>

namespace numsim::tenscas {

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

  // a sum is stored flat: -S flips each term
  if (is_same<scalar_add>(e))
    return detail::negate_terms(e.get<scalar_add>());

  if (detail::has_no_sign<domain_traits<scalar_expression>>(e))
    return e;

  // #310 — sign is inferred lazily on query, not propagated here.
  return make_expression<scalar_negative>(e);
}

} // namespace numsim::tenscas
