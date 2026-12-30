#ifndef NUMSIM_TENSCAS_SCALAR_CONSTANT_RECOGNITION_H
#define NUMSIM_TENSCAS_SCALAR_CONSTANT_RECOGNITION_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/scalar_number.h>
#include <numsim_tenscas/scalar/scalar_constant.h>
#include <numsim_tenscas/scalar/scalar_negative.h>
#include <numsim_tenscas/scalar/scalar_one.h>
#include <numsim_tenscas/scalar/scalar_zero.h>

namespace numsim::tenscas {

// Numeric-constant recognition (#262, Layer A), of constant nodes only (no
// negation unwrap). is_constant_one is the exact 1 of is_one, the identity of
// a product and an exponent; is_constant_zero a zero of any kind. Kept in this
// leaf header so consumers avoid the scalar_std <-> scalar_domain_traits
// include cycle that delegating to domain_traits::try_numeric would introduce.
[[nodiscard]] inline bool
is_constant_one(expression_holder<scalar_expression> const &e) {
  return is_same<scalar_one>(e) || (is_same<scalar_constant>(e) &&
                                    is_one(e.get<scalar_constant>().value()));
}

[[nodiscard]] inline bool
is_constant_zero(expression_holder<scalar_expression> const &e) {
  return is_same<scalar_zero>(e) ||
         (is_same<scalar_constant>(e) &&
          e.get<scalar_constant>().value() == scalar_number{0});
}

namespace detail {
// The number `e` stands for: zero, one, a constant, or a negation of one of
// them. The single numeric extractor of the scalar domain.
[[nodiscard]] inline std::optional<scalar_number>
try_extract_scalar_number(expression_holder<scalar_expression> const &e) {
  if (!e.is_valid())
    return std::nullopt;
  if (is_same<scalar_zero>(e))
    return scalar_number{0};
  if (is_same<scalar_one>(e))
    return scalar_number{1};
  if (is_same<scalar_constant>(e))
    return e.template get<scalar_constant>().value();
  if (is_same<scalar_negative>(e)) {
    if (auto inner =
            try_extract_scalar_number(e.template get<scalar_negative>().expr()))
      return -*inner;
  }
  return std::nullopt;
}
} // namespace detail

} // namespace numsim::tenscas

#endif // NUMSIM_TENSCAS_SCALAR_CONSTANT_RECOGNITION_H
