#ifndef NUMSIM_CAS_CORE_ZERO_BASE_POWER_RULE_H
#define NUMSIM_CAS_CORE_ZERO_BASE_POWER_RULE_H

#include <numsim_cas/core/scalar_number.h>

#include <utility>

namespace numsim::cas::detail {

// Whether `g` is the number 0 in any form the domain recognises: its zero
// node, a constant 0 or 0.0, or (tensor_to_scalar) a wrapped scalar 0.
template <typename Traits>
[[nodiscard]] bool is_numeric_zero(typename Traits::expr_holder_t const &g) {
  auto const value = Traits::try_numeric(g);
  return value && *value == scalar_number{0};
}

// d(0^h) = dh * 0^h / h for a numeric zero base. It is 0 where h > 0, as 0^h
// is flat there; the factor 1/h keeps it undefined at h <= 0, where 0^h has
// no derivative, and keeps log(0) * 0 of the general rule from folding to 0.
template <typename Expr, typename Derivative>
[[nodiscard]] auto zero_base_power_derivative(Expr const &g, Expr const &h,
                                              Derivative dh) {
  return std::move(dh) * (pow(g, h) / h);
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_ZERO_BASE_POWER_RULE_H
