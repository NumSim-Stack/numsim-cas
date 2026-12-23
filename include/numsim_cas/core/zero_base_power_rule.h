#ifndef NUMSIM_CAS_CORE_ZERO_BASE_POWER_RULE_H
#define NUMSIM_CAS_CORE_ZERO_BASE_POWER_RULE_H

#include <utility>

namespace numsim::cas::detail {

// d(0^h) = dh * 0^h / h for a numeric zero base. It is 0 where h > 0, as 0^h
// is flat there, and non-finite where h <= 0, so the derivative is never
// defined where 0^h is not; the general rule folds log(0) * 0 to 0 instead.
template <typename Expr, typename Derivative>
[[nodiscard]] auto zero_base_power_derivative(Expr const &g, Expr const &h,
                                              Derivative dh) {
  return std::move(dh) * (pow(g, h) / h);
}

// d(g^h) for a base g constant in the variable that may be zero only at
// evaluation: the rule above where base_is_zero holds, the log rule elsewhere,
// whose g^h * log(g) is 0 * -inf at g = 0.
template <typename Cond, typename Expr, typename Derivative, typename General>
[[nodiscard]] General
constant_base_power_derivative(Cond const &base_is_zero, Expr const &g,
                               Expr const &h, Derivative const &dh,
                               General log_rule) {
  return if_then_else(base_is_zero,
                      General{zero_base_power_derivative(g, h, dh)},
                      std::move(log_rule));
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_ZERO_BASE_POWER_RULE_H
