#ifndef NUMSIM_TENSCAS_CORE_ZERO_BASE_POWER_RULE_H
#define NUMSIM_TENSCAS_CORE_ZERO_BASE_POWER_RULE_H

#include <utility>

namespace numsim::tenscas::detail {

// d(0^h) = dh * 0^h / h for a zero base: 0 where h > 0, as 0^h is flat there,
// and non-finite where h <= 0, never defined where 0^h is not; the general rule
// folds log(0) * 0 to 0 instead.
template <typename Expr, typename Derivative>
[[nodiscard]] auto zero_base_power_derivative(Expr const &g, Expr const &h,
                                              Derivative dh) {
  return std::move(dh) * (pow(g, h) / h);
}

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_ZERO_BASE_POWER_RULE_H
