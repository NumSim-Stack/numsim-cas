#ifndef LIMIT_ALGEBRA_H
#define LIMIT_ALGEBRA_H

#include <numsim_tenscas/core/limit_result.h>

#include <cstdint>
#include <optional>

namespace numsim::tenscas {

class limit_algebra {
protected:
  static limit_result combine_add(limit_result a, limit_result b);
  static limit_result combine_mul(limit_result a, limit_result b);
  static limit_result apply_neg(limit_result a);
  // zero_from_above: the argument that tends to zero is known to stay
  // positive; without it 1/0, 0^(-c) and log(0) have no provable sign.
  // vanishes_like_power: an argument tending to zero does so like a power
  // of the limit variable, so log(0) grows logarithmically.
  static limit_result apply_log(limit_result a, bool zero_from_above,
                                bool vanishes_like_power = false);
  static limit_result apply_pow(limit_result base, limit_result exponent,
                                bool zero_from_above,
                                std::optional<double> degree = std::nullopt);
  // base^exponent with the base's sign near the target (+1, -1 or 0) and the
  // exponent's integer value, if it has one; degree is the value of a constant
  // exponent, which sets the growth rate of a power of a power-like base.
  static limit_result apply_real_pow(limit_result base, limit_result exponent,
                                     int base_sign,
                                     std::optional<std::int64_t> int_exponent,
                                     std::optional<double> degree);
  static limit_result apply_sqrt(limit_result a, bool zero_from_above);
  static limit_result apply_abs(limit_result a);
  static limit_result apply_reciprocal(limit_result a, bool zero_from_above);
  static limit_result apply_exp(limit_result a);
  static limit_result apply_sinh(limit_result a);
  static limit_result apply_cosh(limit_result a);
  static limit_result apply_tanh(limit_result a);
  static limit_result apply_asinh(limit_result a);
  static limit_result apply_acosh(limit_result a);
  static limit_result apply_atanh(limit_result a);
  static limit_result apply_hypot1(limit_result a);
};

} // namespace numsim::tenscas

#endif // LIMIT_ALGEBRA_H
