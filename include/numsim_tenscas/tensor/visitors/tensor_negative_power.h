#ifndef TENSOR_NEGATIVE_POWER_H
#define TENSOR_NEGATIVE_POWER_H

#include <cstdint>
#include <limits>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_std.h>

namespace numsim::tenscas::detail {

// A^n for n < 0, written as inv(A^(-n)): the form the inverse rule of the
// differentiation visitors handles, so they need no rule of their own.
// -exponent overflows for the most negative int64, so that one is refused.
[[nodiscard]] inline expression_holder<tensor_expression>
negative_power_as_inverse(expression_holder<tensor_expression> const &base,
                          std::int64_t exponent) {
  if (exponent == std::numeric_limits<std::int64_t>::min())
    throw invalid_expression_error(
        "diff: tensor exponent must be an integer constant whose magnitude "
        "fits int64");
  return inv(pow(base, -exponent));
}

} // namespace numsim::tenscas::detail

#endif // TENSOR_NEGATIVE_POWER_H
