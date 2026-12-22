#ifndef TENSOR_NEGATIVE_POWER_H
#define TENSOR_NEGATIVE_POWER_H

#include <cstdint>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_std.h>

namespace numsim::cas::detail {

// A^n for n < 0, written as inv(A^(-n)): the form the inverse rule of the
// differentiation visitors handles, so they need no rule of their own.
[[nodiscard]] inline expression_holder<tensor_expression>
negative_power_as_inverse(expression_holder<tensor_expression> const &base,
                          std::int64_t exponent) {
  return inv(pow(base, -exponent));
}

} // namespace numsim::cas::detail

#endif // TENSOR_NEGATIVE_POWER_H
