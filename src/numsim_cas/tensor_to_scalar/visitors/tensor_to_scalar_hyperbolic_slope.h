#ifndef TENSOR_TO_SCALAR_HYPERBOLIC_SLOPE_H
#define TENSOR_TO_SCALAR_HYPERBOLIC_SLOPE_H

#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>

// f'(g) of the inverse hyperbolic nodes and hypot1 f(g), for the derivatives
// with respect to a tensor and to a scalar.
namespace numsim::cas::detail {

// 1/hypot1(g) = 1/sqrt(g^2 + 1), without the overflow of g^2.
inline expression_holder<tensor_to_scalar_expression>
slope(tensor_to_scalar_asinh const &f) {
  return pow(hypot1(f.expr()), -get_scalar_one());
}

// g/hypot1(g).
inline expression_holder<tensor_to_scalar_expression>
slope(tensor_to_scalar_hypot1 const &f) {
  auto const &g = f.expr();
  return g * pow(hypot1(g), -get_scalar_one());
}

// 1/sqrt((g - 1)(g + 1)) as two roots: exact near 1, no overflow for large g.
inline expression_holder<tensor_to_scalar_expression>
slope(tensor_to_scalar_acosh const &f) {
  auto const &g = f.expr();
  auto one = make_expression<tensor_to_scalar_one>();
  return pow(sqrt(g - one) * sqrt(g + one), -get_scalar_one());
}

// 1/((1 - g)(1 + g)): exact factors near ±1, where 1 - g^2 is not.
inline expression_holder<tensor_to_scalar_expression>
slope(tensor_to_scalar_atanh const &f) {
  auto const &g = f.expr();
  auto one = make_expression<tensor_to_scalar_one>();
  return pow((one - g) * (one + g), -get_scalar_one());
}

} // namespace numsim::cas::detail

#endif // TENSOR_TO_SCALAR_HYPERBOLIC_SLOPE_H
