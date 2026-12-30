#ifndef TENSOR_COFACTOR_POLYNOMIAL_H
#define TENSOR_COFACTOR_POLYNOMIAL_H

#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/scalar/scalar_constant.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

namespace numsim::tenscas::detail {

// cof(A) as a polynomial in A by Cayley-Hamilton, cof(A) = adj(A)^T:
// 2D: I1 I - A^T; 3D: (A^T)^2 - I1 A^T + I2 I. The differentiation visitors
// differentiate it, so the derivative of cof needs no inverse either.
[[nodiscard]] inline expression_holder<tensor_expression>
cofactor_polynomial(expression_holder<tensor_expression> const &A) {
  auto const dim = A.get().dim();
  auto const I = make_expression<identity_tensor>(dim, std::size_t{2});
  // In 1D cof(a) = 1. The evaluator has no 1D cof: tmech::cof gives 1/a
  // there, which would be wrong if that dimension were enabled.
  if (dim == 1)
    return I;
  auto const AT = trans(A);
  auto const I1 = trace(A);
  if (dim == 2)
    return I1 * I - AT;
  if (dim == 3) {
    auto const ATAT = AT * AT;
    auto const half = make_expression<scalar_constant>(scalar_number{1, 2});
    auto const I2 = half * (I1 * I1 - trace(ATAT));
    return ATAT - I1 * AT + I2 * I;
  }
  throw not_implemented_error(
      "cof: the derivative is implemented for dimensions 1 to 3 (got " +
      std::to_string(dim) + ")");
}

} // namespace numsim::tenscas::detail

#endif // TENSOR_COFACTOR_POLYNOMIAL_H
