#include <numsim_tenscas/core/operators.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor/simplifier/tensor_with_scalar_simplifier_mul.h>
#include <numsim_tenscas/tensor/tensor_operators.h>

namespace numsim::tenscas {
namespace tensor_with_scalar_detail {
namespace simplifier {

// lhs := scalar_expression
// rhs := tensor_expression

// c*(c'*T) -> (c'*c)*T through operator*, which drops a folded 0 or 1 and
// moves a negative coefficient out: -(3*T), not -(3)*T.
mul_base::expr_holder_tensor_t
mul_base::dispatch(tensor_scalar_mul const &rhs) {
  return (rhs.expr_lhs() * m_lhs) * rhs.expr_rhs();
}

// c*(-T) -> -(c*T): the sign stays outside, as in scalar products.
mul_base::expr_holder_tensor_t mul_base::dispatch(tensor_negative const &rhs) {
  return -(m_lhs * rhs.expr());
}

} // namespace simplifier
} // namespace tensor_with_scalar_detail
} // namespace numsim::tenscas
