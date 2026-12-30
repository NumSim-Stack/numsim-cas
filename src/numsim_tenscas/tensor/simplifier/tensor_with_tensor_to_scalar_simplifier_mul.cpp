#include <numsim_tenscas/core/operators.h>
#include <numsim_tenscas/functions.h>
#include <numsim_tenscas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_tenscas/tensor/simplifier/tensor_with_tensor_to_scalar_simplifier_mul.h>
#include <numsim_tenscas/tensor/tensor_negative.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/simplifier/tensor_to_scalar_simplifier_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_negative.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

namespace numsim::tenscas {
namespace tensor_with_tensor_to_scalar_detail {
namespace simplifier {

// (T × f) × g  →  T × (f × g)
// Collapse nested tensor_to_scalar_with_tensor_mul on the lhs by
// pushing the inner-lhs tensor outward and folding the two t2s
// factors via the existing t2s × t2s mul (which has its own
// simplifier).
mul_base::expr_holder_tensor_t
mul_base::dispatch(tensor_to_scalar_with_tensor_mul const &lhs) {
  return lhs.expr_lhs() * (lhs.expr_rhs() * m_rhs);
}

// (s × T) × g  →  s × (T × g)
// Bubble the scalar coefficient outward. The inner T × g re-enters
// this simplifier (terminates at the default since T is no longer a
// tensor_scalar_mul nor a t2s-with-tensor-mul under the canonicalised
// build path). The outer s × (...) routes through the existing
// tensor × scalar operator.
//
// `tensor_scalar_mul` operand convention: `expr_lhs()` is the
// *scalar* coefficient and `expr_rhs()` is the *tensor* body. (Yes
// it's lhs=scalar even though the node is named "tensor_scalar_mul";
// match the convention used by tensor_with_scalar_simplifier_mul.cpp,
// which also computes `rhs.expr_lhs() * scalar` to merge
// coefficients.) Misreading this swap would silently corrupt the
// product — read either site to confirm before changing.
mul_base::expr_holder_tensor_t
mul_base::dispatch(tensor_scalar_mul const &lhs) {
  return lhs.expr_lhs() * (lhs.expr_rhs() * m_rhs);
}

// (-T) × g  →  -(T × g): the sign stays outside, so a negative coefficient
// of T still merges with g through the tensor_scalar_mul dispatch.
mul_base::expr_holder_tensor_t mul_base::dispatch(tensor_negative const &lhs) {
  return -(lhs.expr() * m_rhs);
}

std::optional<mul_base::expr_holder_tensor_t>
scalar_factor_out(mul_base::expr_holder_tensor_t const &lhs,
                  mul_base::expr_holder_t2s_t const &rhs) {
  // T*(-g) is -(T*g), as (-c)*T is -(c*T), also for a sum g whose sign or
  // numeric content is taken out
  if (auto const g =
          detail::numeric_operand<domain_traits<tensor_to_scalar_expression>>(
              rhs)) {
    auto rest = lhs * g->second;
    if (is_one(-g->first))
      return -std::move(rest);
    return domain_traits<scalar_expression>::make_constant(g->first) *
           std::move(rest);
  }
  auto [s, rest] = tensor_to_scalar_detail::simplifier::scalar_factor(rhs);
  if (!s.is_valid())
    return std::nullopt;
  return std::move(s) * (lhs * std::move(rest));
}

} // namespace simplifier
} // namespace tensor_with_tensor_to_scalar_detail
} // namespace numsim::tenscas
