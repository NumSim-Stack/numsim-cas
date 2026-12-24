#ifndef NUMSIM_CAS_TENSOR_ISOTROPIC_FUNCTIONS_H
#define NUMSIM_CAS_TENSOR_ISOTROPIC_FUNCTIONS_H

#include <numsim_cas/tensor/isotropic_kind.h>
#include <numsim_cas/tensor/tensor_expression.h>

namespace numsim::cas {

// The fourth-order derivative ∂f(A)/∂A of an isotropic tensor function, as a
// SYMBOLIC expression (#326): ∂f/∂A = Σ_{i,j} [f; λ_i, λ_j] (E_i ⊙ E_j),
// built from divided-difference and eigenprojection nodes. Because those
// primitives are themselves differentiable, the result differentiates to
// arbitrary order via the generic chain rule (d²f/dA², …). This explicit
// expansion remains available to callers; ordinary differentiation retains
// the compact tensor_isotropic_function node with its derivative order.
[[nodiscard]] expression_holder<tensor_expression>
isotropic_tangent(expression_holder<tensor_expression> const &A,
                  isotropic_kind kind);

// Isotropic tensor functions of a symmetric rank-2 tensor A (#227):
// f(A) = Σ f(λ_i) E_i, applied spectrally. These build the
// tensor_isotropic_function node, so evaluation is robust at coincident
// eigenvalues (basis-invariant sum) and differentiation dispatches to the
// next derivative order, evaluated by the native tmech function wrapper.
//
// A must be a symmetric rank-2 tensor of dimension 2 or 3. These overload
// the scalar/t2s exp/log/sqrt, which are concept-constrained to their own
// domains, so a tensor argument dispatches here unambiguously.
//
// pow(A, p) is not provided: pow(tensor, scalar) already means the integer
// matrix power; the real-exponent isotropic power is a separate follow-up.

[[nodiscard]] expression_holder<tensor_expression>
exp(expression_holder<tensor_expression> const &A);

[[nodiscard]] expression_holder<tensor_expression>
log(expression_holder<tensor_expression> const &A);

[[nodiscard]] expression_holder<tensor_expression>
sqrt(expression_holder<tensor_expression> const &A);

} // namespace numsim::cas

#endif // NUMSIM_CAS_TENSOR_ISOTROPIC_FUNCTIONS_H
