#include <numsim_tenscas/tensor/tensor_isotropic_functions.h>

#include <cstddef>
#include <vector>

#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/eigen_decomposition.h>
#include <numsim_tenscas/scalar/scalar_constant.h>
#include <numsim_tenscas/tensor/isotropic_kind.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

namespace numsim::tenscas {

namespace {

expression_holder<tensor_expression>
build_isotropic(expression_holder<tensor_expression> const &A,
                isotropic_kind kind) {
  if (!A.is_valid() || A.get().rank() != 2)
    throw invalid_expression_error(
        "isotropic tensor function: requires a rank-2 tensor");
  auto const dim = A.get().dim();
  if (dim != 2 && dim != 3)
    throw invalid_expression_error(
        "isotropic tensor function: only dimension 2 or 3 is supported");
  return make_expression<tensor_isotropic_function>(A, kind);
}

expression_holder<tensor_expression>
tangent_terms(expression_holder<tensor_expression> const &A,
              isotropic_kind kind) {
  // ∂f/∂A = Σ_{i,j} [f; λ_i, λ_j] (E_i ⊙ E_j), with the minor-symmetric
  // product E_i ⊙ E_j = ½(otimesu + otimesl). The i==j terms carry
  // [f;λ_i,λ_i]=f'(λ_i) with E_i ⊙ E_i = E_i⊗E_i; the i≠j terms carry the
  // divided difference [f;λ_i,λ_j] — coincidence-safe and differentiable.
  eigen_decomposition eig(A);
  const std::size_t dim = A.get().dim();
  auto const half = make_expression<scalar_constant>(scalar_number{1, 2});
  expression_holder<tensor_expression> tangent;
  for (std::size_t i = 0; i < dim; ++i) {
    auto Ei = eig.basis(i);
    for (std::size_t j = 0; j < dim; ++j) {
      auto Ej = eig.basis(j);
      auto ddij = make_expression<tensor_to_scalar_divided_difference>(
          A, kind, std::vector<std::size_t>{i, j});
      auto coeff = ddij * half;                      // t2s
      auto sym = otimesu(Ei, Ej) + otimesl(Ei, Ej);  // rank-4
      auto term = std::move(sym) * std::move(coeff); // tensor * t2s
      tangent = tangent.is_valid() ? tangent + term : term;
    }
  }
  return tangent;
}

} // namespace

expression_holder<tensor_expression>
exp(expression_holder<tensor_expression> const &A) {
  return build_isotropic(A, isotropic_kind::exp);
}

expression_holder<tensor_expression>
log(expression_holder<tensor_expression> const &A) {
  return build_isotropic(A, isotropic_kind::log);
}

expression_holder<tensor_expression>
sqrt(expression_holder<tensor_expression> const &A) {
  return build_isotropic(A, isotropic_kind::sqrt);
}

expression_holder<tensor_expression>
isotropic_tangent(expression_holder<tensor_expression> const &A,
                  isotropic_kind kind) {
  return spectral_guard(tangent_terms(A, kind), A, kind);
}

expression_holder<tensor_expression>
spectral_guard(expression_holder<tensor_expression> const &T,
               expression_holder<tensor_expression> const &A,
               isotropic_kind kind) {
  if (!T.is_valid() || kind == isotropic_kind::exp || is_same<tensor_zero>(T))
    return T;
  if (is_same<tensor_spectral_guard>(T)) {
    auto const &guard = T.get<tensor_spectral_guard>();
    if (guard.kind() == kind && guard.expr_rhs() == A)
      return T;
  }
  return make_expression<tensor_spectral_guard>(T, A, kind);
}

expression_holder<tensor_expression>
isotropic_derivative(expression_holder<tensor_expression> const &A,
                     isotropic_kind kind,
                     expression_holder<tensor_expression> const &dA) {
  return spectral_guard(
      inner_product(tangent_terms(A, kind), sequence{3, 4}, dA, sequence{1, 2}),
      A, kind);
}

} // namespace numsim::tenscas
