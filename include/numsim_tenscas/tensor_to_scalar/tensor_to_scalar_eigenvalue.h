#ifndef TENSOR_TO_SCALAR_EIGENVALUE_H
#define TENSOR_TO_SCALAR_EIGENVALUE_H

#include <cstddef>

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

// #226 — the i-th eigenvalue of a symmetric rank-2 tensor A. Stays an
// opaque scalar at the AST level (materialised only at evaluation, via
// tmech's eigendecomposition), so the symbolic chain rule survives.
// `index` is 0-based into the ascending-sorted eigenvalues.
class tensor_to_scalar_eigenvalue final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_eigenvalue>,
                      tensor_expression> {
public:
  using base =
      unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_eigenvalue>,
               tensor_expression>;

  template <typename E>
  tensor_to_scalar_eigenvalue(E &&e, std::size_t index)
      : base(std::forward<E>(e)), m_index(index) {}

  tensor_to_scalar_eigenvalue(tensor_to_scalar_eigenvalue const &e)
      : base(static_cast<base const &>(e)), m_index(e.m_index) {}
  tensor_to_scalar_eigenvalue(tensor_to_scalar_eigenvalue &&e) noexcept(false)
      : base(std::move(static_cast<base &&>(e))), m_index(e.m_index) {}
  tensor_to_scalar_eigenvalue() = delete;
  ~tensor_to_scalar_eigenvalue() override = default;
  const tensor_to_scalar_eigenvalue &
  operator=(tensor_to_scalar_eigenvalue &&) = delete;

  [[nodiscard]] std::size_t index() const noexcept { return m_index; }

  [[nodiscard]] auto fields() const noexcept { return std::tie(m_index); }

private:
  std::size_t m_index;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_EIGENVALUE_H
