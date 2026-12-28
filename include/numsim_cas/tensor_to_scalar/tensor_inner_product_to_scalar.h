#ifndef TENSOR_INNER_PRODUCT_TO_SCALAR_H
#define TENSOR_INNER_PRODUCT_TO_SCALAR_H

#include <numsim_cas/core/binary_op.h>
#include <numsim_cas/tensor/sequence.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_shape_validation.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::cas {

class tensor_inner_product_to_scalar final
    : public binary_op<
          tensor_to_scalar_node_base_t<tensor_inner_product_to_scalar>,
          tensor_expression, tensor_expression> {
public:
  using base =
      binary_op<tensor_to_scalar_node_base_t<tensor_inner_product_to_scalar>,
                tensor_expression, tensor_expression>;

  template <typename LHS, typename RHS, typename SeqLHS, typename SeqRHS>
  tensor_inner_product_to_scalar(LHS &&_lhs, SeqLHS &&_lhs_indices, RHS &&_rhs,
                                 SeqRHS &&_rhs_indices)
      : base(std::forward<LHS>(_lhs), std::forward<RHS>(_rhs)),
        m_lhs_indices(std::forward<SeqLHS>(_lhs_indices)),
        m_rhs_indices(std::forward<SeqRHS>(_rhs_indices)) {
    detail::validate_full_contraction("dot_product", base::expr_lhs().get(),
                                      m_lhs_indices, base::expr_rhs().get(),
                                      m_rhs_indices);
  }

  static constexpr bool nothrow_move =
      base::nothrow_move && detail::nothrow_take_v<sequence>;
  // NOLINTBEGIN(performance-noexcept-move-constructor)
  tensor_inner_product_to_scalar(
      tensor_inner_product_to_scalar &&data) noexcept(nothrow_move)
      : base(std::move(static_cast<base &&>(data))),
        m_lhs_indices(detail::take_unless_operand(data, data.m_lhs_indices)),
        m_rhs_indices(detail::take_unless_operand(data, data.m_rhs_indices)) {}
  // NOLINTEND(performance-noexcept-move-constructor)

  [[nodiscard]] const auto &indices_lhs() const noexcept {
    return m_lhs_indices;
  }

  [[nodiscard]] const auto &indices_rhs() const noexcept {
    return m_rhs_indices;
  }

  // The contraction indices are part of the identity: A:B and A:B^T differ.
  [[nodiscard]] auto fields() const noexcept {
    return std::tie(m_lhs_indices, m_rhs_indices);
  }

protected:
  sequence m_lhs_indices;
  sequence m_rhs_indices;
};

} // namespace numsim::cas

#endif // TENSOR_INNER_PRODUCT_TO_SCALAR_H
