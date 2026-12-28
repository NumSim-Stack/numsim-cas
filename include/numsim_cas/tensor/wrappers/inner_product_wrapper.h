#ifndef INNER_PRODUCT_WRAPPER_H
#define INNER_PRODUCT_WRAPPER_H

#include <algorithm>
#include <numsim_cas/core/binary_op.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_shape_validation.h>
#include <stdexcept>
#include <vector>

namespace numsim::cas {

class inner_product_wrapper final
    : public binary_op<tensor_node_base_t<inner_product_wrapper>,
                       tensor_expression> {
public:
  using base =
      binary_op<tensor_node_base_t<inner_product_wrapper>, tensor_expression>;

  template <typename LHS, typename RHS, typename SeqLHS, typename SeqRHS>
  inner_product_wrapper(LHS &&_lhs, SeqLHS &&_lhs_indices, RHS &&_rhs,
                        SeqRHS &&_rhs_indices)
      : base(std::forward<LHS>(_lhs), std::forward<RHS>(_rhs), _lhs.get().dim(),
             _lhs.get().rank() + _rhs.get().rank() - _lhs_indices.size() -
                 _rhs_indices.size()),
        m_lhs_indices(std::forward<SeqLHS>(_lhs_indices)),
        m_rhs_indices(std::forward<SeqRHS>(_rhs_indices)) {
    detail::validate_contraction("inner_product", base::expr_lhs().get(),
                                 m_lhs_indices, base::expr_rhs().get(),
                                 m_rhs_indices);
  }

  static constexpr bool nothrow_move =
      base::nothrow_move && detail::nothrow_take_v<sequence>;
  // NOLINTNEXTLINE(performance-noexcept-move-constructor)
  inner_product_wrapper(inner_product_wrapper &&data) noexcept(nothrow_move)
      : base(std::move(static_cast<base &&>(data))),
        m_lhs_indices(detail::take_unless_operand(data, data.m_lhs_indices)),
        m_rhs_indices(detail::take_unless_operand(data, data.m_rhs_indices)) {}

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

#endif // INNER_PRODUCT_WRAPPER_H
