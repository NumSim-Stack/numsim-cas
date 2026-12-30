#ifndef OUTER_PRODUCT_WRAPPER_H
#define OUTER_PRODUCT_WRAPPER_H

#include <numsim_tenscas/core/binary_op.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor/tensor_shape_validation.h>

namespace numsim::tenscas {

class outer_product_wrapper final
    : public binary_op<tensor_node_base_t<outer_product_wrapper>,
                       tensor_expression> {
public:
  using base =
      binary_op<tensor_node_base_t<outer_product_wrapper>, tensor_expression>;

  template <typename LHS, typename RHS>
  outer_product_wrapper(LHS &&_lhs, sequence &&_lhs_indices, RHS &&_rhs,
                        sequence &&_rhs_indices)
      : base(std::forward<LHS>(_lhs), std::forward<RHS>(_rhs), _lhs.get().dim(),
             _lhs.get().rank() + _rhs.get().rank()),
        m_lhs_indices(std::move(_lhs_indices)),
        m_rhs_indices(std::move(_rhs_indices)) {
    detail::validate_outer_product("otimes", base::expr_lhs().get(),
                                   m_lhs_indices, base::expr_rhs().get(),
                                   m_rhs_indices);
  }

  outer_product_wrapper(outer_product_wrapper const &) = default;
  // Copies the indices of a source that is an operand; its parents read them.
  outer_product_wrapper(outer_product_wrapper &&data) noexcept(false)
      : base(static_cast<base &&>(data)),
        m_lhs_indices(detail::take_unless_operand(data, data.m_lhs_indices)),
        m_rhs_indices(detail::take_unless_operand(data, data.m_rhs_indices)) {}

  const auto &indices_lhs() const noexcept { return m_lhs_indices; }
  const auto &indices_rhs() const noexcept { return m_rhs_indices; }

  [[nodiscard]] auto fields() const noexcept {
    return std::tie(m_lhs_indices, m_rhs_indices);
  }

protected:
  sequence m_lhs_indices;
  sequence m_rhs_indices;
};

// template <typename T, typename... Args>
// struct update_hash<
//     numsim::tenscas::binary_op<numsim::tenscas::outer_product_wrapper<T>,
//     Args...>> {
//   using type_t =
//       numsim::tenscas::binary_op<numsim::tenscas::outer_product_wrapper<T>,
//       Args...>;
//   std::size_t operator()(const type_t &expr) const noexcept {
//     std::size_t seed{0};
//     numsim::tenscas::hash_combine(seed, type_t::get_id());
//     numsim::tenscas::hash_combine(seed, expr.expr_lhs().get().hash_value());
//     numsim::tenscas::hash_combine(seed, expr.expr_rhs().get().hash_value());
//     auto const &derived{
//         static_cast<numsim::tenscas::outer_product_wrapper<T> const
//         &>(expr)};
//     numsim::tenscas::hash_combine(seed, derived.indices_lhs());
//     numsim::tenscas::hash_combine(seed, derived.indices_rhs());
//     return seed;
//   }
// };

} // namespace numsim::tenscas

#endif // OUTER_PRODUCT_WRAPPER_H
