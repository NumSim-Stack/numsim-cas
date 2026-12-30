#ifndef TENSOR_TO_SCALAR_ADD_H
#define TENSOR_TO_SCALAR_ADD_H

#include <numsim_tenscas/core/n_ary_tree.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

template <> inline constexpr bool is_sum_node_v<tensor_to_scalar_add> = true;

class tensor_to_scalar_add final
    : public n_ary_tree<tensor_to_scalar_node_base_t<tensor_to_scalar_add>> {
public:
  using expr_t = tensor_to_scalar_expression;
  using base = n_ary_tree<tensor_to_scalar_node_base_t<tensor_to_scalar_add>>;
  using base::base;

  tensor_to_scalar_add() : base() {}
  ~tensor_to_scalar_add() override = default;
  tensor_to_scalar_add(tensor_to_scalar_add const &data)
      : base(static_cast<base const &>(data)) {}
  tensor_to_scalar_add(tensor_to_scalar_add &&data) noexcept(false)
      : base(std::forward<base>(data)) {}

  const tensor_to_scalar_add &operator=(tensor_to_scalar_add &&) = delete;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_ADD_H
