#ifndef TENSOR_TO_SCALAR_TANH_H
#define TENSOR_TO_SCALAR_TANH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

class tensor_to_scalar_tanh final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_tanh>> {
public:
  using base = unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_tanh>>;

  using base::base;
  tensor_to_scalar_tanh(tensor_to_scalar_tanh const &expr)
      : base(static_cast<base const &>(expr)) {}
  tensor_to_scalar_tanh(tensor_to_scalar_tanh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_to_scalar_tanh() = delete;
  ~tensor_to_scalar_tanh() override = default;
  const tensor_to_scalar_tanh &operator=(tensor_to_scalar_tanh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_TANH_H
