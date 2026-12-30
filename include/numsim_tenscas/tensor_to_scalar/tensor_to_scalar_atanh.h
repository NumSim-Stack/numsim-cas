#ifndef TENSOR_TO_SCALAR_ATANH_H
#define TENSOR_TO_SCALAR_ATANH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

class tensor_to_scalar_atanh final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_atanh>> {
public:
  using base = unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_atanh>>;

  using base::base;
  tensor_to_scalar_atanh(tensor_to_scalar_atanh const &expr)
      : base(static_cast<base const &>(expr)) {}
  tensor_to_scalar_atanh(tensor_to_scalar_atanh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_to_scalar_atanh() = delete;
  ~tensor_to_scalar_atanh() override = default;
  const tensor_to_scalar_atanh &operator=(tensor_to_scalar_atanh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_ATANH_H
