#ifndef TENSOR_DET_H
#define TENSOR_DET_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

class tensor_det final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_det>,
                      tensor_expression> {
public:
  using base =
      unary_op<tensor_to_scalar_node_base_t<tensor_det>, tensor_expression>;

  using base::base;
  tensor_det(tensor_det const &expr) : base(static_cast<base const &>(expr)) {}
  tensor_det(tensor_det &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_det() = delete;
  ~tensor_det() override = default;
  const tensor_det &operator=(tensor_det &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // TENSOR_DET_H
