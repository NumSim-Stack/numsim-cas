#ifndef TENSOR_TO_SCALAR_POW_H
#define TENSOR_TO_SCALAR_POW_H

#include <numsim_tenscas/core/binary_op.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

class tensor_to_scalar_pow final
    : public binary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_pow>> {
public:
  using base = binary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_pow>>;

  using base::base;
  tensor_to_scalar_pow(tensor_to_scalar_pow const &expr)
      : base(static_cast<base const &>(expr)) {}
  tensor_to_scalar_pow(tensor_to_scalar_pow &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_to_scalar_pow() = delete;
  ~tensor_to_scalar_pow() override = default;
  const tensor_to_scalar_pow &operator=(tensor_to_scalar_pow &&) = delete;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_POW_H
