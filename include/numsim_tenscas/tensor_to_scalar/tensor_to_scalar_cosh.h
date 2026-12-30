#ifndef TENSOR_TO_SCALAR_COSH_H
#define TENSOR_TO_SCALAR_COSH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

class tensor_to_scalar_cosh final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_cosh>> {
public:
  using base = unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_cosh>>;

  using base::base;
  tensor_to_scalar_cosh(tensor_to_scalar_cosh const &expr)
      : base(static_cast<base const &>(expr)) {}
  tensor_to_scalar_cosh(tensor_to_scalar_cosh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_to_scalar_cosh() = delete;
  ~tensor_to_scalar_cosh() override = default;
  const tensor_to_scalar_cosh &operator=(tensor_to_scalar_cosh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_COSH_H
