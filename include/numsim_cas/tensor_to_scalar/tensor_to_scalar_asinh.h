#ifndef TENSOR_TO_SCALAR_ASINH_H
#define TENSOR_TO_SCALAR_ASINH_H

#include <numsim_cas/core/unary_op.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::cas {

class tensor_to_scalar_asinh final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_asinh>> {
public:
  using base = unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_asinh>>;

  using base::base;
  tensor_to_scalar_asinh(tensor_to_scalar_asinh const &expr)
      : base(static_cast<base const &>(expr)) {}
  tensor_to_scalar_asinh(tensor_to_scalar_asinh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_to_scalar_asinh() = delete;
  ~tensor_to_scalar_asinh() override = default;
  const tensor_to_scalar_asinh &operator=(tensor_to_scalar_asinh &&) = delete;

private:
};
} // namespace numsim::cas

#endif // TENSOR_TO_SCALAR_ASINH_H
