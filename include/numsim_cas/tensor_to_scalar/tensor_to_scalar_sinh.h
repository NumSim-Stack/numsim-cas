#ifndef TENSOR_TO_SCALAR_SINH_H
#define TENSOR_TO_SCALAR_SINH_H

#include <numsim_cas/core/unary_op.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::cas {

class tensor_to_scalar_sinh final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_sinh>> {
public:
  using base = unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_sinh>>;

  using base::base;
  tensor_to_scalar_sinh(tensor_to_scalar_sinh const &expr)
      : base(static_cast<base const &>(expr)) {}
  tensor_to_scalar_sinh(tensor_to_scalar_sinh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_to_scalar_sinh() = delete;
  ~tensor_to_scalar_sinh() override = default;
  const tensor_to_scalar_sinh &operator=(tensor_to_scalar_sinh &&) = delete;

private:
};
} // namespace numsim::cas

#endif // TENSOR_TO_SCALAR_SINH_H
