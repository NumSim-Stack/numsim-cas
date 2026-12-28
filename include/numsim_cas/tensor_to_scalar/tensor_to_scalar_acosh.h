#ifndef TENSOR_TO_SCALAR_ACOSH_H
#define TENSOR_TO_SCALAR_ACOSH_H

#include <numsim_cas/core/unary_op.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::cas {

class tensor_to_scalar_acosh final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_acosh>> {
public:
  using base = unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_acosh>>;

  using base::base;
  tensor_to_scalar_acosh(tensor_to_scalar_acosh const &expr)
      : base(static_cast<base const &>(expr)) {}
  tensor_to_scalar_acosh(tensor_to_scalar_acosh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_to_scalar_acosh() = delete;
  ~tensor_to_scalar_acosh() override = default;
  const tensor_to_scalar_acosh &operator=(tensor_to_scalar_acosh &&) = delete;

private:
};
} // namespace numsim::cas

#endif // TENSOR_TO_SCALAR_ACOSH_H
