#ifndef TENSOR_TO_SCALAR_HYPOT1_H
#define TENSOR_TO_SCALAR_HYPOT1_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

// hypot1(g) = sqrt(g^2 + 1), evaluated as std::hypot(g, 1); see scalar_hypot1.
class tensor_to_scalar_hypot1 final
    : public unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_hypot1>> {
public:
  using base = unary_op<tensor_to_scalar_node_base_t<tensor_to_scalar_hypot1>>;

  using base::base;
  tensor_to_scalar_hypot1(tensor_to_scalar_hypot1 const &expr)
      : base(static_cast<base const &>(expr)) {}
  tensor_to_scalar_hypot1(tensor_to_scalar_hypot1 &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  tensor_to_scalar_hypot1() = delete;
  ~tensor_to_scalar_hypot1() override = default;
  const tensor_to_scalar_hypot1 &operator=(tensor_to_scalar_hypot1 &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_HYPOT1_H
