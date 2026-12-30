#ifndef TENSOR_TO_SCALAR_NEGATIVE_H
#define TENSOR_TO_SCALAR_NEGATIVE_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

class tensor_to_scalar_negative final
    : public negation_op<
          tensor_to_scalar_node_base_t<tensor_to_scalar_negative>> {
public:
  using base =
      negation_op<tensor_to_scalar_node_base_t<tensor_to_scalar_negative>>;

  using base::base;
  tensor_to_scalar_negative(tensor_to_scalar_negative &&data) noexcept(false)
      : base(std::move(static_cast<base &&>(data))) {}
  tensor_to_scalar_negative(tensor_to_scalar_negative const &data)
      : base(static_cast<base const &>(data)) {}

  tensor_to_scalar_negative() = delete;
  ~tensor_to_scalar_negative() override = default;
  const tensor_to_scalar_negative &
  operator=(tensor_to_scalar_negative &&) = delete;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_NEGATIVE_H
