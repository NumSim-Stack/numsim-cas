#ifndef TENSOR_TO_SCALAR_MUL_H
#define TENSOR_TO_SCALAR_MUL_H

#include <numsim_tenscas/core/n_ary_tree.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

class tensor_to_scalar_mul final
    : public n_ary_tree<tensor_to_scalar_node_base_t<tensor_to_scalar_mul>> {
public:
  using base = n_ary_tree<tensor_to_scalar_node_base_t<tensor_to_scalar_mul>>;
  using base::base;

  tensor_to_scalar_mul() : base() {}
  ~tensor_to_scalar_mul() override = default;
  tensor_to_scalar_mul(tensor_to_scalar_mul const &data)
      : base(static_cast<base const &>(data)) {}
  tensor_to_scalar_mul(tensor_to_scalar_mul &&data) noexcept(false)
      : base(std::forward<base>(data)) {}

  const tensor_to_scalar_mul &operator=(tensor_to_scalar_mul &&) = delete;

  [[nodiscard]] expr_holder_t const *
  scaled_term_core() const noexcept override {
    return lone_term();
  }
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_MUL_H
