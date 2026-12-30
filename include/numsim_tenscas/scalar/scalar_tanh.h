#ifndef SCALAR_TANH_H
#define SCALAR_TANH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_tanh final : public unary_op<scalar_node_base_t<scalar_tanh>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_tanh>>;

  using base::base;
  scalar_tanh(scalar_tanh const &expr)
      : base(static_cast<base const &>(expr)) {}
  scalar_tanh(scalar_tanh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_tanh() = delete;
  ~scalar_tanh() override = default;
  const scalar_tanh &operator=(scalar_tanh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // SCALAR_TANH_H
