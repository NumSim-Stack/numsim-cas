#ifndef SCALAR_ASINH_H
#define SCALAR_ASINH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_asinh final : public unary_op<scalar_node_base_t<scalar_asinh>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_asinh>>;

  using base::base;
  scalar_asinh(scalar_asinh const &expr)
      : base(static_cast<base const &>(expr)) {}
  scalar_asinh(scalar_asinh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_asinh() = delete;
  ~scalar_asinh() override = default;
  const scalar_asinh &operator=(scalar_asinh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // SCALAR_ASINH_H
