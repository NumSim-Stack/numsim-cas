#ifndef SCALAR_ATANH_H
#define SCALAR_ATANH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_atanh final : public unary_op<scalar_node_base_t<scalar_atanh>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_atanh>>;

  using base::base;
  scalar_atanh(scalar_atanh const &expr)
      : base(static_cast<base const &>(expr)) {}
  scalar_atanh(scalar_atanh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_atanh() = delete;
  ~scalar_atanh() override = default;
  const scalar_atanh &operator=(scalar_atanh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // SCALAR_ATANH_H
