#ifndef SCALAR_COS_H
#define SCALAR_COS_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_cos final : public unary_op<scalar_node_base_t<scalar_cos>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_cos>>;

  using base::base;
  scalar_cos(scalar_cos const &expr) : base(static_cast<base const &>(expr)) {}
  scalar_cos(scalar_cos &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_cos() = delete;
  ~scalar_cos() override = default;
  const scalar_cos &operator=(scalar_cos &&) = delete;

private:
};
} // namespace numsim::tenscas
#endif // SCALAR_COS_H
