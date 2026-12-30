#ifndef SCALAR_COSH_H
#define SCALAR_COSH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_cosh final : public unary_op<scalar_node_base_t<scalar_cosh>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_cosh>>;

  using base::base;
  scalar_cosh(scalar_cosh const &expr)
      : base(static_cast<base const &>(expr)) {}
  scalar_cosh(scalar_cosh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_cosh() = delete;
  ~scalar_cosh() override = default;
  const scalar_cosh &operator=(scalar_cosh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // SCALAR_COSH_H
