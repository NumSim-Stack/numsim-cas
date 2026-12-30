#ifndef SCALAR_ACOSH_H
#define SCALAR_ACOSH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_acosh final : public unary_op<scalar_node_base_t<scalar_acosh>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_acosh>>;

  using base::base;
  scalar_acosh(scalar_acosh const &expr)
      : base(static_cast<base const &>(expr)) {}
  scalar_acosh(scalar_acosh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_acosh() = delete;
  ~scalar_acosh() override = default;
  const scalar_acosh &operator=(scalar_acosh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // SCALAR_ACOSH_H
