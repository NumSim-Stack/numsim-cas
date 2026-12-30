#ifndef SCALAR_SINH_H
#define SCALAR_SINH_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_sinh final : public unary_op<scalar_node_base_t<scalar_sinh>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_sinh>>;

  using base::base;
  scalar_sinh(scalar_sinh const &expr)
      : base(static_cast<base const &>(expr)) {}
  scalar_sinh(scalar_sinh &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_sinh() = delete;
  ~scalar_sinh() override = default;
  const scalar_sinh &operator=(scalar_sinh &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // SCALAR_SINH_H
