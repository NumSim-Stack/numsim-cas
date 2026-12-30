#ifndef SCALAR_LOG_H
#define SCALAR_LOG_H

#include <numsim_tenscas/core/binary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_log final : public unary_op<scalar_node_base_t<scalar_log>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_log>>;

  using base::base;
  scalar_log(scalar_log const &expr) : base(static_cast<base const &>(expr)) {}
  scalar_log(scalar_log &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_log() = delete;
  ~scalar_log() override = default;
  const scalar_log &operator=(scalar_log &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // SCALAR_LOG_H
