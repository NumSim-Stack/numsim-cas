#ifndef SCALAR_HYPOT1_H
#define SCALAR_HYPOT1_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

// hypot1(x) = sqrt(x^2 + 1), evaluated as std::hypot(x, 1): no overflow of x^2
// for |x| > sqrt(DBL_MAX). It is the denominator of asinh'.
class scalar_hypot1 final : public unary_op<scalar_node_base_t<scalar_hypot1>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_hypot1>>;

  using base::base;
  scalar_hypot1(scalar_hypot1 const &expr)
      : base(static_cast<base const &>(expr)) {}
  scalar_hypot1(scalar_hypot1 &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_hypot1() = delete;
  ~scalar_hypot1() override = default;
  const scalar_hypot1 &operator=(scalar_hypot1 &&) = delete;

private:
};
} // namespace numsim::tenscas

#endif // SCALAR_HYPOT1_H
