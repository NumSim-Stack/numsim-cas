#ifndef SCALAR_MAX_H
#define SCALAR_MAX_H

#include <numsim_tenscas/core/binary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

/**
 * @class scalar_max
 * @brief Two-argument maximum: `max(a, b)`.
 *
 * Models `std::max(a, b)` as a CAS node. Useful for:
 * - **Macauley bracket** `<x>+ = max(x, 0)` (damage activation, ramp yield).
 * - **Clamping** `max(lo, min(hi, x))` (bounded internal variables).
 * - **Stress measures** like `max(|σ_1|, |σ_2|, |σ_3|)`.
 *
 * Equivalent in expressive power to `if_then_else(a > b, a, b)` (#135) but
 * a dedicated node gives:
 * - cleaner printed form (`max(a, b)` vs `a > b ? a : b`),
 * - pattern-matchable construction-time simplifications (`max(x, x) → x`,
 *   `max(c1, c2) → numeric`, idempotence with self-composition),
 * - direct codegen target (`std::max(a, b)`).
 *
 * Differentiation requires `if_then_else` (#135) to express the piecewise
 * derivative symbolically. Until #135 lands, the diff visitor throws
 * `not_implemented_error` — surfacing the gap clearly rather than producing
 * a silent wrong value. Once available, the rule is
 * `d/dx max(a, b) = if_then_else(a > b, da/dx, db/dx)`, with the sub-gradient
 * picking one side at the measure-zero boundary `a == b`.
 *
 * ## Note: `using namespace` clash with `std::max`
 *
 * The free `numsim::tenscas::max(...)` factory is ADL-found for any expression
 * argument. Inside test or user code that also has `std::max` in scope
 * (via `<algorithm>`), an unqualified `max(x, y)` may produce an ambiguous
 * overload error when either operand is a literal numeric type. Either
 * qualify (`numsim::tenscas::max(x, y)`) or pull the CAS overload in via a
 * `using numsim::tenscas::max;` declaration inside the scope.
 *
 * Closes part of #137.
 */
class scalar_max final : public binary_op<scalar_node_base_t<scalar_max>> {
public:
  using base = binary_op<scalar_node_base_t<scalar_max>>;

  using base::base;
  scalar_max(scalar_max const &expr) : base(static_cast<base const &>(expr)) {}
  scalar_max(scalar_max &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_max() = delete;
  ~scalar_max() override = default;
  const scalar_max &operator=(scalar_max &&) = delete;
};

} // namespace numsim::tenscas

#endif // SCALAR_MAX_H
