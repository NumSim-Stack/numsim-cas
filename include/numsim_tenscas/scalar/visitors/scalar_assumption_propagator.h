#ifndef SCALAR_ASSUMPTION_PROPAGATOR_H
#define SCALAR_ASSUMPTION_PROPAGATOR_H

#include <numsim_tenscas/core/assumptions.h>
#include <numsim_tenscas/core/node_memo.h>
#include <numsim_tenscas/scalar/scalar_all.h>

namespace numsim::tenscas {

class scalar_assumption_propagator final : public scalar_visitor_const_t {
public:
  using expr_holder_t = expression_holder<scalar_expression>;

  numeric_assumption_manager apply(expr_holder_t const &expr);

  // Leaf nodes
  void operator()(scalar const &) override;
  void operator()(scalar_zero const &) override;
  void operator()(scalar_one const &) override;
  void operator()(scalar_constant const &) override;

  // Arithmetic
  void operator()(scalar_add const &) override;
  void operator()(scalar_mul const &) override;
  void operator()(scalar_negative const &) override;
  void operator()(scalar_pow const &) override;
  // Functions
  void operator()(scalar_sin const &) override;
  void operator()(scalar_cos const &) override;
  void operator()(scalar_tan const &) override;
  void operator()(scalar_exp const &) override;
  void operator()(scalar_log const &) override;
  void operator()(scalar_sqrt const &) override;
  void operator()(scalar_abs const &) override;
  void operator()(scalar_sign const &) override;
  void operator()(scalar_asin const &) override;
  void operator()(scalar_acos const &) override;
  void operator()(scalar_atan const &) override;
  void operator()(scalar_sinh const &) override;
  void operator()(scalar_cosh const &) override;
  void operator()(scalar_tanh const &) override;
  void operator()(scalar_asinh const &) override;
  void operator()(scalar_acosh const &) override;
  void operator()(scalar_atanh const &) override;
  void operator()(scalar_hypot1 const &) override;
  void operator()(scalar_named_expression const &) override;

  // ─── Comparison nodes (#136) — evaluate to 0/1 (Real) ──────────────
  void operator()(scalar_lt const &) override;
  void operator()(scalar_gt const &) override;
  void operator()(scalar_le const &) override;
  void operator()(scalar_ge const &) override;
  void operator()(scalar_eq const &) override;
  void operator()(scalar_ne const &) override;

  // ─── Min / max (#137) ─────────────────────────────────────────────
  void operator()(scalar_max const &) override;
  void operator()(scalar_min const &) override;

  // ─── if_then_else (#135) ─────────────────────────────────────────
  void operator()(scalar_if_then_else const &) override;

private:
  // The range facts of a function node, from the function table.
  template <typename Node> void from_table(Node const &v);

  // Shared body for all six comparison overrides — recurses into both
  // sides (to populate the inference cache) and writes the standard
  // indicator assumptions into m_result.
  template <typename BinaryNode>
  void handle_comparison_node(BinaryNode const &v);

  numeric_assumption_manager m_result;
  // Facts of the nodes finished in the running call.
  detail::node_memo<numeric_assumption_manager> m_memo;
};

/// Convenience: propagate assumptions bottom-up through the expression tree.
numeric_assumption_manager
propagate_assumptions(expression_holder<scalar_expression> const &expr);

} // namespace numsim::tenscas

#endif // SCALAR_ASSUMPTION_PROPAGATOR_H
