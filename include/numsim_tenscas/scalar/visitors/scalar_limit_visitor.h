#ifndef SCALAR_LIMIT_VISITOR_H
#define SCALAR_LIMIT_VISITOR_H

#include <numsim_tenscas/core/limit_algebra.h>
#include <numsim_tenscas/core/limit_memo.h>
#include <numsim_tenscas/core/limit_result.h>
#include <numsim_tenscas/scalar/scalar_all.h>

namespace numsim::tenscas {

class scalar_limit_visitor final : public scalar_visitor_const_t,
                                   protected limit_algebra {
public:
  using expr_holder_t = expression_holder<scalar_expression>;

  scalar_limit_visitor(expr_holder_t const &limit_var, limit_target target);

  limit_result apply(expr_holder_t const &expr);
  // Number of nodes whose limit was evaluated, over all queries.
  [[nodiscard]] std::size_t node_evaluations() const {
    return m_memo.evaluations();
  }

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
  void operator()(scalar_sinh const &) override;
  void operator()(scalar_cosh const &) override;
  void operator()(scalar_tanh const &) override;
  void operator()(scalar_asinh const &) override;
  void operator()(scalar_acosh const &) override;
  void operator()(scalar_atanh const &) override;
  void operator()(scalar_hypot1 const &) override;
  void operator()(scalar_log const &) override;
  void operator()(scalar_sqrt const &) override;
  void operator()(scalar_abs const &) override;
  void operator()(scalar_sign const &) override;
  void operator()(scalar_asin const &) override;
  void operator()(scalar_acos const &) override;
  void operator()(scalar_atan const &) override;
  void operator()(scalar_named_expression const &) override;

  // ─── Comparison nodes (#136) ─────────────────────────────────────
  void operator()(scalar_lt const &) override;
  void operator()(scalar_gt const &) override;
  void operator()(scalar_le const &) override;
  void operator()(scalar_ge const &) override;
  void operator()(scalar_eq const &) override;
  void operator()(scalar_ne const &) override;

  // ─── Min / max (#137) ────────────────────────────────────────────
  void operator()(scalar_max const &) override;
  void operator()(scalar_min const &) override;

  // ─── if_then_else (#135) ─────────────────────────────────────────
  void operator()(scalar_if_then_else const &) override;

private:
  struct limit_context;
  // sign of expr on the approach to the target, as limit_sign::near_target
  int sign_near_target(expr_holder_t const &expr);
  bool vanishes_like_power(expr_holder_t const &expr);
  void inverse_trig(expr_holder_t const &arg, bool is_asin);

  expr_holder_t m_limit_var;
  limit_target m_target;
  limit_result m_result;
  limit_sign::memo m_memo;
};

} // namespace numsim::tenscas

#endif // SCALAR_LIMIT_VISITOR_H
