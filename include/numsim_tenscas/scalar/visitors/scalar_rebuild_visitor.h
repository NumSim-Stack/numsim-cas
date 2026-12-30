#ifndef SCALAR_REBUILD_VISITOR_H
#define SCALAR_REBUILD_VISITOR_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/node_memo.h>
#include <numsim_tenscas/core/operators.h>
#include <numsim_tenscas/core/recursion_depth.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <ranges>

namespace numsim::tenscas {

class scalar_rebuild_visitor : public scalar_visitor_const_t {
public:
  using expr_holder_t = expression_holder<scalar_expression>;

  ~scalar_rebuild_visitor() override = default;

  virtual expr_holder_t apply(expr_holder_t const &expr) {
    // Only the outermost call is an entry point; a nested one may be handed
    // an unset optional child, which passes through.
    if (m_depth.outermost())
      require_valid("scalar_rebuild_visitor::apply", expr);
    if (!expr.is_valid())
      return expr;
    // A rebuilt node may depend only on the node, not on its parent.
    auto const call = m_memo.enter();
    if (auto const *known = m_memo.find(expr))
      return *known;
    auto result = rebuild(expr);
    if (call.descended())
      m_memo.store(expr, result);
    return result;
  }

  void operator()(scalar const &) override { m_result = m_current; }

  void operator()(scalar_zero const &) override { m_result = m_current; }

  void operator()(scalar_one const &) override { m_result = m_current; }

  void operator()(scalar_constant const &) override { m_result = m_current; }

  void operator()(scalar_add const &v) override {
    expr_holder_t result;
    if (v.coeff().is_valid())
      result += apply(v.coeff());
    for (auto &child : v.symbol_map() | std::views::values)
      result += apply(child);
    m_result = std::move(result);
  }

  void operator()(scalar_mul const &v) override {
    expr_holder_t result;
    if (v.coeff().is_valid())
      result *= apply(v.coeff());
    for (auto &child : v.symbol_map() | std::views::values)
      result *= apply(child);
    m_result = std::move(result);
  }

  void operator()(scalar_negative const &v) override {
    m_result = -apply(v.expr());
  }

  void operator()(scalar_named_expression const &v) override {
    m_result = make_expression<scalar_named_expression>(std::string(v.name()),
                                                        apply(v.expr()));
  }

  void operator()(scalar_sin const &v) override {
    m_result = sin(apply(v.expr()));
  }

  void operator()(scalar_cos const &v) override {
    m_result = cos(apply(v.expr()));
  }

  void operator()(scalar_tan const &v) override {
    m_result = tan(apply(v.expr()));
  }

  void operator()(scalar_asin const &v) override {
    m_result = asin(apply(v.expr()));
  }

  void operator()(scalar_acos const &v) override {
    m_result = acos(apply(v.expr()));
  }

  void operator()(scalar_atan const &v) override {
    m_result = atan(apply(v.expr()));
  }

  void operator()(scalar_pow const &v) override {
    m_result = pow(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }

  void operator()(scalar_sqrt const &v) override {
    m_result = sqrt(apply(v.expr()));
  }

  void operator()(scalar_log const &v) override {
    m_result = log(apply(v.expr()));
  }

  void operator()(scalar_exp const &v) override {
    m_result = exp(apply(v.expr()));
  }

  void operator()(scalar_sinh const &v) override {
    m_result = sinh(apply(v.expr()));
  }

  void operator()(scalar_cosh const &v) override {
    m_result = cosh(apply(v.expr()));
  }

  void operator()(scalar_tanh const &v) override {
    m_result = tanh(apply(v.expr()));
  }

  void operator()(scalar_asinh const &v) override {
    m_result = asinh(apply(v.expr()));
  }

  void operator()(scalar_acosh const &v) override {
    m_result = acosh(apply(v.expr()));
  }

  void operator()(scalar_atanh const &v) override {
    m_result = atanh(apply(v.expr()));
  }

  void operator()(scalar_hypot1 const &v) override {
    m_result = hypot1(apply(v.expr()));
  }

  void operator()(scalar_sign const &v) override {
    m_result = sign(apply(v.expr()));
  }

  void operator()(scalar_abs const &v) override {
    m_result = abs(apply(v.expr()));
  }

  // ─── Comparison nodes (#136) ─────────────────────────────────────
  void operator()(scalar_lt const &v) override {
    m_result = lt(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }
  void operator()(scalar_gt const &v) override {
    m_result = gt(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }
  void operator()(scalar_le const &v) override {
    m_result = le(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }
  void operator()(scalar_ge const &v) override {
    m_result = ge(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }
  void operator()(scalar_eq const &v) override {
    m_result = eq(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }
  void operator()(scalar_ne const &v) override {
    m_result = ne(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }
  void operator()(scalar_max const &v) override {
    m_result = max(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }
  void operator()(scalar_min const &v) override {
    m_result = min(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }
  void operator()(scalar_if_then_else const &v) override {
    m_result = if_then_else(apply(v.expr_cond()), apply(v.expr_then()),
                            apply(v.expr_else()));
  }

protected:
  // apply() of a valid node without the table of finished nodes.
  expr_holder_t rebuild(expr_holder_t const &expr) {
    auto const nested = m_depth.enter();
    m_current = expr;
    expr.get<scalar_visitable_t>().accept(*this);
    return std::move(m_result);
  }

  expr_holder_t m_current;
  expr_holder_t m_result;

private:
  detail::recursion_depth m_depth;
  // Rebuilt nodes of the running call.
  detail::node_memo<expr_holder_t> m_memo;
};

} // namespace numsim::tenscas

#endif // SCALAR_REBUILD_VISITOR_H
