#ifndef TENSOR_TO_SCALAR_REBUILD_VISITOR_H
#define TENSOR_TO_SCALAR_REBUILD_VISITOR_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/node_memo.h>
#include <numsim_tenscas/core/operators.h>
#include <numsim_tenscas/core/recursion_depth.h>
#include <numsim_tenscas/eigen_decomposition.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <ranges>

namespace numsim::tenscas {

class tensor_to_scalar_rebuild_visitor
    : public tensor_to_scalar_visitor_const_t {
public:
  using t2s_holder_t = expression_holder<tensor_to_scalar_expression>;
  using scalar_holder_t = expression_holder<scalar_expression>;
  using tensor_holder_t = expression_holder<tensor_expression>;

  ~tensor_to_scalar_rebuild_visitor() override = default;

  virtual t2s_holder_t apply(t2s_holder_t const &expr) {
    // Only the outermost call is an entry point; a nested one may be handed
    // an unset optional child, which passes through.
    if (m_depth.outermost())
      require_valid("tensor_to_scalar_rebuild_visitor::apply", expr);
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

  virtual scalar_holder_t apply_scalar(scalar_holder_t const &expr) {
    return expr;
  }

  virtual tensor_holder_t apply_tensor(tensor_holder_t const &expr) {
    return expr;
  }

  // Leaf nodes
  void operator()(tensor_to_scalar_zero const &) override {
    m_result = m_current;
  }

  void operator()(tensor_to_scalar_one const &) override {
    m_result = m_current;
  }

  // ─── if_then_else (#135 / #210) ─────────────────────────────────
  void operator()(tensor_to_scalar_if_then_else const &v) override {
    m_result = if_then_else(apply(v.expr_cond()), apply(v.expr_then()),
                            apply(v.expr_else()));
  }

  // Unary t2s -> t2s
  void operator()(tensor_to_scalar_negative const &v) override {
    m_result = -apply(v.expr());
  }

  void operator()(tensor_to_scalar_log const &v) override {
    m_result = log(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_exp const &v) override {
    m_result = exp(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_sqrt const &v) override {
    m_result = sqrt(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_asinh const &v) override {
    m_result = asinh(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_acosh const &v) override {
    m_result = acosh(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_atanh const &v) override {
    m_result = atanh(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_hypot1 const &v) override {
    m_result = hypot1(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_sinh const &v) override {
    m_result = sinh(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_cosh const &v) override {
    m_result = cosh(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_tanh const &v) override {
    m_result = tanh(apply(v.expr()));
  }

  // Unary scalar -> t2s (cross-domain!)
  void operator()(tensor_to_scalar_scalar_wrapper const &v) override {
    m_result = domain_traits<tensor_to_scalar_expression>::from_scalar(
        apply_scalar(v.expr()));
  }

  // Unary tensor -> t2s (cross-domain!)
  void operator()(tensor_trace const &v) override {
    m_result = trace(apply_tensor(v.expr()));
  }

  void operator()(tensor_dot const &v) override {
    m_result = dot(apply_tensor(v.expr()));
  }

  void operator()(tensor_det const &v) override {
    m_result = det(apply_tensor(v.expr()));
  }

  void operator()(tensor_norm const &v) override {
    m_result = norm(apply_tensor(v.expr()));
  }

  void operator()(tensor_to_scalar_eigenvalue const &v) override {
    m_result = eigen_decomposition(apply_tensor(v.expr())).value(v.index());
  }

  void operator()(tensor_to_scalar_divided_difference const &v) override {
    m_result = make_expression<tensor_to_scalar_divided_difference>(
        apply_tensor(v.expr()), v.kind(), v.indices());
  }

  // Binary t2s x t2s -> t2s
  void operator()(tensor_to_scalar_pow const &v) override {
    m_result = pow(apply(v.expr_lhs()), apply(v.expr_rhs()));
  }

  // Binary tensor x tensor -> t2s (cross-domain!)
  void operator()(tensor_inner_product_to_scalar const &v) override {
    m_result = make_expression<tensor_inner_product_to_scalar>(
        apply_tensor(v.expr_lhs()), v.indices_lhs(), apply_tensor(v.expr_rhs()),
        v.indices_rhs());
  }

  // N-ary t2s ops
  void operator()(tensor_to_scalar_add const &v) override {
    t2s_holder_t result;
    if (v.coeff().is_valid())
      result += apply(v.coeff());
    for (auto &child : v.symbol_map() | std::views::values)
      result += apply(child);
    m_result = std::move(result);
  }

  void operator()(tensor_to_scalar_mul const &v) override {
    t2s_holder_t result;
    if (v.coeff().is_valid())
      result *= apply(v.coeff());
    for (auto &child : v.symbol_map() | std::views::values)
      result *= apply(child);
    m_result = std::move(result);
  }

protected:
  // apply() of a valid node without the table of finished nodes.
  t2s_holder_t rebuild(t2s_holder_t const &expr) {
    auto const nested = m_depth.enter();
    m_current = expr;
    expr.get<tensor_to_scalar_visitable_t>().accept(*this);
    return std::move(m_result);
  }

  t2s_holder_t m_current;
  t2s_holder_t m_result;

private:
  detail::recursion_depth m_depth;
  // Rebuilt nodes of the running call.
  detail::node_memo<t2s_holder_t> m_memo;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_REBUILD_VISITOR_H
