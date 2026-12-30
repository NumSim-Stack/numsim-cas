#ifndef TENSOR_TO_SCALAR_EVALUATOR_H
#define TENSOR_TO_SCALAR_EVALUATOR_H

#include <cmath>
#include <ranges>

#include <numsim_tenscas/core/expression.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>
#include <numsim_tenscas/tensor/data/tensor_data.h>
#include <numsim_tenscas/tensor/data/tensor_data_isotropic.h>
#include <numsim_tenscas/tensor/data/tensor_data_to_scalar_wrapper.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_function_domains.h>

namespace numsim::tenscas {

template <typename ValueType>
class tensor_to_scalar_evaluator final
    : public tensor_to_scalar_visitor_const_t {
public:
  using t2s_holder_t = expression_holder<tensor_to_scalar_expression>;
  using tensor_holder_t = expression_holder<tensor_expression>;

  tensor_to_scalar_evaluator() { share_memo(*m_memo); }
  /// Evaluates piecewise nodes under `policy`, which must outlive the
  /// evaluator (a temporary is rejected). Without one, an undefined (NaN)
  /// operand propagates.
  explicit tensor_to_scalar_evaluator(undefined_policy<ValueType> const &policy)
      : m_kernel(policy), m_tensor_eval(policy), m_scalar_eval(policy) {
    share_memo(*m_memo);
  }
  explicit tensor_to_scalar_evaluator(undefined_policy<ValueType> const &&) =
      delete;
  tensor_to_scalar_evaluator(tensor_to_scalar_evaluator const &) = delete;
  tensor_to_scalar_evaluator(tensor_to_scalar_evaluator &&) = delete;
  tensor_to_scalar_evaluator &
  operator=(tensor_to_scalar_evaluator const &) = delete;

  template <typename ExprBase>
  void set(expression_holder<ExprBase> const &symbol,
           std::shared_ptr<tensor_data_base<ValueType>> val) {
    m_tensor_eval.set(symbol, std::move(val));
  }

  template <typename ExprBase>
  void set_scalar(expression_holder<ExprBase> const &symbol, ValueType val) {
    m_scalar_eval.set(symbol, val);
    m_tensor_eval.set_scalar(symbol, val);
  }

  ValueType apply(t2s_holder_t const &expr) {
    require_valid("tensor_to_scalar_evaluator::apply", expr);
    auto const call = m_memo->enter();
    if (auto const *known = m_memo->values.find(expr))
      return m_result = *known;
    expr.template get<tensor_to_scalar_visitable_t>().accept(*this);
    if (call.values.descended() && m_memo->values.shared(expr) &&
        m_memo->values.revisited(expr))
      m_memo->values.store(expr, m_result);
    return m_result;
  }

  // ─── Constants ───────────────────────────────────────────────

  void operator()([[maybe_unused]] tensor_to_scalar_zero const &) override {
    m_result = ValueType{0};
  }

  void operator()([[maybe_unused]] tensor_to_scalar_one const &) override {
    m_result = ValueType{1};
  }

  void operator()(tensor_to_scalar_scalar_wrapper const &v) override {
    m_result = m_scalar_eval.apply(v.expr());
  }

  // ─── if_then_else (#135 / #210) ──────────────────────────────────
  // Lazy on the unselected branch — load-bearing for damage models
  // where the unselected arm may contain expressions that would error
  // at evaluation (e.g. log(x) for x ≤ 0).
  // An undefined condition is decided by the kernel's policy.
  void operator()(tensor_to_scalar_if_then_else const &v) override {
    m_result = m_kernel.select(
        apply(v.expr_cond()), [&] { return apply(v.expr_then()); },
        [&] { return apply(v.expr_else()); });
  }

  // ─── Arithmetic ──────────────────────────────────────────────

  void operator()(tensor_to_scalar_negative const &v) override {
    m_result = -apply(v.expr());
  }

  void operator()(tensor_to_scalar_log const &v) override { function(v); }

  void operator()(tensor_to_scalar_exp const &v) override { function(v); }

  void operator()(tensor_to_scalar_sqrt const &v) override {
    m_result = m_kernel.principal_sqrt(apply(v.expr()));
  }

  void operator()(tensor_to_scalar_asinh const &v) override { function(v); }

  void operator()(tensor_to_scalar_acosh const &v) override { function(v); }

  void operator()(tensor_to_scalar_atanh const &v) override { function(v); }

  void operator()(tensor_to_scalar_hypot1 const &v) override { function(v); }

  void operator()(tensor_to_scalar_sinh const &v) override { function(v); }

  void operator()(tensor_to_scalar_cosh const &v) override { function(v); }

  void operator()(tensor_to_scalar_tanh const &v) override { function(v); }

  void operator()(tensor_to_scalar_add const &v) override {
    ValueType result{0};
    if (v.coeff().is_valid()) {
      result += apply(v.coeff());
    }
    for (auto const &child : v.symbol_map() | std::views::values) {
      result += apply(child);
    }
    m_result = result;
  }

  void operator()(tensor_to_scalar_mul const &v) override {
    ValueType result{1};
    if (v.coeff().is_valid()) {
      result = apply(v.coeff());
    }
    for (auto const &child : v.symbol_map() | std::views::values) {
      result *= apply(child);
    }
    m_result = result;
  }

  void operator()(tensor_to_scalar_pow const &v) override {
    const ValueType base{apply(v.expr_lhs())};
    m_result = m_kernel.template checked_apply<detail::fn_pow>(
        base, apply(v.expr_rhs()));
  }

  // ─── Tensor → scalar operations ─────────────────────────────

  void operator()(tensor_trace const &v) override {
    m_result = eval_tensor_to_scalar<tmech_ops::trace_op>(v.expr());
  }

  void operator()(tensor_det const &v) override {
    m_result = eval_tensor_to_scalar<tmech_ops::det_op>(v.expr());
  }

  void operator()(tensor_norm const &v) override {
    m_result = eval_tensor_to_scalar<tmech_ops::norm_op>(v.expr());
  }

  void operator()(tensor_dot const &v) override {
    m_result = eval_tensor_to_scalar<tmech_ops::dcontract_self_op>(v.expr());
  }

  void operator()(tensor_to_scalar_eigenvalue const &v) override {
    auto data = m_tensor_eval.apply(v.expr());
    const auto dim = data->dim();
    const auto rank = data->rank();
    tensor_data_eigenvalue_wrapper<ValueType> op(*data, v.index());
    m_result = op.evaluate(dim, rank);
  }

  void operator()(tensor_to_scalar_divided_difference const &v) override {
    auto data = m_tensor_eval.apply(v.expr());
    const auto dim = data->dim();
    const auto rank = data->rank();
    tensor_data_divided_difference_wrapper<ValueType> op(*data, v.kind(),
                                                         v.indices(), m_kernel);
    m_result = op.evaluate(dim, rank);
  }

  void operator()(tensor_inner_product_to_scalar const &v) override {
    auto lhs_data = m_tensor_eval.apply(v.expr_lhs());
    auto rhs_data = m_tensor_eval.apply(v.expr_rhs());
    const auto dim = lhs_data->dim();
    const auto rank = lhs_data->rank();
    tensor_data_dcontract_wrapper<ValueType> op(
        *lhs_data, *rhs_data, v.indices_lhs(), v.indices_rhs());
    m_result = op.evaluate(dim, rank);
  }

  template <class T> void operator()([[maybe_unused]] T const &) noexcept {
    static_assert(sizeof(T) == 0,
                  "tensor_to_scalar_evaluator: missing overload for this "
                  "node type");
  }

private:
  // A function node of the table: its argument, then the kernel's check of
  // the poles and the domain the table gives.
  template <typename Node> void function(Node const &v) {
    using fn =
        typename detail::function_entry_of<tensor_to_scalar_function_table,
                                           Node>::function;
    m_result = m_kernel.template checked_apply<fn>(apply(v.expr()));
  }

  template <typename Op>
  ValueType eval_tensor_to_scalar(tensor_holder_t const &tensor_expr) {
    auto data = m_tensor_eval.apply(tensor_expr);
    const auto dim = data->dim();
    const auto rank = data->rank();
    tensor_data_to_scalar_wrapper<Op, ValueType> op(*data);
    return op.evaluate(dim, rank);
  }

  using memo_t = detail::evaluation_memo<ValueType>;
  friend class tensor_evaluator<ValueType>;

  // Its parts, and a tensor evaluator that makes one for a t2s operand,
  // work in one set of tables.
  void share_memo(memo_t &memo) noexcept {
    if (&memo != &*m_memo)
      m_memo.share(memo);
    m_tensor_eval.share_memo(memo);
    m_scalar_eval.share_memo(memo);
  }

  piecewise_kernel<ValueType> m_kernel;
  tensor_evaluator<ValueType> m_tensor_eval;
  scalar_evaluator<ValueType> m_scalar_eval;
  ValueType m_result{};
  // Finished values of the running call.
  detail::memo_handle<memo_t> m_memo;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_EVALUATOR_H
