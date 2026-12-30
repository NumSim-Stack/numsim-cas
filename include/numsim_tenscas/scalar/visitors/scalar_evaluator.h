#ifndef SCALAR_EVALUATOR_H
#define SCALAR_EVALUATOR_H

#include <cmath>
#include <complex>
#include <numsim_tenscas/core/evaluator_base.h>
#include <numsim_tenscas/core/piecewise_kernel.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_function_domains.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <ranges>
#include <variant>

namespace numsim::tenscas {

template <typename ValueType> class tensor_evaluator;
template <typename ValueType> class tensor_to_scalar_evaluator;

template <typename ValueType>
class scalar_evaluator final : public scalar_visitor_const_t,
                               public evaluator_base<ValueType> {
  using base = evaluator_base<ValueType>;
  using base::m_result;

public:
  using expr_holder_t = expression_holder<scalar_expression>;

  scalar_evaluator() = default;
  /// Evaluates piecewise nodes under `policy`, which must outlive the
  /// evaluator (a temporary is rejected). Without one, an undefined (NaN)
  /// operand propagates.
  explicit scalar_evaluator(undefined_policy<ValueType> const &policy)
      : m_kernel(policy) {}
  explicit scalar_evaluator(undefined_policy<ValueType> const &&) = delete;
  scalar_evaluator(scalar_evaluator const &) = delete;
  scalar_evaluator(scalar_evaluator &&) = delete;
  scalar_evaluator &operator=(scalar_evaluator const &) = delete;

  ValueType apply(expr_holder_t const &expr) {
    require_valid("scalar_evaluator::apply", expr);
    auto const call = m_memo->values.enter();
    if (auto const *known = m_memo->values.find(expr))
      return m_result = *known;
    base::m_current_expr = base::to_base_holder(expr);
    expr.template get<scalar_visitable_t>().accept(*this);
    if (call.descended() && m_memo->values.shared(expr) &&
        m_memo->values.revisited(expr))
      m_memo->values.store(expr, m_result);
    return m_result;
  }

  // Forward every stored (scalar_symbol -> ValueType) entry into `target` via
  // target.set_scalar(...). Skips entries whose stored std::any type does not
  // match ValueType (defensive against future precision-mixing). Skips entries
  // whose key is not actually a scalar_expression at runtime — guards against
  // a tensor key ever landing in this map.
  template <typename TargetEvaluator>
  void forward_values_to(TargetEvaluator &target) const {
    for (auto const &[key, val] : base::m_symbols_to_value) {
      if (val.type() != typeid(ValueType))
        continue;
      auto scalar_ptr =
          std::dynamic_pointer_cast<scalar_expression>(key.data());
      if (!scalar_ptr)
        continue;
      target.set_scalar(
          expression_holder<scalar_expression>(std::move(scalar_ptr)),
          std::any_cast<ValueType>(val));
    }
  }

  void operator()(scalar const &) override { base::dispatch(); }

  void operator()([[maybe_unused]] scalar_zero const &) override {
    m_result = ValueType{0};
  }

  void operator()([[maybe_unused]] scalar_one const &) override {
    m_result = ValueType{1};
  }

  void operator()(scalar_constant const &visitable) override {
    m_result = std::visit(
        [](auto const &v) -> ValueType {
          using V = std::decay_t<decltype(v)>;
          if constexpr (std::is_same_v<V, std::complex<double>>) {
            return static_cast<ValueType>(v.real());
          } else if constexpr (std::is_same_v<V, rational_t> ||
                               std::is_same_v<V, big_exact>) {
            return static_cast<ValueType>(v.to_double());
          } else {
            return static_cast<ValueType>(v);
          }
        },
        visitable.value().raw());
  }

  void operator()(scalar_add const &visitable) override {
    ValueType result{0};
    if (visitable.coeff().is_valid()) {
      result += apply(visitable.coeff());
    }
    for (auto const &child : visitable.symbol_map() | std::views::values) {
      result += apply(child);
    }
    m_result = result;
  }

  void operator()(scalar_mul const &visitable) override {
    ValueType result{1};
    if (visitable.coeff().is_valid()) {
      result = apply(visitable.coeff());
    }
    for (auto const &child : visitable.symbol_map() | std::views::values) {
      result *= apply(child);
    }
    m_result = result;
  }

  void operator()(scalar_negative const &visitable) override {
    m_result = -apply(visitable.expr());
  }

  void operator()(scalar_pow const &visitable) override {
    const ValueType base{apply(visitable.expr_lhs())};
    m_result = m_kernel.template checked_apply<detail::fn_pow>(
        base, apply(visitable.expr_rhs()));
  }

  void operator()(scalar_sin const &visitable) override { function(visitable); }

  void operator()(scalar_cos const &visitable) override { function(visitable); }

  void operator()(scalar_tan const &visitable) override { function(visitable); }

  void operator()(scalar_asin const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_acos const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_atan const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_sqrt const &visitable) override {
    m_result = m_kernel.principal_sqrt(apply(visitable.expr()));
  }

  void operator()(scalar_log const &visitable) override { function(visitable); }

  void operator()(scalar_exp const &visitable) override { function(visitable); }

  void operator()(scalar_sinh const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_cosh const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_tanh const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_asinh const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_acosh const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_atanh const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_hypot1 const &visitable) override {
    function(visitable);
  }

  void operator()(scalar_sign const &visitable) override {
    m_result = m_kernel.sign(apply(visitable.expr()));
  }

  void operator()(scalar_abs const &visitable) override {
    m_result = m_kernel.abs(apply(visitable.expr()));
  }

  void operator()(scalar_named_expression const &visitable) override {
    m_result = apply(visitable.expr());
  }

  // ─── Comparison nodes (#136) ─────────────────────────────────────
  // Each evaluates to ValueType{1} when the comparison holds and {0}
  // otherwise — the indicator-function representation that makes
  // `(a < b) * x` work directly as a damage-activation pattern and
  // gives if_then_else a uniform Real-typed condition.

  // An undefined (NaN) operand is decided by the kernel's policy.

  void operator()(scalar_lt const &v) override { piecewise(v, &kernel_t::lt); }
  void operator()(scalar_gt const &v) override { piecewise(v, &kernel_t::gt); }
  void operator()(scalar_le const &v) override { piecewise(v, &kernel_t::le); }
  void operator()(scalar_ge const &v) override { piecewise(v, &kernel_t::ge); }
  void operator()(scalar_eq const &v) override { piecewise(v, &kernel_t::eq); }
  void operator()(scalar_ne const &v) override { piecewise(v, &kernel_t::ne); }

  // ─── Min / max (#137) ────────────────────────────────────────────
  void operator()(scalar_max const &v) override {
    piecewise(v, &kernel_t::max);
  }
  void operator()(scalar_min const &v) override {
    piecewise(v, &kernel_t::min);
  }

  // ─── if_then_else (#135) ─────────────────────────────────────────
  // Condition evaluates to a scalar; non-zero ⇒ take the `then` arm.
  // Lazy evaluation: only apply the selected branch to avoid
  // triggering symbolic errors in the non-taken arm (e.g. evaluating
  // log(x) when x ≤ 0 in the wrong branch).
  // An undefined condition is decided by the kernel's policy.
  void operator()(scalar_if_then_else const &v) override {
    m_result = m_kernel.select(
        apply(v.expr_cond()), [&] { return apply(v.expr_then()); },
        [&] { return apply(v.expr_else()); });
  }

  template <class T> void operator()([[maybe_unused]] T const &) noexcept {
    static_assert(sizeof(T) == 0,
                  "scalar_evaluator: missing overload for this node type");
  }

private:
  friend class tensor_evaluator<ValueType>;
  friend class tensor_to_scalar_evaluator<ValueType>;

  using kernel_t = piecewise_kernel<ValueType>;
  using memo_t = detail::evaluation_memo<ValueType>;

  // Work in the tables of the evaluator this one is a part of.
  void share_memo(memo_t &memo) noexcept { m_memo.share(memo); }

  // A function node of the table: its argument, then the kernel's check of
  // the poles and the domain the table gives.
  template <typename Node> void function(Node const &visitable) {
    using fn = typename detail::function_entry_of<scalar_function_table,
                                                  Node>::function;
    m_result = m_kernel.template checked_apply<fn>(apply(visitable.expr()));
  }

  // A binary piecewise node: both operands, left first, then the kernel.
  template <typename Node>
  void piecewise(Node const &v,
                 ValueType (kernel_t::*operation)(ValueType const &,
                                                  ValueType const &) const) {
    const ValueType lhs{apply(v.expr_lhs())};
    const ValueType rhs{apply(v.expr_rhs())};
    m_result = (m_kernel.*operation)(lhs, rhs);
  }

  kernel_t m_kernel;
  // Finished values of the running call.
  detail::memo_handle<memo_t> m_memo;
};

} // namespace numsim::tenscas

#endif // SCALAR_EVALUATOR_H
