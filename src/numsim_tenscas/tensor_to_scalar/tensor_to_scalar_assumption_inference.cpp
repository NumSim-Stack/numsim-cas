#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_assumption_inference.h>

#include <numsim_tenscas/core/holds_nonfinite.h>
#include <numsim_tenscas/core/sign_rules.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_function_domains.h>

#include <ranges>
#include <unordered_map>

namespace numsim::tenscas {
namespace {

using holder = expression_holder<tensor_to_scalar_expression>;
using facts = numeric_assumption_manager;

// det(A) and, for rank 2, tr(A) of a positive (semi)definite A: every
// x·A·x > 0 (≥ 0) makes the diagonal and the eigenvalues' product so.
facts definiteness_sign(expression_holder<tensor_expression> const &a) {
  if (is_positive_definite(a))
    return detail::facts_of({positive{}, real_tag{}});
  if (is_positive_semidefinite(a))
    return detail::facts_of({nonnegative{}, real_tag{}});
  return detail::facts_of({real_tag{}});
}

// A function of a tensor holding an inf or NaN number may be inf or NaN, so
// it keeps no sign, only real_tag.
facts of_tensor(expression_holder<tensor_expression> const &a, facts f) {
  if (detail::holds_nonfinite_number(a))
    return detail::facts_of({real_tag{}});
  return f;
}

// The rules of one node. `Operand` gives the facts of an operand.
template <typename Operand>
class fact_rules final : public tensor_to_scalar_visitor_const_t {
public:
  explicit fact_rules(Operand operand) : m_operand(operand) {}

  facts apply(holder const &e) {
    m_result = {};
    e.template get<tensor_to_scalar_visitable_t>().accept(*this);
    return sign_rules::closed(m_result);
  }

  // ─── Leaves of tensor operands ───────────────────────────────────
  void operator()(tensor_det const &v) override {
    m_result = of_tensor(v.expr(), definiteness_sign(v.expr()));
  }
  void operator()(tensor_trace const &v) override {
    m_result = v.expr().get().rank() == 2 ? definiteness_sign(v.expr())
                                          : detail::facts_of({real_tag{}});
    m_result = of_tensor(v.expr(), m_result);
  }
  void operator()(tensor_norm const &v) override {
    m_result =
        of_tensor(v.expr(), detail::facts_of({nonnegative{}, real_tag{}}));
  }
  // A:A
  void operator()(tensor_dot const &v) override {
    m_result =
        of_tensor(v.expr(), detail::facts_of({nonnegative{}, real_tag{}}));
  }
  void
  operator()([[maybe_unused]] tensor_inner_product_to_scalar const &) override {
    m_result = detail::facts_of({real_tag{}});
  }
  void
  operator()([[maybe_unused]] tensor_to_scalar_eigenvalue const &) override {}
  void operator()(
      [[maybe_unused]] tensor_to_scalar_divided_difference const &) override {}

  // ─── Constants and wrapped scalars ───────────────────────────────
  void operator()([[maybe_unused]] tensor_to_scalar_zero const &) override {
    m_result = sign_rules::sum{}.result();
  }
  void operator()([[maybe_unused]] tensor_to_scalar_one const &) override {
    m_result = detail::facts_of({positive{}, integer{}});
  }
  void operator()(tensor_to_scalar_scalar_wrapper const &v) override {
    auto const &inner = v.expr();
    if (!inner.is_valid())
      return;
    infer_assumptions(inner);
    m_result = inner.get().assumptions();
  }

  // ─── Arithmetic ──────────────────────────────────────────────────
  void operator()(tensor_to_scalar_add const &v) override {
    sign_rules::sum rule;
    if (v.coeff().is_valid())
      rule.account(m_operand(v.coeff()));
    for (auto const &term : v.symbol_map() | std::views::values)
      rule.account(m_operand(term));
    m_result = rule.result();
  }
  void operator()(tensor_to_scalar_mul const &v) override {
    sign_rules::product rule;
    if (v.coeff().is_valid())
      rule.account(m_operand(v.coeff()),
                   !detail::holds_nonfinite_number(v.coeff()));
    for (auto const &factor : v.symbol_map() | std::views::values)
      rule.account(m_operand(factor), !detail::holds_nonfinite_number(factor));
    m_result = rule.result();
  }
  void operator()(tensor_to_scalar_pow const &v) override {
    using traits = domain_traits<tensor_to_scalar_expression>;
    auto number = sign_rules::exponent_number_of<traits>(v.expr_rhs());
    // t2s does not read the parity yet: u^even gives no sign here
    number.even = false;
    m_result = sign_rules::power(m_operand(v.expr_lhs()),
                                 m_operand(v.expr_rhs()), number);
  }
  void operator()(tensor_to_scalar_if_then_else const &v) override {
    m_result =
        sign_rules::either(m_operand(v.expr_then()), m_operand(v.expr_else()));
  }

  // ─── Functions: their range facts, from the function table ───────
  void operator()(tensor_to_scalar_negative const &v) override {
    from_table(v);
  }
  void operator()(tensor_to_scalar_log const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_exp const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_sqrt const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_sinh const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_cosh const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_tanh const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_asinh const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_acosh const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_atanh const &v) override { from_table(v); }
  void operator()(tensor_to_scalar_hypot1 const &v) override { from_table(v); }

private:
  // A range that does not read its argument leaves the argument uninferred.
  template <typename Node> void from_table(Node const &v) {
    using range =
        typename detail::function_entry_of<tensor_to_scalar_function_table,
                                           Node>::range;
    if constexpr (range::reads_argument)
      m_result = range::of(m_operand(v.expr()));
    else
      m_result = range::of({});
  }

  Operand m_operand;
  facts m_result;
};

// The operands' stored facts, inferred first.
struct stored_facts {
  facts operator()(holder const &e) const {
    if (!e.is_valid())
      return {};
    infer_assumptions(e);
    return e.get().assumptions();
  }
};

// The operands' facts derived afresh, once per node.
struct fresh_facts {
  std::unordered_map<void const *, facts> known;
  facts operator()(holder const &e) {
    if (!e.is_valid())
      return {};
    auto const key = static_cast<void const *>(e.data().get());
    if (auto const it = known.find(key); it != known.end())
      return it->second;
    auto const result = fact_rules<fresh_facts &>{*this}.apply(e);
    known.emplace(key, result);
    return result;
  }
};

} // namespace

void infer_assumptions(holder const &expr) {
  if (!expr.is_valid())
    return;
  auto const now = detail::current_assumption_epoch();
  auto &a = expr.data()->assumptions();
  if (a.inferred() && !a.stale(now))
    return;
  a.replace_derived(fact_rules<stored_facts>{stored_facts{}}.apply(expr), now);
}

namespace detail {
facts derived_t2s_facts(holder const &expr) { return fresh_facts{}(expr); }
} // namespace detail

} // namespace numsim::tenscas
