#include <numsim_cas/scalar/visitors/scalar_assumption_propagator.h>

#include <numsim_cas/core/sign_rules.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/scalar/scalar_function_domains.h>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>

#include <cmath>
#include <ranges>
#include <variant>

namespace numsim::cas {

numeric_assumption_manager
scalar_assumption_propagator::apply(expr_holder_t const &expr) {
  if (!expr.is_valid()) {
    m_result = {};
    return m_result;
  }
  expr.template get<scalar_visitable_t>().accept(*this);
  // Leaves and function ranges may hold partial sets; report them closed.
  m_result = sign_rules::closed(m_result);
  // Symbol facts belong to the user. Compound facts are unioned with
  // earlier ones, as in lazy inference, and stamped with the epoch that
  // justifies them.
  if (!expr.get().is_symbol())
    expr.data()->assumptions().replace_derived(
        m_result, detail::current_assumption_epoch());
  return m_result;
}

// ─── Leaf nodes ────────────────────────────────────────────────────

namespace {
numeric_assumption_manager zero_facts() {
  numeric_assumption_manager m;
  m.insert(nonnegative{});
  m.insert(nonpositive{});
  m.insert(real_tag{});
  m.insert(integer{});
  return m;
}

numeric_assumption_manager one_facts() {
  numeric_assumption_manager m;
  m.insert(positive{});
  m.insert(nonnegative{});
  m.insert(nonzero{});
  m.insert(integer{});
  m.insert(real_tag{});
  return m;
}

// As scalar_constant::annotate_from_value: a complex value has no facts; an
// exact integer is an integer, another exact value rational, and zero (any
// spelling) both.
numeric_assumption_manager constant_facts(scalar_constant const &v) {
  numeric_assumption_manager m;
  bool is_int = is_integer(v.value());
  bool is_rational = is_exact(v.value()) && !is_int;
  bool is_complex =
      std::holds_alternative<std::complex<double>>(v.value().raw());
  double val = std::visit(
      [](auto const &x) -> double {
        using V = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<V, std::complex<double>>) {
          return x.real();
        } else if constexpr (std::is_same_v<V, rational_t>) {
          return x.to_double();
        } else if constexpr (std::is_same_v<V, big_exact>) {
          return x.sign(); // only the sign is read
        } else {
          return static_cast<double>(x);
        }
      },
      v.value().raw());
  if (is_complex)
    return m;

  m.insert(real_tag{});
  if (is_int) {
    m.insert(integer{});
    m.insert(rational{});
  } else if (is_rational) {
    m.insert(rational{});
  }

  if (val > 0) {
    m.insert(positive{});
    m.insert(nonnegative{});
    m.insert(nonzero{});
  } else if (val < 0) {
    m.insert(negative{});
    m.insert(nonpositive{});
    m.insert(nonzero{});
  } else {
    m.insert(nonnegative{});
    m.insert(nonpositive{});
    m.insert(integer{});
    m.insert(rational{});
  }
  return m;
}
} // namespace

void scalar_assumption_propagator::operator()(scalar const &node) {
  // Symbol: keep existing user-set assumptions
  m_result = {};
  for (auto const &a : node.assumptions().data()) {
    m_result.insert(a);
  }
}

void scalar_assumption_propagator::operator()(
    [[maybe_unused]] scalar_zero const &) {
  m_result = zero_facts();
}

void scalar_assumption_propagator::operator()(
    [[maybe_unused]] scalar_one const &) {
  m_result = one_facts();
}

void scalar_assumption_propagator::operator()(scalar_constant const &v) {
  m_result = constant_facts(v);
}

// ─── Arithmetic ────────────────────────────────────────────────────

void scalar_assumption_propagator::operator()(scalar_add const &v) {
  sign_rules::sum rule;
  if (v.coeff().is_valid())
    rule.account(apply(v.coeff()));
  for (auto const &child : v.symbol_map() | std::views::values)
    rule.account(apply(child));
  m_result = rule.result();
}

void scalar_assumption_propagator::operator()(scalar_mul const &v) {
  sign_rules::product rule;
  if (v.coeff().is_valid())
    rule.account(apply(v.coeff()));
  for (auto const &child : v.symbol_map() | std::views::values)
    rule.account(apply(child));
  m_result = rule.result();
}

void scalar_assumption_propagator::operator()(scalar_negative const &v) {
  from_table(v);
}

// What the exponent node says beyond its facts: an integer constant, or a
// number with an integer value.
static sign_rules::exponent_number
exponent_number_of(expression_holder<scalar_expression> const &exponent) {
  sign_rules::exponent_number number;
  if (auto iv = try_int_constant(exponent)) {
    number.integer = true;
    number.even = *iv % 2 == 0;
    return number;
  }
  auto value = domain_traits<scalar_expression>::try_numeric(exponent);
  if (!value)
    return number;
  if (is_integer(*value)) {
    number.integer = true;
    return number;
  }
  number.integer = std::visit(
      [](auto const &x) {
        using V = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<V, rational_t>) {
          return x.den == 1;
        } else if constexpr (std::is_same_v<V, double>) {
          return std::isfinite(x) && std::floor(x) == x;
        } else {
          return false;
        }
      },
      value->raw());
  return number;
}

void scalar_assumption_propagator::operator()(scalar_pow const &v) {
  auto base_a = apply(v.expr_lhs());
  auto exp_a = apply(v.expr_rhs());
  m_result = sign_rules::power(base_a, exp_a, exponent_number_of(v.expr_rhs()));
}

// ─── Functions: their range facts, from the function table ────────

template <typename Node>
void scalar_assumption_propagator::from_table(Node const &v) {
  using range =
      typename detail::function_entry_of<scalar_function_table, Node>::range;
  m_result = range::of(apply(v.expr()));
}

void scalar_assumption_propagator::operator()(scalar_abs const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_sqrt const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_exp const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_sign const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_log const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_sin const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_cos const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_tan const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_asin const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_acos const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_atan const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_sinh const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_cosh const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_tanh const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_asinh const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_acosh const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_atanh const &v) {
  from_table(v);
}
void scalar_assumption_propagator::operator()(scalar_hypot1 const &v) {
  from_table(v);
}

void scalar_assumption_propagator::operator()(
    [[maybe_unused]] scalar_named_expression const &) {
  m_result = {};
}

// ─── Comparison nodes (#136) ───────────────────────────────────────
// Indicator values: always in {0, 1} ⇒ real, integer, nonnegative.
// Children visited for completeness so their assumptions land in any
// downstream caches; only the indicator's own tags get reported.
template <typename BinaryNode>
void scalar_assumption_propagator::handle_comparison_node(BinaryNode const &v) {
  apply(v.expr_lhs());
  apply(v.expr_rhs());
  m_result = sign_rules::indicator();
}

void scalar_assumption_propagator::operator()(scalar_lt const &v) {
  handle_comparison_node(v);
}
void scalar_assumption_propagator::operator()(scalar_gt const &v) {
  handle_comparison_node(v);
}
void scalar_assumption_propagator::operator()(scalar_le const &v) {
  handle_comparison_node(v);
}
void scalar_assumption_propagator::operator()(scalar_ge const &v) {
  handle_comparison_node(v);
}
void scalar_assumption_propagator::operator()(scalar_eq const &v) {
  handle_comparison_node(v);
}
void scalar_assumption_propagator::operator()(scalar_ne const &v) {
  handle_comparison_node(v);
}

// Min / max (#137): the result is bounded by the operand ranges.
void scalar_assumption_propagator::operator()(scalar_max const &v) {
  auto const cl = apply(v.expr_lhs());
  auto const cr = apply(v.expr_rhs());
  m_result = sign_rules::maximum(cl, cr);
}
void scalar_assumption_propagator::operator()(scalar_min const &v) {
  auto const cl = apply(v.expr_lhs());
  auto const cr = apply(v.expr_rhs());
  m_result = sign_rules::minimum(cl, cr);
}

// if_then_else (#135): the result is one of the branches, so it has the
// facts both carry.
void scalar_assumption_propagator::operator()(scalar_if_then_else const &v) {
  apply(v.expr_cond());
  auto const ct = apply(v.expr_then());
  auto const ce = apply(v.expr_else());
  m_result = sign_rules::either(ct, ce);
}

// ─── Convenience function ──────────────────────────────────────────

numeric_assumption_manager
propagate_assumptions(expression_holder<scalar_expression> const &expr) {
  scalar_assumption_propagator prop;
  return prop.apply(expr);
}

// ═══════════════════════════════════════════════════════════════════════
//  Shallow inference: reads children's existing assumptions, no recursion
// ═══════════════════════════════════════════════════════════════════════

namespace {

using expr_holder_t = expression_holder<scalar_expression>;

// Ensure a child node's assumptions are populated via lazy inference.
numeric_assumption_manager const &
ensure_assumptions(expr_holder_t const &expr) {
  infer_assumptions(expr);
  return expr.data()->assumptions();
}

// Shallow inference visitor — dispatches on node type, reads children's
// already-set assumptions without recursion, sets inferred assumptions
// on the node.
class shallow_inference_visitor final : public scalar_visitor_const_t {
public:
  void run(expr_holder_t const &expr, std::uint64_t epoch) {
    if (!expr.is_valid())
      return;
    expr.template get<scalar_visitable_t>().accept(*this);
    // Leaves and function ranges may hold partial sets; store them closed.
    expr.data()->assumptions().replace_derived(sign_rules::closed(m_result),
                                               epoch);
  }

  // Leaf nodes — compute intrinsic assumptions
  void operator()(scalar const &node) override {
    m_result = {};
    for (auto const &a : node.assumptions().data())
      m_result.insert(a);
  }

  void operator()([[maybe_unused]] scalar_zero const &) override {
    m_result = zero_facts();
  }

  void operator()([[maybe_unused]] scalar_one const &) override {
    m_result = one_facts();
  }

  void operator()(scalar_constant const &v) override {
    m_result = constant_facts(v);
  }

  void operator()([[maybe_unused]] scalar_named_expression const &) override {
    m_result = {};
  }

  // Arithmetic
  void operator()(scalar_add const &v) override {
    sign_rules::sum rule;
    if (v.coeff().is_valid())
      rule.account(ensure_assumptions(v.coeff()));
    for (auto const &child : v.symbol_map() | std::views::values)
      rule.account(ensure_assumptions(child));
    m_result = rule.result();
  }

  void operator()(scalar_mul const &v) override {
    sign_rules::product rule;
    if (v.coeff().is_valid())
      rule.account(ensure_assumptions(v.coeff()));
    for (auto const &child : v.symbol_map() | std::views::values)
      rule.account(ensure_assumptions(child));
    m_result = rule.result();
  }

  void operator()(scalar_negative const &v) override { from_table(v); }

  void operator()(scalar_pow const &v) override {
    auto const &base_a = ensure_assumptions(v.expr_lhs());
    auto const &exp_a = ensure_assumptions(v.expr_rhs());
    m_result =
        sign_rules::power(base_a, exp_a, exponent_number_of(v.expr_rhs()));
  }

  // Functions: their range facts, from the function table
  void operator()(scalar_abs const &v) override { from_table(v); }
  void operator()(scalar_sqrt const &v) override { from_table(v); }
  void operator()(scalar_exp const &v) override { from_table(v); }
  void operator()(scalar_sign const &v) override { from_table(v); }
  void operator()(scalar_log const &v) override { from_table(v); }
  void operator()(scalar_sin const &v) override { from_table(v); }
  void operator()(scalar_cos const &v) override { from_table(v); }
  void operator()(scalar_tan const &v) override { from_table(v); }
  void operator()(scalar_asin const &v) override { from_table(v); }
  void operator()(scalar_acos const &v) override { from_table(v); }
  void operator()(scalar_atan const &v) override { from_table(v); }
  void operator()(scalar_sinh const &v) override { from_table(v); }
  void operator()(scalar_cosh const &v) override { from_table(v); }
  void operator()(scalar_tanh const &v) override { from_table(v); }
  void operator()(scalar_asinh const &v) override { from_table(v); }
  void operator()(scalar_acosh const &v) override { from_table(v); }
  void operator()(scalar_atanh const &v) override { from_table(v); }
  void operator()(scalar_hypot1 const &v) override { from_table(v); }

  // ─── Comparison nodes (#136) ─────────────────────────────────────
  // Indicator values: {0, 1} ⇒ real, integer, nonnegative.
  void operator()(scalar_lt const &v) override { handle_comparison(v); }
  void operator()(scalar_gt const &v) override { handle_comparison(v); }
  void operator()(scalar_le const &v) override { handle_comparison(v); }
  void operator()(scalar_ge const &v) override { handle_comparison(v); }
  void operator()(scalar_eq const &v) override { handle_comparison(v); }
  void operator()(scalar_ne const &v) override { handle_comparison(v); }

  // ─── Min / max (#137) ────────────────────────────────────────────
  // Facts from sign_rules::maximum/minimum: real when both operands are
  // real, and also when one operand's sign fixes the result's (max(x,1) is
  // positive and real).
  void operator()(scalar_max const &v) override {
    auto const &cl = ensure_assumptions(v.expr_lhs());
    auto const &cr = ensure_assumptions(v.expr_rhs());
    m_result = sign_rules::maximum(cl, cr);
  }
  void operator()(scalar_min const &v) override {
    auto const &cl = ensure_assumptions(v.expr_lhs());
    auto const &cr = ensure_assumptions(v.expr_rhs());
    m_result = sign_rules::minimum(cl, cr);
  }

  // ─── if_then_else (#135) ─────────────────────────────────────────
  // The result is real iff both branches are real. The condition
  // assumptions don't propagate (they describe a 0/1 indicator,
  // not the selected value).
  void operator()(scalar_if_then_else const &v) override {
    ensure_assumptions(v.expr_cond());
    auto const &ct = ensure_assumptions(v.expr_then());
    auto const &ce = ensure_assumptions(v.expr_else());
    m_result = sign_rules::either(ct, ce);
  }

private:
  // A range that does not read its argument leaves the argument uninferred.
  template <typename Node> void from_table(Node const &v) {
    using range =
        typename detail::function_entry_of<scalar_function_table, Node>::range;
    if constexpr (range::reads_argument)
      m_result = range::of(ensure_assumptions(v.expr()));
    else
      m_result = range::of({});
  }

  template <typename BinaryNode> void handle_comparison(BinaryNode const &v) {
    ensure_assumptions(v.expr_lhs());
    ensure_assumptions(v.expr_rhs());
    m_result = sign_rules::indicator();
  }

  numeric_assumption_manager m_result;
};

} // anonymous namespace

void infer_assumptions(expression_holder<scalar_expression> const &expr) {
  if (!expr.is_valid())
    return;
  // a symbol's facts are the user's; there is nothing to derive
  if (expr.get().is_symbol())
    return;
  auto const now = detail::current_assumption_epoch();
  auto const &a = expr.data()->assumptions();
  if (a.inferred() && !a.stale(now))
    return;
  shallow_inference_visitor v;
  v.run(expr, now);
}

} // namespace numsim::cas
