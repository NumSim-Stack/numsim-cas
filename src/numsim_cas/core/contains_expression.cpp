#include <numsim_cas/core/contains_expression.h>

#include <algorithm>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_cas/tensor_to_scalar/operators/tensor_to_scalar_mul.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <ranges>
#include <unordered_set>
#include <utility>

namespace numsim::cas {

// ─── Scalar containment visitor ───────────────────────────────────

namespace {

// Nodes whose subtree is proven not to contain the needle, keyed by node
// address. Expressions are shared DAGs, so without this a node referenced
// n times is walked n times. Pointers, not holders: equality is coarser
// than structure for some node types, which would skip unrelated subtrees.
//
// Recording starts only after a small tree's worth of nodes, so the common
// case — many queries over tiny expressions — never allocates.
class absent_set {
public:
  bool known(void const *node) const {
    return !m_nodes.empty() && m_nodes.contains(node);
  }

  void note(void const *node) {
    if (m_seen++ >= record_threshold)
      m_nodes.insert(node);
  }

private:
  static constexpr std::size_t record_threshold = 64;

  std::unordered_set<void const *> m_nodes;
  std::size_t m_seen = 0;
};

// Finds a sub-expression for which `match` holds.
template <typename Match>
class scalar_contains_visitor final : public scalar_visitor_const_t {
public:
  using expr_holder_t = expression_holder<scalar_expression>;

  explicit scalar_contains_visitor(Match match) : m_match(std::move(match)) {}

  bool apply(expr_holder_t const &expr) {
    if (!expr.is_valid())
      return false;
    if (m_match(expr))
      return true;
    if (m_absent.known(expr.data().get()))
      return false;
    m_found = false;
    expr.template get<scalar_visitable_t>().accept(*this);
    if (!m_found)
      m_absent.note(expr.data().get());
    return m_found;
  }

  void operator()(scalar const &) override {}
  void operator()(scalar_zero const &) override {}
  void operator()(scalar_one const &) override {}
  void operator()(scalar_constant const &) override {}

  void operator()(scalar_add const &v) override {
    if (v.coeff().is_valid())
      check(v.coeff());
    for (auto const &child : v.symbol_map() | std::views::values) {
      if (m_found)
        return;
      check(child);
    }
  }

  void operator()(scalar_mul const &v) override {
    if (v.coeff().is_valid())
      check(v.coeff());
    for (auto const &child : v.symbol_map() | std::views::values) {
      if (m_found)
        return;
      check(child);
    }
  }

  void operator()(scalar_negative const &v) override { check(v.expr()); }
  void operator()(scalar_pow const &v) override {
    check(v.expr_lhs());
    if (!m_found)
      check(v.expr_rhs());
  }
  void operator()(scalar_sin const &v) override { check(v.expr()); }
  void operator()(scalar_cos const &v) override { check(v.expr()); }
  void operator()(scalar_tan const &v) override { check(v.expr()); }
  void operator()(scalar_asin const &v) override { check(v.expr()); }
  void operator()(scalar_acos const &v) override { check(v.expr()); }
  void operator()(scalar_atan const &v) override { check(v.expr()); }
  void operator()(scalar_sqrt const &v) override { check(v.expr()); }
  void operator()(scalar_log const &v) override { check(v.expr()); }
  void operator()(scalar_exp const &v) override { check(v.expr()); }
  void operator()(scalar_sinh const &v) override { check(v.expr()); }
  void operator()(scalar_cosh const &v) override { check(v.expr()); }
  void operator()(scalar_tanh const &v) override { check(v.expr()); }
  void operator()(scalar_asinh const &v) override { check(v.expr()); }
  void operator()(scalar_acosh const &v) override { check(v.expr()); }
  void operator()(scalar_atanh const &v) override { check(v.expr()); }
  void operator()(scalar_hypot1 const &v) override { check(v.expr()); }
  void operator()(scalar_sign const &v) override { check(v.expr()); }
  void operator()(scalar_abs const &v) override { check(v.expr()); }
  void operator()(scalar_named_expression const &v) override {
    check(v.expr());
  }

  // ─── Comparison nodes (#136) ─────────────────────────────────────
  void operator()(scalar_lt const &v) override { check_binary(v); }
  void operator()(scalar_gt const &v) override { check_binary(v); }
  void operator()(scalar_le const &v) override { check_binary(v); }
  void operator()(scalar_ge const &v) override { check_binary(v); }
  void operator()(scalar_eq const &v) override { check_binary(v); }
  void operator()(scalar_ne const &v) override { check_binary(v); }

  // ─── Min / max (#137) ────────────────────────────────────────────
  void operator()(scalar_max const &v) override { check_binary(v); }
  void operator()(scalar_min const &v) override { check_binary(v); }

  // ─── if_then_else (#135) ─────────────────────────────────────────
  void operator()(scalar_if_then_else const &v) override {
    check(v.expr_cond());
    check(v.expr_then());
    check(v.expr_else());
  }

private:
  void check(expr_holder_t const &expr) {
    if (m_found)
      return;
    m_found = apply(expr);
  }

  template <typename BinaryNode> void check_binary(BinaryNode const &v) {
    check(v.expr_lhs());
    if (!m_found)
      check(v.expr_rhs());
  }

  Match m_match;
  absent_set m_absent;
  bool m_found = false;
};

// ─── Tensor containment visitor ───────────────────────────────────

// What a mixed tensor/t2s search looks for: a tensor sub-expression, a t2s
// sub-expression, or either; an invalid holder is not searched for.
struct needles {
  expression_holder<tensor_expression> tensor;
  expression_holder<tensor_to_scalar_expression> t2s;
  // when set, symbols with asserted facts are collected here, scalar ones
  // included, and the walk covers the whole expression
  detail::assumed_symbols *collect = nullptr;
};

template <class Holder>
void add_once(std::vector<Holder> &out, Holder const &e) {
  if (std::ranges::find(out, e) == out.end())
    out.push_back(e);
}

void collect_assumed_scalars(expression_holder<scalar_expression> const &expr,
                             detail::assumed_symbols &out) {
  scalar_contains_visitor v([&out](
                                expression_holder<scalar_expression> const &e) {
    if (is_same<scalar>(e) &&
        std::ranges::any_of(e.get().assumptions().data(), [](auto const &a) {
          return !std::holds_alternative<real_tag>(a);
        }))
      add_once(out.scalars, e);
    return false;
  });
  v.apply(expr);
}

// Defined below; the tensor and t2s visitors recurse into each other and
// must share one absent set, or a mixed tensor/t2s DAG stays exponential.
bool t2s_contains_impl(
    expression_holder<tensor_to_scalar_expression> const &expr,
    needles const &n, absent_set &absent);

class tensor_contains_visitor final : public tensor_visitor_const_t {
public:
  using expr_holder_t = expression_holder<tensor_expression>;

  tensor_contains_visitor(needles const &n, absent_set &absent)
      : m_needles(n), m_absent(absent) {}

  bool apply(expr_holder_t const &expr) {
    if (!expr.is_valid())
      return false;
    if (m_needles.tensor.is_valid() && expr == m_needles.tensor)
      return true;
    if (m_needles.collect && expr.get().is_symbol()) {
      if (expr.get().space() ||
          !expr.get().tensor_algebra_assumptions().data().empty())
        add_once(m_needles.collect->tensors, expr);
      return false;
    }
    if (m_absent.known(expr.data().get()))
      return false;
    m_found = false;
    expr.template get<tensor_visitable_t>().accept(*this);
    if (!m_found)
      m_absent.note(expr.data().get());
    return m_found;
  }

  void operator()(tensor const &) override {}
  void operator()(tensor_zero const &) override {}
  void operator()(identity_tensor const &) override {}
  void operator()(levi_civita_tensor const &) override {}
  void operator()(tensor_projector const &) override {}

  void operator()(tensor_add const &v) override {
    if (v.coeff().is_valid())
      check(v.coeff());
    for (auto const &child : v.symbol_map() | std::views::values) {
      if (m_found)
        return;
      check(child);
    }
  }

  void operator()(tensor_mul const &v) override {
    if (v.coeff().is_valid())
      check(v.coeff());
    for (auto const &child : v.data()) {
      if (m_found)
        return;
      check(child);
    }
  }

  void operator()(tensor_negative const &v) override { check(v.expr()); }
  void operator()(tensor_pow const &v) override {
    check(v.expr_lhs());
    check_scalar(v.expr_rhs());
  }
  void operator()(tensor_inv const &v) override { check(v.expr()); }
  void operator()(tensor_cof const &v) override { check(v.expr()); }
  void operator()(tensor_eigenprojection const &v) override { check(v.expr()); }
  void operator()(tensor_eigenvector const &v) override { check(v.expr()); }
  void operator()(tensor_isotropic_function const &v) override {
    check(v.expr());
  }

  void operator()(tensor_spectral_guard const &v) override {
    check(v.expr_lhs());
    if (!m_found)
      check(v.expr_rhs());
  }

  void operator()(inner_product_wrapper const &v) override {
    check(v.expr_lhs());
    if (!m_found)
      check(v.expr_rhs());
  }
  void operator()(outer_product_wrapper const &v) override {
    check(v.expr_lhs());
    if (!m_found)
      check(v.expr_rhs());
  }
  void operator()(simple_outer_product const &v) override {
    for (auto const &child : v.data()) {
      if (m_found)
        return;
      check(child);
    }
  }
  void operator()(permute_indices_wrapper const &v) override {
    check(v.expr());
  }

  // tensor_scalar_mul: lhs is scalar, rhs is tensor
  void operator()(tensor_scalar_mul const &v) override {
    check(v.expr_rhs());
    check_scalar(v.expr_lhs());
  }

  // The t2s factor can itself contain a needle.
  void operator()(tensor_to_scalar_with_tensor_mul const &v) override {
    check(v.expr_lhs());
    check_t2s(v.expr_rhs());
  }

  // A scalar condition cannot contain a tensor.
  void operator()(tensor_if_then_else_scalar const &v) override {
    check(v.expr_then());
    if (!m_found)
      check(v.expr_else());
    check_scalar(v.expr_cond());
  }

  // A t2s condition can contain a needle.
  void operator()(tensor_if_then_else_t2s const &v) override {
    check_t2s(v.expr_cond());
    check(v.expr_then());
    check(v.expr_else());
  }

private:
  void check(expr_holder_t const &expr) {
    if (m_found)
      return;
    m_found = apply(expr);
  }

  void check_t2s(expression_holder<tensor_to_scalar_expression> const &expr) {
    if (m_found)
      return;
    m_found = t2s_contains_impl(expr, m_needles, m_absent);
  }

  void check_scalar(expression_holder<scalar_expression> const &expr) {
    if (m_needles.collect)
      collect_assumed_scalars(expr, *m_needles.collect);
  }

  needles const &m_needles;
  absent_set &m_absent;
  bool m_found = false;
};

// ─── T2S depends_on_tensor visitor ────────────────────────────────

// Finds a needle below a t2s expression, also inside the tensor operands of
// trace, det, norm and the other tensor-to-scalar functions.
class t2s_contains_visitor final : public tensor_to_scalar_visitor_const_t {
public:
  using t2s_holder_t = expression_holder<tensor_to_scalar_expression>;
  using tensor_holder_t = expression_holder<tensor_expression>;

  t2s_contains_visitor(needles const &n, absent_set &absent)
      : m_needles(n), m_absent(absent) {}

  bool apply(t2s_holder_t const &expr) {
    if (!expr.is_valid())
      return false;
    if (m_needles.t2s.is_valid() && expr == m_needles.t2s)
      return true;
    if (m_absent.known(expr.data().get()))
      return false;
    m_found = false;
    expr.template get<tensor_to_scalar_visitable_t>().accept(*this);
    if (!m_found)
      m_absent.note(expr.data().get());
    return m_found;
  }

  // T2S operations with tensor children
  void operator()(tensor_trace const &v) override { check_tensor(v.expr()); }
  void operator()(tensor_det const &v) override { check_tensor(v.expr()); }
  void operator()(tensor_norm const &v) override { check_tensor(v.expr()); }
  void operator()(tensor_to_scalar_eigenvalue const &v) override {
    check_tensor(v.expr());
  }
  void operator()(tensor_to_scalar_divided_difference const &v) override {
    check_tensor(v.expr());
  }
  void operator()(tensor_dot const &v) override { check_tensor(v.expr()); }
  void operator()(tensor_inner_product_to_scalar const &v) override {
    check_tensor(v.expr_lhs());
    if (!m_found)
      check_tensor(v.expr_rhs());
  }

  // T2S arithmetic: recurse into T2S children
  void operator()(tensor_to_scalar_add const &v) override {
    if (v.coeff().is_valid())
      check_t2s(v.coeff());
    for (auto const &child : v.symbol_map() | std::views::values) {
      if (m_found)
        return;
      check_t2s(child);
    }
  }
  void operator()(tensor_to_scalar_mul const &v) override {
    if (v.coeff().is_valid())
      check_t2s(v.coeff());
    for (auto const &child : v.symbol_map() | std::views::values) {
      if (m_found)
        return;
      check_t2s(child);
    }
  }
  void operator()(tensor_to_scalar_negative const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_pow const &v) override {
    check_t2s(v.expr_lhs());
    check_t2s(v.expr_rhs());
  }
  void operator()(tensor_to_scalar_log const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_exp const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_sqrt const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_sinh const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_cosh const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_tanh const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_asinh const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_acosh const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_atanh const &v) override {
    check_t2s(v.expr());
  }
  void operator()(tensor_to_scalar_hypot1 const &v) override {
    check_t2s(v.expr());
  }

  // Constants: no tensor dependency
  void operator()(tensor_to_scalar_zero const &) override {}
  void operator()(tensor_to_scalar_one const &) override {}
  // A wrapped scalar holds no tensor, only scalar symbols to collect.
  void operator()(tensor_to_scalar_scalar_wrapper const &v) override {
    if (m_needles.collect)
      collect_assumed_scalars(v.expr(), *m_needles.collect);
  }

  // ─── if_then_else (#135 / #210) — check all three children ──────
  void operator()(tensor_to_scalar_if_then_else const &v) override {
    check_t2s(v.expr_cond());
    if (m_found)
      return;
    check_t2s(v.expr_then());
    if (m_found)
      return;
    check_t2s(v.expr_else());
  }

private:
  void check_tensor(tensor_holder_t const &expr) {
    if (m_found)
      return;
    tensor_contains_visitor v(m_needles, m_absent);
    m_found = v.apply(expr);
  }

  void check_t2s(t2s_holder_t const &expr) {
    if (m_found)
      return;
    m_found = apply(expr);
  }

  needles const &m_needles;
  absent_set &m_absent;
  bool m_found = false;
};

bool t2s_contains_impl(
    expression_holder<tensor_to_scalar_expression> const &expr,
    needles const &n, absent_set &absent) {
  t2s_contains_visitor v(n, absent);
  return v.apply(expr);
}

} // namespace

// ─── Public API ───────────────────────────────────────────────────

bool contains_expression(expression_holder<scalar_expression> const &haystack,
                         expression_holder<scalar_expression> const &needle) {
  require_valid("contains_expression", haystack, needle);
  scalar_contains_visitor v(
      [&needle](expression_holder<scalar_expression> const &e) {
        return e == needle;
      });
  return v.apply(haystack);
}

bool contains_symbol(expression_holder<scalar_expression> const &expr) {
  require_valid("contains_symbol", expr);
  scalar_contains_visitor v([](expression_holder<scalar_expression> const &e) {
    return is_same<scalar>(e);
  });
  return v.apply(expr);
}

bool contains_expression(expression_holder<tensor_expression> const &haystack,
                         expression_holder<tensor_expression> const &needle) {
  require_valid("contains_expression", haystack, needle);
  absent_set absent;
  needles const n{needle, {}};
  tensor_contains_visitor v(n, absent);
  return v.apply(haystack);
}

bool detail::contains_t2s_expression(
    expression_holder<tensor_to_scalar_expression> const &haystack,
    expression_holder<tensor_to_scalar_expression> const &needle) {
  require_valid("contains_expression", haystack, needle);
  absent_set absent;
  return t2s_contains_impl(haystack, {{}, needle}, absent);
}

bool detail::contains_t2s_expression(
    expression_holder<tensor_expression> const &haystack,
    expression_holder<tensor_to_scalar_expression> const &needle) {
  require_valid("contains_expression", haystack, needle);
  absent_set absent;
  needles const n{{}, needle};
  tensor_contains_visitor v(n, absent);
  return v.apply(haystack);
}

detail::assumed_symbols
detail::find_assumed_symbols(expression_holder<scalar_expression> const &expr) {
  require_valid("find_assumed_symbols", expr);
  assumed_symbols out;
  collect_assumed_scalars(expr, out);
  return out;
}

detail::assumed_symbols
detail::find_assumed_symbols(expression_holder<tensor_expression> const &expr) {
  require_valid("find_assumed_symbols", expr);
  assumed_symbols out;
  absent_set absent;
  needles const n{{}, {}, &out};
  tensor_contains_visitor v(n, absent);
  v.apply(expr);
  return out;
}

detail::assumed_symbols detail::find_assumed_symbols(
    expression_holder<tensor_to_scalar_expression> const &expr) {
  require_valid("find_assumed_symbols", expr);
  assumed_symbols out;
  absent_set absent;
  t2s_contains_impl(expr, {{}, {}, &out}, absent);
  return out;
}

bool depends_on_tensor(
    expression_holder<tensor_to_scalar_expression> const &expr,
    expression_holder<tensor_expression> const &tensor_var) {
  require_valid("depends_on_tensor", expr, tensor_var);
  absent_set absent;
  return t2s_contains_impl(expr, {tensor_var, {}}, absent);
}

} // namespace numsim::cas
