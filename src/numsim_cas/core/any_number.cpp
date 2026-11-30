#include <numsim_cas/core/any_number.h>

#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/visitors/scalar_rebuild_visitor.h>
#include <numsim_cas/tensor/visitors/tensor_rebuild_visitor.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_rebuild_visitor.h>

#include <cmath>
#include <ranges>
#include <unordered_set>
#include <variant>

namespace numsim::cas {

namespace {

// Shared by the three visitors, which recurse into each other. Expressions
// are shared DAGs, so each node is visited once, by address.
struct search_state {
  number_predicate const &pred;
  std::unordered_set<void const *> seen{};
  bool found{false};

  template <class Holder> bool enter(Holder const &expr) {
    return expr.is_valid() && !found && seen.insert(expr.data().get()).second;
  }
};

void search(expression_holder<scalar_expression> const &, search_state &);
void search(expression_holder<tensor_expression> const &, search_state &);
void search(expression_holder<tensor_to_scalar_expression> const &,
            search_state &);

template <class Search, class Node>
void search_terms(Search &visitor, Node const &node) {
  if (node.coeff().is_valid())
    visitor.apply(node.coeff());
  for (auto const &child : node.symbol_map() | std::views::values)
    visitor.apply(child);
}

// The n-ary nodes are overridden because rebuilding them is quadratic.
class scalar_number_search final : public scalar_rebuild_visitor {
public:
  explicit scalar_number_search(search_state &state) : m_state(state) {}

  expr_holder_t apply(expr_holder_t const &expr) override {
    if (!m_state.enter(expr))
      return expr;
    if (auto value = domain_traits<scalar_expression>::try_numeric(expr))
      m_state.found = m_state.pred(*value);
    else
      static_cast<void>(scalar_rebuild_visitor::apply(expr));
    return expr;
  }

  using scalar_rebuild_visitor::operator();
  void operator()(scalar_add const &v) override { search_terms(*this, v); }
  void operator()(scalar_mul const &v) override { search_terms(*this, v); }

private:
  search_state &m_state;
};

class tensor_number_search final : public tensor_rebuild_visitor {
public:
  explicit tensor_number_search(search_state &state) : m_state(state) {}

  tensor_holder_t apply(tensor_holder_t const &expr) override {
    if (m_state.enter(expr))
      static_cast<void>(tensor_rebuild_visitor::apply(expr));
    return expr;
  }
  scalar_holder_t apply_scalar(scalar_holder_t const &expr) override {
    search(expr, m_state);
    return expr;
  }
  t2s_holder_t apply_t2s(t2s_holder_t const &expr) override {
    search(expr, m_state);
    return expr;
  }

  using tensor_rebuild_visitor::operator();
  void operator()(tensor_add const &v) override { search_terms(*this, v); }

private:
  search_state &m_state;
};

class t2s_number_search final : public tensor_to_scalar_rebuild_visitor {
public:
  explicit t2s_number_search(search_state &state) : m_state(state) {}

  t2s_holder_t apply(t2s_holder_t const &expr) override {
    if (m_state.enter(expr))
      static_cast<void>(tensor_to_scalar_rebuild_visitor::apply(expr));
    return expr;
  }
  scalar_holder_t apply_scalar(scalar_holder_t const &expr) override {
    search(expr, m_state);
    return expr;
  }
  tensor_holder_t apply_tensor(tensor_holder_t const &expr) override {
    search(expr, m_state);
    return expr;
  }

  using tensor_to_scalar_rebuild_visitor::operator();
  void operator()(tensor_to_scalar_add const &v) override {
    search_terms(*this, v);
  }
  void operator()(tensor_to_scalar_mul const &v) override {
    search_terms(*this, v);
  }

private:
  search_state &m_state;
};

void search(expression_holder<scalar_expression> const &expr,
            search_state &state) {
  scalar_number_search(state).apply(expr);
}
void search(expression_holder<tensor_expression> const &expr,
            search_state &state) {
  tensor_number_search(state).apply(expr);
}
void search(expression_holder<tensor_to_scalar_expression> const &expr,
            search_state &state) {
  t2s_number_search(state).apply(expr);
}

template <class Holder>
bool any_number_imp(Holder const &expr, number_predicate const &pred) {
  search_state state{pred};
  search(expr, state);
  return state.found;
}

} // namespace

template <>
bool any_number(expression_holder<scalar_expression> const &expr,
                number_predicate const &pred) {
  return any_number_imp(expr, pred);
}

template <>
bool any_number(expression_holder<tensor_expression> const &expr,
                number_predicate const &pred) {
  return any_number_imp(expr, pred);
}

template <>
bool any_number(expression_holder<tensor_to_scalar_expression> const &expr,
                number_predicate const &pred) {
  return any_number_imp(expr, pred);
}

bool is_non_finite(scalar_number const &value) {
  auto const *d = std::get_if<double>(&value.raw());
  return d != nullptr && !std::isfinite(*d);
}

} // namespace numsim::cas
