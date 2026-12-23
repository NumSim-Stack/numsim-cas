#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/projector_algebra.h>
#include <numsim_cas/tensor/simplifier/tensor_simplifier_add.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>

#include <algorithm>
#include <ranges>
#include <utility>

namespace numsim::cas {
namespace simplifier {
namespace tensor_detail {

namespace {

using tensor_holder_t = expression_holder<tensor_expression>;
using scalar_holder_t = expression_holder<scalar_expression>;

// A term as factor * core: c*u -> (c*c_u, T_u), -(u) -> (-c_u, T_u),
// T -> (1, T). The core of c*(-T) is T, so it meets -T and T as a like term.
std::pair<scalar_holder_t, tensor_holder_t>
split_factor(tensor_holder_t const &term) {
  if (is_same<tensor_negative>(term)) {
    auto [factor, core] = split_factor(term.get<tensor_negative>().expr());
    return {-factor, core};
  }
  if (is_same<tensor_scalar_mul>(term)) {
    auto const &m{term.get<tensor_scalar_mul>()};
    auto [factor, core] = split_factor(m.expr_rhs());
    return {m.expr_lhs() * factor, core};
  }
  return {get_scalar_one(), term};
}

// factor * core with a negative factor as a negation, as negation builds it:
// -(3*T), and -T for -1.
tensor_holder_t scale(scalar_holder_t const &factor,
                      tensor_holder_t const &core) {
  if (is_same<scalar_negative>(factor)) {
    return -(factor.get<scalar_negative>().expr() * core);
  }
  return factor * core;
}

} // namespace

bool tensor_holds_nonfinite(expression_holder<tensor_expression> const &e) {
  if (auto const *m = detail::as<tensor_scalar_mul>(e))
    return detail::holds_nonfinite<domain_traits<scalar_expression>>(
               m->expr_lhs()) ||
           tensor_holds_nonfinite(m->expr_rhs());
  if (auto const *n = detail::as<tensor_negative>(e))
    return tensor_holds_nonfinite(n->expr());
  if (auto const *a = detail::as<tensor_add>(e))
    return std::ranges::any_of(a->symbol_map() | std::views::values,
                               tensor_holds_nonfinite);
  return false;
}

[[nodiscard]] expression_holder<tensor_expression>
try_merge_like_terms(expression_holder<tensor_expression> const &a,
                     expression_holder<tensor_expression> const &b) {
  auto [factor_a, core_a] = split_factor(a);
  auto [factor_b, core_b] = split_factor(b);
  if (core_a != core_b) {
    return tensor_holder_t{};
  }
  return scale(factor_a + factor_b, core_a);
}

// ------------------------------------------------------------
// n_ary_add
// ------------------------------------------------------------
n_ary_add::n_ary_add(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node(m_lhs.template get<tensor_add>()) {}

template <typename Expr>
[[nodiscard]] n_ary_add::expr_holder_t
n_ary_add::dispatch([[maybe_unused]] Expr const &rhs) {
  auto expr_add{make_expression<tensor_add>(m_lhs_node)};
  auto &add{expr_add.template get<tensor_add>()};
  auto pos{add.find_like(m_rhs)};
  if (pos != add.symbol_map().end()) {
    auto combined{pos->second + m_rhs};
    add.erase_term(pos);
    if (!is_same<tensor_zero>(combined)) {
      // signed insert: the combined term may exactly negate another child
      // ((5A-2A)+(-3A) left a {2A,-(2A)} pair, round-9 review)
      add_insert_signed(add, std::move(combined), [](expr_holder_t const &e) {
        return is_same<tensor_zero>(e);
      });
    }
    add.invalidate_hash();
    add.recompute_space();
    if (add.size() == 0) {
      return tensor_traits::zero(m_lhs);
    }
    if (add.size() == 1 && !add.coeff().is_valid()) {
      return add.symbol_map().begin()->second;
    }
    return expr_add;
  }
  // miss path: an exact -rhs child must still cancel (round-10 review;
  // ((A+B)-C)+C kept a {C,-C} pair via raw push_back)
  add_insert_signed(add, m_rhs, [](expr_holder_t const &e) {
    return is_same<tensor_zero>(e);
  });
  add.invalidate_hash();
  add.recompute_space();
  if (add.size() == 0) {
    return tensor_traits::zero(m_lhs);
  }
  if (add.size() == 1 && !add.coeff().is_valid()) {
    return add.symbol_map().begin()->second;
  }
  return expr_add;
}

[[nodiscard]] n_ary_add::expr_holder_t
n_ary_add::dispatch(tensor_add const &rhs) {
  auto expr{make_expression<tensor_add>(rhs.dim(), rhs.rank())};
  auto &add{expr.template get<tensor_add>()};
  // zero filter + collapse: childwise combines may fully cancel
  // ((A+B)+(C-A) left a literal 0{2} child, round-8 review)
  merge_add(m_lhs_node, rhs, add,
            [](expr_holder_t const &e) { return is_same<tensor_zero>(e); });
  add.invalidate_hash();
  add.recompute_space();
  if (add.size() == 0) {
    return tensor_traits::zero(m_lhs);
  }
  if (add.size() == 1 && !add.coeff().is_valid()) {
    return add.symbol_map().begin()->second;
  }
  return expr;
}

[[nodiscard]] n_ary_add::expr_holder_t
n_ary_add::dispatch(tensor_negative const &rhs) {
  const auto &expr_rhs{rhs.expr()};
  const auto pos{m_lhs_node.symbol_map().find(expr_rhs)};
  if (pos != m_lhs_node.symbol_map().end()) {
    auto expr{make_expression<tensor_add>(m_lhs_node)};
    auto &add{expr.template get<tensor_add>()};
    add.erase_term(expr_rhs);
    add.invalidate_hash();
    add.recompute_space();
    if (add.size() == 1 && !add.coeff().is_valid()) {
      return add.symbol_map().begin()->second;
    }
    return expr;
  }
  // non-cancelling -t: insert into a copy — get_default would nest the
  // whole lhs add as a single child (round-9 review)
  auto expr{make_expression<tensor_add>(m_lhs_node)};
  auto &add{expr.template get<tensor_add>()};
  add_insert_signed(add, m_rhs, [](expr_holder_t const &e) {
    return is_same<tensor_zero>(e);
  });
  add.invalidate_hash();
  add.recompute_space();
  if (add.size() == 0) {
    return tensor_traits::zero(m_lhs);
  }
  if (add.size() == 1 && !add.coeff().is_valid()) {
    return add.symbol_map().begin()->second;
  }
  return expr;
}

// ------------------------------------------------------------
// symbol_add
// ------------------------------------------------------------
symbol_add::symbol_add(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<tensor>()} {}

[[nodiscard]] symbol_add::expr_holder_t
symbol_add::dispatch(tensor const &rhs) {
  if (m_lhs_node == rhs) {
    return make_expression<tensor_scalar_mul>(
        make_expression<scalar_constant>(2), m_rhs);
  }
  return get_default();
}

// ------------------------------------------------------------
// add_negative
// ------------------------------------------------------------
add_negative::add_negative(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<tensor_negative>()} {}

[[nodiscard]] add_negative::expr_holder_t
add_negative::dispatch(tensor_negative const &rhs) {
  return -(m_lhs_node.expr() + rhs.expr());
}

// ------------------------------------------------------------
// add_base
// ------------------------------------------------------------
add_base::add_base(expr_holder_t lhs, expr_holder_t rhs)
    : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

[[nodiscard]] add_base::expr_holder_t add_base::dispatch(tensor_zero const &) {
  return std::move(m_rhs);
}

[[nodiscard]] add_base::expr_holder_t add_base::dispatch(tensor_add const &) {
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  n_ary_add visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

[[nodiscard]] add_base::expr_holder_t
add_base::dispatch(tensor_scalar_mul const &) {
  // like terms merge in get_default (try_merge_like_terms)
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  add_default<void> visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

[[nodiscard]] add_base::expr_holder_t
add_base::dispatch(tensor_negative const &) {
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  add_negative visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

[[nodiscard]] add_base::expr_holder_t add_base::dispatch(tensor const &) {
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  symbol_add visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

[[nodiscard]] add_base::expr_holder_t
add_base::dispatch(inner_product_wrapper const &) {
  // Check if both LHS and RHS are projector contractions with same argument
  auto lhs_info = as_projector_contraction(m_lhs);
  auto rhs_info = as_projector_contraction(m_rhs);
  if (lhs_info && rhs_info) {
    auto k_lhs = classify(*lhs_info->proj);
    auto k_rhs = classify(*rhs_info->proj);
    if (k_lhs != ProjKind::Other && k_rhs != ProjKind::Other &&
        lhs_info->argument == rhs_info->argument) {
      auto combined = addition_rule(k_lhs, k_rhs);
      if (combined)
        return apply_projection(*combined, lhs_info->argument);
      if (is_identity_sum(k_lhs, k_rhs)) {
        return lhs_info->argument;
      }
    }
  }
  // Fall through to default
  auto &_rhs{m_rhs.template get<tensor_visitable_t>()};
  add_default<void> visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

} // namespace tensor_detail
} // namespace simplifier
} // namespace numsim::cas
