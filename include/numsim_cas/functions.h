#ifndef FUNCTIONS_H
#define FUNCTIONS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/n_ary_tree.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/term_order.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <ranges>
#include <vector>

namespace numsim::cas {

/// `a + b` if + folds the pair into one term, else an invalid holder: a sum
/// would nest in the tree as a child, and a negated sum would be split back
/// into the pair it came from by the insert below.
template <typename Derived>
[[nodiscard]] expression_holder<typename Derived::expr_t>
fold_into_term(n_ary_tree<Derived> const &,
               expression_holder<typename Derived::expr_t> const &a,
               expression_holder<typename Derived::expr_t> const &b) {
  using negative_t =
      typename domain_traits<typename Derived::expr_t>::negative_type;
  auto sum = a + b;
  if (is_same<n_ary_tree<Derived>>(sum) ||
      (is_same<negative_t>(sum) &&
       is_same<n_ary_tree<Derived>>(sum.template get<negative_t>().expr()))) {
    return expression_holder<typename Derived::expr_t>{};
  }
  return sum;
}

namespace detail {

/// The term `t` without its outer sign, if it has one: -u gives u. A domain
/// with more negated forms names them in `traits::negated_core`.
template <typename Traits>
[[nodiscard]] std::optional<typename Traits::expr_holder_t>
negated_core(typename Traits::expr_holder_t const &t) {
  if constexpr (requires { Traits::negated_core(t); }) {
    return Traits::negated_core(t);
  } else {
    using negative_t = typename Traits::negative_type;
    if (is_same<negative_t>(t))
      return t.template get<negative_t>().expr();
    return std::nullopt;
  }
}

/// The sign rule of a sum, which picks one of S and -S: the sign is pulled
/// out, giving -(sum of the flipped terms), iff the negated terms outnumber
/// the positive ones; on a tie the leading term in sign-blind term order
/// decides. A numeric coefficient counts as a term and leads.
template <typename Derived>
[[nodiscard]] bool pulls_sign_out(n_ary_tree<Derived> const &sum) {
  using expr_t = typename Derived::expr_t;
  using traits = domain_traits<expr_t>;
  using holder_t = expression_holder<expr_t>;
  std::ptrdiff_t balance{0};
  std::optional<bool> coeff_negated;
  if (sum.coeff().is_valid()) {
    if (auto const v = traits::try_numeric(sum.coeff())) {
      coeff_negated = *v < scalar_number{0};
      balance += *coeff_negated ? 1 : -1;
    }
  }
  // a domain with more negated forms than its negation node counts them
  std::ptrdiff_t negated{0};
  if constexpr (requires(holder_t const &t) { traits::negated_core(t); }) {
    for (auto const &t : sum.symbol_map() | std::views::values)
      negated += negated_core<traits>(t) ? 1 : 0;
  } else {
    negated = static_cast<std::ptrdiff_t>(sum.negated_terms());
  }
  balance += 2 * negated - static_cast<std::ptrdiff_t>(sum.size());
  if (balance != 0)
    return balance > 0;
  if (coeff_negated)
    return *coeff_negated;
  // the term order runs only on a tie, with one key per term
  std::vector<holder_t> unsigned_terms;
  std::vector<bool> negated_terms;
  unsigned_terms.reserve(sum.size());
  negated_terms.reserve(sum.size());
  for (auto const &t : sum.symbol_map() | std::views::values) {
    auto core = negated_core<traits>(t);
    negated_terms.push_back(core.has_value());
    unsigned_terms.push_back(core ? std::move(*core) : t);
  }
  if (unsigned_terms.empty())
    return false;
  return negated_terms[first_in_structural_order(unsigned_terms)];
}

/// An empty tree of the kind of `tree`, with its shape but none of its facts.
template <typename Tree>
[[nodiscard]] expression_holder<typename Tree::expr_t>
make_empty_like(Tree const &tree) {
  if constexpr (requires {
                  tree.dim();
                  tree.rank();
                })
    return make_expression<Tree>(tree.dim(), tree.rank());
  else
    return make_expression<Tree>();
}

/// `sum` with its coefficient and every term negated, in a fresh tree: a copy
/// would carry the facts of `sum`. Negation keeps a tensor space, so the
/// flipped sum gets back the space of `sum` that its edits dropped.
template <typename Tree>
[[nodiscard]] expression_holder<typename Tree::expr_t>
negate_terms(Tree const &sum) {
  auto flipped{make_empty_like(sum)};
  auto &tree{flipped.template get<Tree>()};
  if (sum.coeff().is_valid())
    tree.set_coeff(-sum.coeff());
  for (auto const &term : sum.symbol_map() | std::views::values)
    tree.push_back(-term);
  tree.invalidate_hash();
  if constexpr (requires { tree.recompute_space(); }) {
    tree.recompute_space();
    if (auto const &sp = sum.space())
      tree.set_space(*sp);
  }
  return flipped;
}

/// `sum` (held by `expr`) under the sign rule: itself, or -(flipped terms).
template <typename Tree>
[[nodiscard]] expression_holder<typename Tree::expr_t>
sign_normal(expression_holder<typename Tree::expr_t> expr) {
  using negative_t =
      typename domain_traits<typename Tree::expr_t>::negative_type;
  auto const &sum{expr.template get<Tree>()};
  if (!pulls_sign_out(sum))
    return expr;
  return make_expression<negative_t>(negate_terms(sum));
}

/// A result of + or - under the sign rule: a sum or a negated sum gets the
/// form sign_normal gives, so S and -S have one spelling each.
template <typename Traits>
[[nodiscard]] typename Traits::expr_holder_t
sign_exit(typename Traits::expr_holder_t expr) {
  using add_t = typename Traits::add_type;
  using negative_t = typename Traits::negative_type;
  if (is_same<add_t>(expr))
    return sign_normal<add_t>(std::move(expr));
  if (is_same<negative_t>(expr)) {
    auto const &inner{expr.template get<negative_t>().expr()};
    if (is_same<add_t>(inner) && pulls_sign_out(inner.template get<add_t>()))
      return negate_terms(inner.template get<add_t>());
  }
  return expr;
}

} // namespace detail

/// Insert `entry` into an add-semantics tree, combining with an existing
/// exact match or exact negation until no collision remains; a sum is
/// inserted term by term, its coefficient added to the tree's, and a negated
/// sum without a like term in the tree term by term with each sign flipped.
/// `is_zero`
/// filters fully-cancelled results so {t, -t} pairs never coexist
/// (round-8 review: such a pair downstream caused a double-consume merge).
template <typename Derived, typename IsZero>
constexpr inline void
add_insert_signed(n_ary_tree<Derived> &tree,
                  expression_holder<typename Derived::expr_t> entry,
                  IsZero &&is_zero) {
  static_assert(n_ary_tree<Derived>::pairs_like_terms,
                "a sum type must set is_sum_node_v");
  // an invalid entry is a caller's bug; skipping it would drop the term
  if (!entry.is_valid())
    throw invalid_expression_error("add_insert_signed: invalid entry");
  // a sum (x - (-(y+z)) inserts y+z) adds its coefficient and each term;
  // pushed whole it would nest
  if (is_same<n_ary_tree<Derived>>(entry)) {
    auto const &sum = entry.template get<n_ary_tree<Derived>>();
    if (sum.coeff().is_valid()) {
      auto coeff =
          tree.coeff().is_valid() ? tree.coeff() + sum.coeff() : sum.coeff();
      if (is_zero(coeff))
        tree.set_coeff({});
      else
        tree.set_coeff(std::move(coeff));
    }
    for (auto const &[key, term] : sum.symbol_map())
      add_insert_signed(tree, term, is_zero);
    return;
  }
  while (!is_zero(entry)) {
    auto pos = tree.find_like(entry);
    if (pos == tree.symbol_map().end()) {
      auto neg{-entry};
      pos = tree.find_like(neg);
      if (pos != tree.symbol_map().end() && !(pos->second == neg)) {
        // a like term of the negation (2*X for -(3*X)) merges only if +
        // folds the pair
        auto next = fold_into_term(tree, pos->second, entry);
        if (!next.is_valid()) {
          pos = tree.symbol_map().end();
        } else {
          tree.erase_term(pos);
          entry = std::move(next);
          continue;
        }
      }
    }
    if (pos == tree.symbol_map().end()) {
      using negative_t =
          typename domain_traits<typename Derived::expr_t>::negative_type;
      if (is_same<negative_t>(entry) &&
          is_same<n_ary_tree<Derived>>(
              entry.template get<negative_t>().expr())) {
        // x - (y - 2*x): flip each term of the sum, so its terms collect
        // with the tree's like the terms of a plain sum do
        auto const &sum{entry.template get<negative_t>()
                            .expr()
                            .template get<n_ary_tree<Derived>>()};
        if (sum.coeff().is_valid()) {
          auto coeff = tree.coeff().is_valid() ? tree.coeff() - sum.coeff()
                                               : -sum.coeff();
          if (is_zero(coeff))
            tree.set_coeff({});
          else
            tree.set_coeff(std::move(coeff));
        }
        for (auto const &[key, term] : sum.symbol_map())
          add_insert_signed(tree, -term, is_zero);
        return;
      }
      tree.merge_or_insert(std::move(entry));
      return;
    }
    auto next = pos->second + entry;
    if (!next.is_valid())
      throw invalid_expression_error(
          "add_insert_signed: adding a like term gave an invalid result");
    tree.erase_term(pos);
    entry = std::move(next);
  }
}

/// merge two n_ary_trees
///   --> add (x+y+z) + (x+a) --> 2*x+y+z+a --> mul
/// `is_zero` filters fully-cancelled combines (x + (-x)); negation pairs
/// share no hash, so a failed find_like retries with -child (round-7).
/// A matched rhs child is consumed exactly once: a second lhs child must
/// not re-match it (round-8 review: 5x and -(5x) both consuming -(5x)
/// turned y-5x into y-10x).
template <typename Derived, typename IsZero>
constexpr inline void merge_add(n_ary_tree<Derived> const &lhs,
                                n_ary_tree<Derived> const &rhs,
                                n_ary_tree<Derived> &result, IsZero &&is_zero) {
  static_assert(n_ary_tree<Derived>::pairs_like_terms,
                "a sum type must set is_sum_node_v");
  using expr_t = typename Derived::expr_t;

  if (lhs.coeff().is_valid() && rhs.coeff().is_valid()) {
    // cancelled coefficients must be dropped, not stored as a literal
    // zero ((2+x)+(y-2) printed "0+x+y", round-9 review)
    auto coeff{lhs.coeff() + rhs.coeff()};
    if (!is_zero(coeff)) {
      result.set_coeff(std::move(coeff));
    }
  } else {
    if (lhs.coeff().is_valid()) {
      result.set_coeff(lhs.coeff());
    }
    if (rhs.coeff().is_valid()) {
      result.set_coeff(rhs.coeff());
    }
  }

  expr_set<expression_holder<expr_t>> used_expr;
  for (auto &child : lhs.symbol_map() | std::views::values) {
    auto pos{rhs.find_like(child)};
    if (pos != rhs.symbol_map().end() && used_expr.count(pos->second)) {
      pos = rhs.symbol_map().end();
    }
    if (pos == rhs.symbol_map().end()) {
      // only an exact -child cancels; like-terms of -child would nest adds
      auto neg_child{-child};
      pos = rhs.find_like(neg_child);
      if (pos != rhs.symbol_map().end() &&
          (!(pos->second == neg_child) || used_expr.count(pos->second))) {
        pos = rhs.symbol_map().end();
      }
    }
    if (pos != rhs.symbol_map().end()) {
      used_expr.insert(pos->second);
      auto combined{child + pos->second};
      if (!is_zero(combined)) {
        add_insert_signed(result, std::move(combined), is_zero);
      }
    } else {
      add_insert_signed(result, child, is_zero);
    }
  }
  if (used_expr.size() != rhs.size()) {
    for (auto &child : rhs.symbol_map() | std::views::values) {
      if (!used_expr.count(child)) {
        add_insert_signed(result, child, is_zero);
      }
    }
  }
}

} // namespace numsim::cas

#endif // FUNCTIONS_H
