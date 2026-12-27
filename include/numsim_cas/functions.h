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
#include <utility>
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

template <typename Traits> struct normal_form_traits;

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

/// Whether t is its own negation: NaN and zero have no sign, so a product
/// with the coefficient NaN or zero (a kept zero) has none. A domain whose
/// products are no n-ary nodes names them in `traits::has_no_sign`.
template <typename Traits>
[[nodiscard]] bool has_no_sign(typename Traits::expr_holder_t const &t) {
  if constexpr (requires { Traits::has_no_sign(t); }) {
    return Traits::has_no_sign(t);
  } else {
    using mul_t = typename Traits::mul_type;
    if (!is_same<mul_t>(t))
      return false;
    auto const &coeff = t.template get<mul_t>().coeff();
    auto const v = coeff.is_valid() ? Traits::try_numeric(coeff) : std::nullopt;
    return v && (is_nan(*v) || *v == scalar_number{0});
  }
}

/// Whether t is the NaN of its domain, which takes a sum or a product it is
/// in with it: the NaN number, or the form a domain without numbers names in
/// `traits::is_nan_form`.
template <typename Traits>
[[nodiscard]] bool is_nan_form(typename Traits::expr_holder_t const &t) {
  if constexpr (requires { Traits::is_nan_form(t); }) {
    return Traits::is_nan_form(t);
  } else {
    auto const v = Traits::try_numeric(t);
    return v && is_nan(*v);
  }
}

/// Whether the sign of a sum is taken out where a sign matters, as for the
/// argument of an odd or even function: S is read as -(sum of the flipped
/// terms) iff its negated terms outnumber the positive ones; on a tie the
/// leading term in sign-blind term order decides. A numeric coefficient
/// counts as a term and leads; NaN and a term with the coefficient NaN or
/// zero have no sign and do not count. Sums are stored flat; this only reads
/// them.
template <typename Derived>
[[nodiscard]] bool pulls_sign_out(n_ary_tree<Derived> const &sum) {
  using expr_t = typename Derived::expr_t;
  using traits = domain_traits<expr_t>;
  using holder_t = expression_holder<expr_t>;
  std::ptrdiff_t balance{0};
  std::optional<bool> coeff_negated;
  if (sum.coeff().is_valid()) {
    if (auto const v = traits::try_numeric(sum.coeff()); v && !is_nan(*v)) {
      coeff_negated = *v < scalar_number{0};
      balance += *coeff_negated ? 1 : -1;
    }
  }
  // the cores wait for a tie, where each gets one key of the term order
  std::vector<holder_t> unsigned_terms;
  std::vector<bool> negated_terms;
  unsigned_terms.reserve(sum.size());
  negated_terms.reserve(sum.size());
  for (auto const &t : sum.symbol_map() | std::views::values) {
    if (has_no_sign<traits>(t))
      continue;
    auto core = negated_core<traits>(t);
    balance += core ? 1 : -1;
    negated_terms.push_back(core.has_value());
    unsigned_terms.push_back(core ? std::move(*core) : t);
  }
  if (balance != 0)
    return balance > 0;
  if (coeff_negated)
    return *coeff_negated;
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
/// would carry the facts of `sum`.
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
  return flipped;
}

/// -S for a sum S for which pulls_sign_out holds, else nothing.
template <typename Traits>
[[nodiscard]] std::optional<typename Traits::expr_holder_t>
flipped_sum(typename Traits::expr_holder_t const &e) {
  using add_t = typename Traits::add_type;
  if (is_same<add_t>(e) && pulls_sign_out(e.template get<add_t>()))
    return negate_terms(e.template get<add_t>());
  return std::nullopt;
}

/// The operand `e` without its sign, if the sign is taken out: u for -u, and
/// -S for a sum S for which pulls_sign_out holds. An odd or even function, or
/// a product, takes it out, so f(S) and f(-S) get one form.
template <typename Traits>
[[nodiscard]] std::optional<typename Traits::expr_holder_t>
unsigned_operand(typename Traits::expr_holder_t const &e) {
  using negative_t = typename Traits::negative_type;
  if (is_same<negative_t>(e))
    return e.template get<negative_t>().expr();
  return flipped_sum<Traits>(e);
}

/// A sum `e` as c*S, where its sign or its numeric content is taken out: c
/// is the content of `normal_form_traits`, negative iff pulls_sign_out holds
/// for what is left. Nothing if c is 1 or `e` is no sum.
template <typename Traits>
[[nodiscard]] std::optional<
    std::pair<scalar_number, typename Traits::expr_holder_t>>
sum_operand(typename Traits::expr_holder_t const &e) {
  using add_t = typename Traits::add_type;
  if (!is_same<add_t>(e))
    return std::nullopt;
  auto split = normal_form_traits<Traits>::content(e.template get<add_t>());
  if (auto flipped = flipped_sum<Traits>(split ? split->second : e))
    return std::pair{split ? -split->first : scalar_number{-1},
                     std::move(*flipped)};
  return split;
}

/// The operand `e` as c*u, if a number is taken out of it: (-1, u) for -u,
/// sum_operand for a sum S, and that times c for a stored c*S. A product, an
/// integer power, abs and sign take it out, so that f(c*S) and f(S scaled term
/// by term) get one form.
template <typename Traits>
[[nodiscard]] std::optional<
    std::pair<scalar_number, typename Traits::expr_holder_t>>
numeric_operand(typename Traits::expr_holder_t const &e) {
  using negative_t = typename Traits::negative_type;
  if (is_same<negative_t>(e))
    return std::pair{scalar_number{-1}, e.template get<negative_t>().expr()};
  // a stored c*S keeps the content of S inside
  using mul_t = typename Traits::mul_type;
  if (is_same<mul_t>(e)) {
    auto const &mul = e.template get<mul_t>();
    auto const c = mul.size() == 1 && mul.coeff().is_valid()
                       ? Traits::try_numeric(mul.coeff())
                       : std::nullopt;
    if (!c)
      return std::nullopt;
    auto sum = sum_operand<Traits>(mul.symbol_map().begin()->second);
    if (sum)
      sum->first = *c * sum->first;
    return sum;
  }
  return sum_operand<Traits>(e);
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

} // namespace numsim::cas

#endif // FUNCTIONS_H
