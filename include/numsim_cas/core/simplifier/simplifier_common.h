#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_COMMON_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_COMMON_H

#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/functions.h>

#include <algorithm>
#include <ranges>
#include <vector>

namespace numsim::cas::detail {

// finalize_add: collapses an `n_ary_tree`-backed add expression to a simpler
// form when its content is trivial. Used at the end of dispatchers that
// build an add from scratch (e.g. n_ary_sub_dispatch::dispatch(add_type),
// where children matching by key can fully cancel).
//
// Returns one of:
//   - the coefficient expression — if the symbol_map is empty and the
//     coefficient is valid;
//   - Traits::zero() — if the symbol_map is empty AND the coefficient is
//     invalid (i.e. nothing remained after cancellation);
//   - the single child — if the symbol_map has exactly one child and no
//     coefficient is set;
//   - the original `expr` unchanged otherwise.
//
// Callers via the visitor pattern propagate the holder transparently, so
// the return-type broadening is invisible to them.
//
// Why a free helper rather than a member on n_ary_tree: the zero-fallback
// is domain-specific (Traits::zero()), which n_ary_tree doesn't have access
// to. This helper sits in the simplifier layer where Traits is already in
// scope at the call site.
template <typename Traits>
[[nodiscard]] expression_holder<typename Traits::expression_type>
finalize_add(expression_holder<typename Traits::expression_type> expr) {
  auto &add = expr.template get<typename Traits::add_type>();
  // callers reach here after erase/mutation on a copied node; the copied
  // cached hash is stale either way (round-2 review on #339)
  add.invalidate_hash();
  if (add.symbol_map().empty()) {
    return add.coeff().is_valid() ? add.coeff() : Traits::zero();
  }
  if (add.symbol_map().size() == 1 && !add.coeff().is_valid()) {
    return add.symbol_map().begin()->second;
  }
  return expr;
}

// merge_or_insert with exact-negation combining and zero filtering:
// dispatcher-side child insertion must never leave a {t, -t} pair or a
// literal zero child (round-8/9 reviews).
template <typename Traits>
inline void insert_signed(typename Traits::add_type &add,
                          typename Traits::expr_holder_t entry) {
  add_insert_signed(add, std::move(entry),
                    [](typename Traits::expr_holder_t const &e) {
                      return is_zero_number<Traits>(e);
                    });
}

// The numbers of add, its coefficient and its terms, and delta, joined
// (join_sum) into the coefficient; numbers that do not join stay terms of
// their own, so the form does not depend on the order they came in.
template <typename Traits>
void join_numbers(typename Traits::add_type &add, counted_numbers numbers) {
  using holder = typename Traits::expr_holder_t;
  std::vector<holder> found;
  if (add.coeff().is_valid())
    numbers.emplace_back(*Traits::try_numeric(add.coeff()), 1);
  for (auto const &t : add.symbol_map() | std::views::values)
    if (auto const v = Traits::try_numeric(t)) {
      numbers.emplace_back(*v, 1);
      found.push_back(t);
    }
  add.set_coeff({});
  for (auto const &n : found)
    add.erase_term(n);
  auto const kept = join_sum(std::move(numbers));
  if (kept.empty())
    return;
  auto [coeff, rest] = kept_terms<Traits>(kept);
  add.set_coeff(std::move(coeff));
  for (auto const &n : rest) {
    auto const shares_hash = [&n](holder const &t) {
      return t.get().hash_value() == n.get().hash_value();
    };
    if (std::ranges::none_of(add.symbol_map() | std::views::values,
                             shares_hash))
      add.push_back(n);
    else
      insert_signed<Traits>(add, n);
  }
}

template <typename Traits>
void join_numbers(typename Traits::add_type &add, scalar_number const &delta) {
  join_numbers<Traits>(add, counted_numbers{{delta, 1}});
}

// Whether add may hold a number as a term, checked without a search: a term
// above zero is a constant, and a term below zero follows the coefficient,
// the least of the kept numbers (kept_terms), so twice it does not fold.
template <typename Traits>
bool may_hold_number(typename Traits::add_type const &add) {
  if (add.template may_hold<typename Traits::constant_type>())
    return true;
  auto const c = Traits::try_numeric(add.coeff());
  return c && add.template may_hold<typename Traits::negative_type>() &&
         !folded(*c + *c, *c, *c);
}

// Whether add holds a number as a term.
template <typename Traits>
bool holds_number_term(typename Traits::add_type const &add) {
  return may_hold_number<Traits>(add) &&
         std::ranges::any_of(
             add.symbol_map() | std::views::values,
             [](auto const &t) { return Traits::try_numeric(t).has_value(); });
}

// Whether the numbers of two sums do not join as their coefficients do: a
// number is kept as a term, or the coefficients do not fold.
template <typename Traits>
bool keeps_numbers(typename Traits::add_type const &a,
                   typename Traits::add_type const &b) {
  if (holds_number_term<Traits>(a) || holds_number_term<Traits>(b))
    return true;
  auto const x = Traits::try_numeric(a.coeff());
  auto const y = Traits::try_numeric(b.coeff());
  return x && y && !folded(*x + *y, *x, *y);
}

// A copy of add without its numbers, which go to numbers.
template <typename Traits>
typename Traits::expr_holder_t
numbers_apart(typename Traits::add_type const &add, counted_numbers &numbers) {
  using add_type = typename Traits::add_type;
  auto e = make_expression<add_type>(add);
  auto &copy = e.template get<add_type>();
  if (auto const c = Traits::try_numeric(copy.coeff())) {
    numbers.emplace_back(*c, 1);
    copy.set_coeff({});
  }
  std::vector<typename Traits::expr_holder_t> found;
  for (auto const &t : copy.symbol_map() | std::views::values)
    if (auto const v = Traits::try_numeric(t)) {
      numbers.emplace_back(*v, 1);
      found.push_back(t);
    }
  for (auto const &t : found)
    copy.erase_term(t);
  return e;
}

// Fold a numeric delta into the coefficient of `expr` (an add node).
// A valid-but-non-numeric coefficient (symbolic, t2s) is combined as an
// expression — get_coefficient reports 0 for it, and the old free()/
// set_coeff pattern silently deleted it (round-6 review).
template <typename Traits>
[[nodiscard]] expression_holder<typename Traits::expression_type>
fold_constant_into_add_coeff(
    expression_holder<typename Traits::expression_type> expr,
    scalar_number const &delta) {
  auto &add = expr.template get<typename Traits::add_type>();
  if (add.coeff().is_valid() && !Traits::try_numeric(add.coeff())) {
    auto sym = add.coeff();
    add.set_coeff({});
    add.set_coeff(sym + Traits::make_constant(delta));
    return finalize_add<Traits>(std::move(expr));
  }
  auto const coeff = get_coefficient<Traits>(add, 0);
  auto const value = folded(coeff + delta, coeff, delta);
  // Only a sum that may hold a number term is searched for one.
  if (!value || holds_number_term<Traits>(add)) {
    join_numbers<Traits>(add, delta);
    return finalize_add<Traits>(std::move(expr));
  }
  add.set_coeff({});
  if (*value != 0) {
    add.set_coeff(Traits::make_constant(*value));
  }
  return finalize_add<Traits>(std::move(expr));
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_COMMON_H
