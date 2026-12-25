#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_COMMON_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_COMMON_H

#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/functions.h>

#include <algorithm>
#include <ranges>
#include <span>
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

// The numbers of add, its coefficient and its terms, and delta, joined in
// term order into the coefficient; a number that does not join stays a term
// of its own, so the form does not depend on the order they came in.
template <typename Traits>
void join_numbers(typename Traits::add_type &add, scalar_number const &delta) {
  using holder = typename Traits::expr_holder_t;
  // Reserved up front: GCC 14 reports a false -Warray-bounds when this grows
  // from a one-element initializer list.
  std::vector<holder> numbers;
  numbers.reserve(add.symbol_map().size() + 2);
  numbers.push_back(Traits::make_constant(delta));
  if (add.coeff().is_valid())
    numbers.push_back(add.coeff());
  for (auto const &t : add.symbol_map() | std::views::values)
    if (Traits::try_numeric(t))
      numbers.push_back(t);
  add.set_coeff({});
  for (auto const &n : numbers | std::views::drop(1))
    if (add.symbol_map().find(n) != add.symbol_map().end())
      add.erase_term(n);
  std::sort(numbers.begin(), numbers.end());
  scalar_number sum{0};
  std::vector<holder> kept;
  for (auto const &n : numbers) {
    auto const v = *Traits::try_numeric(n);
    // The same inf or a second NaN adds nothing to the value of the sum.
    auto const repeats = [&v](holder const &k) {
      return same_nonfinite(*Traits::try_numeric(k), v);
    };
    if (auto const s = folded(sum + v, sum, v))
      sum = *s;
    else if (auto const k = std::ranges::find_if(kept, repeats);
             k == kept.end())
      kept.push_back(n);
    else if (kept_instead(*Traits::try_numeric(*k), v))
      *k = n;
  }
  // Without a sum the first kept number is the coefficient, as in x + inf.
  std::span<holder const> rest{kept};
  if (sum != scalar_number{0}) {
    add.set_coeff(Traits::make_constant(sum));
  } else if (!kept.empty()) {
    add.set_coeff(kept.front());
    rest = rest.subspan(1);
  }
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

// The number rules of an n-ary node, shared by the domains: each node type
// has one function here, which its normal form calls.
template <typename Traits> struct number_policy {
  // Joins the number delta into the numbers of the sum `add`: into its
  // coefficient, or into kept forms when it does not fold. A symbolic
  // coefficient (t2s) is combined as an expression.
  static void join_sum(typename Traits::add_type &add,
                       scalar_number const &delta) {
    if (add.coeff().is_valid() && !Traits::try_numeric(add.coeff())) {
      auto sym = add.coeff();
      add.set_coeff({});
      add.set_coeff(sym + Traits::make_constant(delta));
      return;
    }
    auto const coeff = get_coefficient<Traits>(add, 0);
    auto const value = folded(coeff + delta, coeff, delta);
    auto const numeric = [](auto const &t) {
      return Traits::try_numeric(t).has_value();
    };
    // Only a sum that ever held a constant term is searched for one.
    if (!value ||
        (add.template may_hold<typename Traits::constant_type>() &&
         std::ranges::any_of(add.symbol_map() | std::views::values, numeric)))
      return join_numbers<Traits>(add, delta);
    add.set_coeff({});
    if (*value != 0) {
      add.set_coeff(Traits::make_constant(*value));
    }
  }
};

// Fold a numeric delta into the coefficient of `expr` (an add node).
template <typename Traits>
[[nodiscard]] expression_holder<typename Traits::expression_type>
fold_constant_into_add_coeff(
    expression_holder<typename Traits::expression_type> expr,
    scalar_number const &delta) {
  number_policy<Traits>::join_sum(
      expr.template get<typename Traits::add_type>(), delta);
  return finalize_add<Traits>(std::move(expr));
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_COMMON_H
