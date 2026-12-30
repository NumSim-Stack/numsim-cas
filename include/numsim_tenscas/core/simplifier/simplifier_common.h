#ifndef NUMSIM_TENSCAS_CORE_SIMPLIFIER_COMMON_H
#define NUMSIM_TENSCAS_CORE_SIMPLIFIER_COMMON_H

#include <numsim_tenscas/core/domain_traits.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/scalar_number.h>
#include <numsim_tenscas/core/simplifier/simplifier_numbers.h>
#include <numsim_tenscas/functions.h>

#include <algorithm>
#include <ranges>
#include <vector>

namespace numsim::tenscas::detail {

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
    return add.coeff().is_valid() ? add.coeff() : Traits::zero(expr);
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

// The number rules of an n-ary node, shared by the domains: each node type
// has one function here, which its normal form calls.
template <typename Traits> struct number_policy {
  // Joins the number delta into the coefficient of the sum `add`, the one
  // number it holds. A symbolic coefficient (t2s) is combined as an
  // expression.
  static void join_sum(typename Traits::add_type &add,
                       scalar_number const &delta) {
    if (add.coeff().is_valid() && !Traits::try_numeric(add.coeff())) {
      auto sym = add.coeff();
      add.set_coeff({});
      add.set_coeff(sym + Traits::make_constant(delta));
      return;
    }
    auto const value = joined_sum(get_coefficient<Traits>(add, 0), delta);
    add.set_coeff({});
    if (value != 0)
      add.set_coeff(Traits::make_constant(value));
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

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_SIMPLIFIER_COMMON_H
