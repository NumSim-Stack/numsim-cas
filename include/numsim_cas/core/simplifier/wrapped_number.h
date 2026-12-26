#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_WRAPPED_NUMBER_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_WRAPPED_NUMBER_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>

#include <algorithm>
#include <optional>
#include <ranges>
#include <utility>

namespace numsim::cas::detail {

// A wrapped scalar w(s) of an n-ary node of the outer domain that holds a
// number for the node, as Number (product_number) says: the
// number joins the coefficient of the node and the rest stays wrapped.
template <typename Traits, typename Inner, typename Number>
class wrapped_number {
public:
  using holder = typename Traits::expr_holder_t;
  using wrapper_type = typename Traits::constant_type;

  // Whether f is a number or such a wrapped scalar; builds nothing.
  static bool holds(holder const &f) {
    if (Traits::try_numeric(f))
      return true;
    auto const *w = as<wrapper_type>(f);
    return w && Number::holds(w->expr());
  }

  // The number and the wrapped rest of a wrapped scalar that holds() one.
  static std::pair<scalar_number, holder> split(holder const &f) {
    auto [c, rest] = Number::split(f.template get<wrapper_type>().expr());
    return {c, Traits::from_scalar(std::move(rest))};
  }

  // Joins the numbers of the terms of `tree` into c and puts each rest back
  // with put(tree, rest), until no term holds one whose join folds; a rest can
  // combine into a term that holds a number again, so each pass takes one.
  template <typename Tree, typename Put>
  static scalar_number collect(Tree &tree, scalar_number c, Put &&put) {
    for (bool moved = true; moved;) {
      moved = false;
      for (auto const &[key, f] : tree.symbol_map()) {
        if (!holds(f))
          continue;
        auto const v = Traits::try_numeric(f);
        auto const s = v ? std::nullopt : std::optional{split(f)};
        auto const n = v ? *v : s->first;
        auto const joined = Number::join(c, n);
        if (!joined)
          continue;
        auto const k = key;
        tree.erase_term(k);
        c = *joined;
        if (s)
          put(tree, s->second);
        moved = true;
        break;
      }
    }
    return c;
  }

  template <typename Tree> static bool any(Tree const &tree) {
    return std::ranges::any_of(tree.symbol_map() | std::views::values,
                               [](holder const &f) { return holds(f); });
  }
};

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_WRAPPED_NUMBER_H
