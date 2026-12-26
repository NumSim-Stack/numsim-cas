#ifndef SCALAR_ASSUME_H
#define SCALAR_ASSUME_H

#include <algorithm>
#include <numsim_cas/core/assumptions.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/require_symbol.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace numsim::cas {

// Derives a compound's facts from its operands and caches them on the node,
// despite the const&. The is_* queries call it; call it yourself only before
// reading expr.data()->assumptions() directly (docs/scalar.md).
void infer_assumptions(expression_holder<scalar_expression> const &expr);

namespace detail {
// The facts a scalar assertion establishes: the tag and all it implies. A
// tag without an entry cannot be asserted on a scalar symbol; a new tag
// needs one specialization here and nothing else.
template <typename Tag> struct scalar_fact_closure;

template <typename Tag, typename... Implied> struct implied_facts {
  static constexpr std::string_view name =
      numeric_assumption_name(numeric_assumption{Tag{}});
  static void add_to(numeric_assumption_manager &facts) {
    facts.insert(Tag{});
    (facts.insert(Implied{}), ...);
  }
};

// clang-format off
template <> struct scalar_fact_closure<positive> : implied_facts<positive, nonnegative, nonzero, real_tag> {};
template <> struct scalar_fact_closure<negative> : implied_facts<negative, nonpositive, nonzero, real_tag> {};
template <> struct scalar_fact_closure<nonnegative> : implied_facts<nonnegative, real_tag> {};
template <> struct scalar_fact_closure<nonpositive> : implied_facts<nonpositive, real_tag> {};
template <> struct scalar_fact_closure<nonzero> : implied_facts<nonzero> {};
template <> struct scalar_fact_closure<integer> : implied_facts<integer, rational, real_tag> {};
template <> struct scalar_fact_closure<even> : implied_facts<even, integer, rational, real_tag> {};
template <> struct scalar_fact_closure<odd> : implied_facts<odd, nonzero, integer, rational, real_tag> {};
template <> struct scalar_fact_closure<prime> : implied_facts<prime, integer, positive, nonnegative, nonzero, rational, real_tag> {};
template <> struct scalar_fact_closure<rational> : implied_facts<rational, real_tag> {};
template <> struct scalar_fact_closure<real_tag> : implied_facts<real_tag> {};
// clang-format on

template <typename Tag>
concept assertable_scalar_fact =
    requires { scalar_fact_closure<std::remove_cvref_t<Tag>>::name; };

// Kept for the t2s wrapper's constraint. `irrational` and `complex_tag` have
// no closure, so the assumption() concept rejects them at compile time.
template <typename T>
struct is_numeric_assumption_tag
    : std::bool_constant<assertable_scalar_fact<T>> {};

// A fact with its closure; a fact without one stands for itself.
inline numeric_assumption_manager closure_of(numeric_assumption const &fact) {
  numeric_assumption_manager facts;
  std::visit(
      [&](auto const &f) {
        using F = std::decay_t<decltype(f)>;
        if constexpr (assertable_scalar_fact<F>)
          scalar_fact_closure<F>::add_to(facts);
        else
          facts.insert(f);
      },
      fact);
  return facts;
}

// Facts no value has all at once. Together with the closures they decide
// every contradiction; a new exclusive combination is one more row.
inline std::vector<std::vector<numeric_assumption>> const &exclusive_facts() {
  static std::vector<std::vector<numeric_assumption>> const rows = {
      {positive{}, negative{}},
      {positive{}, nonpositive{}},
      {negative{}, nonnegative{}},
      {nonnegative{}, nonpositive{}, nonzero{}},
      {even{}, odd{}},
      {rational{}, irrational{}},
  };
  return rows;
}

// Names the held facts that `fact`'s closure completes to an exclusive row.
inline std::optional<std::string>
contradicting_fact(numeric_assumption_manager const &held,
                   numeric_assumption const &fact) {
  auto const added = closure_of(fact);
  auto const holds = [&](numeric_assumption const &f) {
    return held.contains(f) || added.contains(f);
  };
  for (auto const &row : exclusive_facts()) {
    if (!std::ranges::all_of(row, holds) ||
        std::ranges::all_of(row,
                            [&](auto const &f) { return held.contains(f); }))
      continue;
    std::string existing;
    for (auto const &f : row) {
      if (!held.contains(f) || added.contains(f))
        continue;
      existing += existing.empty() ? "" : " and ";
      existing += numeric_assumption_name(f);
    }
    return existing;
  }
  return std::nullopt;
}

inline void reject_contradiction(expression_holder<scalar_expression> const &e,
                                 std::string_view where,
                                 numeric_assumption const &fact) {
  if (auto existing = contradicting_fact(e.data()->assumptions(), fact))
    throw invalid_assumption_error(std::string(where) +
                                   ": contradicts the symbol's existing '" +
                                   *existing + "' assumption");
}

// The one write path for user facts on a scalar symbol. The fact and its
// implications are committed together: the seal is checked once and the
// epoch advances once, only when something is new. `entry` names the
// caller's spelling for messages.
template <assertable_scalar_fact Tag>
void assert_scalar_fact(expression_holder<scalar_expression> const &expr,
                        Tag fact, std::string_view entry) {
  using closure = scalar_fact_closure<Tag>;
  auto const where =
      std::string(entry) + "(" + std::string(closure::name) + ")";
  require_symbol(expr.get(), where);
  reject_contradiction(expr, where, fact);
  numeric_assumption_manager implied;
  closure::add_to(implied);
  expr.data()->assumptions().insert_all(implied);
}
} // namespace detail

// ── assume(): deprecated spelling of expression_holder::assumption() ────
// Only symbols take assertions; compounds and constants throw
// invalid_assumption_error. Asserting a held or implied fact is a no-op.
template <detail::assertable_scalar_fact Tag>
[[deprecated("use expression_holder<scalar_expression>::assumption() instead")]]
inline void assume(expression_holder<scalar_expression> const &expr, Tag fact) {
  detail::assert_scalar_fact(expr, fact, "assume");
}

// ── remove_assumption(): remove a single assumption ─────────────────────

inline void remove_assumption(expression_holder<scalar_expression> const &expr,
                              numeric_assumption const &a) {
  expr.data()->assumptions().erase(a);
}

// ── Query helpers ───────────────────────────────────────────────────────

inline bool is_positive(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(positive{});
}

inline bool is_negative(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(negative{});
}

inline bool is_nonnegative(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(nonnegative{});
}

inline bool is_nonpositive(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(nonpositive{});
}

inline bool is_nonzero(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(nonzero{});
}

inline bool is_integer(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(integer{});
}

inline bool is_even(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(even{});
}

inline bool is_real(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(real_tag{});
}

inline bool is_rational(expression_holder<scalar_expression> const &expr) {
  infer_assumptions(expr);
  return expr.get().assumptions().contains(rational{});
}

// ── apply_assumption: dispatch for expression_holder::assumption() ──
// Found via ADL from the holder's variadic assumption() method; it takes
// the same write path as the deprecated assume().
template <detail::assertable_scalar_fact Tag>
inline void apply_assumption(expression_holder<scalar_expression> &h,
                             Tag &&tag) {
  detail::assert_scalar_fact(h, std::remove_cvref_t<Tag>{tag}, "assumption");
}

} // namespace numsim::cas

#endif // SCALAR_ASSUME_H
