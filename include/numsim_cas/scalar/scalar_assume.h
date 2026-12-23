#ifndef SCALAR_ASSUME_H
#define SCALAR_ASSUME_H

#include <numsim_cas/core/assumptions.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/require_symbol.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <optional>
#include <string_view>
#include <type_traits>

namespace numsim::cas {

// Lazy assumption inference (defined in scalar_assumption_propagator.cpp)
void infer_assumptions(expression_holder<scalar_expression> const &expr);

namespace detail {
// A fact is rejected when it, or anything it implies, contradicts what the
// symbol already carries. Implications mirror the joint insertions below.
inline std::optional<std::string_view>
contradicting_fact(numeric_assumption_manager const &a,
                   numeric_assumption const &fact) {
  auto const has = [&](auto tag) { return a.contains(tag); };
  // an odd integer is never zero
  bool const has_nonzero = a.contains(nonzero{}) || a.contains(odd{});
  bool implies_positive = false, implies_negative = false;
  bool implies_nonnegative = false, implies_nonpositive = false;
  bool implies_nonzero = false, implies_even = false, implies_odd = false;
  bool implies_rational = false, implies_irrational = false;
  std::visit(
      [&](auto const &f) {
        using F = std::decay_t<decltype(f)>;
        if constexpr (std::is_same_v<F, positive> || std::is_same_v<F, prime>)
          implies_positive = implies_nonnegative = implies_nonzero = true;
        else if constexpr (std::is_same_v<F, negative>)
          implies_negative = implies_nonpositive = implies_nonzero = true;
        else if constexpr (std::is_same_v<F, nonnegative>)
          implies_nonnegative = true;
        else if constexpr (std::is_same_v<F, nonpositive>)
          implies_nonpositive = true;
        else if constexpr (std::is_same_v<F, nonzero>)
          implies_nonzero = true;
        else if constexpr (std::is_same_v<F, even>)
          implies_even = implies_rational = true;
        else if constexpr (std::is_same_v<F, odd>)
          implies_odd = implies_nonzero = implies_rational = true;
        else if constexpr (std::is_same_v<F, integer> ||
                           std::is_same_v<F, rational>)
          implies_rational = true;
        else if constexpr (std::is_same_v<F, irrational>)
          implies_irrational = true;
      },
      fact);
  implies_rational |= std::holds_alternative<prime>(fact);
  if (implies_positive && has(negative{}))
    return "negative";
  if (implies_positive && has(nonpositive{}))
    return "nonpositive";
  if (implies_negative && has(positive{}))
    return "positive";
  if (implies_negative && has(nonnegative{}))
    return "nonnegative";
  if (implies_nonnegative && has(negative{}))
    return "negative";
  if (implies_nonpositive && has(positive{}))
    return "positive";
  // nonnegative together with nonpositive pins the value to zero
  if (implies_nonzero && has(nonnegative{}) && has(nonpositive{}))
    return "nonnegative and nonpositive";
  if (implies_nonnegative && has(nonpositive{}) && has_nonzero)
    return "nonpositive and nonzero";
  if (implies_nonpositive && has(nonnegative{}) && has_nonzero)
    return "nonnegative and nonzero";
  if (implies_even && has(odd{}))
    return "odd";
  if (implies_odd && has(even{}))
    return "even";
  if (implies_rational && has(irrational{}))
    return "irrational";
  if (implies_irrational && (has(rational{}) || has(integer{})))
    return "rational";
  return std::nullopt;
}

inline void reject_contradiction(expression_holder<scalar_expression> const &e,
                                 std::string_view fn_name,
                                 numeric_assumption const &fact) {
  if (auto existing = contradicting_fact(e.data()->assumptions(), fact))
    throw invalid_assumption_error(std::string(fn_name) +
                                   ": contradicts the symbol's existing '" +
                                   std::string(*existing) + "' assumption");
}

// The facts a scalar assertion establishes: the tag and all it implies. A
// tag without an entry cannot be asserted on a scalar symbol; a new tag
// needs one specialization here and nothing else.
template <typename Tag> struct scalar_fact_closure;

template <typename... Facts> struct implied_facts {
  static void add_to(numeric_assumption_manager &facts) {
    (facts.insert(Facts{}), ...);
  }
};

template <>
struct scalar_fact_closure<positive>
    : implied_facts<positive, nonnegative, nonzero, real_tag> {
  static constexpr std::string_view name = "assume(positive)";
};
template <>
struct scalar_fact_closure<negative>
    : implied_facts<negative, nonpositive, nonzero, real_tag> {
  static constexpr std::string_view name = "assume(negative)";
};
template <>
struct scalar_fact_closure<nonnegative> : implied_facts<nonnegative, real_tag> {
  static constexpr std::string_view name = "assume(nonnegative)";
};
template <>
struct scalar_fact_closure<nonpositive> : implied_facts<nonpositive, real_tag> {
  static constexpr std::string_view name = "assume(nonpositive)";
};
template <> struct scalar_fact_closure<nonzero> : implied_facts<nonzero> {
  static constexpr std::string_view name = "assume(nonzero)";
};
template <>
struct scalar_fact_closure<integer>
    : implied_facts<integer, rational, real_tag> {
  static constexpr std::string_view name = "assume(integer)";
};
template <>
struct scalar_fact_closure<even>
    : implied_facts<even, integer, rational, real_tag> {
  static constexpr std::string_view name = "assume(even)";
};
template <>
struct scalar_fact_closure<odd>
    : implied_facts<odd, integer, rational, real_tag> {
  static constexpr std::string_view name = "assume(odd)";
};
template <>
struct scalar_fact_closure<prime>
    : implied_facts<prime, integer, positive, nonnegative, nonzero, rational,
                    real_tag> {
  static constexpr std::string_view name = "assume(prime)";
};
template <>
struct scalar_fact_closure<rational> : implied_facts<rational, real_tag> {
  static constexpr std::string_view name = "assume(rational)";
};
template <> struct scalar_fact_closure<real_tag> : implied_facts<real_tag> {
  static constexpr std::string_view name = "assume(real_tag)";
};

template <typename Tag>
concept assertable_scalar_fact =
    requires { scalar_fact_closure<std::remove_cvref_t<Tag>>::name; };

// Kept for the t2s wrapper's constraint. `irrational` and `complex_tag` have
// no closure, so the assumption() concept rejects them at compile time.
template <typename T>
struct is_numeric_assumption_tag
    : std::bool_constant<assertable_scalar_fact<T>> {};

// The one write path for user facts on a scalar symbol. The fact and its
// implications are committed together: the seal is checked once and the
// epoch advances once, only when something is new.
template <assertable_scalar_fact Tag>
void assert_scalar_fact(expression_holder<scalar_expression> const &expr,
                        Tag const &fact) {
  using closure = scalar_fact_closure<std::remove_cvref_t<Tag>>;
  require_symbol(expr.get(), closure::name);
  reject_contradiction(expr, closure::name, fact);
  auto &held = expr.data()->assumptions();
  auto grown = held;
  closure::add_to(grown);
  held = grown;
}
} // namespace detail

// ── assume(): deprecated spelling of expression_holder::assumption() ────
// Only symbols take assertions; compounds and constants throw
// invalid_assumption_error. Asserting a held or implied fact is a no-op.
template <detail::assertable_scalar_fact Tag>
[[deprecated("use expression_holder<scalar_expression>::assumption() instead")]]
inline void assume(expression_holder<scalar_expression> const &expr,
                   Tag const &fact) {
  detail::assert_scalar_fact(expr, fact);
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
  detail::assert_scalar_fact(h, tag);
}

} // namespace numsim::cas

#endif // SCALAR_ASSUME_H
