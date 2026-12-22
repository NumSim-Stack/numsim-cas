#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_RULE_FACTS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_RULE_FACTS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/scalar_number.h>

#include <concepts>
#include <optional>
#include <utility>

// A rewrite may not make an expression defined on more points than it was.
// A rule whose result is defined on more points declares the facts its operand
// must have for the input to be defined there, and fires only with them.

namespace numsim::cas::detail {

// A fact about an operand: admits(v) is its meaning for a number v, and
// holds(e) is true for a number it admits or when the domain knows the fact.
struct fact_positive {
  static bool admits(scalar_number const &v) {
    return numeric_less(scalar_number{0}, v);
  }
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &e) {
    return Traits::positive(e);
  }
};

struct fact_nonzero {
  static bool admits(scalar_number const &v) { return v != scalar_number{0}; }
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &e) {
    return Traits::nonzero(e);
  }
};

// |x| <= 1: no domain stores a bound, so only a number has this fact.
struct fact_unit_interval {
  static bool admits(scalar_number const &v) {
    return !numeric_less(v, scalar_number{-1}) &&
           !numeric_less(scalar_number{1}, v);
  }
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &) {
    return false;
  }
};

// Defined at every point: a rewrite that drops the operand needs it.
struct fact_defined {
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &e) {
    return Traits::defined(e);
  }
};

// A tensor with an inverse.
struct fact_invertible {
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &e) {
    return Traits::invertible(e);
  }
};

template <typename Fact, typename Traits>
bool fact_holds(typename Traits::expr_holder_t const &e) {
  if constexpr (requires(scalar_number const &v) { Fact::admits(v); })
    if (auto const v = Traits::try_numeric(e))
      return Fact::admits(*v);
  return Fact::template known<Traits>(e);
}

// The facts a rule needs of the operand it guards; none for a rewrite that
// keeps the domain.
template <typename... Facts> struct needs {
  static constexpr bool none = sizeof...(Facts) == 0;

  template <typename Traits>
  static bool hold([[maybe_unused]] typename Traits::expr_holder_t const &e) {
    return (fact_holds<Facts, Traits>(e) && ...);
  }

  // Whether a number has every fact.
  static bool admit([[maybe_unused]] scalar_number const &v) {
    return (Facts::admits(v) && ...);
  }
};

// What a rule found: the operand its facts are asked of, and the result.
template <typename Traits> struct rule_match {
  typename Traits::expr_holder_t guarded;
  typename Traits::expr_holder_t result;
};

// A rule states its facts as a type and matches on structure alone.
template <typename Rule, typename Traits>
concept fact_guarded_rule = requires(typename Traits::expr_holder_t const &e) {
  typename Rule::facts;
  { Rule::match(e) } -> std::same_as<std::optional<rule_match<Traits>>>;
};

// The result of a rule, if it matches and its facts hold.
template <typename Rule, typename Traits>
requires fact_guarded_rule<Rule, Traits>
std::optional<typename Traits::expr_holder_t>
apply_rule(typename Traits::expr_holder_t const &e) {
  auto m = Rule::match(e);
  if (!m || !Rule::facts::template hold<Traits>(m->guarded))
    return std::nullopt;
  return std::move(m->result);
}

// f(g(x)) -> x for a node g of type Inner; the facts make g(x) defined.
template <typename Traits, typename Inner, typename... Facts>
struct inverse_pair_rule {
  using facts = needs<Facts...>;

  static std::optional<rule_match<Traits>>
  match(typename Traits::expr_holder_t const &e) {
    if (!is_same<Inner>(e))
      return std::nullopt;
    auto const &x = e.template get<Inner>().expr();
    return rule_match<Traits>{x, x};
  }
};

// (x^a)^n -> x^(a*n) with a < 0 and n < 0: the input is undefined at x = 0.
struct compose_negative_powers {
  using facts = needs<fact_nonzero>;
};

// x^a * x^b -> x^(a+b) with an exponent < 0 and a+b >= 0: the input is
// undefined at x = 0. x/x -> 1 is the case a+b = 0.
struct merge_negative_power {
  using facts = needs<fact_nonzero>;
};

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_RULE_FACTS_H
