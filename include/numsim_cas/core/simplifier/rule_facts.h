#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_RULE_FACTS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_RULE_FACTS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>

#include <array>
#include <concepts>
#include <optional>
#include <utility>

// A rewrite may not make an expression defined on more points than it was.
// A rule whose result is defined on more points declares the facts its operand
// must have for the input to be defined there, and fires only with them.

namespace numsim::cas::detail {

// A fact about an operand: admits(v) is its meaning for a number v,
// admits_value(v) the same for an evaluated value (±inf included), and
// holds(e) is true for a number it admits or when the domain knows the fact.
struct fact_positive {
  static bool admits(scalar_number const &v) {
    return numeric_less(scalar_number{0}, v);
  }
  template <std::floating_point V> static bool admits_value(V v) {
    return v > V{0};
  }
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &e) {
    return Traits::positive(e);
  }
};

struct fact_negative {
  static bool admits(scalar_number const &v) {
    return numeric_less(v, scalar_number{0});
  }
  template <std::floating_point V> static bool admits_value(V v) {
    return v < V{0};
  }
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &e) {
    return Traits::negative(e);
  }
};

struct fact_nonnegative {
  static bool admits(scalar_number const &v) {
    return !numeric_less(v, scalar_number{0});
  }
  template <std::floating_point V> static bool admits_value(V v) {
    return v >= V{0};
  }
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &e) {
    return Traits::nonnegative(e);
  }
};

struct fact_nonpositive {
  static bool admits(scalar_number const &v) {
    return !numeric_less(scalar_number{0}, v);
  }
  template <std::floating_point V> static bool admits_value(V v) {
    return v <= V{0};
  }
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &e) {
    return Traits::nonpositive(e);
  }
};

struct fact_nonzero {
  static bool admits(scalar_number const &v) { return v != scalar_number{0}; }
  template <std::floating_point V> static bool admits_value(V v) {
    return v != V{0};
  }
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
  template <std::floating_point V> static bool admits_value(V v) {
    return v >= V{-1} && v <= V{1};
  }
  template <typename Traits>
  static bool known(typename Traits::expr_holder_t const &) {
    return false;
  }
};

// Defined at every point: a rewrite that drops the operand needs it. A
// finite number has a value (fact_holds asks admits only of finite numbers).
struct fact_defined {
  static bool admits(scalar_number const &) { return true; }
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

// An inf or NaN number has no fact, so no rule rewrites with it.
template <typename Fact, typename Traits>
bool fact_holds(typename Traits::expr_holder_t const &e) {
  if constexpr (requires(scalar_number const &v) { Fact::admits(v); })
    if (auto const v = Traits::try_numeric(e))
      return is_finite(*v) && Fact::admits(*v);
  return Fact::template known<Traits>(e);
}

// The facts a rule needs of each operand it guards; none for a rewrite that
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
  // The same for an evaluated value, in its own type: it is not rounded.
  template <std::floating_point V>
  static bool admit_value([[maybe_unused]] V v) {
    return (Facts::admits_value(v) && ...);
  }
};

// The operands a rule asks its facts of: one or two, an invalid slot is unused.
template <typename Holder> struct rule_guard {
  std::array<Holder, 2> guarded;
};

// What a rewriting rule found: the guarded operands and the result.
template <typename Holder> struct rule_match : rule_guard<Holder> {
  Holder result;
};

// A rule states its facts as a type and matches on structure alone. match
// gives a rule_match, or a rule_guard when the caller builds the result.
template <typename Rule, typename Traits, typename... Args>
concept fact_guarded_rule = requires(Args const &...args) {
  typename Rule::facts;
  {
    *Rule::match(args...)
  } -> std::convertible_to<rule_guard<typename Traits::expr_holder_t> const &>;
};

template <typename Rule, typename Traits>
bool facts_hold(rule_guard<typename Traits::expr_holder_t> const &g) {
  for (auto const &e : g.guarded)
    if (e.is_valid() && !Rule::facts::template hold<Traits>(e))
      return false;
  return true;
}

// The result of a rule, if it matches and its facts hold.
template <typename Rule, typename Traits, typename... Args>
requires fact_guarded_rule<Rule, Traits, Args...>
std::optional<typename Traits::expr_holder_t> apply_rule(Args const &...args) {
  auto m = Rule::match(args...);
  if (!m || !facts_hold<Rule, Traits>(*m))
    return std::nullopt;
  return std::move(m->result);
}

// False only when the rule matches and a fact is missing: the caller then
// keeps the input.
template <typename Rule, typename Traits, typename... Args>
requires fact_guarded_rule<Rule, Traits, Args...>
bool rule_permits(Args const &...args) {
  auto const m = Rule::match(args...);
  return !m || facts_hold<Rule, Traits>(*m);
}

// A fold to a value that does not depend on an operand drops it, so the
// operand must be defined: 0*log(x) -> 0 has a value where log(x) has none.
template <typename Traits> struct drop_operand_rule {
  using facts = needs<fact_defined>;
  using holder = typename Traits::expr_holder_t;

  static std::optional<rule_guard<holder>> match(holder const &dropped) {
    return rule_guard<holder>{{{dropped}}};
  }
};

// Strict, in every domain: a fold may drop e only if e holds no inf or NaN
// number and is defined everywhere. A power of numbers that stays, such as
// pow(3,100000), is defined to the facts, so both are asked.
template <typename Traits>
bool may_drop_defined(typename Traits::expr_holder_t const &e) {
  return !holds_nonfinite(e) &&
         rule_permits<drop_operand_rule<Traits>, Traits>(e);
}

// By the domain's policy: strict where Traits::drop_needs_defined, else a
// fold keeps only an operand that holds an inf or NaN number.
template <typename Traits>
bool may_drop(typename Traits::expr_holder_t const &e) {
  if constexpr (Traits::drop_needs_defined)
    return may_drop_defined<Traits>(e);
  else
    return !holds_nonfinite(e);
}

// f(g(x)) -> x for a node g of type Inner; Needs makes g(x) defined.
template <typename Traits, typename Inner, typename Needs = needs<>>
struct inverse_pair_rule {
  using facts = Needs;

  using holder = typename Traits::expr_holder_t;

  static std::optional<rule_match<holder>> match(holder const &e) {
    if (!is_same<Inner>(e))
      return std::nullopt;
    auto const &x = e.template get<Inner>().expr();
    return rule_match<holder>{{{{x}}}, x};
  }
};

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_RULE_FACTS_H
