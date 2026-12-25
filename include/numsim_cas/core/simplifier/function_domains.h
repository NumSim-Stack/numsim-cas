#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_FUNCTION_DOMAINS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_FUNCTION_DOMAINS_H

#include <numsim_cas/core/assumptions.h>
#include <numsim_cas/core/simplifier/rule_facts.h>

#include <cmath>
#include <concepts>
#include <initializer_list>
#include <string_view>
#include <type_traits>

// What each unary function is, stated once for every domain: where it has a
// value, where it has a pole, what its value is known to be, and its parity.
// The rules, the definedness walk and the fact inference read it from here.

namespace numsim::cas::detail {

// The functions, each naming its node type in a domain and building it. A
// numeric function also gives its IEEE value at a number; abs and sign are
// piecewise and are evaluated by the comparisons of the evaluator instead.
#define NUMSIM_CAS_FUNCTION_TAG_BODY(fn)                                       \
  static constexpr std::string_view name = #fn;                                \
  template <typename Traits> using node = typename Traits::fn##_type;          \
  static auto call(auto const &x) { return fn(x); }
#define NUMSIM_CAS_FUNCTION_TAG(fn)                                            \
  struct fn_##fn {                                                             \
    NUMSIM_CAS_FUNCTION_TAG_BODY(fn)                                           \
  };
#define NUMSIM_CAS_NUMERIC_FUNCTION_TAG(fn, number)                            \
  struct fn_##fn {                                                             \
    NUMSIM_CAS_FUNCTION_TAG_BODY(fn)                                           \
    template <std::floating_point V> static V value(V u) { return number; }    \
  };
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(exp, std::exp(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(log, std::log(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(sqrt, std::sqrt(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(sin, std::sin(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(cos, std::cos(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(tan, std::tan(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(asin, std::asin(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(acos, std::acos(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(atan, std::atan(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(sinh, std::sinh(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(cosh, std::cosh(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(tanh, std::tanh(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(asinh, std::asinh(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(acosh, std::acosh(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(atanh, std::atanh(u))
NUMSIM_CAS_NUMERIC_FUNCTION_TAG(hypot1, std::hypot(u, V{1}))
NUMSIM_CAS_FUNCTION_TAG(abs)
NUMSIM_CAS_FUNCTION_TAG(sign)
#undef NUMSIM_CAS_NUMERIC_FUNCTION_TAG
#undef NUMSIM_CAS_FUNCTION_TAG
#undef NUMSIM_CAS_FUNCTION_TAG_BODY

// -x, a node of every domain.
struct fn_negative {
  static constexpr std::string_view name = "negative";
  template <typename Traits> using node = typename Traits::negative_type;
  static auto call(auto const &x) { return -x; }
};

// a^b, a binary node: no domain table holds it. The rules of pow(f, n) and
// the evaluator read it.
struct fn_pow {
  static constexpr std::string_view name = "pow";
  template <typename Traits> using node = typename Traits::pow_type;
  template <std::floating_point V> static V value(V a, V b) {
    return std::pow(a, b);
  }
};

// ── Domain: needs<Facts...>, f(u) has a value where u has the facts. ──────

// A domain no fact can state: f(u) is not known to be defined anywhere.
struct domain_unstated {};

// ── Poles: the numbers u where f(u) is ±inf. ─────────────────────────────

struct no_poles {
  static bool at(double) { return false; }
};
struct pole_at_zero {
  static bool at(double u) { return u == 0.0; }
};
struct poles_at_unit {
  static bool at(double u) { return std::abs(u) == 1.0; }
};
// ±0 to a negative power.
struct poles_of_power {
  static bool at(double a, double b) { return a == 0.0 && b < 0.0; }
};

// ── Values: the numbers at which the evaluator takes the IEEE value of f. ─
// Elsewhere, apart from poles and NaN operands, the undefined_policy decides.
// A stated domain gives them (needs<>::admit_value); a function without one
// states them here. ±inf is a number to them: sin(inf) is IEEE NaN, not a
// domain error.

// u >= 1: acosh.
struct values_from_one {
  static bool admit_value(double u) { return u >= 1.0; }
};

// Every base and exponent, except a negative base with a finite non-integer
// exponent, where IEEE gives NaN or, for a base of -inf, a value although
// there is none.
struct values_of_power {
  static bool admit_value(double a, double b) {
    return !(a < 0.0 && std::isfinite(b) && b != std::trunc(b));
  }
};

// ── Range: the facts of f(u) from the facts of u, where f(u) is defined. ──
// A range that does not read the facts of u says so, and the lazy inference
// then leaves u alone.

inline numeric_assumption_manager
facts_of(std::initializer_list<numeric_assumption> facts) {
  numeric_assumption_manager r;
  for (auto const &f : facts)
    r.insert(f);
  return r;
}

// The facts in `wanted` that u has.
inline numeric_assumption_manager
kept_facts(numeric_assumption_manager const &u,
           std::initializer_list<numeric_assumption> wanted) {
  numeric_assumption_manager r;
  for (auto const &f : wanted)
    if (u.contains(f))
      r.insert(f);
  return r;
}

inline bool provably_negative(numeric_assumption_manager const &a) {
  return a.contains(negative{}) ||
         (a.contains(nonpositive{}) && a.contains(nonzero{}));
}

// Positive for every u: exp, cosh, hypot1.
struct range_positive {
  static constexpr bool reads_argument = false;
  static numeric_assumption_manager of(numeric_assumption_manager const &) {
    return facts_of({positive{}, nonnegative{}, nonzero{}, real_tag{}});
  }
};

// -1, 0 or 1: sign.
struct range_integer {
  static constexpr bool reads_argument = false;
  static numeric_assumption_manager of(numeric_assumption_manager const &) {
    return facts_of({integer{}, real_tag{}});
  }
};

// Real for a real u: the trigonometric functions and their inverses.
struct range_real_of_real {
  static constexpr bool reads_argument = true;
  static numeric_assumption_manager of(numeric_assumption_manager const &u) {
    return kept_facts(u, {real_tag{}});
  }
};

// Real for a positive u: log.
struct range_real_of_positive {
  static constexpr bool reads_argument = true;
  static numeric_assumption_manager of(numeric_assumption_manager const &u) {
    return u.contains(positive{}) ? facts_of({real_tag{}})
                                  : numeric_assumption_manager{};
  }
};

// |u|: nonnegative, and positive for a nonzero u.
struct range_magnitude {
  static constexpr bool reads_argument = true;
  static numeric_assumption_manager of(numeric_assumption_manager const &u) {
    auto r = facts_of({nonnegative{}, real_tag{}});
    if (u.contains(nonzero{}))
      r.insert(positive{});
    return r;
  }
};

// Nonnegative, unless u is negative and f(u) has no value: sqrt. An unknown
// sign keeps the facts: unassumed symbols are real by default here.
struct range_nonnegative_unless_negative {
  static constexpr bool reads_argument = true;
  static numeric_assumption_manager of(numeric_assumption_manager const &u) {
    if (provably_negative(u))
      return {};
    return facts_of({nonnegative{}, real_tag{}});
  }
};

// Nonnegative, unless u is nonpositive and f(u) has no value: acosh.
struct range_nonnegative_unless_nonpositive {
  static constexpr bool reads_argument = true;
  static numeric_assumption_manager of(numeric_assumption_manager const &u) {
    if (u.contains(nonpositive{}) || provably_negative(u))
      return {};
    return facts_of({nonnegative{}, real_tag{}});
  }
};

// The sign facts of a real u: sinh, tanh, asinh and atanh are odd and
// increasing.
struct range_odd_increasing {
  static constexpr bool reads_argument = true;
  static numeric_assumption_manager of(numeric_assumption_manager const &u) {
    if (!u.contains(real_tag{}))
      return {};
    return kept_facts(u, {real_tag{}, positive{}, negative{}, nonnegative{},
                          nonpositive{}, nonzero{}});
  }
};

// The sign facts of u flipped: -u.
struct range_negated {
  static constexpr bool reads_argument = true;
  static numeric_assumption_manager of(numeric_assumption_manager const &u) {
    auto r = kept_facts(u, {nonzero{}, real_tag{}, integer{}});
    if (u.contains(positive{}))
      r.insert(negative{});
    if (u.contains(negative{}))
      r.insert(positive{});
    if (u.contains(nonnegative{}))
      r.insert(nonpositive{});
    if (u.contains(nonpositive{}))
      r.insert(nonnegative{});
    return r;
  }
};

// No facts of f(u): pow, whose facts depend on both operands.
struct range_unstated {
  static constexpr bool reads_argument = false;
  static numeric_assumption_manager of(numeric_assumption_manager const &) {
    return {};
  }
};

// ── Parity: f(-u) = sign·f(u). ────────────────────────────────────────────

template <int Sign> struct parity_sign {
  static constexpr int sign = Sign;
};
using odd_function = parity_sign<-1>;
using even_function = parity_sign<1>;
struct no_parity {};

template <typename Parity>
concept has_parity = requires { Parity::sign; };

// ── The properties of each function. ────────────────────────────────────

template <typename Domain, typename Poles, typename Range, typename Parity,
          typename Values = Domain>
struct function_properties_of {
  using domain = Domain;
  using poles = Poles;
  using range = Range;
  using parity = Parity;
  using values = Values;
};

template <typename Fn> struct function_properties;

template <>
struct function_properties<fn_negative>
    : function_properties_of<needs<>, no_poles, range_negated, odd_function> {};
template <>
struct function_properties<fn_exp>
    : function_properties_of<needs<>, no_poles, range_positive, no_parity> {};
template <>
struct function_properties<fn_log>
    : function_properties_of<needs<fact_positive>, pole_at_zero,
                             range_real_of_positive, no_parity> {};
template <>
struct function_properties<fn_sqrt>
    : function_properties_of<needs<fact_nonnegative>, no_poles,
                             range_nonnegative_unless_negative, no_parity> {};
template <>
struct function_properties<fn_sin>
    : function_properties_of<needs<>, no_poles, range_real_of_real,
                             odd_function> {};
template <>
struct function_properties<fn_cos>
    : function_properties_of<needs<>, no_poles, range_real_of_real,
                             even_function> {};
// tan has poles at the odd multiples of pi/2, which no double hits, and no
// fact excludes them.
template <>
struct function_properties<fn_tan>
    : function_properties_of<domain_unstated, no_poles, range_real_of_real,
                             odd_function, needs<>> {};
template <>
struct function_properties<fn_asin>
    : function_properties_of<needs<fact_unit_interval>, no_poles,
                             range_real_of_real, odd_function> {};
template <>
struct function_properties<fn_acos>
    : function_properties_of<needs<fact_unit_interval>, no_poles,
                             range_real_of_real, no_parity> {};
template <>
struct function_properties<fn_atan>
    : function_properties_of<needs<>, no_poles, range_real_of_real,
                             odd_function> {};
template <>
struct function_properties<fn_sinh>
    : function_properties_of<needs<>, no_poles, range_odd_increasing,
                             odd_function> {};
template <>
struct function_properties<fn_cosh>
    : function_properties_of<needs<>, no_poles, range_positive, even_function> {
};
template <>
struct function_properties<fn_tanh>
    : function_properties_of<needs<>, no_poles, range_odd_increasing,
                             odd_function> {};
template <>
struct function_properties<fn_asinh>
    : function_properties_of<needs<>, no_poles, range_odd_increasing,
                             odd_function> {};
// acosh needs u >= 1 and atanh |u| < 1: no fact states either.
template <>
struct function_properties<fn_acosh>
    : function_properties_of<domain_unstated, no_poles,
                             range_nonnegative_unless_nonpositive, no_parity,
                             values_from_one> {};
template <>
struct function_properties<fn_atanh>
    : function_properties_of<domain_unstated, poles_at_unit,
                             range_odd_increasing, odd_function,
                             needs<fact_unit_interval>> {};
template <>
struct function_properties<fn_hypot1>
    : function_properties_of<needs<>, no_poles, range_positive, even_function> {
};
template <>
struct function_properties<fn_abs>
    : function_properties_of<needs<>, no_poles, range_magnitude,
                             even_function> {};
template <>
struct function_properties<fn_sign>
    : function_properties_of<needs<>, no_poles, range_integer, odd_function> {};
template <>
struct function_properties<fn_pow>
    : function_properties_of<domain_unstated, poles_of_power, range_unstated,
                             no_parity, values_of_power> {};

// ── The table of a domain: one entry per function node. ─────────────────

// Node is the node of the function Fn in a domain.
template <typename Node, typename Fn>
struct function_entry : function_properties<Fn> {
  using node = Node;
  using function = Fn;
  using domain = typename function_properties<Fn>::domain;

  static constexpr bool domain_stated =
      !std::is_same_v<domain, domain_unstated>;

  // Whether e is this node and has a value where its argument has one.
  template <typename Traits, typename Defined>
  static bool defined(typename Traits::expr_holder_t const &e,
                      Defined const &argument_defined) {
    if constexpr (!domain_stated) {
      return false;
    } else {
      if (!is_same<Node>(e))
        return false;
      auto const &x = e.template get<Node>().expr();
      return domain::template hold<Traits>(x) && argument_defined(x);
    }
  }
};

template <typename... Entries> struct function_table {
  // Whether e is a node of the table that has a value at every point.
  template <typename Traits, typename Defined>
  static bool defined(typename Traits::expr_holder_t const &e,
                      Defined const &argument_defined) {
    return (Entries::template defined<Traits>(e, argument_defined) || ...);
  }
};

template <typename Node, typename... Entries> struct find_entry {};
template <typename Node, typename Entry, typename... Rest>
struct find_entry<Node, Entry, Rest...>
    : std::conditional_t<std::is_same_v<typename Entry::node, Node>,
                         std::type_identity<Entry>, find_entry<Node, Rest...>> {
};

template <typename Table, typename Node> struct entry_lookup {};
template <typename Node, typename... Entries>
struct entry_lookup<function_table<Entries...>, Node>
    : find_entry<Node, Entries...> {};

// The entry of Node in Table; none for a node that is not a function.
template <typename Table, typename Node>
using function_entry_of = typename entry_lookup<Table, Node>::type;

// The facts the table states for the argument of Node.
template <typename Table, typename Node>
using argument_facts = typename function_entry_of<Table, Node>::domain;

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_FUNCTION_DOMAINS_H
