#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_FUNCTION_DOMAINS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_FUNCTION_DOMAINS_H

#include <numsim_cas/core/assumptions.h>
#include <numsim_cas/core/simplifier/rule_facts.h>

#include <cmath>
#include <initializer_list>
#include <string_view>
#include <type_traits>

// What each unary function is, stated once for every domain: where it has a
// value, where it has a pole, what its value is known to be, and its parity.
// The rules, the definedness walk and the fact inference read it from here.

namespace numsim::cas::detail {

// The functions, each naming its node type in a domain and building it.
#define NUMSIM_CAS_FUNCTION_TAG(fn)                                            \
  struct fn_##fn {                                                             \
    static constexpr std::string_view name = #fn;                              \
    template <typename Traits> using node = typename Traits::fn##_type;        \
    static auto call(auto const &x) { return fn(x); }                          \
  };
NUMSIM_CAS_FUNCTION_TAG(exp)
NUMSIM_CAS_FUNCTION_TAG(log)
NUMSIM_CAS_FUNCTION_TAG(sqrt)
NUMSIM_CAS_FUNCTION_TAG(sin)
NUMSIM_CAS_FUNCTION_TAG(cos)
NUMSIM_CAS_FUNCTION_TAG(tan)
NUMSIM_CAS_FUNCTION_TAG(asin)
NUMSIM_CAS_FUNCTION_TAG(acos)
NUMSIM_CAS_FUNCTION_TAG(atan)
NUMSIM_CAS_FUNCTION_TAG(sinh)
NUMSIM_CAS_FUNCTION_TAG(cosh)
NUMSIM_CAS_FUNCTION_TAG(tanh)
NUMSIM_CAS_FUNCTION_TAG(asinh)
NUMSIM_CAS_FUNCTION_TAG(acosh)
NUMSIM_CAS_FUNCTION_TAG(atanh)
NUMSIM_CAS_FUNCTION_TAG(hypot1)
NUMSIM_CAS_FUNCTION_TAG(abs)
NUMSIM_CAS_FUNCTION_TAG(sign)
#undef NUMSIM_CAS_FUNCTION_TAG

// -x, a node of every domain.
struct fn_negative {
  static constexpr std::string_view name = "negative";
  template <typename Traits> using node = typename Traits::negative_type;
  static auto call(auto const &x) { return -x; }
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

template <typename Domain, typename Poles, typename Range, typename Parity>
struct function_properties_of {
  using domain = Domain;
  using poles = Poles;
  using range = Range;
  using parity = Parity;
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
                             odd_function> {};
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
                             range_nonnegative_unless_nonpositive, no_parity> {
};
template <>
struct function_properties<fn_atanh>
    : function_properties_of<domain_unstated, poles_at_unit,
                             range_odd_increasing, odd_function> {};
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

// ── The old lists, until their readers move to the table. ───────────────

// Node(x) has a value where x has one and has the facts.
template <typename Node, typename... Facts> struct argument_domain {
  using facts = needs<Facts...>;

  template <typename Traits, typename Defined>
  static bool defined(typename Traits::expr_holder_t const &e,
                      Defined const &argument_defined) {
    if (!is_same<Node>(e))
      return false;
    auto const &x = e.template get<Node>().expr();
    return facts::template hold<Traits>(x) && argument_defined(x);
  }
};

// The entries of a domain. A node without an entry is not known to be defined.
template <typename... Entries> struct domain_table : Entries... {
  // Whether e is a node of the table that has a value at every point.
  template <typename Traits, typename Defined>
  static bool defined(typename Traits::expr_holder_t const &e,
                      Defined const &argument_defined) {
    return (Entries::template defined<Traits>(e, argument_defined) || ...);
  }
};

template <typename Node> struct argument_lookup {
  template <typename... Facts>
  static argument_domain<Node, Facts...>
  entry(argument_domain<Node, Facts...> const *);
};

// The facts the table states for the argument of Node.
template <typename Table, typename Node>
using argument_facts = typename decltype(argument_lookup<Node>::entry(
    static_cast<Table const *>(nullptr)))::facts;

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_FUNCTION_DOMAINS_H
