#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_FUNCTION_DOMAINS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_FUNCTION_DOMAINS_H

#include <numsim_cas/core/simplifier/rule_facts.h>

// Where the unary functions of a domain are defined, stated once: the rules
// and the definedness walk both read it from here.

namespace numsim::cas::detail {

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
