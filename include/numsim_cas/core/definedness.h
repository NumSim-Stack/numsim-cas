#ifndef NUMSIM_CAS_CORE_DEFINEDNESS_H
#define NUMSIM_CAS_CORE_DEFINEDNESS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/holds_nonfinite.h>
#include <numsim_cas/core/simplifier/function_domains.h>
#include <numsim_cas/core/simplifier/rule_facts.h>
#include <numsim_cas/core/simplifier/simplifier_pow.h>
#include <numsim_cas/type_list.h>

#include <type_traits>

// Whether an expression has a value at every point of its symbols, in every
// domain: a fold that drops an operand asks it (fact_defined). The walk reads
// the function table, sums, products and powers, and the nodes a domain lists
// in Traits::defined_nodes. Any other node is not known to be defined, so no
// fold widens a domain on it.

namespace numsim::cas::detail {

// A node without operands that has a value everywhere: a symbol, a constant.
template <typename Node> struct defined_leaf {
  using node = Node;
};

// A node that has a value where its operands have one and hold Facts.
template <typename Node, typename Facts = needs<>> struct defined_where {
  using node = Node;
  using facts = Facts;
};

template <typename Holder>
using holder_traits =
    domain_traits<typename std::remove_cvref_t<Holder>::expr_type>;

// An operand of any domain: defined everywhere, with Facts.
template <typename Facts, typename Holder>
bool operand_defined(Holder const &h) {
  using traits = holder_traits<Holder>;
  return h.is_valid() && Facts::template hold<traits>(h) && traits::defined(h);
}

// The terms and the coefficient of an n-ary node, the condition and both
// branches of a piecewise one, the two operands of a binary one, or the
// operand of a unary one.
template <typename Facts, typename Node> bool operands_defined(Node const &n) {
  auto const coefficient_defined = [](auto const &nary) {
    return !nary.coeff().is_valid() || operand_defined<Facts>(nary.coeff());
  };
  if constexpr (requires { n.symbol_map(); }) {
    for (auto const &kv : n.symbol_map())
      if (!operand_defined<Facts>(kv.second))
        return false;
    return coefficient_defined(n);
  } else if constexpr (requires {
                         n.data().begin();
                         n.coeff();
                       }) {
    for (auto const &term : n.data())
      if (!operand_defined<Facts>(term))
        return false;
    return coefficient_defined(n);
  } else if constexpr (requires {
                         n.expr_cond();
                         n.expr_then();
                         n.expr_else();
                       }) {
    return operand_defined<Facts>(n.expr_cond()) &&
           operand_defined<Facts>(n.expr_then()) &&
           operand_defined<Facts>(n.expr_else());
  } else if constexpr (requires {
                         n.expr_lhs();
                         n.expr_rhs();
                       }) {
    return operand_defined<Facts>(n.expr_lhs()) &&
           operand_defined<Facts>(n.expr_rhs());
  } else {
    static_assert(requires { n.expr(); }, "a defined_where node has operands");
    return operand_defined<Facts>(n.expr());
  }
}

// x^a as evaluated: x > 0; x >= 0 with a >= 0; any x with an integer a >= 0;
// x != 0 with an integer a. A domain without signs (tensors) has only the
// integer cases, with an invertible x for x != 0.
template <typename Traits, typename Pow> bool power_defined(Pow const &p) {
  auto const &x = p.expr_lhs();
  constexpr bool signed_base = requires(
      typename Traits::expr_holder_t const &h) { Traits::positive(h); };
  if constexpr (signed_base)
    if (Traits::positive(x))
      return true;
  auto const a =
      holder_traits<decltype(p.expr_rhs())>::try_numeric(p.expr_rhs());
  if (!a || !is_finite(*a))
    return false;
  bool const nonneg = !numeric_less(*a, scalar_number{0});
  if (is_integer_exponent_number(*a)) {
    if constexpr (signed_base)
      return nonneg || Traits::nonzero(x);
    else
      return nonneg || fact_holds<fact_invertible, Traits>(x);
  }
  if constexpr (signed_base)
    return nonneg && Traits::nonnegative(x);
  else
    return false;
}

template <typename Entry, typename Holder>
bool listed_node_defined(Holder const &e) {
  using node = typename Entry::node;
  if (!is_same<node>(e))
    return false;
  auto const &n = e.template get<node>();
  // An entry may take only some nodes of its type, by their fields.
  if constexpr (requires { Entry::admits(n); })
    if (!Entry::admits(n))
      return false;
  if constexpr (requires { typename Entry::facts; })
    return operands_defined<typename Entry::facts>(n);
  else
    return true;
}

template <typename Traits, typename... Entries>
bool listed_defined(typename Traits::expr_holder_t const &e,
                    type_list<Entries...>) {
  return (listed_node_defined<Entries>(e) || ...);
}

template <typename Traits>
bool walk_defined(typename Traits::expr_holder_t const &e) {
  // A number has a value unless it is inf or NaN.
  if (auto const v = Traits::try_numeric(e))
    return is_finite(*v);
  using add = typename Traits::add_type;
  using mul = typename Traits::mul_type;
  using pow = typename Traits::pow_type;
  if constexpr (!std::is_void_v<add>)
    if (is_same<add>(e))
      return operands_defined<needs<>>(e.template get<add>());
  if constexpr (!std::is_void_v<mul>)
    if (is_same<mul>(e))
      return operands_defined<needs<>>(e.template get<mul>());
  if constexpr (!std::is_void_v<pow>)
    if (is_same<pow>(e)) {
      // a power of numbers alone that does not fold is defined where it is
      // real, also for an exponent that is no number: pow(-2,pow(2,100))
      if (auto const real = numbers_alone_real(e))
        return *real;
      auto const &p = e.template get<pow>();
      return power_defined<Traits>(p) && operands_defined<needs<>>(p);
    }
  if constexpr (requires { typename Traits::function_table; })
    if (Traits::function_table::template defined<Traits>(
            e, [](auto const &x) { return Traits::defined(x); }))
      return true;
  if (listed_defined<Traits>(e, typename Traits::defined_nodes{}))
    return true;
  // a function of numbers alone has a value where the evaluator's table
  // gives one: log(2), tan(3), but not log(-1)
  return numbers_alone_real(e).value_or(false);
}

// Whether e has a value at every point of its symbols. The answer is cached
// on the node: it depends only on the operands, whose facts are frozen.
template <typename Traits>
bool defined_everywhere(typename Traits::expr_holder_t const &e) {
  if (!e.is_valid())
    return false;
  if (auto const cached = e.get().cached_definedness())
    return *cached;
  bool const defined = walk_defined<Traits>(e);
  e.get().cache_definedness(defined);
  return defined;
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_DEFINEDNESS_H
