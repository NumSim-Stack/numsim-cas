#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/visitor_base.h>

#include <cmath>
#include <complex>
#include <concepts>
#include <functional>
#include <optional>
#include <ranges>
#include <type_traits>
#include <variant>

namespace numsim::cas::detail {

// The node of type Node that e is, or null.
template <typename Node, typename Holder> Node const *as(Holder const &e) {
  return is_same<Node>(e) ? &e.template get<Node>() : nullptr;
}

// Numbers fold as reals: an inf or NaN constant is kept as built, and a fold
// to inf, NaN, or a double 0 from a non-zero exact value is not done; the
// operation stays as written, as 1/0 does (docs/definedness.md).
[[nodiscard]] inline bool is_finite(scalar_number const &v) {
  return std::visit(
      [](auto const &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, double>)
          return std::isfinite(x);
        else if constexpr (std::is_same_v<T, std::complex<double>>)
          return std::isfinite(x.real()) && std::isfinite(x.imag());
        else
          return true;
      },
      v.raw());
}

// The result of a fold of numbers, or nothing when the fold is not done.
template <typename... Operands>
[[nodiscard]] std::optional<scalar_number> folded(scalar_number const &result,
                                                  Operands const &...operands) {
  if (!is_finite(result) || !(is_finite(operands) && ...))
    return std::nullopt;
  if ((is_exact(operands) && ...) && !is_exact(result) &&
      result == scalar_number{0})
    return std::nullopt;
  return result;
}

// a op b kept as written: the n-ary node of op with the number a and the
// term b.
template <typename Nary, typename Holder>
[[nodiscard]] Holder kept_operation(Holder const &a, Holder const &b) {
  auto e = make_expression<Nary>();
  auto &n = e.template get<Nary>();
  n.set_coeff(a);
  n.push_back(b);
  return e;
}

namespace nonfinite {
inline double as_double(scalar_number const &v) {
  return std::visit(
      [](auto const &x) -> double {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, rational_t>)
          return static_cast<double>(x.num) / static_cast<double>(x.den);
        else if constexpr (std::is_same_v<T, std::complex<double>>)
          return x.real();
        else
          return static_cast<double>(x);
      },
      v.raw());
}

// Calls f on the operands of e that are of e's own domain, if e is one of
// Nodes with one or two operands; the node types come from the visitor.
template <typename Visitor> struct same_domain_operands;
template <typename R, typename... Nodes>
struct same_domain_operands<visitor_return<R, Nodes...>> {
  template <typename Holder, typename F>
  static void of(Holder const &e, F const &f) {
    [[maybe_unused]] bool const matched = (visit<Nodes>(e, f) || ...);
  }

private:
  template <typename Node, typename Holder, typename F>
  static bool visit(Holder const &e, F const &f) {
    static_assert(sizeof(Node) > 0, "every node type must be complete here");
    if (!is_same<Node>(e))
      return false;
    auto const &n = e.template get<Node>();
    if constexpr (requires {
                    { n.expr() } -> std::same_as<Holder const &>;
                  })
      f(n.expr());
    if constexpr (requires {
                    { n.expr_lhs() } -> std::same_as<Holder const &>;
                    { n.expr_rhs() } -> std::same_as<Holder const &>;
                  }) {
      f(n.expr_lhs());
      f(n.expr_rhs());
    }
    return true;
  }
};

// The double value of e if it is built of numbers alone; sets found when e,
// or a part of it, is a number or a kept fold that is not finite. A power
// of 0 is a pole, not a kept fold.
template <typename Traits>
std::optional<double> walk(typename Traits::expr_holder_t const &e,
                           bool &found) {
  using holder = typename Traits::expr_holder_t;
  auto const flag = [&](std::optional<double> v) {
    if (v && !std::isfinite(*v))
      found = true;
    return v;
  };
  if (auto const v = Traits::try_numeric(e))
    return flag(as_double(*v));
  if (auto const *n = as<typename Traits::negative_type>(e)) {
    auto const v = walk<Traits>(n->expr(), found);
    return v ? std::optional{-*v} : std::nullopt;
  }
  // The parts built of numbers alone combine as the kept fold of the node.
  auto const nary = [&]<typename Nary>(Nary const &n, double unit, auto op) {
    double part{unit};
    bool numbers_only = true;
    auto const take = [&](holder const &t) {
      if (auto const w = walk<Traits>(t, found))
        part = op(part, *w);
      else
        numbers_only = false;
    };
    if (n.coeff().is_valid())
      take(n.coeff());
    for (auto const &t : n.symbol_map() | std::views::values)
      take(t);
    flag(part);
    return numbers_only ? std::optional{part} : std::nullopt;
  };
  if constexpr (!std::is_void_v<typename Traits::mul_type>) {
    using wrapper = typename Traits::constant_type;
    if constexpr (requires(wrapper const &w) { w.expr(); }) {
      if (auto const *w = as<wrapper>(e)) {
        using inner = std::remove_cvref_t<decltype(w->expr())>;
        return walk<domain_traits<typename inner::expr_type>>(w->expr(), found);
      }
    }
    if (auto const *p = as<typename Traits::pow_type>(e)) {
      auto const b = walk<Traits>(p->expr_lhs(), found);
      auto const x = walk<Traits>(p->expr_rhs(), found);
      if (!b || !x || *b == 0.0)
        return std::nullopt;
      return flag(std::pow(*b, *x));
    }
    if (auto const *m = as<typename Traits::mul_type>(e))
      return nary(*m, 1.0, std::multiplies<>{});
    if (auto const *a = as<typename Traits::add_type>(e))
      return nary(*a, 0.0, std::plus<>{});
  }
  // A function of a value that is not finite holds one too.
  same_domain_operands<typename Traits::visitor_return_expr_t>::of(
      e, [&](holder const &x) { walk<Traits>(x, found); });
  return std::nullopt;
}
} // namespace nonfinite

// Whether e holds an inf or NaN number, or a kept fold of numbers whose value
// is not finite, also in a function argument: a rewrite that drops or cancels
// e then does not fire.
template <typename Traits>
[[nodiscard]] bool holds_nonfinite(typename Traits::expr_holder_t const &e) {
  bool found = false;
  nonfinite::walk<Traits>(e, found);
  return found;
}

// Zero by value, of any kind: a cancelled coefficient or term is dropped.
template <typename Traits>
bool is_zero_number(typename Traits::expr_holder_t const &e) {
  auto const v = Traits::try_numeric(e);
  return is_same<typename Traits::zero_type>(e) ||
         (v && *v == scalar_number{0});
}

// The value v of a function whose argument is a zero of any kind, as a number
// of the argument's kind (an exact 0 gives an exact v, a double 0 a double).
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_function_at_zero(typename Traits::expr_holder_t const &e, int v) {
  auto const a = Traits::try_numeric(e);
  if (!a || *a != scalar_number{0})
    return std::nullopt;
  return Traits::make_constant(is_exact(*a) ? scalar_number{v}
                                            : scalar_number{double(v)});
}

// Whether a number acts as the identity or annihilator n at the merge step:
// next to a non-number a 0 or 1 of any kind does; next to a number it can fold
// into only an exact one does, so numbers keep their kind (a double stays a
// double).
inline bool acts_as(std::optional<scalar_number> const &v, int n,
                    bool next_to_number) {
  return v && *v == scalar_number{n} && (is_exact(*v) || !next_to_number);
}

// A number, or a sum or product (Nary) holding a number that one folds into.
template <typename Traits, typename Nary>
bool holds_number(std::optional<scalar_number> const &v,
                  typename Traits::expr_holder_t const &e) {
  if (v || !is_same<Nary>(e))
    return v.has_value();
  auto const &coeff = e.template get<Nary>().coeff();
  return coeff.is_valid() && Traits::try_numeric(coeff).has_value();
}

// The number layer of +, - and *, shared by the domains.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_add(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(a, 0, holds_number<Traits, add_type>(b, rhs)))
    return rhs;
  if (acts_as(b, 0, holds_number<Traits, add_type>(a, lhs)))
    return lhs;
  if (a && b) {
    if (auto const v = folded(*a + *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<add_type>(lhs, rhs);
  }
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_sub(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(b, 0, holds_number<Traits, add_type>(a, lhs)))
    return lhs;
  if (acts_as(a, 0, holds_number<Traits, add_type>(b, rhs)))
    return -rhs;
  if (a && b) {
    if (auto const v = folded(*a - *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<add_type>(lhs, Traits::make_constant(-*b));
  }
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_mul(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using mul_type = typename Traits::mul_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(a, 0, b.has_value()))
    return holds_nonfinite<Traits>(rhs) ? kept_operation<mul_type>(lhs, rhs)
                                        : Traits::zero();
  if (acts_as(b, 0, a.has_value()))
    return holds_nonfinite<Traits>(lhs) ? kept_operation<mul_type>(rhs, lhs)
                                        : Traits::zero();
  if (acts_as(a, 1, holds_number<Traits, mul_type>(b, rhs)))
    return rhs;
  if (acts_as(b, 1, holds_number<Traits, mul_type>(a, lhs)))
    return lhs;
  if (a && b) {
    if (auto const v = folded(*a * *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<mul_type>(lhs, rhs);
  }
  return std::nullopt;
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
