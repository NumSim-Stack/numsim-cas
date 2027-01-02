#ifndef NUMSIM_TENSCAS_TESTS_SWEEP_RANGE_TABLE_H
#define NUMSIM_TENSCAS_TESTS_SWEEP_RANGE_TABLE_H

#include "expression_recipe.h"
#include "shadow_evaluator.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace numsim::tenscas::sweep {

// The signs a scalar recipe can take where it has a value, as the sweep
// knows them without the library: a set of below 0, 0 and above 0.
class range_table {
public:
  using signs = unsigned;
  static constexpr signs below = 1, zero = 2, above = 4,
                         any = below | zero | above;

  // The numbers are the shadow's values of the leaves that are no symbol
  // of the point; operations must outlive the table.
  range_table(shadow_operations const &operations, sample_point point)
      : m_operations(operations), m_point(std::move(point)) {}

  // The symbols of the pools with a sign: p > 0, n < 0.
  static std::map<std::string, signs> const &signed_symbols() {
    static const std::map<std::string, signs> table{{"p", above}, {"n", below}};
    return table;
  }

  [[nodiscard]] bool admits_zero(expression_recipe const &r) const {
    return (of(r) & zero) != 0;
  }

  // Tensor nodes take any sign; only trace, det and norm read them.
  [[nodiscard]] signs of(expression_recipe const &r) const {
    if (r.is_leaf())
      return of_leaf(r.op);
    if (auto const s = of_constant(r))
      return *s;
    auto const arg = [&](std::size_t i) { return of(r.args[i]); };
    auto const &op = r.op;
    if (op == "neg")
      return negated(arg(0));
    if (op == "add")
      return sum(arg(0), arg(1));
    if (op == "sub")
      return sum(arg(0), negated(arg(1)));
    if (op == "mul")
      return product(arg(0), arg(1));
    if (op == "div")
      return or_any(product(arg(0), arg(1) & ~zero));
    if (op == "pow")
      return power(arg(0), r.args[1]);
    if (op == "exp" || op == "cosh" || op == "hypot1")
      return above;
    // sign keeps the sign; these are odd and increasing.
    if (op == "sign" || op == "sinh" || op == "tanh" || op == "asinh" ||
        op == "atanh")
      return arg(0);
    if (op == "abs")
      return magnitude(arg(0));
    if (op == "sqrt")
      return or_any(arg(0) & (zero | above));
    if (op == "acosh" || op == "norm")
      return zero | above;
    // log, the trigonometric functions and their inverses, trace, det.
    return any;
  }

private:
  [[nodiscard]] signs of_leaf(std::string const &id) const {
    if (auto const v = number_of(id))
      return of_number(*v);
    auto const it = signed_symbols().find(id);
    return it == signed_symbols().end() ? any : it->second;
  }

  [[nodiscard]] bool holds_symbol(expression_recipe const &r) const {
    return r.is_leaf() ? m_point.symbols.contains(r.op)
                       : std::ranges::any_of(r.args, [this](auto const &a) {
                           return holds_symbol(a);
                         });
  }

  // A node of numbers alone has the sign of its value where rounding cannot
  // have set it: exact, or far from 0 against the values it is made of.
  [[nodiscard]] std::optional<signs>
  of_constant(expression_recipe const &r) const {
    if (holds_symbol(r))
      return std::nullopt;
    auto const v = value_of(r);
    if (!v || !std::isfinite(v->value.front()))
      return std::nullopt;
    double const x = v->value.front();
    if (v->exact || (x != 0 && std::abs(x) > 1e-9 * largest_in(r)))
      return of_number(x);
    return std::nullopt;
  }

  // The largest magnitude of the values of the nodes of r.
  [[nodiscard]] double largest_in(expression_recipe const &r) const {
    auto const v = value_of(r);
    double out = v ? std::abs(v->value.front()) : 0.0;
    for (auto const &a : r.args)
      out = std::max(out, largest_in(a));
    return out;
  }

  [[nodiscard]] std::optional<shadow_value>
  value_of(expression_recipe const &r) const {
    auto v = shadow_evaluator{m_operations, m_point}.interpret(r);
    if (!v.usable() || v.singular || v.value.size() != 1)
      return std::nullopt;
    return v;
  }

  static signs of_number(double v) {
    return v < 0 ? below : (v > 0 ? above : (v == 0 ? zero : any));
  }

  // An empty set has no value anywhere; it says nothing.
  static signs or_any(signs s) { return s == 0 ? any : s; }

  static signs negated(signs s) {
    return (s & zero) | (s & below ? above : 0) | (s & above ? below : 0);
  }

  // Over every pair of signs of the operands.
  template <class F> static signs pairwise(signs a, signs b, F const &f) {
    signs out = 0;
    for (signs u : {below, zero, above})
      for (signs v : {below, zero, above})
        if ((a & u) && (b & v))
          out |= f(u, v);
    return out;
  }

  static signs sum(signs a, signs b) {
    return pairwise(a, b, [](signs u, signs v) {
      return u == zero ? v : (v == zero || u == v ? u : any);
    });
  }

  static signs product(signs a, signs b) {
    return pairwise(a, b, [](signs u, signs v) {
      return u == zero || v == zero ? zero : (u == v ? above : below);
    });
  }

  static signs magnitude(signs s) {
    return (s & zero) | (s & (below | above) ? above : 0);
  }

  // A number exponent decides the sign of a negative base and whether a
  // zero base is 0 or a pole; any other is 0 somewhere, giving 1.
  [[nodiscard]] signs power(signs base,
                            expression_recipe const &exponent) const {
    auto const k = exponent.is_leaf() ? number_of(exponent.op) : std::nullopt;
    if (!k || !std::isfinite(*k))
      return (base & above) | (base & below ? below | above : 0) |
             (base & zero ? zero | above : 0);
    if (*k == 0)
      return above;
    bool const integer = *k == std::round(*k);
    bool const even = integer && std::fmod(*k, 2.0) == 0;
    signs out = base & above;
    if ((base & below) && integer)
      out |= even ? above : below;
    if ((base & zero) && *k > 0)
      out |= zero;
    return or_any(out);
  }

  [[nodiscard]] std::optional<double> number_of(std::string const &id) const {
    if (m_point.symbols.contains(id))
      return std::nullopt;
    auto const v = value_of({id, {}});
    return v ? std::optional{v->value.front()} : std::nullopt;
  }

  shadow_operations const &m_operations;
  sample_point m_point;
};

} // namespace numsim::tenscas::sweep

#endif // NUMSIM_TENSCAS_TESTS_SWEEP_RANGE_TABLE_H
