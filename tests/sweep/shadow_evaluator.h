#ifndef SWEEP_SHADOW_EVALUATOR_H
#define SWEEP_SHADOW_EVALUATOR_H

#include "expression_recipe.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace numsim::cas::sweep {

// A number (one component) or a 3x3 matrix (nine, row-major).
using components = std::vector<double>;

// Values of the symbols at one evaluation point.
struct sample_point {
  std::map<std::string, components> symbols;
};

// defined: the recipe has a value here. reliable: plain double arithmetic
// can be trusted for it (no overflow, not next to a domain boundary).
// exact: the value is what the recipe means, not a rounding of it, so landing
// on a boundary is no accident. singular: an operand was inverted at a
// singular matrix, where the library's evaluator may not be called.
struct shadow_value {
  components value;
  bool defined = true;
  bool reliable = true;
  bool exact = false;
  bool singular = false;
  // Unreliable only by its magnitude, and finite: a zero still absorbs it.
  bool large = false;

  static shadow_value undefined() { return {{}, false, true, false, false}; }
  static shadow_value unreliable() { return {{}, true, false, false, false}; }
  static shadow_value too_large() {
    return {{}, true, false, false, false, true};
  }
  static shadow_value at_singular_matrix() {
    return {{}, true, false, false, true};
  }
  static shadow_value of(components value) {
    return {std::move(value), true, true, false, false};
  }
  [[nodiscard]] bool usable() const { return defined && reliable; }
};

// Whether two recipes are the same up to the operand order of the nodes
// that swappable accepts.
using swappable_node = std::function<bool(expression_recipe const &)>;

inline bool same_up_to_order(expression_recipe const &a,
                             expression_recipe const &b,
                             swappable_node const &swappable) {
  if (a.op != b.op || a.args.size() != b.args.size())
    return false;
  auto const same = [&](std::size_t i, std::size_t j) {
    return same_up_to_order(a.args[i], b.args[j], swappable);
  };
  bool straight = true;
  for (std::size_t i = 0; i < a.args.size(); ++i)
    straight = straight && same(i, i);
  return straight || (a.args.size() == 2 && swappable(a) && swappable(b) &&
                      same(0, 1) && same(1, 0));
}

// Plain double arithmetic per operation, keyed by tag and operand sizes.
class shadow_operations {
public:
  using function = std::function<shadow_value(std::span<const shadow_value>)>;

  void define(std::string const &op, std::vector<std::size_t> const &sizes,
              function f) {
    m_functions[key(op, sizes)] = std::move(f);
  }

  // An operation whose result is exact when its operands are.
  void keeps_exact(std::string const &op) { m_exact.push_back(op); }
  // An operation that gives an exact zero for two equal operands.
  void cancels(std::string const &op) { m_cancelling.push_back(op); }
  // An operation that gives an exact zero for an operand and its negation.
  void cancels_negated(std::string const &op, std::string const &negation) {
    m_negations[op] = negation;
  }
  // An operation that gives an exact zero when applied to the result of
  // inner: the volumetric part of a deviator.
  void annihilates(std::string const &op, std::string const &inner) {
    m_annihilating.emplace_back(op, inner);
  }
  // An operation that gives an exact zero when one operand is one.
  void absorbs_zero(std::string const &op) { m_absorbing.push_back(op); }
  // An operation whose two operands may be swapped; only used to see that
  // two recipes are equal.
  void commutes(std::string const &op) { m_commutative.push_back(op); }
  // The same, but only between scalar operands: a matrix product does not.
  void commutes_for_scalars(std::string const &op) {
    m_scalar_commutative.push_back(op);
  }

  [[nodiscard]] bool is_exact(std::string const &op) const {
    return has(m_exact, op);
  }
  [[nodiscard]] bool is_cancelling(std::string const &op) const {
    return has(m_cancelling, op);
  }
  [[nodiscard]] bool is_absorbing(std::string const &op) const {
    return has(m_absorbing, op);
  }
  [[nodiscard]] bool is_annihilating(std::string const &op,
                                     std::string const &inner) const {
    return std::ranges::find(m_annihilating, std::pair{op, inner}) !=
           m_annihilating.end();
  }
  [[nodiscard]] bool commutes_always(std::string const &op) const {
    return has(m_commutative, op);
  }
  [[nodiscard]] bool commutes_between_scalars(std::string const &op) const {
    return has(m_scalar_commutative, op);
  }
  // The negation that op cancels against, if it has one.
  [[nodiscard]] std::string const *negation_for(std::string const &op) const {
    auto const it = m_negations.find(op);
    return it == m_negations.end() ? nullptr : &it->second;
  }

  void constant(std::string const &id, double value) {
    m_constants[id] = {value};
  }

  [[nodiscard]] function const *
  find(std::string const &op, std::vector<std::size_t> const &sizes) const {
    auto const it = m_functions.find(key(op, sizes));
    return it == m_functions.end() ? nullptr : &it->second;
  }

  [[nodiscard]] components const *find_constant(std::string const &id) const {
    auto const it = m_constants.find(id);
    return it == m_constants.end() ? nullptr : &it->second;
  }

private:
  static bool has(std::vector<std::string> const &names,
                  std::string const &op) {
    return std::ranges::find(names, op) != names.end();
  }

  static std::string key(std::string const &op,
                         std::vector<std::size_t> const &sizes) {
    std::string k = op;
    for (auto s : sizes)
      k += "/" + std::to_string(s);
    return k;
  }

  std::map<std::string, function> m_functions;
  std::map<std::string, components> m_constants;
  std::map<std::string, std::string> m_negations;
  std::vector<std::pair<std::string, std::string>> m_annihilating;
  std::vector<std::string> m_exact, m_cancelling, m_absorbing, m_commutative,
      m_scalar_commutative;
};

// Evaluates a recipe at one point; an undefined, unreliable or singular
// operand makes the result so.
class shadow_evaluator final : public recipe_interpreter<shadow_value> {
public:
  // Larger intermediate values are not compared: their rounding error is.
  static constexpr double magnitude_limit = 1e6;

  shadow_evaluator(shadow_operations const &operations,
                   sample_point const &point)
      : m_operations(operations), m_point(point) {}

  [[nodiscard]] shadow_value
  interpret(expression_recipe const &recipe) const override {
    if (recipe.is_leaf())
      return leaf(recipe.op);
    std::vector<shadow_value> args;
    std::vector<std::size_t> sizes;
    shadow_value out;
    bool all_exact = true, exact_zero = false, finite = true;
    for (auto const &a : recipe.args) {
      args.push_back(interpret(a));
      auto const &v = args.back();
      out.defined = out.defined && v.defined;
      out.reliable = out.reliable && v.reliable;
      out.singular = out.singular || v.singular;
      all_exact = all_exact && v.exact;
      finite = finite && (v.usable() || v.large);
      exact_zero = exact_zero || (v.exact && is_zero(v.value));
      sizes.push_back(v.value.size());
    }
    if (!out.usable()) {
      // A zero matrix times a finite number too large to compare.
      if (finite && !out.singular && m_operations.is_absorbing(recipe.op))
        for (auto const &v : args)
          if (v.exact && v.value.size() == 9 && is_zero(v.value))
            return v;
      return out;
    }
    auto const *f = m_operations.find(recipe.op, sizes);
    if (!f)
      throw std::invalid_argument("shadow: no operation for " +
                                  recipe.to_string());
    out = (*f)(args);
    if (recipe.args.size() == 1 &&
        m_operations.is_annihilating(recipe.op, recipe.args[0].op)) {
      std::ranges::fill(out.value, 0.0);
      out.exact = true;
      return out;
    }
    out.exact = (m_operations.is_exact(recipe.op) && all_exact) ||
                (m_operations.is_absorbing(recipe.op) && exact_zero) ||
                cancels(recipe);
    for (double c : out.value)
      if (!(std::abs(c) <= magnitude_limit))
        return std::isfinite(c) ? shadow_value::too_large()
                                : shadow_value::unreliable();
    return out;
  }

private:
  // Whether the operands of a usable node cancel to an exact zero: equal
  // ones under a cancelling operation, or one and its negation.
  [[nodiscard]] bool cancels(expression_recipe const &recipe) const {
    if (recipe.args.size() != 2)
      return false;
    swappable_node const swappable = [this](expression_recipe const &r) {
      return m_operations.commutes_always(r.op) ||
             (m_operations.commutes_between_scalars(r.op) &&
              std::ranges::all_of(r.args, [this](auto const &a) {
                return interpret(a).value.size() == 1;
              }));
    };
    auto const &a = recipe.args[0];
    auto const &b = recipe.args[1];
    if (m_operations.is_cancelling(recipe.op))
      return same_up_to_order(a, b, swappable);
    auto const *negation = m_operations.negation_for(recipe.op);
    auto const negates = [&](expression_recipe const &n,
                             expression_recipe const &of) {
      return negation && n.op == *negation && n.args.size() == 1 &&
             same_up_to_order(n.args[0], of, swappable);
    };
    return negates(a, b) || negates(b, a);
  }

  static bool is_zero(components const &c) {
    return !c.empty() &&
           std::ranges::all_of(c, [](double v) { return v == 0; });
  }

  [[nodiscard]] shadow_value leaf(std::string const &id) const {
    if (auto const it = m_point.symbols.find(id); it != m_point.symbols.end())
      return shadow_value::of(it->second);
    if (auto const *c = m_operations.find_constant(id))
      return {*c, true, true, true, false};
    throw std::invalid_argument("shadow: unknown leaf " + id);
  }

  shadow_operations const &m_operations;
  sample_point const &m_point;
};

} // namespace numsim::cas::sweep

#endif // SWEEP_SHADOW_EVALUATOR_H
