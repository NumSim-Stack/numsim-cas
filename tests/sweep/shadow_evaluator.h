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
// exact: the value comes from constants through operations that keep small
// rationals exact, so landing on a boundary is not a rounding accident.
struct shadow_value {
  components value;
  bool defined = true;
  bool reliable = true;
  bool exact = false;

  static shadow_value undefined() { return {{}, false, true, false}; }
  static shadow_value unreliable() { return {{}, true, false, false}; }
  static shadow_value of(components value) {
    return {std::move(value), true, true, false};
  }
  [[nodiscard]] bool usable() const { return defined && reliable; }
};

// Plain double arithmetic per operation, keyed by tag and operand sizes.
class shadow_operations {
public:
  using function = std::function<shadow_value(std::span<const shadow_value>)>;

  void define(std::string const &op, std::vector<std::size_t> const &sizes,
              function f) {
    m_functions[key(op, sizes)] = std::move(f);
  }

  // Marks an operation whose result is exact when its operands are.
  void keeps_exact(std::string const &op) { m_exact.push_back(op); }

  [[nodiscard]] bool is_exact(std::string const &op) const {
    return std::ranges::find(m_exact, op) != m_exact.end();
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
  static std::string key(std::string const &op,
                         std::vector<std::size_t> const &sizes) {
    std::string k = op;
    for (auto s : sizes)
      k += "/" + std::to_string(s);
    return k;
  }

  std::map<std::string, function> m_functions;
  std::map<std::string, components> m_constants;
  std::vector<std::string> m_exact;
};

// Evaluates a recipe at one point; an undefined or unreliable operand makes
// the result undefined or unreliable.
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
    bool defined = true, reliable = true;
    bool exact = m_operations.is_exact(recipe.op);
    for (auto const &a : recipe.args) {
      args.push_back(interpret(a));
      defined = defined && args.back().defined;
      reliable = reliable && args.back().reliable;
      exact = exact && args.back().exact;
      sizes.push_back(args.back().value.size());
    }
    // Unreliable first: an operand that cannot be trusted decides nothing.
    if (!reliable)
      return shadow_value::unreliable();
    if (!defined)
      return shadow_value::undefined();
    auto const *f = m_operations.find(recipe.op, sizes);
    if (!f)
      throw std::invalid_argument("shadow: no operation for " +
                                  recipe.to_string());
    auto out = (*f)(args);
    out.exact = exact;
    for (double c : out.value)
      if (!(std::abs(c) <= magnitude_limit))
        return shadow_value::unreliable();
    return out;
  }

private:
  [[nodiscard]] shadow_value leaf(std::string const &id) const {
    if (auto const it = m_point.symbols.find(id); it != m_point.symbols.end())
      return {it->second, true, true, false};
    if (auto const *c = m_operations.find_constant(id))
      return {*c, true, true, true};
    throw std::invalid_argument("shadow: unknown leaf " + id);
  }

  shadow_operations const &m_operations;
  sample_point const &m_point;
};

} // namespace numsim::cas::sweep

#endif // SWEEP_SHADOW_EVALUATOR_H
