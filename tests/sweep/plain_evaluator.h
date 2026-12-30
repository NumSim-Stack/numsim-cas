#ifndef NUMSIM_TENSCAS_TESTS_SWEEP_PLAIN_EVALUATOR_H
#define NUMSIM_TENSCAS_TESTS_SWEEP_PLAIN_EVALUATOR_H

#include "shadow_evaluator.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace numsim::tenscas::sweep {

// The scalar functions as the floating-point unit computes them, with no
// guard: a pole gives an infinity and a domain error a NaN.
class plain_operations {
public:
  using function = std::function<double(std::span<const double>)>;

  void define(std::string const &op, function f) {
    m_functions[op] = std::move(f);
  }

  // outer(inner(a)) is a wherever inner(a) is finite; rounding would give
  // a neighbour of a, which matters next to a jump.
  void inverts(std::string const &outer, std::string const &inner) {
    m_inverse_pairs.emplace_back(outer, inner);
  }

  [[nodiscard]] bool is_inverse_pair(std::string const &outer,
                                     std::string const &inner) const {
    return std::ranges::find(m_inverse_pairs, std::pair{outer, inner}) !=
           m_inverse_pairs.end();
  }

  [[nodiscard]] function const *find(std::string const &op) const {
    auto const it = m_functions.find(op);
    return it == m_functions.end() ? nullptr : &it->second;
  }

private:
  std::map<std::string, function> m_functions;
  std::vector<std::pair<std::string, std::string>> m_inverse_pairs;
};

// A recipe in plain IEEE arithmetic, as evaluating an unsimplified
// expression would give it: an infinity may come back as a finite value.
// Operations without a plain version are those of the shadow.
class plain_evaluator final : public recipe_interpreter<components> {
public:
  plain_evaluator(shadow_operations const &guarded,
                  plain_operations const &plain, sample_point const &point)
      : m_guarded(guarded), m_plain(plain), m_point(point) {}

  [[nodiscard]] components
  interpret(expression_recipe const &recipe) const override {
    if (recipe.is_leaf())
      return leaf(recipe.op);
    std::vector<components> args;
    std::vector<double> scalars;
    std::vector<std::size_t> sizes;
    for (auto const &a : recipe.args) {
      args.push_back(interpret(a));
      sizes.push_back(args.back().size());
      if (sizes.back() == 1)
        scalars.push_back(args.back().front());
    }
    if (scalars.size() == 1 && std::isfinite(scalars.front()) &&
        m_plain.is_inverse_pair(recipe.op, recipe.args[0].op))
      return interpret(recipe.args[0].args[0]);
    if (auto const *f = m_plain.find(recipe.op);
        f && scalars.size() == args.size())
      return {(*f)(scalars)};
    auto const *f = m_guarded.find(recipe.op, sizes);
    if (!f)
      throw std::invalid_argument("plain: no operation for " +
                                  recipe.to_string());
    std::vector<shadow_value> operands;
    for (auto &a : args)
      operands.push_back(shadow_value::of(std::move(a)));
    auto out = (*f)(operands).value;
    // The shadow gave no value: the inverse of a singular matrix.
    if (out.empty())
      out.assign(sizes.front(), std::numeric_limits<double>::quiet_NaN());
    return out;
  }

private:
  [[nodiscard]] components leaf(std::string const &id) const {
    if (auto const it = m_point.symbols.find(id); it != m_point.symbols.end())
      return it->second;
    if (auto const *c = m_guarded.find_constant(id))
      return *c;
    throw std::invalid_argument("plain: unknown leaf " + id);
  }

  shadow_operations const &m_guarded;
  plain_operations const &m_plain;
  sample_point const &m_point;
};

} // namespace numsim::tenscas::sweep

#endif
