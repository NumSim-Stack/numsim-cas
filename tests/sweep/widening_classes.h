#ifndef NUMSIM_CAS_TESTS_SWEEP_WIDENING_CLASSES_H
#define NUMSIM_CAS_TESTS_SWEEP_WIDENING_CLASSES_H

#include "shadow_evaluator.h"
#include "sweep_runner.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace numsim::cas::sweep {

// What the shadow says about a recipe over all sample points.
class recipe_facts {
public:
  // odd_functions: those with f(-a) = -f(a), which the library uses.
  recipe_facts(shadow_operations const &operations,
               std::vector<sample_point> const &points,
               std::vector<std::string> odd_functions)
      : m_operations(operations), m_points(points),
        m_odd(std::move(odd_functions)) {}

  // Whether at some point the value does not depend on a scalar operand
  // that has none there: it is the same for two values put in its place.
  [[nodiscard]] bool
  ignores_an_operand_without_value(expression_recipe const &r) const {
    for (auto const &point : m_points) {
      std::vector<expression_recipe> without_value;
      collect_without_value(r, point, without_value);
      for (auto const &operand : without_value) {
        auto const filled = replaced(r, operand, point);
        auto const first = with_fill(filled, point, 0.61);
        auto const second = with_fill(filled, point, 1.7);
        if (first.usable() && second.usable() &&
            close(first.value, second.value))
          return true;
      }
    }
    return false;
  }

  // Zero wherever it has a value, and it has one somewhere.
  [[nodiscard]] bool vanishes(expression_recipe const &r) const {
    auto const v = values(r);
    return !v.empty() && std::ranges::all_of(v, [](components const &c) {
      return std::ranges::all_of(
          c, [](double x) { return std::abs(x) < rounding; });
    });
  }

  [[nodiscard]] bool is_negative_somewhere(expression_recipe const &r) const {
    return std::ranges::any_of(values(r), [](components const &c) {
      return c.size() == 1 && c.front() < 0;
    });
  }

  // Beyond what a power takes as exponent without leaving the doubles.
  [[nodiscard]] bool is_huge_somewhere(expression_recipe const &r) const {
    return std::ranges::any_of(values(r), [](components const &c) {
      return c.size() == 1 && std::abs(c.front()) > 64;
    });
  }

  // The same value at every point, as a constant has.
  [[nodiscard]] bool is_constant(expression_recipe const &r) const {
    auto const v = values(r);
    return v.size() == m_points.size() &&
           std::ranges::all_of(
               v, [&](components const &c) { return c == v.front(); });
  }

private:
  static constexpr double rounding = 1e-12;
  static constexpr char const *fill = "?";

  [[nodiscard]] shadow_value at(expression_recipe const &r,
                                sample_point const &point) const {
    return shadow_evaluator{m_operations, point}.interpret(r);
  }

  [[nodiscard]] std::vector<components>
  values(expression_recipe const &r) const {
    std::vector<components> out;
    for (auto const &point : m_points)
      if (auto const v = at(r, point); v.usable() && !v.singular)
        out.push_back(v.value);
    return out;
  }

  static bool close(components const &a, components const &b) {
    return a.size() == b.size() &&
           std::ranges::equal(a, b, [](double x, double y) {
             return std::abs(x - y) <= 1e-9 * (1 + std::abs(x));
           });
  }

  [[nodiscard]] bool is_scalar_with_value(expression_recipe const &r,
                                          sample_point const &point) const {
    auto const v = at(r, point);
    return v.usable() && !v.singular && v.value.size() == 1;
  }

  // The innermost nodes without a value: scalar operands that all have one.
  void collect_without_value(expression_recipe const &r,
                             sample_point const &point,
                             std::vector<expression_recipe> &out) const {
    if (r.is_leaf() || at(r, point).defined)
      return;
    if (std::ranges::all_of(r.args, [&](auto const &a) {
          return is_scalar_with_value(a, point);
        }))
      out.push_back(r);
    for (auto const &a : r.args)
      collect_without_value(a, point, out);
  }

  // Whether a and b apply the same function to scalar operands whose
  // values at the point are equal up to the given sign.
  [[nodiscard]] bool same_function_of(expression_recipe const &a,
                                      expression_recipe const &b,
                                      sample_point const &point,
                                      double sign) const {
    if (a.op != b.op || a.args.size() != b.args.size())
      return false;
    for (std::size_t i = 0; i < a.args.size(); ++i) {
      if (!is_scalar_with_value(a.args[i], point) ||
          !is_scalar_with_value(b.args[i], point) ||
          at(a.args[i], point).value != scaled(at(b.args[i], point), sign))
        return false;
    }
    return true;
  }

  static components scaled(shadow_value const &v, double factor) {
    return {factor * v.value.front()};
  }

  // r with the fill leaf in place of every node that has the value of
  // operand, and its negation where an odd function makes it minus that.
  [[nodiscard]] expression_recipe replaced(expression_recipe const &r,
                                           expression_recipe const &operand,
                                           sample_point const &point) const {
    if (r == operand || same_function_of(r, operand, point, 1))
      return {fill, {}};
    if (r.args.size() == 1 && std::ranges::find(m_odd, r.op) != m_odd.end() &&
        same_function_of(r, operand, point, -1))
      return {"neg", {expression_recipe{fill, {}}}};
    auto out = r;
    for (auto &a : out.args)
      a = replaced(a, operand, point);
    return out;
  }

  [[nodiscard]] shadow_value with_fill(expression_recipe const &r,
                                       sample_point point, double value) const {
    point.symbols[fill] = {value};
    return at(r, point);
  }

  shadow_operations const &m_operations;
  std::vector<sample_point> const &m_points;
  std::vector<std::string> m_odd;
};

using recipe_pattern = std::function<bool(expression_recipe const &)>;

// A pattern that holds when some node of the recipe matches.
inline recipe_pattern anywhere(recipe_pattern node) {
  return [node = std::move(node)](expression_recipe const &r) {
    auto const self = anywhere(node);
    return node(r) || std::ranges::any_of(r.args, self);
  };
}

// The ways a built expression is known to be defined where its recipe is
// not, each as a pattern on the reduced recipe.
class widening_classes {
public:
  explicit widening_classes(recipe_facts const &facts) : m_facts(facts) {}

  // A function folded with its inverse, or a sign read off an operand that
  // has no value: exp(log(e)), sign(e).
  [[nodiscard]] recipe_pattern inverse_pair_or_sign() const {
    return anywhere([](expression_recipe const &r) {
      static const std::vector<std::pair<std::string, std::string>> pairs = {
          {"exp", "log"}, {"sin", "asin"}, {"cos", "acos"}};
      return r.op == "sign" ||
             (r.args.size() == 1 &&
              std::ranges::find(pairs, std::pair{r.op, r.args[0].op}) !=
                  pairs.end());
    });
  }

  // An operand that is dropped together with the points where it has no
  // value: 0*e, e-e, e/e, pow(e,0), pow(1,e), sym(e*skew(A)); and 0/e,
  // where the missing value may be the quotient's own, as in 0/0.
  [[nodiscard]] recipe_pattern dropped_operand() const {
    auto const zero_numerator = anywhere([this](expression_recipe const &r) {
      return r.op == "div" && m_facts.vanishes(r.args[0]);
    });
    return [this, zero_numerator](expression_recipe const &r) {
      return m_facts.ignores_an_operand_without_value(r) || zero_numerator(r);
    };
  }

  // pow(0, e) with a symbolic e, which is infinite where e is negative.
  [[nodiscard]] recipe_pattern zero_to_a_symbolic_power() const {
    return anywhere([this](expression_recipe const &r) {
      return is_pole_of_a_power(r) && !m_facts.is_constant(r.args[1]);
    });
  }

  // An infinite value that an outer operation turns finite again:
  // 2/log(0), atan(1/0), pow(0,-1).
  [[nodiscard]] recipe_pattern infinite_intermediate() const {
    return anywhere([this](expression_recipe const &r) {
      return (r.op == "div" && m_facts.vanishes(r.args[1])) ||
             (r.op == "log" && m_facts.vanishes(r.args[0])) ||
             is_pole_of_a_power(r);
    });
  }

  // A power so large or small that it folds to inf or 0, and 0 then drops
  // the other factors: pow(e/3, 6561).
  [[nodiscard]] recipe_pattern overflowing_power() const {
    return anywhere([this](expression_recipe const &r) {
      return r.op == "pow" && m_facts.is_huge_somewhere(r.args[1]);
    });
  }

  // Two powers of one base merged in a product or quotient, which loses
  // the points where the single powers have no value: pow(a,e)*pow(a,e).
  [[nodiscard]] recipe_pattern merged_powers() const {
    return anywhere([](expression_recipe const &r) {
      return (r.op == "mul" || r.op == "div") && r.args[0].op == "pow" &&
             r.args[1].op == "pow" && r.args[0].args[0] == r.args[1].args[0];
    });
  }

private:
  [[nodiscard]] bool is_pole_of_a_power(expression_recipe const &r) const {
    return r.op == "pow" && m_facts.vanishes(r.args[0]) &&
           m_facts.is_negative_somewhere(r.args[1]);
  }

  recipe_facts const &m_facts;
};

// A known gap that holds the failures whose reduced recipe matches.
inline known_gap gap_of_reduced(std::string issue, recipe_pattern pattern,
                                long allowed) {
  return {std::move(issue),
          [pattern = std::move(pattern)](failure const &f) {
            return pattern(f.recipe);
          },
          allowed, true};
}

} // namespace numsim::cas::sweep

#endif
