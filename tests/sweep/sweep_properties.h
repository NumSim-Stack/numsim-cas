#ifndef SWEEP_PROPERTIES_H
#define SWEEP_PROPERTIES_H

#include "library_builder.h"
#include "recipe_generator.h"
#include "shadow_evaluator.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace numsim::cas::sweep {

struct verdict {
  bool holds = true;
  std::string detail;

  static verdict pass() { return {}; }
  static verdict fail(std::string detail) { return {false, std::move(detail)}; }
};

// Failures a property may have today, and where they are tracked. It only
// goes down.
struct budget {
  long allowed = 0;
  std::string tracked_by;
};

// What the properties need to look at a recipe from both sides.
struct sweep_environment {
  library_builder const &builder;
  library_evaluator const &evaluator;
  shadow_operations const &shadow;
  sort_inference const &sorts;
  std::vector<sample_point> const &points;

  [[nodiscard]] shadow_value shadow_at(expression_recipe const &recipe,
                                       sample_point const &point) const {
    return shadow_evaluator{shadow, point}.interpret(recipe);
  }
};

// One invariant of a built expression against the recipe that asked for it.
class property {
public:
  property(std::string name, budget allowance)
      : m_name(std::move(name)), m_budget(std::move(allowance)) {}
  virtual ~property() = default;

  [[nodiscard]] std::string const &name() const { return m_name; }
  [[nodiscard]] budget const &allowance() const { return m_budget; }

  [[nodiscard]] virtual verdict check(expression_recipe const &recipe,
                                      library_value const &built) const = 0;

private:
  std::string m_name;
  budget m_budget;
};

namespace property_detail {

inline bool all_finite(components const &c) {
  return std::ranges::all_of(c, [](double v) { return std::isfinite(v); });
}

inline bool close(components const &a, components const &b, double tolerance) {
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (!(std::abs(a[i] - b[i]) <=
          tolerance * std::max({1.0, std::abs(a[i]), std::abs(b[i])})))
      return false;
  return true;
}

inline std::string show(components const &c) {
  std::ostringstream o;
  for (std::size_t i = 0; i < c.size(); ++i)
    o << (i ? " " : "") << c[i];
  return o.str();
}

inline std::string at_point(std::size_t index, components const &shadow,
                            components const &library) {
  return "at point " + std::to_string(index) + ": recipe gives [" +
         show(shadow) + "], expression gives [" + show(library) + "]";
}

} // namespace property_detail

// Where the recipe has a value, the built expression has the same one.
class value_agrees final : public property {
public:
  value_agrees(sweep_environment const &env, budget allowance,
               double tolerance = 1e-6)
      : property("value_agrees", std::move(allowance)), m_env(env),
        m_tolerance(tolerance) {}

  [[nodiscard]] verdict check(expression_recipe const &recipe,
                              library_value const &built) const override {
    for (std::size_t i = 0; i < m_env.points.size(); ++i) {
      auto const expected = m_env.shadow_at(recipe, m_env.points[i]);
      if (!expected.usable())
        continue;
      auto const got = m_env.evaluator.evaluate(built, m_env.points[i]);
      if (!property_detail::close(expected.value, got, m_tolerance))
        return verdict::fail(property_detail::at_point(i, expected.value, got));
    }
    return verdict::pass();
  }

private:
  sweep_environment const &m_env;
  double m_tolerance;
};

// Whether a rewrite may make an expression defined where it was not.
class definedness_policy {
public:
  virtual ~definedness_policy() = default;
  [[nodiscard]] virtual bool admits_widening() const = 0;
};

class strict_definedness final : public definedness_policy {
public:
  [[nodiscard]] bool admits_widening() const override { return false; }
};

class where_defined_definedness final : public definedness_policy {
public:
  [[nodiscard]] bool admits_widening() const override { return true; }
};

// Where the recipe has no value, the built expression has none either,
// unless the policy admits it.
class domain_not_widened final : public property {
public:
  domain_not_widened(sweep_environment const &env,
                     definedness_policy const &policy, budget allowance)
      : property("domain_not_widened", std::move(allowance)), m_env(env),
        m_policy(policy) {}

  [[nodiscard]] verdict check(expression_recipe const &recipe,
                              library_value const &built) const override {
    if (m_policy.admits_widening())
      return verdict::pass();
    for (std::size_t i = 0; i < m_env.points.size(); ++i) {
      auto const expected = m_env.shadow_at(recipe, m_env.points[i]);
      if (expected.defined || !expected.reliable)
        continue;
      auto const got = m_env.evaluator.evaluate(built, m_env.points[i]);
      if (property_detail::all_finite(got))
        return verdict::fail("at point " + std::to_string(i) +
                             ": recipe is undefined, expression gives [" +
                             property_detail::show(got) + "]");
    }
    return verdict::pass();
  }

private:
  sweep_environment const &m_env;
  definedness_policy const &m_policy;
};

// The derivative with respect to one symbol agrees with central differences
// of the recipe along a fixed direction.
class derivative_agrees final : public property {
public:
  derivative_agrees(sweep_environment const &env, std::string variable,
                    budget allowance)
      : property("derivative_agrees", std::move(allowance)), m_env(env),
        m_variable(std::move(variable)) {}

  [[nodiscard]] verdict check(expression_recipe const &recipe,
                              library_value const &built) const override {
    auto const derivative =
        differentiate(built, m_env.builder.leaves().at(m_variable));
    if (!derivative)
      return verdict::pass();
    for (std::size_t i = 0; i < m_env.points.size(); i += 2) {
      auto const &point = m_env.points[i];
      auto const direction = direction_for(point.symbols.at(m_variable).size());
      auto const fine = difference(recipe, point, direction, 1e-6);
      auto const coarse = difference(recipe, point, direction, 1e-4);
      // Two step sizes that disagree mean a kink or a badly scaled point.
      if (!fine || !coarse || !property_detail::close(*fine, *coarse, 1e-3))
        continue;
      auto const full = m_env.evaluator.evaluate(*derivative, point);
      if (!property_detail::all_finite(full))
        continue;
      auto const got = contract(full, direction);
      if (!property_detail::close(*fine, got, 1e-3))
        return verdict::fail("d/d" + m_variable + " = " + print(*derivative) +
                             " " + property_detail::at_point(i, *fine, got));
    }
    return verdict::pass();
  }

private:
  static std::optional<library_value>
  differentiate(library_value const &expr, library_value const &variable) {
    return std::visit(
        [](auto const &e, auto const &v) -> std::optional<library_value> {
          if constexpr (requires { library_value{diff(e, v)}; })
            return library_value{diff(e, v)};
          else
            return std::nullopt;
        },
        expr, variable);
  }

  static components direction_for(std::size_t size) {
    components d(size);
    for (std::size_t k = 0; k < size; ++k)
      d[k] = 1.0 - 0.17 * static_cast<double>(k);
    return d;
  }

  // Central difference of the recipe along the direction, if it has reliable
  // values on both sides.
  std::optional<components> difference(expression_recipe const &recipe,
                                       sample_point const &point,
                                       components const &direction,
                                       double step) const {
    auto const moved = [&](double h) {
      sample_point p = point;
      auto &v = p.symbols.at(m_variable);
      for (std::size_t k = 0; k < v.size(); ++k)
        v[k] += h * direction[k];
      return m_env.shadow_at(recipe, p);
    };
    auto const here = moved(0), plus = moved(step), minus = moved(-step);
    if (!here.usable() || !plus.usable() || !minus.usable())
      return std::nullopt;
    components d(plus.value.size());
    for (std::size_t i = 0; i < d.size(); ++i)
      d[i] = (plus.value[i] - minus.value[i]) / (2 * step);
    return d;
  }

  // The variable's indices are the trailing ones of the derivative.
  static components contract(components const &full,
                             components const &direction) {
    components out(full.size() / direction.size(), 0.0);
    for (std::size_t i = 0; i < out.size(); ++i)
      for (std::size_t k = 0; k < direction.size(); ++k)
        out[i] += full[i * direction.size() + k] * direction[k];
    return out;
  }

  sweep_environment const &m_env;
  std::string m_variable;
};

// Shared by the two properties that compare a recipe with its mirror image.
class mirror_property : public property {
public:
  mirror_property(std::string name, sweep_environment const &env,
                  budget allowance)
      : property(std::move(name), std::move(allowance)), m_env(env) {}

protected:
  [[nodiscard]] library_value mirror(expression_recipe const &recipe) const {
    return m_env.builder.interpret(mirrored(recipe, m_env.sorts));
  }

private:
  sweep_environment const &m_env;
};

// Swapping the operands of the commutative operations gives the same
// expression.
class order_independent final : public mirror_property {
public:
  order_independent(sweep_environment const &env, budget allowance)
      : mirror_property("order_independent", env, std::move(allowance)) {}

  [[nodiscard]] verdict check(expression_recipe const &recipe,
                              library_value const &built) const override {
    auto const other = mirror(recipe);
    if (other == built)
      return verdict::pass();
    return verdict::fail(print(built) + " against the mirrored " +
                         print(other));
  }
};

// Expressions that compare equal have equal hashes.
class hash_follows_equality final : public mirror_property {
public:
  hash_follows_equality(sweep_environment const &env, budget allowance)
      : mirror_property("hash_follows_equality", env, std::move(allowance)) {}

  [[nodiscard]] verdict check(expression_recipe const &recipe,
                              library_value const &built) const override {
    auto const other = mirror(recipe);
    if (!(other == built) || hashes(other) == hashes(built))
      return verdict::pass();
    return verdict::fail(print(built) + " == " + print(other) +
                         " but the hashes differ");
  }

private:
  static std::pair<std::size_t, std::size_t> hashes(library_value const &v) {
    return std::visit(
        [](auto const &e) {
          return std::pair{e.get().hash_value(), e.get().value_hash()};
        },
        v);
  }
};

} // namespace numsim::cas::sweep

#endif // SWEEP_PROPERTIES_H
