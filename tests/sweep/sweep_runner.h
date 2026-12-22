#ifndef SWEEP_RUNNER_H
#define SWEEP_RUNNER_H

#include "sweep_properties.h"

#include <exception>
#include <ostream>
#include <string>
#include <vector>

namespace numsim::cas::sweep {

struct failure {
  expression_recipe recipe;
  std::string detail;
};

struct property_outcome {
  property const *checked = nullptr;
  long failures = 0;
  std::vector<failure> examples;
};

struct sweep_report {
  long recipes = 0;
  long construction_failures = 0;
  std::vector<failure> construction_examples;
  std::vector<property_outcome> outcomes;
};

// Whether a recipe may refuse to build.
class construction_policy {
public:
  virtual ~construction_policy() = default;
  [[nodiscard]] virtual bool
  may_throw(expression_recipe const &recipe) const = 0;
};

// Construction may throw only for a recipe with no value at any point.
class throws_only_where_undefined final : public construction_policy {
public:
  explicit throws_only_where_undefined(sweep_environment const &env)
      : m_env(env) {}

  [[nodiscard]] bool may_throw(expression_recipe const &recipe) const override {
    return std::ranges::none_of(m_env.points, [&](sample_point const &p) {
      return m_env.shadow_at(recipe, p).usable();
    });
  }

private:
  sweep_environment const &m_env;
};

// A property's verdict on a recipe; a throw anywhere counts against it.
inline verdict checked(property const &p, expression_recipe const &recipe,
                       library_value const &built) {
  try {
    return p.check(recipe, built);
  } catch (std::exception const &e) {
    return verdict::fail(std::string("throws: ") + e.what());
  }
}

// Generator x builder x properties: counts the failures of each property
// and keeps the first ones as examples.
class sweep_runner {
public:
  sweep_runner(recipe_generator &generator,
               recipe_interpreter<library_value> const &builder,
               construction_policy const &construction,
               std::vector<property const *> properties,
               std::size_t kept_examples = 3)
      : m_generator(generator), m_builder(builder),
        m_construction(construction), m_properties(std::move(properties)),
        m_kept_examples(kept_examples) {}

  // Writes every recipe before it is built: the last line names the recipe
  // of a crash, which no report can.
  void trace_to(std::ostream &out) { m_trace = &out; }

  [[nodiscard]] sweep_report run(long count) {
    sweep_report report;
    for (auto const *p : m_properties)
      report.outcomes.push_back({p, 0, {}});
    for (long i = 0; i < count; ++i) {
      auto const recipe = m_generator.next();
      ++report.recipes;
      if (m_trace)
        *m_trace << recipe.to_string() << std::endl;
      library_value built;
      try {
        built = m_builder.interpret(recipe);
      } catch (std::exception const &e) {
        if (m_construction.may_throw(recipe))
          continue;
        ++report.construction_failures;
        if (report.construction_examples.size() < m_kept_examples)
          report.construction_examples.push_back({recipe, e.what()});
        continue;
      }
      for (auto &outcome : report.outcomes) {
        auto const v = checked(*outcome.checked, recipe, built);
        if (v.holds)
          continue;
        ++outcome.failures;
        if (outcome.examples.size() < m_kept_examples)
          outcome.examples.push_back({recipe, v.detail});
      }
    }
    return report;
  }

private:
  recipe_generator &m_generator;
  recipe_interpreter<library_value> const &m_builder;
  construction_policy const &m_construction;
  std::vector<property const *> m_properties;
  std::size_t m_kept_examples;
  std::ostream *m_trace = nullptr;
};

// Reduces a failing recipe by replacing a node with one of its operands of
// the same sort, as long as the property keeps failing.
class recipe_shrinker {
public:
  recipe_shrinker(recipe_interpreter<library_value> const &builder,
                  recipe_interpreter<std::string> const &sorts)
      : m_builder(builder), m_sorts(sorts) {}

  [[nodiscard]] failure shrink(failure current, property const &p) const {
    for (bool smaller = true; smaller;) {
      smaller = false;
      std::vector<expression_recipe> candidates;
      collect(current.recipe, candidates);
      for (auto const &c : candidates)
        if (auto const v = fails(c, p); !v.holds) {
          current = {c, v.detail};
          smaller = true;
          break;
        }
    }
    return current;
  }

private:
  void collect(expression_recipe const &r,
               std::vector<expression_recipe> &out) const {
    auto const sort = m_sorts.interpret(r);
    for (auto const &a : r.args)
      if (m_sorts.interpret(a) == sort)
        out.push_back(a);
    for (std::size_t i = 0; i < r.args.size(); ++i) {
      std::vector<expression_recipe> inner;
      collect(r.args[i], inner);
      for (auto &s : inner) {
        auto c = r;
        c.args[i] = std::move(s);
        out.push_back(std::move(c));
      }
    }
  }

  // A recipe that does not build does not show the property failing.
  [[nodiscard]] verdict fails(expression_recipe const &r,
                              property const &p) const {
    try {
      return checked(p, r, m_builder.interpret(r));
    } catch (std::exception const &) {
      return verdict::pass();
    }
  }

  recipe_interpreter<library_value> const &m_builder;
  recipe_interpreter<std::string> const &m_sorts;
};

} // namespace numsim::cas::sweep

#endif // SWEEP_RUNNER_H
