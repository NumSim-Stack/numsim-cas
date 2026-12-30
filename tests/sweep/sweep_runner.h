#ifndef SWEEP_RUNNER_H
#define SWEEP_RUNNER_H

#include "sweep_properties.h"

#include <algorithm>
#include <exception>
#include <functional>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace numsim::tenscas::sweep {

struct failure {
  expression_recipe recipe;
  std::string detail;
  std::optional<std::size_t> point = std::nullopt;
  components observed = {};

  static failure of(expression_recipe recipe, verdict const &v) {
    return {std::move(recipe), v.detail, v.point, v.observed};
  }
};

struct property_outcome {
  property const *checked = nullptr;
  std::vector<failure> failures;
};

struct sweep_report {
  long recipes = 0;
  std::vector<failure> construction_failures;
  std::vector<property_outcome> outcomes;
};

// A class of failures that is known and filed: what it explains, the open
// issue, and how many failures it may explain. It only goes down, and goes
// away with the fix.
struct known_gap {
  std::string issue;
  std::function<bool(failure const &)> explains;
  long allowed = 0;
  // Whether it reads the failure after shrinking, where the recipe shows
  // little more than the cause.
  bool reads_reduced = false;
  // Takes what it explains where no other gap of its list does: a named
  // remainder, so it overlaps none of them.
  bool remainder = false;
  // What it explains but does not count, where platforms differ on it.
  std::function<bool(failure const &)> uncounted = {};

  [[nodiscard]] long count(std::vector<failure> const &explained) const {
    return std::ranges::count_if(explained, [this](failure const &f) {
      return !uncounted || !uncounted(f);
    });
  }
};

// Whether sin, cos or tan takes an argument with a 1e200 or 1e300 leaf: its
// fold reduces that in libm, whose last bit differs between platforms.
inline bool reduces_a_huge_argument(expression_recipe const &r) {
  std::function<bool(expression_recipe const &)> const huge =
      [&](expression_recipe const &a) {
        return a.op == "1e200" || a.op == "1e300" ||
               std::ranges::any_of(a.args, huge);
      };
  bool const periodic = r.op == "sin" || r.op == "cos" || r.op == "tan";
  return (periodic && std::ranges::any_of(r.args, huge)) ||
         std::ranges::any_of(r.args, reduces_a_huge_argument);
}

// The known gaps of one property in one domain. Their classes must not
// overlap: a failure that two of them explain is ambiguous. A ranked list
// gives it to the first instead, for classes that refine one another.
struct gap_list {
  std::vector<known_gap> gaps;
  bool ranked = false;
};

// Which gap of a list takes a failure: one that explains it alone, or the
// remainder where no other does. matching holds the others that explain it.
struct classification {
  std::vector<std::size_t> matching;
  std::optional<std::size_t> gap;

  [[nodiscard]] bool ambiguous() const { return matching.size() > 1 && !gap; }
};

// reduced: the failure after shrinking, for the gaps that read it.
inline classification classify(gap_list const &list, failure const &f,
                               failure const &reduced) {
  classification out;
  std::optional<std::size_t> remainder;
  // A ranked list stops at the first gap that explains the failure.
  for (std::size_t i = 0;
       i < list.gaps.size() && !(list.ranked && !out.matching.empty()); ++i) {
    auto const &g = list.gaps[i];
    if (!g.explains(g.reads_reduced ? reduced : f))
      continue;
    if (g.remainder)
      remainder = i;
    else
      out.matching.push_back(i);
  }
  if (out.matching.size() == 1 || (list.ranked && !out.matching.empty()))
    out.gap = out.matching.front();
  else if (out.matching.empty())
    out.gap = remainder;
  return out;
}

// The known gaps per domain and property; a failure none of them explains
// is not allowed.
class budget_table {
public:
  void allow(std::string const &domain, std::string const &property,
             known_gap gap) {
    m_gaps[{domain, property}].gaps.push_back(std::move(gap));
  }

  // The first gap of the list that explains a failure takes it.
  void rank(std::string const &domain, std::string const &property) {
    m_gaps[{domain, property}].ranked = true;
  }

  [[nodiscard]] gap_list const &gaps(std::string const &domain,
                                     std::string const &property) const {
    static const gap_list none;
    auto const it = m_gaps.find({domain, property});
    return it == m_gaps.end() ? none : it->second;
  }

private:
  std::map<std::pair<std::string, std::string>, gap_list> m_gaps;
};

// Whether a recipe may refuse to build.
class construction_policy {
public:
  virtual ~construction_policy() = default;
  [[nodiscard]] virtual bool
  may_throw(expression_recipe const &recipe) const = 0;
};

// Construction may throw only for a recipe that is undefined or singular
// at every point; a value that is merely unreliable excuses nothing.
class throws_only_where_undefined final : public construction_policy {
public:
  explicit throws_only_where_undefined(sweep_environment const &env)
      : m_env(env) {}

  [[nodiscard]] bool may_throw(expression_recipe const &recipe) const override {
    return std::ranges::all_of(m_env.points, [&](sample_point const &p) {
      auto const v = m_env.shadow_at(recipe, p);
      return !v.defined || v.singular;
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

// Generator x builder x properties: collects the failures of each property.
class sweep_runner {
public:
  sweep_runner(recipe_generator &generator,
               recipe_interpreter<library_value> const &builder,
               construction_policy const &construction,
               std::vector<property const *> properties)
      : m_generator(generator), m_builder(builder),
        m_construction(construction), m_properties(std::move(properties)) {}

  // Writes every recipe before it is built: the last line names the recipe
  // of a crash, which no report can.
  void trace_to(std::ostream &out) { m_trace = &out; }

  [[nodiscard]] sweep_report run(long count) {
    sweep_report report;
    for (auto const *p : m_properties)
      report.outcomes.push_back({p, {}});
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
        report.construction_failures.push_back({recipe, e.what()});
        continue;
      }
      for (auto &outcome : report.outcomes) {
        auto const v = checked(*outcome.checked, recipe, built);
        if (!v.holds)
          outcome.failures.push_back(failure::of(recipe, v));
      }
    }
    return report;
  }

private:
  recipe_generator &m_generator;
  recipe_interpreter<library_value> const &m_builder;
  construction_policy const &m_construction;
  std::vector<property const *> m_properties;
  std::ostream *m_trace = nullptr;
};

// Reduces a failing recipe by replacing a node with one of its operands of
// the same sort, as long as the property keeps failing.
class recipe_shrinker {
public:
  recipe_shrinker(recipe_interpreter<library_value> const &builder,
                  recipe_interpreter<std::string> const &sorts)
      : m_builder(builder), m_sorts(sorts) {}

  // The smallest recipe found that still fails the property in any way.
  [[nodiscard]] failure shrink(failure current, property const &p) const {
    return reduce(std::move(current), p,
                  [](failure const &, verdict const &) { return true; });
  }

  // The smallest that fails in the same way, at the same point and with
  // the same value: it shows the cause of this failure, not of another.
  [[nodiscard]] failure shrink_same_failure(failure current,
                                            property const &p) const {
    return reduce(std::move(current), p,
                  [](failure const &from, verdict const &to) {
                    return to.detail == from.detail;
                  });
  }

private:
  template <class Accept>
  [[nodiscard]] failure reduce(failure current, property const &p,
                               Accept accept) const {
    for (bool smaller = true; smaller;) {
      smaller = false;
      std::vector<expression_recipe> candidates;
      collect(current.recipe, candidates);
      for (auto const &c : candidates)
        if (auto const v = fails(c, p); !v.holds && accept(current, v)) {
          current = failure::of(c, v);
          smaller = true;
          break;
        }
    }
    return current;
  }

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

} // namespace numsim::tenscas::sweep

#endif // SWEEP_RUNNER_H
