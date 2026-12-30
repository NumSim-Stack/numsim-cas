#ifndef SWEEP_ORDER_PROPERTIES_H
#define SWEEP_ORDER_PROPERTIES_H

#include "sweep_properties.h"

#include <algorithm>
#include <exception>
#include <string>
#include <vector>

namespace numsim::tenscas::sweep {

// Swapping the operands of the commutative operations gives the same
// expression.
class order_independent final : public property {
public:
  explicit order_independent(sweep_environment const &env)
      : property("order_independent"), m_env(env) {}

  [[nodiscard]] verdict check(expression_recipe const &recipe,
                              library_value const &built) const override {
    auto const other = build_mirrored(m_env, recipe);
    if (other == built)
      return verdict::pass();
    return verdict::fail(print(built) + " against the mirrored " +
                         print(other));
  }

private:
  sweep_environment const &m_env;
};

// The same recipe with every nested sum or product bracketed the other way:
// (a . b) . c becomes a . (b . c) and back, where the sorts allow it.
inline expression_recipe
regrouped(expression_recipe const &recipe, sort_inference const &sorts,
          std::vector<std::string> const &associative) {
  if (recipe.is_leaf())
    return recipe;
  expression_recipe out{recipe.op, {}};
  for (auto const &a : recipe.args)
    out.args.push_back(regrouped(a, sorts, associative));
  if (out.args.size() != 2 ||
      std::ranges::find(associative, out.op) == associative.end())
    return out;
  auto const &l = out.args[0], &r = out.args[1];
  expression_recipe turned = out;
  if (l.op == out.op && l.args.size() == 2)
    turned = {out.op, {l.args[0], {out.op, {l.args[1], r}}}};
  else if (r.op == out.op && r.args.size() == 2)
    turned = {out.op, {{out.op, {l, r.args[0]}}, r.args[1]}};
  try {
    if (sorts.interpret(turned) == sorts.interpret(out))
      return turned;
  } catch (std::exception const &) {
    // No signature for the other bracketing: keep this one.
  }
  return out;
}

// Bracketing a sum or a product the other way gives the same expression.
class grouping_independent final : public property {
public:
  explicit grouping_independent(sweep_environment const &env)
      : property("grouping_independent"), m_env(env) {}

  [[nodiscard]] verdict check(expression_recipe const &recipe,
                              library_value const &built) const override {
    auto const other_recipe = regrouped(recipe, m_env.sorts, {"add", "mul"});
    if (other_recipe == recipe)
      return verdict::pass();
    auto const other = m_env.builder.interpret(other_recipe);
    if (other == built)
      return verdict::pass();
    return verdict::fail(print(built) + " against " + print(other) + " from " +
                         other_recipe.to_string());
  }

private:
  sweep_environment const &m_env;
};

} // namespace numsim::tenscas::sweep

#endif // SWEEP_ORDER_PROPERTIES_H
