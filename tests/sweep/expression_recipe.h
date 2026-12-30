#ifndef SWEEP_EXPRESSION_RECIPE_H
#define SWEEP_EXPRESSION_RECIPE_H

#include <cstddef>
#include <string>
#include <vector>

namespace numsim::tenscas::sweep {

// What was asked for: an operation tag over sub-recipes, or a leaf id.
// Knows nothing of the library's nodes.
struct expression_recipe {
  std::string op;
  std::vector<expression_recipe> args;

  [[nodiscard]] bool is_leaf() const { return args.empty(); }

  [[nodiscard]] std::size_t size() const {
    std::size_t n = 1;
    for (auto const &a : args)
      n += a.size();
    return n;
  }

  [[nodiscard]] std::string to_string() const {
    if (is_leaf())
      return op;
    std::string s = op + "(";
    for (std::size_t i = 0; i < args.size(); ++i)
      s += (i ? ", " : "") + args[i].to_string();
    return s + ")";
  }

  friend bool operator==(expression_recipe const &,
                         expression_recipe const &) = default;
};

// One interpretation of a recipe; implementations share only the recipe.
template <class Result> class recipe_interpreter {
public:
  virtual ~recipe_interpreter() = default;
  [[nodiscard]] virtual Result
  interpret(expression_recipe const &recipe) const = 0;
};

} // namespace numsim::tenscas::sweep

#endif // SWEEP_EXPRESSION_RECIPE_H
