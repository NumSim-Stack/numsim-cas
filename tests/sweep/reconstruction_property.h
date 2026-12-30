#ifndef SWEEP_RECONSTRUCTION_PROPERTY_H
#define SWEEP_RECONSTRUCTION_PROPERTY_H

#include "sweep_properties.h"

#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>

#include <exception>

namespace numsim::tenscas::sweep {

// In which sense an expression read back from its print is the same.
class sameness {
public:
  virtual ~sameness() = default;
  [[nodiscard]] virtual std::string name() const = 0;
  [[nodiscard]] virtual bool same(library_value const &built,
                                  library_value const &again) const = 0;
};

class same_print final : public sameness {
public:
  [[nodiscard]] std::string name() const override { return "print"; }
  [[nodiscard]] bool same(library_value const &built,
                          library_value const &again) const override {
    return print(built) == print(again);
  }
};

class same_expression final : public sameness {
public:
  [[nodiscard]] std::string name() const override { return "=="; }
  [[nodiscard]] bool same(library_value const &built,
                          library_value const &again) const override {
    return built == again;
  }
};

// The recipe's symbols with their facts, as the parser will resolve them.
inline parser::symbol_table recipe_symbols(library_leaves const &leaves) {
  parser::symbol_table table;
  for (auto const &[id, entry] : leaves.scalars()) {
    auto s = table.get_or_declare_scalar(id);
    if (entry.assume)
      entry.assume(s);
  }
  for (auto const &[id, symbol] : leaves.tensors())
    table.get_or_declare_tensor(id, symbol.get().rank(), symbol.get().dim());
  return table;
}

// The text parsed in the domain of built.
inline library_value read_back(library_value const &built,
                               std::string const &text,
                               parser::symbol_table &table) {
  return std::visit(
      [&]<class Holder>(Holder const &) -> library_value {
        if constexpr (std::is_same_v<Holder, scalar_holder>)
          return parser::parse_scalar(text, table);
        else if constexpr (std::is_same_v<Holder, t2s_holder>)
          return parser::parse_t2s(text, table);
        else
          return parser::parse_tensor(text, table);
      },
      built);
}

// Building an expression again from its own printed form gives the same
// expression.
class reconstruction_is_fixed_point final : public property {
public:
  reconstruction_is_fixed_point(sweep_environment const &env,
                                sameness const &compare)
      : property("reconstruction_is_fixed_point (" + compare.name() + ")"),
        m_env(env), m_compare(compare) {}

  [[nodiscard]] verdict check(expression_recipe const &,
                              library_value const &built) const override {
    auto const text = print(built);
    library_value again;
    try {
      auto table = recipe_symbols(m_env.builder.leaves());
      again = read_back(built, text, table);
    } catch (std::exception const &error) {
      // The print stays with the error, so a gap can tell what was not read.
      return verdict::fail(text + " throws: " + error.what());
    }
    if (m_compare.same(built, again))
      return verdict::pass();
    return verdict::fail(text + " is read back as " + print(again));
  }

private:
  sweep_environment const &m_env;
  sameness const &m_compare;
};

} // namespace numsim::tenscas::sweep

#endif // SWEEP_RECONSTRUCTION_PROPERTY_H
