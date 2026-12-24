#ifndef SWEEP_RECONSTRUCTION_PROPERTY_H
#define SWEEP_RECONSTRUCTION_PROPERTY_H

#include "sweep_properties.h"

#include <numsim_cas/parser/parser.h>
#include <numsim_cas/parser/symbol_table.h>

#include <exception>

namespace numsim::cas::sweep {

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
      again = std::visit(
          [&](auto const &e) -> library_value { return parse_as(e, text); },
          built);
    } catch (std::exception const &error) {
      // The print stays with the error, so a gap can tell what was not read.
      return verdict::fail(text + " throws: " + error.what());
    }
    if (m_compare.same(built, again))
      return verdict::pass();
    return verdict::fail(text + " is read back as " + print(again));
  }

private:
  // The recipe's symbols with their facts, as the parser will resolve them.
  [[nodiscard]] parser::symbol_table symbols() const {
    parser::symbol_table table;
    for (auto const &[id, entry] : m_env.builder.leaves().scalars()) {
      auto s = table.get_or_declare_scalar(id);
      if (entry.assume)
        entry.assume(s);
    }
    for (auto const &[id, symbol] : m_env.builder.leaves().tensors())
      table.get_or_declare_tensor(id, symbol.get().rank(), symbol.get().dim());
    return table;
  }

  library_value parse_as(scalar_holder const &, std::string const &text) const {
    auto table = symbols();
    return parser::parse_scalar(text, table);
  }
  library_value parse_as(t2s_holder const &, std::string const &text) const {
    auto table = symbols();
    return parser::parse_t2s(text, table);
  }
  library_value parse_as(tensor_holder const &, std::string const &text) const {
    auto table = symbols();
    return parser::parse_tensor(text, table);
  }

  sweep_environment const &m_env;
  sameness const &m_compare;
};

} // namespace numsim::cas::sweep

#endif // SWEEP_RECONSTRUCTION_PROPERTY_H
