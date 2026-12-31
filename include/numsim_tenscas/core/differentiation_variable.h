#ifndef DIFFERENTIATION_VARIABLE_H
#define DIFFERENTIATION_VARIABLE_H

#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/require_valid.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <string>

namespace numsim::tenscas {

// The variable of a derivative. Only a symbol (named variable) qualifies:
// the derivative with respect to a compound or a constant is not defined,
// so construction throws instead of letting diff answer 0.
template <class Domain> class differentiation_variable {
public:
  using holder_t = expression_holder<Domain>;

  explicit differentiation_variable(holder_t const &variable)
      : m_variable(variable) {
    require_valid("diff", m_variable);
    if (!m_variable.get().is_symbol())
      throw invalid_expression_error(
          "diff: the variable must be a symbol (named variable), got '" +
          printed() + "'");
  }

  [[nodiscard]] holder_t const &holder() const noexcept { return m_variable; }

private:
  // The domain's own to_string, found by argument-dependent lookup.
  [[nodiscard]] std::string printed() const {
    holder_t copy{m_variable};
    return to_string(copy);
  }

  holder_t m_variable;
};

} // namespace numsim::tenscas

#endif // DIFFERENTIATION_VARIABLE_H
