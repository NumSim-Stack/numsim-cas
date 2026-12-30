#ifndef SCALAR_NAMED_EXPRESSION_H
#define SCALAR_NAMED_EXPRESSION_H

#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_named_expression final
    : public unary_op<scalar_node_base_t<scalar_named_expression>> {
public:
  using base = unary_op<scalar_node_base_t<scalar_named_expression>>;
  using base::base;
  using expression = expression_holder<typename base::expr_t>;

  scalar_named_expression() : base(), m_name() {}
  scalar_named_expression(std::string const &name, expression &&expr)
      : base(std::move(expr)), m_name(name) {}
  scalar_named_expression(std::string const &name, expression const &expr)
      : base(expr), m_name(name) {}
  scalar_named_expression(scalar_named_expression const &) = default;
  // Copies the name of a source that is an operand; its parents read it.
  scalar_named_expression(scalar_named_expression &&data) noexcept(false)
      : base(static_cast<base &&>(data)),
        m_name(detail::take_unless_operand(data, data.m_name)) {}

  const auto &name() const { return m_name; }

  [[nodiscard]] auto fields() const noexcept { return std::tie(m_name); }

private:
  std::string m_name;
};
} // namespace numsim::tenscas

#endif // SCALAR_NAMED_EXPRESSION_H
