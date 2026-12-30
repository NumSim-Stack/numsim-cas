#ifndef SCALAR_H
#define SCALAR_H

#include <numsim_tenscas/core/symbol_base.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar final : public symbol_base<scalar_node_base_t<scalar>> {
public:
  using base_t = symbol_base<scalar_node_base_t<scalar>>;
  using expr_t = typename base_t::expr_t;

  explicit scalar(std::string const &name) : base_t(name) {}

  explicit scalar(scalar const &data) = delete;

  explicit scalar(scalar &&data) noexcept(false)
      : base_t(std::move(static_cast<base_t &&>(data))) {}

  // is_symbol() is inherited from symbol_base (returns true). No need to
  // re-override here; symbol_base is the single source of truth for the
  // Symbol classification.

  using base_t::operator=;

  const scalar &operator=(scalar const &data) {
    this->m_name = data.name();
    return *this;
  }

  const scalar &operator=(scalar &&data) noexcept(false) {
    this->m_name = detail::take_unless_operand(data, data.m_name);
    return *this;
  }
};

} // namespace numsim::tenscas

#endif // SCALAR_H
