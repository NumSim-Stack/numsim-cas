#ifndef TENSOR_SPECTRAL_GUARD_H
#define TENSOR_SPECTRAL_GUARD_H

#include <numsim_cas/core/binary_op.h>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/tensor/isotropic_kind.h>
#include <numsim_cas/tensor/tensor_expression.h>

namespace numsim::cas {

// A spectral derivative T of the isotropic function f = kind at A, guarded as
// a whole: where an eigenvalue of A is outside dom f every entry is the
// policy's on_domain_error, else where one is at a pole of f or at the edge
// of dom f, where f' is unbounded (sqrt at 0), every entry goes through
// on_pole; elsewhere the value is T. A NaN eigenvalue gives NaN in
// every entry without asking the policy. Built by spectral_guard(); printed
// as T.
class tensor_spectral_guard final
    : public binary_op<tensor_node_base_t<tensor_spectral_guard>,
                       tensor_expression, tensor_expression> {
public:
  using base = binary_op<tensor_node_base_t<tensor_spectral_guard>,
                         tensor_expression, tensor_expression>;

  template <typename ExprT, typename ExprA>
  tensor_spectral_guard(ExprT &&value, ExprA &&arg, isotropic_kind kind)
      : base(std::forward<ExprT>(value), std::forward<ExprA>(arg),
             value.get().dim(), value.get().rank()),
        m_kind(kind) {
    if (this->expr_rhs().get().rank() != 2)
      throw invalid_expression_error(
          "tensor_spectral_guard: the spectral argument must be rank 2");
    if (auto const &space = this->expr_lhs().get().space())
      this->set_space(*space);
  }

  tensor_spectral_guard(tensor_spectral_guard const &e)
      : base(static_cast<base const &>(e)), m_kind(e.m_kind) {}
  tensor_spectral_guard(tensor_spectral_guard &&e) noexcept
      : base(std::move(static_cast<base &&>(e))), m_kind(e.m_kind) {}
  tensor_spectral_guard() = delete;
  ~tensor_spectral_guard() override = default;
  const tensor_spectral_guard &operator=(tensor_spectral_guard &&) = delete;

  [[nodiscard]] isotropic_kind kind() const noexcept { return m_kind; }

  [[nodiscard]] auto fields() const noexcept { return std::tie(m_kind); }

private:
  isotropic_kind m_kind;
};

} // namespace numsim::cas

#endif // TENSOR_SPECTRAL_GUARD_H
