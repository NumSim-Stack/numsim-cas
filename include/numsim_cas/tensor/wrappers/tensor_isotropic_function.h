#ifndef TENSOR_ISOTROPIC_FUNCTION_H
#define TENSOR_ISOTROPIC_FUNCTION_H

#include <cstddef>
#include <limits>

#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/unary_op.h>
#include <numsim_cas/tensor/isotropic_kind.h>
#include <numsim_cas/tensor/tensor_expression.h>

namespace numsim::cas {

// The Nth Frechet derivative of f(sym(A)), with output rank 2 + 2N.
// Output indices come first, followed by N symmetric direction pairs.
// Keeping the order in one node permits native evaluation without expanding
// eigenprojectors, including at repeated eigenvalues.
class tensor_isotropic_function final
    : public unary_op<tensor_node_base_t<tensor_isotropic_function>> {
public:
  using base = unary_op<tensor_node_base_t<tensor_isotropic_function>>;

  template <typename Expr>
  tensor_isotropic_function(Expr &&e, isotropic_kind kind,
                            std::size_t derivative_order = 0)
      : base(std::forward<Expr>(e), e.get().dim(),
             result_rank(derivative_order)),
        m_kind(kind), m_derivative_order(derivative_order) {
    if (this->expr().get().rank() != 2)
      throw invalid_expression_error(
          "tensor_isotropic_function: input must be a rank-2 tensor");
    // f(A) is symmetric when A is (it is evaluated on sym(A)).
    if (m_derivative_order == 0)
      this->set_space({Symmetric{}, AnyTraceTag{}});
  }

  tensor_isotropic_function(tensor_isotropic_function const &e)
      : base(static_cast<base const &>(e)), m_kind(e.m_kind),
        m_derivative_order(e.m_derivative_order) {}
  tensor_isotropic_function(tensor_isotropic_function &&e) noexcept
      : base(std::move(static_cast<base &&>(e))), m_kind(e.m_kind),
        m_derivative_order(e.m_derivative_order) {}
  tensor_isotropic_function() = delete;
  ~tensor_isotropic_function() override = default;
  const tensor_isotropic_function &
  operator=(tensor_isotropic_function &&) = delete;

  [[nodiscard]] isotropic_kind kind() const noexcept { return m_kind; }

  [[nodiscard]] std::size_t derivative_order() const noexcept {
    return m_derivative_order;
  }

  friend bool operator==(tensor_isotropic_function const &a,
                         tensor_isotropic_function const &b) {
    return a.m_kind == b.m_kind &&
           a.m_derivative_order == b.m_derivative_order && a.expr() == b.expr();
  }

  friend bool operator<(tensor_isotropic_function const &a,
                        tensor_isotropic_function const &b) {
    if (a.hash_value() != b.hash_value())
      return a.hash_value() < b.hash_value();
    if (a.m_kind != b.m_kind)
      return a.m_kind < b.m_kind;
    if (a.m_derivative_order != b.m_derivative_order)
      return a.m_derivative_order < b.m_derivative_order;
    return a.expr() < b.expr();
  }

protected:
  void update_hash_value() const override {
    this->m_hash_value = 0;
    hash_combine(this->m_hash_value, this->get_id());
    if (this->expr().is_valid())
      hash_combine(this->m_hash_value, this->expr().get().hash_value());
    hash_combine(this->m_hash_value, static_cast<std::size_t>(m_kind));
    hash_combine(this->m_hash_value, m_derivative_order);
  }

private:
  static std::size_t result_rank(std::size_t order) {
    if (order > (std::numeric_limits<std::size_t>::max() - 2) / 2)
      throw invalid_expression_error(
          "isotropic derivative order overflows rank");
    return 2 + 2 * order;
  }

  isotropic_kind m_kind;
  std::size_t m_derivative_order;
};

} // namespace numsim::cas

#endif // TENSOR_ISOTROPIC_FUNCTION_H
