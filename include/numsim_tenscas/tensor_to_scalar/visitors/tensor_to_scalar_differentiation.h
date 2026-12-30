#ifndef TENSOR_TO_SCALAR_DIFFERENTIATION_H
#define TENSOR_TO_SCALAR_DIFFERENTIATION_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor/tensor_zero.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

// Forward declare the diff CPOs used recursively
expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &,
           differentiation_variable<tensor_expression> const &);

expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_to_scalar_expression> const &,
           differentiation_variable<tensor_expression> const &);

// The same for an operand inside a running call.
expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &,
           differentiation_variable<tensor_expression> const &,
           detail::derivative_memo &);

expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_to_scalar_expression> const &,
           differentiation_variable<tensor_expression> const &,
           detail::derivative_memo &);

} // namespace numsim::tenscas

namespace numsim::tenscas {

class tensor_to_scalar_differentiation final
    : public tensor_to_scalar_visitor_const_t {
public:
  using tensor_holder_t = expression_holder<tensor_expression>;
  using t2s_holder_t = expression_holder<tensor_to_scalar_expression>;

  // Takes the checked variable, so a direct construction cannot skip the
  // symbol check of diff().
  explicit tensor_to_scalar_differentiation(
      differentiation_variable<tensor_expression> const &variable)
      : m_variable(variable), m_arg(variable.holder()) {
    init();
  }

  /// For an operand inside a running call, whose table it shares.
  tensor_to_scalar_differentiation(
      differentiation_variable<tensor_expression> const &variable,
      detail::derivative_memo &memo)
      : m_variable(variable), m_arg(variable.holder()), m_memo(memo) {
    init();
  }

  tensor_to_scalar_differentiation(tensor_to_scalar_differentiation const &) =
      delete;
  tensor_to_scalar_differentiation(tensor_to_scalar_differentiation &&) =
      delete;
  const tensor_to_scalar_differentiation &
  operator=(tensor_to_scalar_differentiation const &) = delete;

  [[nodiscard]] tensor_holder_t apply(t2s_holder_t const &expr) {
    return m_memo->result<tensor_expression>(expr, [&]() -> tensor_holder_t {
      m_result = tensor_holder_t{};
      if (expr.is_valid()) {
        m_expr = expr;
        expr.get<tensor_to_scalar_visitable_t>().accept(*this);
      }
      if (!m_result.is_valid()) {
        return make_expression<tensor_zero>(m_dim, m_rank_arg);
      }
      return m_result;
    });
  }

  // All operator() methods declared here, defined in .cpp
  void operator()(tensor_to_scalar_zero const &visitable) override;
  void operator()(tensor_to_scalar_one const &visitable) override;
  void operator()(tensor_to_scalar_scalar_wrapper const &visitable) override;
  void operator()(tensor_to_scalar_negative const &visitable) override;
  void operator()(tensor_to_scalar_add const &visitable) override;
  void operator()(tensor_to_scalar_mul const &visitable) override;
  void operator()(tensor_to_scalar_pow const &visitable) override;
  void operator()(tensor_to_scalar_log const &visitable) override;
  void operator()(tensor_to_scalar_exp const &visitable) override;
  void operator()(tensor_to_scalar_sqrt const &visitable) override;
  void operator()(tensor_to_scalar_asinh const &visitable) override;
  void operator()(tensor_to_scalar_acosh const &visitable) override;
  void operator()(tensor_to_scalar_atanh const &visitable) override;
  void operator()(tensor_to_scalar_hypot1 const &visitable) override;
  void operator()(tensor_to_scalar_sinh const &visitable) override;
  void operator()(tensor_to_scalar_cosh const &visitable) override;
  void operator()(tensor_to_scalar_tanh const &visitable) override;
  void operator()(tensor_trace const &visitable) override;
  void operator()(tensor_dot const &visitable) override;
  void operator()(tensor_norm const &visitable) override;
  void operator()(tensor_det const &visitable) override;
  void operator()(tensor_to_scalar_eigenvalue const &visitable) override;
  void
  operator()(tensor_to_scalar_divided_difference const &visitable) override;
  void operator()(tensor_inner_product_to_scalar const &visitable) override;

  // ─── if_then_else (#135 / #210) ─────────────────────────────────
  void operator()(tensor_to_scalar_if_then_else const &visitable) override;

private:
  // dg * f'(g) for a hyperbolic node f(g).
  template <typename Node> void chain_rule(Node const &visitable);

  void init() {
    m_dim = m_arg.get().dim();
    m_rank_arg = m_arg.get().rank();
    m_I = make_expression<identity_tensor>(m_dim, std::size_t{2});
  }

  differentiation_variable<tensor_expression> const &m_variable;
  tensor_holder_t const &m_arg;
  // Finished derivatives of the running call.
  detail::memo_handle<detail::derivative_memo> m_memo;
  std::size_t m_dim{0};
  std::size_t m_rank_arg{0};
  tensor_holder_t m_result;
  t2s_holder_t m_expr;
  tensor_holder_t m_I;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_DIFFERENTIATION_H
