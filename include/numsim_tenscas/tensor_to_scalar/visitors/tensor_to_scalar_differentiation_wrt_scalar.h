#ifndef TENSOR_TO_SCALAR_DIFFERENTIATION_WRT_SCALAR_H
#define TENSOR_TO_SCALAR_DIFFERENTIATION_WRT_SCALAR_H

// Differentiates a tensor-to-scalar expression with respect to a
// SCALAR variable. Companion to tensor_differentiation_wrt_scalar
// (#275) and tensor_to_scalar_differentiation (which differentiates
// w.r.t. a tensor variable).
//
// Result type: tensor_to_scalar_expression. A scalar-valued
// quantity that may contain tensor invariants (trace, norm, det,
// dot) is naturally typed as t2s; pure-scalar results are wrapped
// via tensor_to_scalar_scalar_wrapper. Closes #285.
//
// Each node applies the chain/product rule, routing:
//   - a scalar coefficient's derivative through the existing
//     diff(scalar, scalar),
//   - a tensor sub-expression's scalar-derivative through #275's
//     diff(tensor, scalar),
//   - tensor reductions (trace, norm, dot, det) via their known
//     derivatives composed with the inner tensor's scalar
//     derivative.

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

// Forward declare the CPO this visitor implements.
expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_to_scalar_expression> const &,
           differentiation_variable<scalar_expression> const &);

// The same for an operand inside a running call.
expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_to_scalar_expression> const &,
           differentiation_variable<scalar_expression> const &,
           detail::derivative_memo &);

expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_expression> const &,
           differentiation_variable<scalar_expression> const &,
           detail::derivative_memo &);

class tensor_to_scalar_differentiation_wrt_scalar final
    : public tensor_to_scalar_visitor_const_t {
public:
  using tensor_holder_t = expression_holder<tensor_expression>;
  using t2s_holder_t = expression_holder<tensor_to_scalar_expression>;
  using scalar_holder_t = expression_holder<scalar_expression>;

  // Takes the checked variable, so a direct construction cannot skip the
  // symbol check of diff().
  explicit tensor_to_scalar_differentiation_wrt_scalar(
      differentiation_variable<scalar_expression> const &variable)
      : m_variable(variable), m_arg(variable.holder()) {}

  /// For an operand inside a running call, whose table it shares.
  tensor_to_scalar_differentiation_wrt_scalar(
      differentiation_variable<scalar_expression> const &variable,
      detail::derivative_memo &memo)
      : m_variable(variable), m_arg(variable.holder()), m_memo(memo) {}

  tensor_to_scalar_differentiation_wrt_scalar(
      tensor_to_scalar_differentiation_wrt_scalar const &) = delete;
  tensor_to_scalar_differentiation_wrt_scalar(
      tensor_to_scalar_differentiation_wrt_scalar &&) = delete;
  const tensor_to_scalar_differentiation_wrt_scalar &
  operator=(tensor_to_scalar_differentiation_wrt_scalar const &) = delete;

  [[nodiscard]] t2s_holder_t apply(t2s_holder_t const &expr);

  // All operator() declared here, defined in .cpp.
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
  void operator()(tensor_to_scalar_if_then_else const &visitable) override;

private:
  // dg * f'(g) for a hyperbolic node f(g).
  template <typename Node> void chain_rule(Node const &visitable);

  differentiation_variable<scalar_expression> const &m_variable;
  // apply() without the table.
  t2s_holder_t derive(t2s_holder_t const &expr);

  scalar_holder_t const &m_arg;
  // Finished derivatives of the running call.
  detail::memo_handle<detail::derivative_memo> m_memo;
  t2s_holder_t m_result;
  t2s_holder_t m_expr;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_DIFFERENTIATION_WRT_SCALAR_H
