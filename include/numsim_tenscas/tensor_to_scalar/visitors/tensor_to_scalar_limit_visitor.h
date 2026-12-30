#ifndef TENSOR_TO_SCALAR_LIMIT_VISITOR_H
#define TENSOR_TO_SCALAR_LIMIT_VISITOR_H

#include <numsim_tenscas/core/limit_algebra.h>
#include <numsim_tenscas/core/limit_memo.h>
#include <numsim_tenscas/core/limit_result.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_tenscas/tensor_to_scalar/operators/tensor_to_scalar_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_definitions.h>

namespace numsim::tenscas {

enum class dependency_mode { exact_match, tensor_dependency };

class tensor_to_scalar_limit_visitor final
    : public tensor_to_scalar_visitor_const_t,
      protected limit_algebra {
public:
  using t2s_holder_t = expression_holder<tensor_to_scalar_expression>;
  using tensor_holder_t = expression_holder<tensor_expression>;

  // Mode 1: exact sub-expression match (e.g., det(F) is the limit var)
  tensor_to_scalar_limit_visitor(t2s_holder_t const &limit_var,
                                 limit_target target);

  // Mode 2: any T2S expression depending on tensor F
  tensor_to_scalar_limit_visitor(tensor_holder_t const &tensor_var,
                                 limit_target target);

  limit_result apply(t2s_holder_t const &expr);
  // Number of nodes whose limit was evaluated, over all queries.
  [[nodiscard]] std::size_t node_evaluations() const {
    return m_memo.evaluations();
  }

  // T2S functions
  void operator()(tensor_trace const &) override;
  void operator()(tensor_dot const &) override;
  void operator()(tensor_det const &) override;
  void operator()(tensor_norm const &) override;
  void operator()(tensor_to_scalar_eigenvalue const &) override;
  void operator()(tensor_to_scalar_divided_difference const &) override;
  void operator()(tensor_inner_product_to_scalar const &) override;

  // Arithmetic
  void operator()(tensor_to_scalar_add const &) override;
  void operator()(tensor_to_scalar_mul const &) override;
  void operator()(tensor_to_scalar_negative const &) override;
  void operator()(tensor_to_scalar_pow const &) override;
  void operator()(tensor_to_scalar_log const &) override;
  void operator()(tensor_to_scalar_exp const &) override;
  void operator()(tensor_to_scalar_sqrt const &) override;
  void operator()(tensor_to_scalar_asinh const &) override;
  void operator()(tensor_to_scalar_acosh const &) override;
  void operator()(tensor_to_scalar_atanh const &) override;
  void operator()(tensor_to_scalar_hypot1 const &) override;
  void operator()(tensor_to_scalar_sinh const &) override;
  void operator()(tensor_to_scalar_cosh const &) override;
  void operator()(tensor_to_scalar_tanh const &) override;

  // Constants
  void operator()(tensor_to_scalar_zero const &) override;
  void operator()(tensor_to_scalar_one const &) override;
  void operator()(tensor_to_scalar_scalar_wrapper const &) override;

  // ─── if_then_else (#135 / #210) ─────────────────────────────────
  void operator()(tensor_to_scalar_if_then_else const &) override;

private:
  bool operand_depends(tensor_holder_t const &operand) const;
  struct limit_context;
  // sign of expr on the approach to the target, as limit_sign::near_target
  int sign_near_target(t2s_holder_t const &expr);
  bool vanishes_like_power(t2s_holder_t const &expr);

  dependency_mode m_mode;
  t2s_holder_t m_limit_var_t2s;
  tensor_holder_t m_tensor_var;
  limit_target m_target;
  limit_result m_result;
  limit_sign::memo m_memo;
};

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_LIMIT_VISITOR_H
