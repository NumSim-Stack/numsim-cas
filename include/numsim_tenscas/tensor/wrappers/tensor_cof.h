#ifndef TENSOR_COF_H
#define TENSOR_COF_H

#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/core/unary_op.h>
#include <numsim_tenscas/tensor/tensor_expression.h>

namespace numsim::tenscas {

// The cofactor matrix cof(A) = det(A) A^{-T} of a rank-2 tensor, as a
// polynomial in the entries of A: defined at every A, singular ones included.
// Built by cof(); the derivative of det(A) is cof(A).
class tensor_cof final : public unary_op<tensor_node_base_t<tensor_cof>> {
public:
  using base = unary_op<tensor_node_base_t<tensor_cof>>;

  template <typename Expr>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  explicit tensor_cof(Expr &&_expr)
      : base(std::forward<Expr>(_expr), _expr.get().dim(), _expr.get().rank()) {
    if (this->rank() != 2)
      throw invalid_expression_error(
          "tensor_cof: only rank-2 tensors are supported (got rank " +
          std::to_string(this->rank()) + ")");
  }
};

} // namespace numsim::tenscas

#endif // TENSOR_COF_H
