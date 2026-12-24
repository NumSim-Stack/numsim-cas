#ifndef TENSOR_SOLVE_H
#define TENSOR_SOLVE_H

#include <numsim_cas/solve_result.h>
#include <numsim_cas/tensor/tensor_expression.h>

namespace numsim::cas {

class tensor_solver {
public:
  using expr_holder_t = expression_holder<tensor_expression>;

  tensor_solver(expr_holder_t const &expr, expr_holder_t const &x);

  solve_result<tensor_expression> solve() const;

private:
  expr_holder_t m_expr;
  expr_holder_t m_x;
};

// Solve expr == 0 for X: linear equations whose derivative is a multiple c of
// the identity, with the condition c != 0. A zero derivative is unsupported
// even for 0 = 0, since diff does not see X in a piecewise condition.
solve_result<tensor_expression>
solve(expression_holder<tensor_expression> const &expr,
      expression_holder<tensor_expression> const &x);

} // namespace numsim::cas

#endif // TENSOR_SOLVE_H
