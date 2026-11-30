#ifndef TENSOR_SOLVE_H
#define TENSOR_SOLVE_H

#include <type_traits>

#include <numsim_cas/core/contains_expression.h>
#include <numsim_cas/core/solve.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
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

bool is_provably_nonzero(
    expression_holder<tensor_to_scalar_expression> const &expr);

// Drops the conditions that are provable. A solution that cannot be shown to
// share the unknown's algebraic properties and space is undecidable. A branch
// that is not exact proves nothing.
admissibility admit(expression_holder<tensor_expression> const &x,
                    solve_result<tensor_expression>::branch &branch,
                    bool exact);

// Solve expr == 0 for X; supports equations linear in X whose derivative is
// a scalar multiple of the identity.
solve_result<tensor_expression>
tag_invoke(detail::solve_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &expr,
           expression_holder<tensor_expression> const &x);

} // namespace numsim::cas

#endif // TENSOR_SOLVE_H
