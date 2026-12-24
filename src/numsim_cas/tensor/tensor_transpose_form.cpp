#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <algorithm>
#include <optional>

namespace numsim::cas::detail {

std::optional<expression_holder<tensor_expression>>
try_transpose_form(expression_holder<tensor_expression> const &expr) {
  if (is_same<tensor_negative>(expr))
    return -trans(expr.get<tensor_negative>().expr());
  if (is_same<tensor_scalar_mul>(expr)) {
    auto const &m = expr.get<tensor_scalar_mul>();
    return m.expr_lhs() * trans(m.expr_rhs());
  }
  if (is_same<tensor_to_scalar_with_tensor_mul>(expr)) {
    auto const &m = expr.get<tensor_to_scalar_with_tensor_mul>();
    return trans(m.expr_lhs()) * m.expr_rhs();
  }
  // the transpose of a matrix power is the power of the transpose
  if (is_same<tensor_pow>(expr)) {
    auto const &p = expr.get<tensor_pow>();
    return pow(trans(p.expr_lhs()), p.expr_rhs());
  }
  // trans(A*B*C) = trans(C)*trans(B)*trans(A) for a product of matrices; a
  // rank-2 product of other ranks has no such reversal.
  if (is_same<tensor_mul>(expr)) {
    auto const &factors = expr.get<tensor_mul>().data();
    if (factors.empty() ||
        !std::all_of(factors.begin(), factors.end(),
                     [](auto const &f) { return f.get().rank() == 2; }))
      return std::nullopt;
    auto product{trans(factors.back())};
    for (auto it = std::next(factors.rbegin()); it != factors.rend(); ++it)
      product = std::move(product) * trans(*it);
    return product;
  }
  return std::nullopt;
}

} // namespace numsim::cas::detail
