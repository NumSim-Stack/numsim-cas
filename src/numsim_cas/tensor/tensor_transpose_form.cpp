#include <numsim_cas/functions.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <algorithm>
#include <optional>
#include <ranges>
#include <vector>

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
  // trans(A+B) = trans(A)+trans(B), joined as operator+ joins the transposed
  // terms in the order of the sum; the partial sum takes each in place.
  if (is_same<tensor_add>(expr)) {
    auto const &sum = expr.get<tensor_add>();
    expression_holder<tensor_expression> result;
    if (sum.coeff().is_valid())
      result = trans(sum.coeff());
    for (auto const &term : sum.symbol_map() | std::views::values)
      result += trans(term);
    if (!result.is_valid())
      return std::nullopt;
    return result;
  }
  // trans(inv(A)) = inv(trans(A))
  if (is_same<tensor_inv>(expr))
    return inv(trans(expr.get<tensor_inv>().expr()));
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

std::optional<bool> sum_transpose_parity(tensor_add const &a,
                                         tensor_add const &x) {
  // each term of a is the transpose of one term of x, all with one sign. It
  // builds trans(term) to look the partner up by key: one transpose and one
  // lookup per term, stopping at the first miss, so the cost stays linear.
  if (a.size() != x.size() || a.coeff().is_valid() != x.coeff().is_valid())
    return std::nullopt;
  std::optional<bool> parity;
  auto const holds = [&](expression_holder<tensor_expression> const &u,
                         auto const &in) {
    for (bool const negated : {false, true}) {
      if (parity && *parity != negated)
        continue;
      if (in(negated ? -u : u)) {
        parity = negated;
        return true;
      }
    }
    return false;
  };
  if (x.coeff().is_valid() &&
      !holds(trans(x.coeff()), [&](auto const &v) { return v == a.coeff(); }))
    return std::nullopt;
  for (auto const &term : x.symbol_map() | std::views::values)
    if (!holds(trans(term), [&](auto const &v) {
          return a.symbol_map().find(v) != a.symbol_map().end();
        }))
      return std::nullopt;
  return parity.value_or(false);
}

} // namespace numsim::cas::detail
