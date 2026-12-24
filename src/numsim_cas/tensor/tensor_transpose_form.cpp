#include <numsim_cas/functions.h>
#include <numsim_cas/tensor/simplifier/tensor_simplifier_add.h>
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
  // terms in the order of the sum. Only steps on a one-term partial sum fold a
  // projector pair or mark a transpose pair; later steps only insert.
  if (is_same<tensor_add>(expr)) {
    auto const &sum = expr.get<tensor_add>();
    std::vector<expression_holder<tensor_expression>> terms;
    terms.reserve(sum.size() + 1);
    if (sum.coeff().is_valid())
      terms.push_back(trans(sum.coeff()));
    for (auto const &term : sum.symbol_map() | std::views::values)
      terms.push_back(trans(term));
    if (terms.empty())
      return std::nullopt;
    auto const is_sum = [](expression_holder<tensor_expression> const &e) {
      return is_same<tensor_add>(e) ||
             (is_same<tensor_negative>(e) &&
              is_same<tensor_add>(e.get<tensor_negative>().expr()));
    };
    auto it = terms.begin();
    auto partial{std::move(*it++)};
    while (it != terms.end() && !is_sum(partial))
      partial = std::move(partial) + std::move(*it++);
    if (it == terms.end())
      return partial;
    // on a sum, operator+ inserts each term, so they join one tree here
    auto result{make_empty_like(sum)};
    auto &tree{result.get<tensor_add>()};
    auto const is_zero = [](expression_holder<tensor_expression> const &e) {
      return is_same<tensor_zero>(e);
    };
    add_insert_signed(tree, std::move(partial), is_zero);
    for (; it != terms.end(); ++it)
      add_insert_signed(tree, std::move(*it), is_zero);
    return cas::simplifier::tensor_detail::finish_sum(std::move(result));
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
