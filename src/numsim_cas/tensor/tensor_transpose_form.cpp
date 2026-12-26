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

namespace {
using holder = expression_holder<tensor_expression>;

// Levels of operands transpose_key reads; below them it keeps the node type.
constexpr int transpose_key_levels{4};

hash_t transpose_key(holder const &e, int levels) {
  // transpose_parity drops the signs, and pairs trans(X) with X
  auto const *p = &e;
  while (true) {
    if (auto const *n = as<tensor_negative>(*p))
      p = &n->expr();
    else if (is_transpose_node(*p))
      p = &p->get<permute_indices_wrapper>().expr();
    else
      break;
  }
  hash_t seed = p->get().id();
  if (levels == 0)
    return seed;
  // one case per operand_transpose_parity rule: the operands it requires to
  // be equal enter by hash, the ones it pairs by their own key
  if (auto const *m = as<tensor_scalar_mul>(*p)) {
    hash_combine(seed, m->expr_lhs().get().hash_value());
    hash_combine(seed, transpose_key(m->expr_rhs(), levels - 1));
  } else if (auto const *g = as<tensor_to_scalar_with_tensor_mul>(*p)) {
    hash_combine(seed, g->expr_rhs().get().hash_value());
    hash_combine(seed, transpose_key(g->expr_lhs(), levels - 1));
  } else if (auto const *w = as<tensor_pow>(*p)) {
    hash_combine(seed, w->expr_rhs().get().hash_value());
    hash_combine(seed, transpose_key(w->expr_lhs(), levels - 1));
  } else if (auto const *i = as<tensor_inv>(*p)) {
    hash_combine(seed, transpose_key(i->expr(), levels - 1));
  } else if (auto const *f = as<tensor_mul>(*p)) {
    // trans() reverses the factors: a sum of their keys keeps no order
    hash_t factors{0};
    for (auto const &factor : f->data())
      factors += transpose_key(factor, levels - 1);
    hash_combine(seed, f->data().size());
    hash_combine(seed, factors);
  } else if (auto const *s = as<tensor_add>(*p)) {
    hash_combine(seed, s->size());
    hash_combine(seed, s->coeff().is_valid());
  } else {
    // any other node pairs only with itself
    hash_combine(seed, p->get().hash_value());
  }
  return seed;
}
} // namespace

hash_t transpose_key(holder const &e) {
  return transpose_key(e, transpose_key_levels);
}

std::optional<bool> sum_transpose_parity(tensor_add const &a,
                                         tensor_add const &x) {
  // each term of a is the transpose of one term of x, all with one sign. The
  // terms of a are bucketed by transpose_key, so the cost stays linear.
  if (a.size() != x.size() || a.coeff().is_valid() != x.coeff().is_valid())
    return std::nullopt;
  std::optional<bool> parity;
  if (x.coeff().is_valid()) {
    parity = transpose_parity(a.coeff(), x.coeff());
    if (!parity)
      return std::nullopt;
  }
  transpose_buckets terms;
  terms.reserve(a.size());
  for (auto const &term : a.symbol_map() | std::views::values)
    terms.emplace(transpose_key(term), &term);
  for (auto const &term : x.symbol_map() | std::views::values) {
    auto const partner =
        transpose_partner(terms, term, [&](holder const &, bool p) {
          return !parity || *parity == p;
        });
    if (!partner)
      return std::nullopt;
    parity = partner->second;
  }
  return parity.value_or(false);
}

} // namespace numsim::cas::detail
