#include <numsim_tenscas/core/holds_nonfinite.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>

#include <cstddef>
#include <optional>
#include <ranges>
#include <utility>

namespace numsim::tenscas::detail_ip {

std::optional<ProjKind>
left_projection_kind(expression_holder<tensor_expression> const &lhs,
                     sequence const &lhs_indices, sequence const &rhs_indices) {
  // sequence stores its indices 0-based: {3, 4} is (2, 3); no temporary
  // sequence is built
  auto const pair = [](sequence const &s, std::size_t a, std::size_t b) {
    return s.size() == 2 && s[0] == a && s[1] == b;
  };
  if (!is_same<tensor_projector>(lhs) || !pair(lhs_indices, 2, 3) ||
      !pair(rhs_indices, 0, 1))
    return std::nullopt;
  auto const &proj = lhs.get<tensor_projector>();
  if (proj.acts_on_rank() != 2)
    return std::nullopt;
  auto const kind = classify(proj);
  if (kind == ProjKind::Other)
    return std::nullopt;
  return kind;
}

expression_holder<tensor_expression>
projection(ProjKind kind, expression_holder<tensor_expression> const &x) {
  if (x.get().rank() != 2) {
    auto const d = x.get().dim();
    auto const p = kind == ProjKind::Sym    ? P_sym(d)
                   : kind == ProjKind::Skew ? P_skew(d)
                   : kind == ProjKind::Vol  ? P_vol(d)
                                            : P_devi(d);
    return inner_product(p, sequence{3, 4}, x, sequence{1, 2});
  }
  switch (kind) {
  case ProjKind::Sym:
    return sym(x);
  case ProjKind::Skew:
    return skew(x);
  case ProjKind::Vol:
    return vol(x);
  case ProjKind::Dev:
    return dev(x);
  default:
    std::unreachable();
  }
}

/// If RHS is a rank-2 projector and both index sets are {1,2},
/// normalize X:{1,2} P:{1,2} → sym/dev/vol/skew(X).
std::optional<expression_holder<tensor_expression>>
try_normalize_reversed_projector(
    expression_holder<tensor_expression> const &lhs,
    sequence const &lhs_indices,
    expression_holder<tensor_expression> const &rhs,
    sequence const &rhs_indices) {
  if (!is_same<tensor_projector>(rhs))
    return std::nullopt;
  if (lhs.get().rank() != 2)
    return std::nullopt;
  auto const &proj = rhs.get<tensor_projector>();
  if (proj.acts_on_rank() != 2)
    return std::nullopt;
  if (lhs_indices != sequence{1, 2} || rhs_indices != sequence{1, 2})
    return std::nullopt;
  auto const kind = classify(proj);
  if (kind == ProjKind::Other)
    return std::nullopt;
  return projection(kind, lhs);
}

std::optional<expression_holder<tensor_expression>>
try_distribute_projector(expression_holder<tensor_expression> const &lhs,
                         sequence const &lhs_indices,
                         expression_holder<tensor_expression> const &rhs,
                         sequence const &rhs_indices) {
  if (!is_same<tensor_add>(rhs))
    return std::nullopt;
  auto const kind = left_projection_kind(lhs, lhs_indices, rhs_indices);
  if (!kind)
    return std::nullopt;
  auto const &sum = rhs.get<tensor_add>();
  // A term in a subspace that a projection annihilates would drop with its
  // domain (#607): such a sum is projected as a whole, by every projection.
  auto const in_subspace = [](expression_holder<tensor_expression> const &t) {
    if (t.get().rank() != 2)
      return false;
    auto const *bare = &t;
    while (true) {
      if (auto const *n = detail::as<tensor_negative>(*bare))
        bare = &n->expr();
      else if (auto const *m = detail::as<tensor_scalar_mul>(*bare))
        bare = &m->expr_rhs();
      else
        break;
    }
    if (is_same<identity_tensor>(*bare))
      return true;
    auto const &sp = tensor_facts(t).space;
    return sp && classify_space(*sp) != ProjKind::Other;
  };
  if (sum.coeff().is_valid() && in_subspace(sum.coeff()))
    return std::nullopt;
  for (auto const &term : sum.symbol_map() | std::views::values)
    if (in_subspace(term))
      return std::nullopt;
  // joined as operator+ joins the projected terms in the order of the sum,
  // as trans(A+B) is
  expression_holder<tensor_expression> result;
  auto const take = [&result](expression_holder<tensor_expression> t) {
    result =
        result.is_valid() ? std::move(result) + std::move(t) : std::move(t);
  };
  if (sum.coeff().is_valid())
    take(projection(*kind, sum.coeff()));
  for (auto const &term : sum.symbol_map() | std::views::values)
    take(projection(*kind, term));
  // a number the projected terms overflow to as they join would turn a zero
  // entry into NaN, as a factor moved out of a product would
  if (!result.is_valid() ||
      (detail::holds_nonfinite(result) && !detail::holds_nonfinite(rhs)))
    return std::nullopt;
  return result;
}

} // namespace numsim::tenscas::detail_ip
