#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>

#include <optional>

namespace numsim::tenscas::detail_ip {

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
  auto kind = classify(proj);
  switch (kind) {
  case ProjKind::Sym:
    return sym(lhs);
  case ProjKind::Skew:
    return skew(lhs);
  case ProjKind::Vol:
    return vol(lhs);
  case ProjKind::Dev:
    return dev(lhs);
  default:
    return std::nullopt;
  }
}

} // namespace numsim::tenscas::detail_ip
