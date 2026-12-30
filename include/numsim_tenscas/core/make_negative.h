#ifndef MAKE_NEGATIVE_H
#define MAKE_NEGATIVE_H

#include <type_traits>

#include <numsim_tenscas/core/require_valid.h>
#include <numsim_tenscas/core/tag_invoke.h>
#include <numsim_tenscas/numsim_tenscas_forward.h>

namespace numsim::tenscas::detail {

struct neg_fn {
  template <class ExprBase>
  constexpr auto operator()(expression_holder<ExprBase> const &e) const
      -> tag_invoke_result_t<neg_fn, std::type_identity<ExprBase>,
                             expression_holder<ExprBase> const &>
  requires tag_invocable<neg_fn, std::type_identity<ExprBase>,
                         expression_holder<ExprBase> const &>
  {
    require_valid("operator-", e);
    return tag_invoke(*this, std::type_identity<ExprBase>{}, e);
  }
};

inline constexpr neg_fn neg{};

} // namespace numsim::tenscas::detail

#endif // MAKE_NEGATIVE_H
