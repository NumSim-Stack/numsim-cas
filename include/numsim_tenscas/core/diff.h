#ifndef DIFF_H
#define DIFF_H

#include <type_traits>

#include <numsim_tenscas/core/differentiation_variable.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/node_memo.h>
#include <numsim_tenscas/core/tag_invoke.h>
#include <numsim_tenscas/numsim_tenscas_forward.h>

namespace numsim::tenscas::detail {

struct diff_fn {
  // explicit typed call; the variable is checked here, once for every pair
  template <class ExprBase, class ArgBase>
  constexpr auto operator()(std::type_identity<ExprBase>,
                            std::type_identity<ArgBase>,
                            expression_holder<ExprBase> const &expr,
                            expression_holder<ArgBase> const &arg) const
      -> tag_invoke_result_t<diff_fn, std::type_identity<ExprBase>,
                             std::type_identity<ArgBase>,
                             expression_holder<ExprBase> const &,
                             differentiation_variable<ArgBase> const &>
  requires tag_invocable<diff_fn, std::type_identity<ExprBase>,
                         std::type_identity<ArgBase>,
                         expression_holder<ExprBase> const &,
                         differentiation_variable<ArgBase> const &>

  {
    require_valid("diff", expr);
    differentiation_variable<ArgBase> const variable(arg);
    return tag_invoke(*this, std::type_identity<ExprBase>{},
                      std::type_identity<ArgBase>{}, expr, variable);
  }

  // ergonomic call: diff(expr, arg)
  template <class ExprBase, class ArgBase>
  constexpr auto operator()(expression_holder<ExprBase> const &expr,
                            expression_holder<ArgBase> const &arg) const
      -> decltype((*this)(std::type_identity<ExprBase>{},
                          std::type_identity<ArgBase>{}, expr, arg)) {
    return (*this)(std::type_identity<ExprBase>{},
                   std::type_identity<ArgBase>{}, expr, arg);
  }
};

inline constexpr diff_fn diff{};

// diff of an operand inside a running call: the visitors recurse with it, so
// that the whole call fills one table. Not part of the public diff object.
struct diff_operand_fn {
  template <class ExprBase, class ArgBase>
  auto operator()(expression_holder<ExprBase> const &expr,
                  differentiation_variable<ArgBase> const &variable,
                  derivative_memo &memo) const
      -> tag_invoke_result_t<
          diff_fn, std::type_identity<ExprBase>, std::type_identity<ArgBase>,
          expression_holder<ExprBase> const &,
          differentiation_variable<ArgBase> const &, derivative_memo &>
  requires tag_invocable<
      diff_fn, std::type_identity<ExprBase>, std::type_identity<ArgBase>,
      expression_holder<ExprBase> const &,
      differentiation_variable<ArgBase> const &, derivative_memo &>
  {
    require_valid("diff", expr);
    return tag_invoke(diff_fn{}, std::type_identity<ExprBase>{},
                      std::type_identity<ArgBase>{}, expr, variable, memo);
  }
};

inline constexpr diff_operand_fn diff_operand{};

} // namespace numsim::tenscas::detail

namespace numsim::tenscas {
using detail::diff;
} // namespace numsim::tenscas

#endif // DIFF_H
