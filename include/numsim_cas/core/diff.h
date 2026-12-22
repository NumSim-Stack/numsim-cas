#ifndef DIFF_H
#define DIFF_H

#include <type_traits>

#include <numsim_cas/core/differentiation_variable.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/tag_invoke.h>
#include <numsim_cas/numsim_cas_forward.h>

namespace numsim::cas::detail {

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
    require_valid(expr, "diff");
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

} // namespace numsim::cas::detail

namespace numsim::cas {
using detail::diff;
} // namespace numsim::cas

#endif // DIFF_H
