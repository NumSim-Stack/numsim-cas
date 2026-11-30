#ifndef SOLVE_H
#define SOLVE_H

#include <type_traits>
#include <utility>
#include <vector>

#include <numsim_cas/core/any_number.h>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/exact_literals.h>
#include <numsim_cas/core/solve_result.h>
#include <numsim_cas/core/tag_invoke.h>

namespace numsim::cas {

// Whether a solution satisfies the assumptions of the unknown.
enum class admissibility { admissible, inadmissible, undecidable };

namespace detail {

// Status of an equation the unknown does not occur in. A domain that can
// prove a value nonzero provides is_provably_nonzero.
template <class ExprBase>
solve_status residual_status(expression_holder<ExprBase> const &residual) {
  using traits = domain_traits<ExprBase>;
  if (is_same<typename traits::zero_type>(residual))
    return solve_status::all_values;
  if (auto value = traits::try_numeric(residual);
      value && *value == scalar_number{0})
    return solve_status::all_values;
  if (any_number(residual, is_non_finite))
    return solve_status::independent;
  if constexpr (requires { is_provably_nonzero(residual); }) {
    if (is_provably_nonzero(residual))
      return solve_status::no_solution;
  }
  return solve_status::independent;
}

// Dispatches on (equation, unknown) via tag_invoke, like diff. The overload
// only sees an equation that contains the unknown. `contains_expression` and
// `admit`, which matches a branch against the unknown's assumptions, are found
// by ADL and come with the domain's solve header, as does is_provably_nonzero
// for the domain of the conditions.
//
// Double literals are read as exact decimals. If one does not fit, or exact
// arithmetic overflows, nothing is proven: conditions stay on the branches, and
// any other outcome, or a result that rounding may have made, is unsupported.
struct solve_fn {
  template <class ExprBase, class ArgBase>
  requires tag_invocable<
      solve_fn, std::type_identity<ExprBase>, std::type_identity<ArgBase>,
      expression_holder<ExprBase> const &, expression_holder<ArgBase> const &>
  [[nodiscard]] auto operator()(expression_holder<ExprBase> const &expr,
                                expression_holder<ArgBase> const &x) const {
    using result = tag_invoke_result_t<solve_fn, std::type_identity<ExprBase>,
                                       std::type_identity<ArgBase>,
                                       expression_holder<ExprBase> const &,
                                       expression_holder<ArgBase> const &>;
    if (!expr.is_valid() || !x.is_valid())
      throw invalid_expression_error("solve: invalid expression");

    if (!contains_expression(expr, x))
      return result::without_solution(residual_status(expr));
    if (any_number(expr, is_non_finite))
      return result::without_solution(solve_status::unsupported);

    exactness_scope const scope;
    auto const equation = with_exact_literals(expr);
    auto const unknown = with_exact_literals(x);
    bool const exact_equation = !any_number(equation, is_inexact);
    auto const is_exact = [&] { return exact_equation && !scope.lost(); };
    // written so that a NaN is not reliable
    auto const is_reliable = [&] {
      return is_exact() || scope.error_growth() <= 1e6;
    };

    if (!contains_expression(equation, unknown))
      return result::without_solution(is_exact() ? residual_status(equation)
                                                 : solve_status::unsupported);

    result found = tag_invoke(*this, std::type_identity<ExprBase>{},
                              std::type_identity<ArgBase>{}, equation, unknown);
    if (!is_exact() &&
        (found.status() != solve_status::solved || !is_reliable()))
      return result::without_solution(solve_status::unsupported);
    if (found.status() != solve_status::solved)
      return found;

    // The branches are exhaustive only where their nonzero conditions hold.
    bool exhaustive = true;
    std::vector<typename result::branch> kept;
    for (auto branch : found.branches()) {
      if (any_number(branch.value, is_non_finite))
        return result::without_solution(solve_status::unsupported);
      for (auto const &c : branch.conditions)
        exhaustive &=
            c.kind != condition_kind::nonzero || is_provably_nonzero(c.expr);
      switch (admit(unknown, branch, is_exact())) {
      case admissibility::admissible:
        kept.push_back(std::move(branch));
        break;
      case admissibility::inadmissible:
        break;
      case admissibility::undecidable:
        return result::without_solution(solve_status::unsupported);
      }
    }
    if (kept.empty())
      return result::without_solution(exhaustive ? solve_status::no_solution
                                                 : solve_status::unsupported);
    return result::solved(std::move(kept));
  }
};

inline constexpr solve_fn solve{};

} // namespace detail

using detail::solve;

} // namespace numsim::cas

#endif // SOLVE_H
