#ifndef SOLVE_H
#define SOLVE_H

#include <type_traits>
#include <utility>
#include <vector>

#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/domain_traits.h>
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
  if constexpr (requires { is_provably_nonzero(residual); }) {
    if (is_provably_nonzero(residual))
      return solve_status::no_solution;
  }
  return solve_status::independent;
}

// Dispatches on (equation, unknown) via tag_invoke, like diff. The overload
// only sees an equation that contains the unknown. `contains_expression` and
// `admit`, which matches a branch against the unknown's assumptions, are found
// by ADL and come with the domain's solve header.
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

    result found = tag_invoke(*this, std::type_identity<ExprBase>{},
                              std::type_identity<ArgBase>{}, expr, x);
    if (found.status() != solve_status::solved)
      return found;

    std::vector<typename result::branch> kept;
    for (auto branch : found.branches()) {
      switch (admit(x, branch)) {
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
      return result::without_solution(solve_status::no_solution);
    return result::solved(std::move(kept));
  }
};

inline constexpr solve_fn solve{};

} // namespace detail

using detail::solve;

} // namespace numsim::cas

#endif // SOLVE_H
