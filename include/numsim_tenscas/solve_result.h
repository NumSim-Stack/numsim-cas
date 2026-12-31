#ifndef NUMSIM_TENSCAS_SOLVE_RESULT_H
#define NUMSIM_TENSCAS_SOLVE_RESULT_H

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

namespace numsim::tenscas {

// A root holds only where `expr != 0`.
template <class CondDomain> struct nonzero_condition {
  expression_holder<CondDomain> expr;
};

// A root is real only where `expr >= 0`.
template <class CondDomain> struct nonnegative_condition {
  expression_holder<CondDomain> expr;
};

// More kinds of condition may be added; prefer get_if to exhaustive visits.
template <class CondDomain>
using solve_condition = std::variant<nonzero_condition<CondDomain>,
                                     nonnegative_condition<CondDomain>>;

// Conditions are scalar for a scalar unknown and tensor-to-scalar otherwise.
template <class ExprBase> struct solve_condition_domain {
  using type = tensor_to_scalar_expression;
};
template <> struct solve_condition_domain<scalar_expression> {
  using type = scalar_expression;
};
template <class ExprBase>
using solve_condition_domain_t =
    typename solve_condition_domain<ExprBase>::type;

// A root and the conditions on the other symbols under which it is a real
// solution. Without conditions it is one wherever the equation is defined.
template <class ExprBase> struct solve_branch {
  using condition_type = solve_condition<solve_condition_domain_t<ExprBase>>;
  expression_holder<ExprBase> root;
  std::vector<condition_type> conditions;
};

// The roots found. An empty list means there is no real solution.
template <class ExprBase> struct solve_roots {
  std::vector<solve_branch<ExprBase>> branches;
};

// Every value of the unknown solves the equation: it is identically zero.
struct solve_all_values {};

// The unknown does not occur, and whether the rest is zero is not known.
struct solve_independent {};

// solve has no method for this equation; `reason` says why.
struct solve_unsupported {
  std::string reason;
};

// What solve(expr, x) found for expr == 0. Test with is<T>(), read with
// get<T>() (std::bad_variant_access on another outcome), or roots(). More
// outcomes may be added; a std::visit over outcome() should have a fallback.
template <class ExprBase> class solve_result {
public:
  using branch_type = solve_branch<ExprBase>;
  using outcome_type = std::variant<solve_roots<ExprBase>, solve_all_values,
                                    solve_independent, solve_unsupported>;

  solve_result(solve_roots<ExprBase> roots) : m_outcome(std::move(roots)) {}
  solve_result(solve_all_values all) : m_outcome(all) {}
  solve_result(solve_independent independent) : m_outcome(independent) {}
  solve_result(solve_unsupported refused) : m_outcome(std::move(refused)) {}

  template <class T> [[nodiscard]] bool is() const noexcept {
    return std::holds_alternative<T>(m_outcome);
  }

  template <class T> [[nodiscard]] T const &get() const & {
    return std::get<T>(m_outcome);
  }
  template <class T> [[nodiscard]] T get() && {
    return std::get<T>(std::move(m_outcome));
  }

  [[nodiscard]] outcome_type const &outcome() const & noexcept {
    return m_outcome;
  }
  [[nodiscard]] outcome_type outcome() && { return std::move(m_outcome); }

  // True when there is a list of roots, also an empty one.
  [[nodiscard]] bool solved() const noexcept {
    return is<solve_roots<ExprBase>>();
  }

  // True when the equation provably has no real solution.
  [[nodiscard]] bool no_solution() const noexcept {
    return solved() && get<solve_roots<ExprBase>>().branches.empty();
  }

  // The roots; throws not_implemented_error with the reason when unsupported,
  // tenscas_error when there is no list. On a temporary, roots() and get()
  // return by value, so `for (auto const &b : solve(e, x).roots())` does not
  // dangle.
  [[nodiscard]] std::vector<branch_type> const &roots() const & {
    return roots_of(m_outcome);
  }
  [[nodiscard]] std::vector<branch_type> roots() && {
    return std::move(roots_of(m_outcome));
  }

private:
  template <class Outcome> static auto &roots_of(Outcome &outcome) {
    if (auto *found = std::get_if<solve_roots<ExprBase>>(&outcome))
      return found->branches;
    if (auto const *refused = std::get_if<solve_unsupported>(&outcome))
      throw not_implemented_error("solve: " + refused->reason);
    if (std::holds_alternative<solve_all_values>(outcome))
      throw tenscas_error("solve: every value solves the equation");
    throw tenscas_error("solve: the unknown does not occur in the equation");
  }

  outcome_type m_outcome;
};

} // namespace numsim::tenscas

#endif // NUMSIM_TENSCAS_SOLVE_RESULT_H
