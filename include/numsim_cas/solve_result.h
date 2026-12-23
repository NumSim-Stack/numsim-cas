#ifndef NUMSIM_CAS_SOLVE_RESULT_H
#define NUMSIM_CAS_SOLVE_RESULT_H

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/scalar/scalar_expression.h>

namespace numsim::cas {

// A root holds only where `expr != 0`.
struct nonzero_condition {
  expression_holder<scalar_expression> expr;
};

// A root is real only where `expr >= 0`.
struct nonnegative_condition {
  expression_holder<scalar_expression> expr;
};

using solve_condition = std::variant<nonzero_condition, nonnegative_condition>;

// A root and the conditions on the other symbols under which it is a real
// solution. Without conditions it is one wherever the equation is defined.
template <class ExprBase> struct solve_branch {
  expression_holder<ExprBase> root;
  std::vector<solve_condition> conditions;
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
// get<T>() (std::bad_variant_access on another outcome), or roots().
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

  template <class T> [[nodiscard]] T const &get() const {
    return std::get<T>(m_outcome);
  }

  [[nodiscard]] outcome_type const &outcome() const noexcept {
    return m_outcome;
  }

  // True when there is a list of roots, also an empty one.
  [[nodiscard]] bool solved() const noexcept {
    return is<solve_roots<ExprBase>>();
  }

  // True when the equation provably has no real solution.
  [[nodiscard]] bool no_solution() const noexcept {
    return solved() && get<solve_roots<ExprBase>>().branches.empty();
  }

  // The roots. Throws not_implemented_error, with the reason, for an
  // unsupported equation, and cas_error when there is no list of roots.
  [[nodiscard]] std::vector<branch_type> const &roots() const {
    if (auto const *found = std::get_if<solve_roots<ExprBase>>(&m_outcome))
      return found->branches;
    if (auto const *refused = std::get_if<solve_unsupported>(&m_outcome))
      throw not_implemented_error("solve: " + refused->reason);
    if (is<solve_all_values>())
      throw cas_error("solve: every value solves the equation");
    throw cas_error("solve: the unknown does not occur in the equation");
  }

private:
  outcome_type m_outcome;
};

} // namespace numsim::cas

#endif // NUMSIM_CAS_SOLVE_RESULT_H
