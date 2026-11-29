#ifndef SOLVE_RESULT_H
#define SOLVE_RESULT_H

#include <cstddef>
#include <iterator>
#include <utility>
#include <vector>

#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/numsim_cas_forward.h>

namespace numsim::cas {

// Why a solve produced the branches it did. An empty list alone cannot tell
// "no root" from "this form is not handled".
enum class solve_status {
  solved,      // every branch solves the equation under its conditions
  no_solution, // provably none over the reals
  all_values,  // the equation is identically zero
  independent, // x does not constrain the equation; zero is not provable
  unsupported  // no method for this form
};

enum class condition_kind { nonzero, nonnegative };

// What must hold for a branch to be valid.
template <typename Domain> struct solve_condition {
  condition_kind kind;
  expression_holder<Domain> expr;
};

// Where the conditions of a solution live. Only a scalar equation has purely
// scalar conditions; the others can depend on invariants such as tr(A).
template <typename Domain> struct solve_condition_domain {
  using type = tensor_to_scalar_expression;
};
template <> struct solve_condition_domain<scalar_expression> {
  using type = scalar_expression;
};
template <typename Domain>
using solve_condition_domain_t = typename solve_condition_domain<Domain>::type;

// Domain is the domain the solution lives in, not that of the unknown:
// tr(A)*x - 3 = 0 has a scalar unknown and a tensor_to_scalar solution.
// Iteration and operator[] yield the solutions; branches() adds conditions.
template <typename Domain> class solve_result {
public:
  using value_type = expression_holder<Domain>;
  using condition = solve_condition<solve_condition_domain_t<Domain>>;

  struct branch {
    value_type value;
    std::vector<condition> conditions{};
  };

  class const_iterator {
  public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = expression_holder<Domain>;
    using difference_type = std::ptrdiff_t;
    using pointer = value_type const *;
    using reference = value_type const &;

    const_iterator() = default;
    explicit const_iterator(branch const *pos) : m_pos(pos) {}
    reference operator*() const { return m_pos->value; }
    pointer operator->() const { return &m_pos->value; }
    const_iterator &operator++() {
      ++m_pos;
      return *this;
    }
    const_iterator operator++(int) {
      auto old = *this;
      ++m_pos;
      return old;
    }
    friend bool operator==(const_iterator const &,
                           const_iterator const &) = default;

  private:
    branch const *m_pos{nullptr};
  };

  [[nodiscard]] static solve_result solved(std::vector<branch> branches) {
    if (branches.empty())
      throw internal_error("solve_result: solved without a branch");
    return solve_result(solve_status::solved, std::move(branches));
  }

  [[nodiscard]] static solve_result without_solution(solve_status status) {
    if (status == solve_status::solved)
      throw internal_error("solve_result: solved without a branch");
    return solve_result(status, {});
  }

  [[nodiscard]] solve_status status() const noexcept { return m_status; }
  [[nodiscard]] std::vector<branch> const &branches() const & noexcept {
    return m_branches;
  }
  // By value, so `for (auto &b : solve(e, x).branches())` does not dangle.
  [[nodiscard]] std::vector<branch> branches() && noexcept {
    return std::move(m_branches);
  }
  [[nodiscard]] bool empty() const noexcept { return m_branches.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return m_branches.size(); }
  [[nodiscard]] value_type const &operator[](std::size_t i) const {
    return m_branches[i].value;
  }
  [[nodiscard]] const_iterator begin() const noexcept {
    return const_iterator(m_branches.data());
  }
  [[nodiscard]] const_iterator end() const noexcept {
    return const_iterator(m_branches.data() + m_branches.size());
  }

private:
  solve_result(solve_status status, std::vector<branch> branches)
      : m_status(status), m_branches(std::move(branches)) {}

  solve_status m_status;
  std::vector<branch> m_branches;
};

} // namespace numsim::cas

#endif // SOLVE_RESULT_H
