#include <numsim_cas/tensor/tensor_solve.h>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/contains_expression.h>
#include <numsim_cas/core/holds_nonfinite.h>
#include <numsim_cas/core/require_valid.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_diff.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_zero.h>
#include <numsim_cas/tensor/visitors/tensor_substitution.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

#include <algorithm>
#include <ranges>

namespace numsim::cas {

namespace {

using tensor_holder_t = expression_holder<tensor_expression>;

// The constant term of expr: the terms without x as written, and the terms
// with x at x = 0 without the kept zeros this probe makes (0*T,
// s*zero_tensor), which are 0 where they have a value. Of the terms as
// written, s*zero_tensor goes too, so the root keeps only the domain of the
// coefficient; a kept zero 0*T stays, as 0*log(x) does in the scalar solve.
tensor_holder_t constant_term(tensor_holder_t const &expr,
                              tensor_holder_t const &x) {
  auto const zero = make_expression<tensor_zero>(x.get().dim(), x.get().rank());
  // X = 0 reads off the constant term; it is a probe, not a claim that zero
  // satisfies X's assumptions, so it uses the unchecked typed call.
  auto const at_zero = [&](tensor_holder_t const &t) -> tensor_holder_t {
    auto b = substitute(std::type_identity<tensor_expression>{},
                        std::type_identity<tensor_expression>{}, t, x, zero);
    if (detail::is_kept_zero_tensor(b))
      return {};
    auto const *sum = detail::as<tensor_add>(b);
    if (!sum || std::ranges::none_of(sum->symbol_map() | std::views::values,
                                     detail::is_kept_zero_tensor))
      return b;
    tensor_holder_t rest;
    for (auto const &term : sum->symbol_map() | std::views::values)
      if (!detail::is_kept_zero_tensor(term))
        rest += term;
    return rest;
  };
  tensor_holder_t b;
  auto const add = [&](tensor_holder_t const &term) {
    if (!contains_expression(term, x)) {
      if (!detail::is_zero_tensor_term(term))
        b += term;
    } else if (auto t = at_zero(term); t.is_valid()) {
      b += t;
    }
  };
  if (auto const *sum = detail::as<tensor_add>(expr)) {
    if (sum->coeff().is_valid())
      add(sum->coeff());
    for (auto const &term : sum->symbol_map() | std::views::values)
      add(term);
  } else {
    b = at_zero(expr);
  }
  return b.is_valid() ? b
                      : make_expression<tensor_zero>(expr.get().dim(),
                                                     expr.get().rank());
}

// Whether a term of expr with x is a kept zero as written, 0*inv(A+X): it has
// no value where its operand has none, so it is no linear term, as the scalar
// solve refuses y + 0*log(y).
bool holds_kept_zero_with(tensor_holder_t const &expr,
                          tensor_holder_t const &x) {
  auto const kept = [&x](tensor_holder_t const &t) {
    return detail::is_kept_zero_tensor(t) && contains_expression(t, x);
  };
  if (auto const *sum = detail::as<tensor_add>(expr))
    return (sum->coeff().is_valid() && kept(sum->coeff())) ||
           std::ranges::any_of(sum->symbol_map() | std::views::values, kept);
  return kept(expr);
}

using scalar_holder_t = expression_holder<scalar_expression>;

// Check if D is identity_tensor (possibly scaled by a scalar or negated).
// Returns the scalar factor if so (1 for bare identity), nullopt otherwise.
std::optional<scalar_holder_t> try_identity_factor(tensor_holder_t const &D) {
  if (is_same<identity_tensor>(D)) {
    return get_scalar_one();
  }
  if (is_same<tensor_negative>(D)) {
    auto const &neg = D.get<tensor_negative>();
    auto inner = try_identity_factor(neg.expr());
    if (inner)
      return -(*inner);
    return std::nullopt;
  }
  if (is_same<tensor_scalar_mul>(D)) {
    auto const &sm = D.get<tensor_scalar_mul>();
    if (is_same<identity_tensor>(sm.expr_rhs())) {
      return sm.expr_lhs();
    }
  }
  return std::nullopt;
}

} // namespace

tensor_solver::tensor_solver(expr_holder_t const &expr, expr_holder_t const &x)
    : m_expr(expr), m_x(x) {}

solve_result<tensor_expression> tensor_solver::solve() const {
  // 1. Check if X appears in expr
  // Without X, as in the scalar domain: 0 = 0 holds for every X, a nonzero
  // multiple of the identity for none, and anything else is independent.
  if (!contains_expression(m_expr, m_x)) {
    if (is_same<tensor_zero>(m_expr))
      return solve_all_values{};
    if (auto const factor = try_identity_factor(m_expr)) {
      auto const value = domain_traits<scalar_expression>::try_numeric(*factor);
      if (value && *value == scalar_number{0})
        return solve_all_values{};
      if (value || is_nonzero(*factor))
        return solve_roots<tensor_expression>{};
    }
    return solve_independent{};
  }

  // 2. Compute derivative (the "linear coefficient")
  //    D has rank = rank_expr + rank_X
  auto D = diff(m_expr, m_x);

  // 3. Check linearity: derivative must not depend on X
  if (contains_expression(D, m_x) || holds_kept_zero_with(m_expr, m_x))
    return solve_unsupported{"the equation is not linear in the unknown"};

  // 4. Check D is not zero (degenerate)
  if (is_same<tensor_zero>(D))
    return solve_unsupported{"the derivative by the unknown is zero"};

  // 5. Get constant term by substituting X = 0
  auto b = constant_term(m_expr, m_x);

  // 6. Build solution
  auto neg_b = -b;

  // Fast path: D is (scalar * identity_tensor)
  // Then X = neg_b / scalar — no inv() needed; it needs scalar != 0.
  if (auto factor = try_identity_factor(D)) {
    auto const value = domain_traits<scalar_expression>::try_numeric(*factor);
    if (value && *value == scalar_number{0})
      return solve_unsupported{"the derivative by the unknown is zero"};
    // c*X = 0 holds at X = 0 for every c: the zero, not 0/c.
    solve_branch<tensor_expression> branch{
        is_same<tensor_zero>(b) ? b : (get_scalar_one() / *factor) * neg_b, {}};
    // A root that holds inf or NaN is not a double, as in the scalar domain.
    if (detail::holds_nonfinite(branch.root))
      return solve_unsupported{"a root is outside the range of a double"};
    // c*X = 0 holds at X = 0 for every c, as in the scalar domain.
    if (!value && !is_nonzero(*factor) && !is_same<tensor_zero>(b))
      branch.conditions.emplace_back(
          nonzero_condition<tensor_to_scalar_expression>{
              domain_traits<tensor_to_scalar_expression>::from_scalar(
                  *factor)});
    return solve_roots<tensor_expression>{{std::move(branch)}};
  }

  // General case: D is not a scalar multiple of identity.
  // The symbolic inv(D) : b approach is not supported because tmech::inv
  // cannot handle rank-4 tensors without minor symmetry (e.g., the minor
  // identity delta_ik delta_jl).
  return solve_unsupported{
      "the derivative by the unknown is not a multiple of the identity"};
}

solve_result<tensor_expression>
solve(expression_holder<tensor_expression> const &expr,
      expression_holder<tensor_expression> const &x) {
  require_valid("solve", expr, x);
  return tensor_solver(expr, x).solve();
}

} // namespace numsim::cas
