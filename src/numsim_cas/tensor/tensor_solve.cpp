#include <numsim_cas/tensor/tensor_solve.h>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/contains_expression.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_solve.h>
#include <numsim_cas/tensor/tensor_assume.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_diff.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_zero.h>
#include <numsim_cas/tensor/visitors/tensor_substitution.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

#include <algorithm>
#include <ranges>
#include <variant>

namespace numsim::cas {

namespace {

using tensor_holder_t = expression_holder<tensor_expression>;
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

// Whether the value is known to have every property assumed of the unknown.
bool shares_assumptions(tensor_holder_t const &x,
                        tensor_holder_t const &value) {
  auto const &known = value.get().tensor_algebra_assumptions();
  for (auto const &property : x.get().tensor_algebra_assumptions().data()) {
    bool const shared = std::holds_alternative<orthogonal>(property)
                            ? is_orthogonal(value)
                            : known.contains(property);
    if (!shared)
      return false;
  }
  auto const &space = x.get().space();
  if (!space)
    return true;
  auto const &other = value.get().space();
  return other && other->perm == space->perm && other->trace == space->trace;
}

// Sums, scalar multiples and X-independent choices of affine terms. A constant
// derivative alone does not show this: diff treats the condition of a piecewise
// expression as constant.
bool is_affine_in(tensor_holder_t const &e, tensor_holder_t const &x) {
  if (e == x || !contains_expression(e, x))
    return true;
  if (is_same<tensor_negative>(e))
    return is_affine_in(e.get<tensor_negative>().expr(), x);
  if (is_same<tensor_scalar_mul>(e))
    return is_affine_in(e.get<tensor_scalar_mul>().expr_rhs(), x);
  if (is_same<tensor_if_then_else_scalar>(e)) {
    auto const &choice = e.get<tensor_if_then_else_scalar>();
    return is_affine_in(choice.expr_then(), x) &&
           is_affine_in(choice.expr_else(), x);
  }
  if (is_same<tensor_if_then_else_t2s>(e)) {
    auto const &choice = e.get<tensor_if_then_else_t2s>();
    return !depends_on_tensor(choice.expr_cond(), x) &&
           is_affine_in(choice.expr_then(), x) &&
           is_affine_in(choice.expr_else(), x);
  }
  if (is_same<tensor_add>(e))
    return std::ranges::all_of(
        e.get<tensor_add>().symbol_map() | std::views::values,
        [&](auto const &term) { return is_affine_in(term, x); });
  return false;
}

} // namespace

tensor_solver::tensor_solver(expr_holder_t const &expr, expr_holder_t const &x)
    : m_expr(expr), m_x(x) {}

solve_result<tensor_expression> tensor_solver::solve() const {
  using result = solve_result<tensor_expression>;

  if (!is_affine_in(m_expr, m_x))
    return result::without_solution(solve_status::unsupported);

  // Linear coefficient: rank is rank_expr + rank_X.
  auto D = diff(m_expr, m_x);

  // X = 0 reads off the constant term; it is a probe, not a claim that zero
  // satisfies X's assumptions, so it uses the unchecked typed call.
  auto zero_tensor =
      make_expression<tensor_zero>(m_x.get().dim(), m_x.get().rank());
  auto b = substitute(std::type_identity<tensor_expression>{},
                      std::type_identity<tensor_expression>{}, m_expr, m_x,
                      zero_tensor);

  // X cancelled out, so the constant that remains decides
  if (is_same<tensor_zero>(D))
    return result::without_solution(detail::residual_status(b));

  // Any other D would need inv(D) : b, but tmech::inv cannot handle rank-4
  // tensors without minor symmetry (e.g. delta_ik delta_jl).
  auto factor = try_identity_factor(D);
  if (!factor || domain_traits<scalar_expression>::try_numeric(*factor) ==
                     scalar_number{0})
    return result::without_solution(solve_status::unsupported);

  return result::solved(
      {{(get_scalar_one() / *factor) * -b,
        {{condition_kind::nonzero,
          make_expression<tensor_to_scalar_scalar_wrapper>(*factor)}}}});
}

bool is_provably_nonzero(
    expression_holder<tensor_to_scalar_expression> const &expr) {
  return is_same<tensor_to_scalar_scalar_wrapper>(expr) &&
         is_provably_nonzero(
             expr.get<tensor_to_scalar_scalar_wrapper>().expr());
}

admissibility admit(expression_holder<tensor_expression> const &x,
                    solve_result<tensor_expression>::branch &branch) {
  std::erase_if(branch.conditions, [](auto const &c) {
    return c.kind == condition_kind::nonzero && is_provably_nonzero(c.expr);
  });
  return shares_assumptions(x, branch.value) ? admissibility::admissible
                                             : admissibility::undecidable;
}

solve_result<tensor_expression>
tag_invoke(detail::solve_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &expr,
           expression_holder<tensor_expression> const &x) {
  return tensor_solver(expr, x).solve();
}

} // namespace numsim::cas
