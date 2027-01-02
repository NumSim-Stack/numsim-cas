#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_limit_visitor.h>

#include <numsim_tenscas/core/contains_expression.h>
#include <numsim_tenscas/core/limit_sign.h>
#include <numsim_tenscas/core/simplifier/rule_facts.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/visitors/scalar_limit_visitor.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <ranges>

namespace numsim::tenscas {

using dir = limit_result::direction;

namespace {

// A value that does not depend on the limit variable: only its facts can give
// it a sign (apply infers them before the visit).
limit_result constant_sign(tensor_to_scalar_expression const &e) {
  if (e.assumptions().contains(positive{}))
    return {dir::finite_positive};
  if (e.assumptions().contains(negative{}))
    return {dir::finite_negative};
  return {dir::unknown};
}

using traits = domain_traits<tensor_to_scalar_expression>;

} // namespace

// ─── Constructors ─────────────────────────────────────────────────

tensor_to_scalar_limit_visitor::tensor_to_scalar_limit_visitor(
    t2s_holder_t const &limit_var, limit_target target)
    : m_mode(dependency_mode::exact_match), m_limit_var_t2s(limit_var),
      m_target(target) {}

tensor_to_scalar_limit_visitor::tensor_to_scalar_limit_visitor(
    tensor_holder_t const &tensor_var, limit_target target)
    : m_mode(dependency_mode::tensor_dependency), m_tensor_var(tensor_var),
      m_target(target) {}

// ─── Dependency check ─────────────────────────────────────────────

// Whether a tensor operand holds the limit variable: the tensor variable
// itself, or, in exact match mode, the t2s limit variable as a factor.
bool tensor_to_scalar_limit_visitor::operand_depends(
    tensor_holder_t const &operand) const {
  if (m_mode == dependency_mode::exact_match)
    return detail::contains_t2s_expression(operand, m_limit_var_t2s);
  return contains_expression(operand, m_tensor_var);
}

// The limit variable and the t2s sign tags, for the generic sign queries.
struct tensor_to_scalar_limit_visitor::limit_context {
  tensor_to_scalar_limit_visitor &v;

  bool is_limit_var(t2s_holder_t const &e) const {
    return v.m_mode == dependency_mode::exact_match && e == v.m_limit_var_t2s;
  }
  int limit_var_sign() const { return limit_sign::target_side(v.m_target); }
  bool target_is_zero() const {
    return v.m_mode == dependency_mode::exact_match &&
           limit_sign::target_is_zero(v.m_target);
  }
  bool depends(t2s_holder_t const &e) const {
    if (v.m_mode == dependency_mode::exact_match)
      return detail::contains_t2s_expression(e, v.m_limit_var_t2s);
    return depends_on_tensor(e, v.m_tensor_var);
  }
  static int fact_sign(t2s_holder_t const &e) {
    if (auto const value = traits::try_numeric(e)) {
      if (!detail::is_finite(*value))
        return 0;
      if (detail::fact_positive::admits(*value))
        return limit_sign::strictly;
      if (detail::fact_negative::admits(*value))
        return -limit_sign::strictly;
      return detail::fact_nonnegative::admits(*value) ? 1 : 0;
    }
    auto const tags = positivity::read(e);
    if (tags.contains(positive{}))
      return limit_sign::strictly;
    if (tags.contains(negative{}))
      return -limit_sign::strictly;
    if (tags.contains(nonnegative{}))
      return 1;
    return tags.contains(nonpositive{}) ? -1 : 0;
  }
  static bool nonnegative_by_construction(t2s_holder_t const &e) {
    return is_same<tensor_norm>(e);
  }
  bool finite_nonzero(t2s_holder_t const &e) const {
    auto const d = v.apply(e).dir;
    return d == dir::finite_positive || d == dir::finite_negative;
  }
};

// ─── Apply ────────────────────────────────────────────────────────

limit_result tensor_to_scalar_limit_visitor::apply(t2s_holder_t const &expr) {
  require_valid("tensor_to_scalar_limit_visitor::apply", expr);
  if (m_mode == dependency_mode::exact_match && m_memo.idle() &&
      limit_sign::target_side_excluded(m_limit_var_t2s, limit_context{*this})) {
    m_result = limit_result{dir::unknown}.normalized();
    return m_result;
  }

  // In exact match mode, check if this IS the limit variable
  if (m_mode == dependency_mode::exact_match && expr == m_limit_var_t2s) {
    using pt = limit_target::point;
    switch (m_target.target) {
    case pt::zero_plus:
      [[fallthrough]];
    case pt::zero_minus:
      m_result = {dir::zero};
      break;
    case pt::pos_infinity:
      m_result = {dir::pos_infinity, {growth_rate::type::polynomial, 1.0}};
      break;
    case pt::neg_infinity:
      m_result = {dir::neg_infinity, {growth_rate::type::polynomial, 1.0}};
      break;
    }
    return m_result;
  }

  m_result = m_memo.get(expr, [&] {
    infer_assumptions(expr);
    expr.template get<tensor_to_scalar_visitable_t>().accept(*this);
    return m_result.normalized();
  });
  return m_result;
}

int tensor_to_scalar_limit_visitor::sign_near_target(t2s_holder_t const &expr) {
  return limit_sign::near_target<traits>(expr, limit_context{*this});
}

bool tensor_to_scalar_limit_visitor::vanishes_like_power(
    t2s_holder_t const &expr) {
  limit_context ctx{*this};
  return limit_sign::vanishes_like_power<traits>(expr, ctx);
}

// ─── T2S functions ────────────────────────────────────────────────
// A function of a tensor operand that holds the limit variable has no limit
// the AST gives in general; otherwise it is constant and only its sign tags
// count.

void tensor_to_scalar_limit_visitor::operator()(tensor_trace const &v) {
  m_result =
      operand_depends(v.expr()) ? limit_result{dir::unknown} : constant_sign(v);
}

void tensor_to_scalar_limit_visitor::operator()(tensor_dot const &v) {
  m_result =
      operand_depends(v.expr()) ? limit_result{dir::unknown} : constant_sign(v);
}

void tensor_to_scalar_limit_visitor::operator()(tensor_det const &v) {
  m_result =
      operand_depends(v.expr()) ? limit_result{dir::unknown} : constant_sign(v);
}

void tensor_to_scalar_limit_visitor::operator()(tensor_norm const &v) {
  if (!operand_depends(v.expr())) {
    m_result = constant_sign(v);
    return;
  }
  // norm(F) as F -> infinity => +infinity (polynomial)
  using pt = limit_target::point;
  if (m_mode == dependency_mode::tensor_dependency &&
      m_target.target == pt::pos_infinity)
    m_result = {dir::pos_infinity, {growth_rate::type::polynomial, 1.0}};
  else
    m_result = {dir::unknown};
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_eigenvalue const &v) {
  m_result =
      operand_depends(v.expr()) ? limit_result{dir::unknown} : constant_sign(v);
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_divided_difference const &v) {
  m_result =
      operand_depends(v.expr()) ? limit_result{dir::unknown} : constant_sign(v);
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_inner_product_to_scalar const &v) {
  m_result = operand_depends(v.expr_lhs()) || operand_depends(v.expr_rhs())
                 ? limit_result{dir::unknown}
                 : constant_sign(v);
}

// ─── Arithmetic ───────────────────────────────────────────────────

void tensor_to_scalar_limit_visitor::operator()(tensor_to_scalar_add const &v) {
  limit_result result{dir::zero};
  if (v.coeff().is_valid()) {
    result = apply(v.coeff());
  }
  for (auto const &child : v.symbol_map() | std::views::values) {
    result = combine_add(result, apply(child));
  }
  m_result = result;
}

void tensor_to_scalar_limit_visitor::operator()(tensor_to_scalar_mul const &v) {
  if (auto const r = limit_sign::infinite_number_product<traits>(
          v, limit_context{*this})) {
    m_result = *r;
    return;
  }
  limit_result result{dir::finite_positive};
  if (v.coeff().is_valid()) {
    result = apply(v.coeff());
  }
  for (auto const &child : v.symbol_map() | std::views::values) {
    result = combine_mul(result, apply(child));
  }
  m_result = result;
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_negative const &v) {
  m_result = apply_neg(apply(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(tensor_to_scalar_pow const &v) {
  auto const base = apply(v.expr_lhs());
  auto const exponent = apply(v.expr_rhs());
  m_result = apply_real_pow(base, exponent, sign_near_target(v.expr_lhs()),
                            limit_sign::int_exponent<traits>(v.expr_rhs()),
                            limit_sign::real_value<traits>(v.expr_rhs()));
}

void tensor_to_scalar_limit_visitor::operator()(tensor_to_scalar_log const &v) {
  auto const arg = apply(v.expr());
  bool const from_above = sign_near_target(v.expr()) > 0;
  m_result = apply_log(arg, from_above, vanishes_like_power(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(tensor_to_scalar_exp const &v) {
  m_result = apply_exp(apply(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_sqrt const &v) {
  auto const arg = apply(v.expr());
  m_result = apply_sqrt(arg, sign_near_target(v.expr()) > 0);
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_asinh const &v) {
  m_result = apply_asinh(apply(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_acosh const &v) {
  m_result = apply_acosh(apply(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_atanh const &v) {
  m_result = apply_atanh(apply(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_hypot1 const &v) {
  m_result = apply_hypot1(apply(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_sinh const &v) {
  m_result = apply_sinh(apply(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_cosh const &v) {
  m_result = apply_cosh(apply(v.expr()));
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_tanh const &v) {
  m_result = apply_tanh(apply(v.expr()));
}

// ─── Constants ────────────────────────────────────────────────────

void tensor_to_scalar_limit_visitor::operator()(
    [[maybe_unused]] tensor_to_scalar_zero const &) {
  m_result = {dir::zero};
}

void tensor_to_scalar_limit_visitor::operator()(
    [[maybe_unused]] tensor_to_scalar_one const &) {
  m_result = {dir::finite_positive};
}

void tensor_to_scalar_limit_visitor::operator()(
    tensor_to_scalar_scalar_wrapper const &v) {
  // A scalar sub-expression is constant with respect to the limit variable.
  auto const &e = v.expr();
  if (auto const n = domain_traits<scalar_expression>::try_numeric(e))
    m_result = limit_sign::number_limit(*n);
  else if (is_same<scalar_zero>(e))
    m_result = {dir::zero};
  else if (is_positive(e))
    m_result = {dir::finite_positive};
  else if (is_negative(e))
    m_result = {dir::finite_negative};
  else
    m_result = {dir::unknown};
}

// if_then_else (#135 / #210): limit depends on the condition's eventual
// behaviour near the limit target — out of scope for the current limit
// machinery. Report unknown, matching the scalar variant's behavior.
void tensor_to_scalar_limit_visitor::operator()(
    [[maybe_unused]] tensor_to_scalar_if_then_else const &) {
  m_result = {dir::unknown};
}

} // namespace numsim::tenscas
