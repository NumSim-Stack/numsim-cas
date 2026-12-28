#include <numsim_cas/scalar/visitors/scalar_differentiation.h>

#include <numsim_cas/core/product_rule.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/core/zero_base_power_rule.h>
#include <numsim_cas/printer_base.h>
#include <numsim_cas/scalar/scalar_diff.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <optional>
#include <ranges>

#include "../../core/hypot1_slope.h"

namespace numsim::cas {

void scalar_differentiation::operator()(
    scalar_named_expression const &visitable) {
  scalar_differentiation d(m_variable, *m_memo);
  expr_holder_t result{d.apply(visitable.expr())};
  if (result.is_valid()) {
    m_result = make_expression<scalar_named_expression>("d" + visitable.name(),
                                                        result);
  }
}

void scalar_differentiation::operator()(scalar_mul const &visitable) {
  auto expr_result = detail::product_rule<domain_traits<scalar_expression>>(
      visitable,
      [this](expr_holder_t const &factor) -> std::optional<expr_holder_t> {
        scalar_differentiation d(m_variable, *m_memo);
        auto derivative{d.apply(factor)};
        if (is_same<scalar_zero>(derivative))
          return std::nullopt;
        return derivative;
      },
      [](expr_holder_t rest, expr_holder_t const &derivative) {
        return std::move(rest) * derivative;
      });
  if (!expr_result.is_valid())
    expr_result = get_scalar_zero();

  // NOTE: This assumes coeff() is constant w.r.t. m_arg
  if (visitable.coeff().is_valid()) {
    m_result = detail::derivative_times<domain_traits<scalar_expression>>(
        expr_result, visitable.coeff());
  } else {
    m_result = std::move(expr_result);
  }
}

void scalar_differentiation::operator()(scalar_add const &visitable) {
  // Identity-init: see scalar_mul comment above.
  expr_holder_t expr_result = get_scalar_zero();
  for (auto &child : visitable.symbol_map() | std::views::values) {
    scalar_differentiation d(m_variable, *m_memo);
    expr_result += d.apply(child);
  }
  m_result = std::move(expr_result);
}

void scalar_differentiation::operator()(scalar_negative const &visitable) {
  scalar_differentiation d(m_variable, *m_memo);
  // d.apply() is always valid and -scalar_zero folds to scalar_zero, so
  // no zero special-case needed.
  m_result = -d.apply(visitable.expr());
}

void scalar_differentiation::operator()(scalar_pow const &visitable) {
  const auto &g{visitable.expr_lhs()};
  const auto &h{visitable.expr_rhs()};
  const auto &one{get_scalar_one()};

  auto dg{detail::diff_operand(g, m_variable, *m_memo)};
  auto dh{detail::diff_operand(h, m_variable, *m_memo)};

  // a zero number of any kind: the derivative of 0.0*tan(x) is 0.0
  auto const zero = [](expr_holder_t const &d) {
    return !d.is_valid() ||
           detail::acts_as(domain_traits<scalar_expression>::try_numeric(d), 0);
  };
  bool dh_zero = zero(dh);
  bool dg_zero = zero(dg);

  if (dg_zero && dh_zero) {
    m_result = dg.is_valid() && !is_same<scalar_zero>(dg) ? dg
               : dh.is_valid()                            ? dh
                                                          : get_scalar_zero();
    return;
  }

  // a zero inner derivative gives the zero, also where the outer one has
  // no value
  auto const times = [](expr_holder_t const &a, expr_holder_t const &b) {
    return detail::derivative_times<domain_traits<scalar_expression>>(a, b);
  };
  if (dh_zero) {
    // h is constant (w.r.t. m_arg)
    m_result = times(h * pow(g, h - one), dg);
  } else if (dg_zero &&
             (detail::is_zero_number<domain_traits<scalar_expression>>(g) ||
              detail::is_kept_zero<domain_traits<scalar_expression>>(g))) {
    m_result = detail::zero_base_power_derivative(g, h, std::move(dh));
  } else if (dg_zero) {
    // g is constant (w.r.t. m_arg)
    m_result = times(pow(g, h) * log(g), dh);
  } else {
    // general case
    m_result = times(pow(g, h - one), times(h, dg) + times(log(g) * g, dh));
  }
}

void scalar_differentiation::operator()(scalar_tan const &visitable) {
  const auto &one{get_scalar_one()};
  m_result = pow(one / cos(visitable.expr()), 2);
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_sin const &visitable) {
  m_result = cos(visitable.expr());
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_cos const &visitable) {
  m_result = -sin(visitable.expr());
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_atan const &visitable) {
  auto &one{get_scalar_one()};
  m_result = (one / (one + pow(visitable.expr(), 2)));
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_asin const &visitable) {
  auto &one{get_scalar_one()};
  m_result = (one / (sqrt(one - pow(visitable.expr(), 2))));
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_acos const &visitable) {
  auto &one{get_scalar_one()};
  m_result = -(one / (sqrt(one - pow(visitable.expr(), 2))));
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_sqrt const &visitable) {
  auto &one{get_scalar_one()};
  m_result = one / (2 * m_expr);
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_exp const &visitable) {
  m_result = m_expr;
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_sinh const &visitable) {
  m_result = cosh(visitable.expr());
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_cosh const &visitable) {
  m_result = sinh(visitable.expr());
  apply_inner_unary(visitable);
}

// tanh' = 1 / cosh^2: finite where 1 - tanh^2 would lose all digits.
void scalar_differentiation::operator()(scalar_tanh const &visitable) {
  m_result = pow(cosh(visitable.expr()), -2);
  apply_inner_unary(visitable);
}

// asinh' = 1/hypot1(x) = 1/sqrt(x^2 + 1), without the overflow of x^2.
void scalar_differentiation::operator()(scalar_asinh const &visitable) {
  auto &one{get_scalar_one()};
  m_result = one / hypot1(visitable.expr());
  apply_inner_unary(visitable);
}

// x/hypot1(x) where u' = 1, so that nothing can merge with x.
void scalar_differentiation::operator()(scalar_hypot1 const &visitable) {
  auto const &u{visitable.expr()};
  scalar_differentiation inner_diff(m_variable, *m_memo);
  auto inner{inner_diff.apply(u)};
  m_result = is_same<scalar_one>(inner)
                 ? u / m_expr
                 : detail::hypot1_slope(u) * std::move(inner);
}

// acosh' = 1/sqrt((x - 1)(x + 1)), as two roots: x - 1 is exact near 1 and the
// product of the roots does not overflow.
void scalar_differentiation::operator()(scalar_acosh const &visitable) {
  auto &one{get_scalar_one()};
  auto const &x{visitable.expr()};
  m_result = one / (sqrt(x - one) * sqrt(x + one));
  apply_inner_unary(visitable);
}

// atanh' = 1/((1 - x)(1 + x)): exact factors near ±1, where 1 - x^2 is not.
void scalar_differentiation::operator()(scalar_atanh const &visitable) {
  auto &one{get_scalar_one()};
  auto const &x{visitable.expr()};
  m_result = one / ((one - x) * (one + x));
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_abs const &visitable) {
  if (is_positive(visitable.expr()) || is_nonnegative(visitable.expr())) {
    // |u| = u when u >= 0, so d|u|/dx = u'
    m_result = get_scalar_one();
  } else if (is_negative(visitable.expr()) ||
             is_nonpositive(visitable.expr())) {
    // |u| = -u when u <= 0, so d|u|/dx = -u'
    m_result = -get_scalar_one();
  } else {
    // General case: d|u|/dx = (u/|u|) * u'
    m_result = visitable.expr() / m_expr;
  }
  apply_inner_unary(visitable);
}

void scalar_differentiation::operator()(scalar_log const &visitable) {
  auto &one{get_scalar_one()};
  m_result = one / visitable.expr();
  apply_inner_unary(visitable);
}

// ─── max / min via if_then_else (#137 + #135) ──────────────────────
// d/dx max(a, b) = if_then_else(a > b, da/dx, db/dx)
// d/dx min(a, b) = if_then_else(a < b, da/dx, db/dx)
// Boundary a == b: sub-gradients agree almost everywhere, so picking
// either side is fine in practice. The constitutive-modelling use
// cases hit the boundary on a measure-zero set under time evolution.
void scalar_differentiation::operator()(scalar_max const &v) {
  scalar_differentiation inner_diff(m_variable, *m_memo);
  auto da = inner_diff.apply(v.expr_lhs());
  auto db = inner_diff.apply(v.expr_rhs());
  m_result = if_then_else(gt(v.expr_lhs(), v.expr_rhs()), std::move(da),
                          std::move(db));
}
void scalar_differentiation::operator()(scalar_min const &v) {
  scalar_differentiation inner_diff(m_variable, *m_memo);
  auto da = inner_diff.apply(v.expr_lhs());
  auto db = inner_diff.apply(v.expr_rhs());
  m_result = if_then_else(lt(v.expr_lhs(), v.expr_rhs()), std::move(da),
                          std::move(db));
}

// ─── if_then_else (#135) ───────────────────────────────────────────
// Assumes the condition does not depend on x; strictly there are
// Dirac contributions at the boundary that this rule ignores, but
// they vanish in practice for yield-function / contact-gap models.
//
// Asymmetry vs. scalar_evaluator: the evaluator is LAZY — it applies
// only the selected branch (load-bearing for damage models with
// undefined-on-the-other-arm expressions like log of a nonpositive
// argument). The diff visitor is EAGER because it's symbolic, not
// numeric: we don't know which arm a future evaluation will select,
// so we must build symbolic derivatives of both. Don't try to
// "fix" this by short-circuiting on a known cond — the diff rule
// must be valid for every cond value, not just the one being seen
// at this construction site.
void scalar_differentiation::operator()(scalar_if_then_else const &v) {
  scalar_differentiation inner_diff(m_variable, *m_memo);
  auto dt = inner_diff.apply(v.expr_then());
  auto de = inner_diff.apply(v.expr_else());
  m_result = if_then_else(v.expr_cond(), std::move(dt), std::move(de));
}

} // namespace numsim::cas
