#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_product.h>
#include <numsim_cas/scalar/scalar_definitions.h>
#include <numsim_cas/scalar/scalar_make_constant.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/scalar/simplifier/scalar_simplifier_pow.h>

namespace numsim::cas {
bool domain_traits<scalar_expression>::power_exponents_compose(
    expr_holder_t const &base, expr_holder_t const &inner,
    expr_holder_t const &outer) {
  auto integer = [](expr_holder_t const &e) {
    return detail::numeric_integer_exponent<domain_traits<scalar_expression>>(
               e) ||
           is_integer(e);
  };
  if (is_nonnegative(base) || is_positive(base) ||
      (integer(inner) && integer(outer)))
    return true;
  auto const a = try_numeric(inner);
  auto const n = try_numeric(outer);
  return a && n && detail::integer_power_composes(*a, *n);
}

bool domain_traits<scalar_expression>::nonnegative(expr_holder_t const &base) {
  return is_nonnegative(base) || is_positive(base);
}

bool domain_traits<scalar_expression>::positive(expr_holder_t const &e) {
  return is_positive(e);
}

bool domain_traits<scalar_expression>::negative(expr_holder_t const &e) {
  return is_negative(e);
}

bool domain_traits<scalar_expression>::nonpositive(expr_holder_t const &e) {
  return is_nonpositive(e) || is_negative(e);
}

bool domain_traits<scalar_expression>::indicator(expr_holder_t const &e) {
  return is_same<scalar_lt>(e) || is_same<scalar_gt>(e) ||
         is_same<scalar_le>(e) || is_same<scalar_ge>(e) ||
         is_same<scalar_eq>(e) || is_same<scalar_ne>(e);
}

bool domain_traits<scalar_expression>::defined(expr_holder_t const &e) {
  return defined_everywhere(e);
}

bool domain_traits<scalar_expression>::nonzero(expr_holder_t const &e) {
  return is_nonzero(e) || is_positive(e) || is_negative(e);
}
} // namespace numsim::cas

namespace numsim::cas::simplifier {

pow_pow::pow_pow(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<scalar_pow>()} {}

/// pow(pow(x,a),b) --> pow(x,a*b)
/// (The double-negative case pow(pow(x,-a),-b) = pow(x,ab) is covered by
/// the a*b exponent multiply above; closed #268.)
pow_pow::expr_holder_t pow_pow::compose() {
  if (detail::pow_exponents_compose<scalar_traits>(
          m_lhs_node.expr_lhs(), m_lhs_node.expr_rhs(), m_rhs))
    return pow(m_lhs_node.expr_lhs(), m_lhs_node.expr_rhs() * m_rhs);
  if (auto root = detail::root_power_normal_form<scalar_traits>(
          m_lhs_node.expr_lhs(), m_lhs_node.expr_rhs(), m_rhs))
    return std::move(*root);
  return get_default();
}

template <typename Expr>
pow_pow::expr_holder_t pow_pow::dispatch(Expr const &) {
  return compose();
}

pow_pow::expr_holder_t pow_pow::dispatch(scalar_negative const &) {
  return compose();
}

mul_pow::mul_pow(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<scalar_mul>()} {}

/// Each extracted factor composes its exponent with the outer one, so it
/// needs the same real-domain check as pow(pow(x,a),b).
bool mul_pow::factors_compose(std::vector<expr_holder_t> const &pows) const {
  for (auto const &entry : pows) {
    auto const &p{entry.get<scalar_pow>()};
    if (!detail::pow_exponents_compose<scalar_traits>(p.expr_lhs(),
                                                      p.expr_rhs(), m_rhs))
      return false;
  }
  return true;
}

// pow(scalar_mul, -rhs)
mul_pow::expr_holder_t
mul_pow::dispatch([[maybe_unused]] scalar_negative const &rhs) {
  const bool int_exp{try_int_constant(m_rhs).has_value()};
  auto mul_expr{make_expression<scalar_mul>(m_lhs_node)};
  auto &mul{mul_expr.template get<scalar_mul>()};
  // pow(x*y*pow(z,base), rhs) --> pow(x*y, rhs) * pos(z,base*rhs)
  const auto pows{get_all<scalar_pow>(m_lhs_node)};
  if (!pows.empty() && int_exp && factors_compose(pows)) {
    expr_holder_t result;
    for (const auto &expr : pows) {
      const auto &pow_expr{expr.get<scalar_pow>()};
      mul.erase_term(expr);
      mul.invalidate_hash();
      auto pow_n{pow(pow_expr.expr_lhs(), pow_expr.expr_rhs() * m_rhs)};
      if (!result.is_valid()) {
        result = std::move(pow_n);
      } else {
        result = result * std::move(pow_n);
      }
    }
    if (mul.symbol_map().empty()) {
      return (mul.coeff().is_valid() ? pow(mul.coeff(), m_rhs)
                                     : get_scalar_one()) *
             result;
    }
    if (mul.symbol_map().size() == 1 && !mul.coeff().is_valid()) {
      return pow(mul.symbol_map().begin()->second, m_rhs) * result;
    }
    return pow(mul_expr, m_rhs) * result;
  }

  return get_default();
}

template <typename Expr>
mul_pow::expr_holder_t mul_pow::dispatch([[maybe_unused]] Expr const &rhs) {
  auto mul_expr{make_expression<scalar_mul>(m_lhs_node)};
  auto &mul{mul_expr.template get<scalar_mul>()};

  // pow(x*y*pow(z,base), rhs) --> pow(x*y, rhs) * pos(z,base*rhs)
  const auto pows{get_all<scalar_pow>(m_lhs_node)};
  if (!pows.empty() && try_int_constant(m_rhs) && factors_compose(pows)) {
    expr_holder_t result;
    for (const auto &expr : pows) {
      const auto &pow_expr{expr.get<scalar_pow>()};
      mul.erase_term(expr);
      mul.invalidate_hash();
      auto pow_n{pow(pow_expr.expr_lhs(), pow_expr.expr_rhs() * m_rhs)};
      if (!result.is_valid()) {
        result = std::move(pow_n);
      } else {
        result = result * std::move(pow_n);
      }
    }
    if (mul.symbol_map().empty()) {
      return (mul.coeff().is_valid() ? pow(mul.coeff(), m_rhs)
                                     : get_scalar_one()) *
             result;
    }
    if (mul.symbol_map().size() == 1 && !mul.coeff().is_valid()) {
      return pow(mul.symbol_map().begin()->second, m_rhs) * result;
    }
    return pow(mul_expr, m_rhs) * result;
  }

  return get_default();
}

pow_base::pow_base(expr_holder_t lhs, expr_holder_t rhs)
    : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

pow_base::expr_holder_t pow_base::dispatch(scalar_exp const &) {
  return exp(m_lhs.template get<scalar_exp>().expr() * m_rhs);
}

/// pow(sqrt(x), n) is pow(pow(x,1/2), n): pow(x, n/2) where the exponents
/// compose (x >= 0, or an odd n, where both sides are undefined for x < 0),
/// otherwise kept.
pow_base::expr_holder_t pow_base::dispatch(scalar_sqrt const &) {
  auto const &radicand{m_lhs.template get<scalar_sqrt>().expr()};
  auto half = make_expression<scalar_constant>(scalar_number{1, 2});
  if (!detail::pow_exponents_compose<scalar_traits>(radicand, half, m_rhs))
    return make_expression<scalar_pow>(std::move(m_lhs), std::move(m_rhs));
  return pow(radicand, m_rhs * half);
}

pow_base::expr_holder_t pow_base::dispatch(scalar_pow const &) {
  auto &_rhs{m_rhs.template get<scalar_visitable_t>()};
  pow_pow visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

pow_base::expr_holder_t pow_base::dispatch(scalar_mul const &mul) {
  auto const positive = [](expr_holder_t const &e) { return is_positive(e); };
  // A split numeric power takes its whole part back from the coefficient
  // first, so its exponents compose instead of the coefficient being raised.
  auto const joined = detail::rejoined_powers<scalar_traits>::of(mul);
  if (joined && !is_same<scalar_mul>(*joined))
    return pow(*joined, m_rhs);
  auto const &product = joined ? joined->template get<scalar_mul>() : mul;
  if (auto r = detail::distribute_pow<scalar_traits>(product, m_rhs, positive))
    return std::move(*r);
  return make_expression<scalar_pow>(std::move(m_lhs), std::move(m_rhs));
}

} // namespace numsim::cas::simplifier
