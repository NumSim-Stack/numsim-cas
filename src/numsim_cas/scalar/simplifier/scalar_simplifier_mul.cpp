#include <numsim_cas/scalar/scalar_definitions.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/simplifier/scalar_simplifier_mul.h>

#include <algorithm>

namespace numsim::cas {
namespace simplifier {

namespace {
expression_holder<scalar_expression>
factor_base(expression_holder<scalar_expression> const &factor) {
  if (is_same<scalar_pow>(factor)) {
    return factor.get<scalar_pow>().expr_lhs();
  }
  return factor;
}

// The product without its coefficient; a single factor stands for itself.
expression_holder<scalar_expression> without_coeff(scalar_mul const &mul) {
  if (mul.symbol_map().size() == 1)
    return mul.symbol_map().begin()->second;
  auto result{make_expression<scalar_mul>(mul)};
  result.get<scalar_mul>().set_coeff(expression_holder<scalar_expression>{});
  return result;
}

// A product with a factor erased: its coefficient or its one factor where
// nothing else is left, so a degenerate product never leaves this file.
expression_holder<scalar_expression>
collapsed(expression_holder<scalar_expression> expr) {
  auto &mul{expr.get<scalar_mul>()};
  mul.invalidate_hash();
  if (mul.symbol_map().empty())
    return mul.coeff().is_valid() ? mul.coeff() : get_scalar_one();
  if (mul.symbol_map().size() == 1 && !mul.coeff().is_valid())
    return mul.symbol_map().begin()->second;
  return expr;
}

bool has_numeric_coeff(scalar_mul const &mul) {
  return mul.coeff().is_valid() &&
         scalar_traits::try_numeric(mul.coeff()).has_value();
}
} // namespace

// pow(a*b, n) = pow(a, n)*pow(b, n) for integer n; otherwise only for a
// numeric n with every factor positive.
std::optional<expression_holder<scalar_expression>>
split_shared_pow_product(expression_holder<scalar_expression> const &lhs,
                         expression_holder<scalar_expression> const &rhs) {
  auto const splits = [](scalar_mul const &product,
                         expression_holder<scalar_expression> const &n) {
    if (try_int_constant(n))
      return true;
    if (!scalar_traits::try_numeric(n) ||
        (product.coeff().is_valid() && !is_positive(product.coeff())))
      return false;
    return std::ranges::all_of(product.symbol_map(), [](auto const &entry) {
      return is_positive(entry.second);
    });
  };
  return detail::split_shared_pow_product<scalar_traits>(lhs, rhs, splits);
}

expression_holder<scalar_expression> times_base(scalar_pow const &power) {
  return pow(power.expr_lhs(), power.expr_rhs() + get_scalar_one());
}

expression_holder<scalar_expression>
mul_with_factor(scalar_mul const &mul,
                expression_holder<scalar_expression> factor) {
  auto result{make_expression<scalar_mul>(mul)};
  auto &tree{result.get<scalar_mul>()};
  const auto base{factor_base(factor)};
  for (const auto &child : mul.symbol_map() | std::views::values) {
    if (factor_base(child) != base) {
      continue;
    }
    auto combined{child * factor};
    tree.symbol_map().erase(child);
    tree.invalidate_hash();
    // The rest may have collapsed, and the combined factor may be one.
    expression_holder<scalar_expression> rest{result};
    if (tree.symbol_map().empty()) {
      rest = tree.coeff().is_valid() ? tree.coeff() : get_scalar_one();
    } else if (tree.symbol_map().size() == 1 && !tree.coeff().is_valid()) {
      rest = tree.symbol_map().begin()->second;
    }
    return std::move(rest) * std::move(combined);
  }
  tree.push_back(std::move(factor));
  return result;
}

constant_mul::constant_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<scalar_constant>()} {}

constant_mul::expr_holder_t constant_mul::dispatch(scalar_constant const &rhs) {
  return scalar_traits::make_constant(m_lhs_node.value() * rhs.value());
}

constant_mul::expr_holder_t
constant_mul::dispatch([[maybe_unused]] scalar_mul const &rhs) {
  // Rebuilt as number * rest, so a coefficient folding to 1 or -1 drops.
  if (has_numeric_coeff(rhs))
    return scalar_traits::make_constant(get_coefficient<scalar_traits>(rhs, 1) *
                                        m_lhs_node.value()) *
           without_coeff(rhs);
  auto mul_expr{make_expression<scalar_mul>(rhs)};
  auto &mul{mul_expr.template get<scalar_mul>()};
  auto coeff{get_coefficient<scalar_traits>(mul, 1) * m_lhs_node.value()};
  mul.set_coeff(scalar_traits::make_constant(coeff));
  return mul_expr;
}

n_ary_mul::n_ary_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<scalar_mul>()} {}

// expr * constant
n_ary_mul::expr_holder_t
n_ary_mul::dispatch([[maybe_unused]] scalar_constant const &rhs) {
  if (has_numeric_coeff(m_lhs_node))
    return (m_lhs_node.coeff() * m_rhs) * without_coeff(m_lhs_node);
  auto mul_expr{make_expression<scalar_mul>(m_lhs_node)};
  auto &mul{mul_expr.template get<scalar_mul>()};
  auto coeff{mul.coeff().is_valid() ? mul.coeff() * m_rhs : m_rhs};
  mul.set_coeff(std::move(coeff));
  return mul_expr;
}

n_ary_mul::expr_holder_t
n_ary_mul::dispatch([[maybe_unused]] scalar const &rhs) {
  return mul_with_factor(m_lhs_node, std::move(m_rhs));
}

n_ary_mul::expr_holder_t
n_ary_mul::dispatch([[maybe_unused]] scalar_pow const &rhs) {
  auto expr_mul{make_expression<scalar_mul>(m_lhs_node)};
  auto &mul{expr_mul.template get<scalar_mul>()};

  const auto &smap{m_lhs_node.symbol_map()};
  if (smap.contains(rhs.expr_lhs())) {
    mul.symbol_map().erase(rhs.expr_lhs());
    return collapsed(expr_mul) *
           pow(rhs.expr_lhs(), rhs.expr_rhs() + get_scalar_one());
  }

  const auto pows{get_all<scalar_pow>(m_lhs_node)};
  for (const auto &expr : pows) {
    if (auto pow{simplify_scalar_pow_pow_mul(expr.template get<scalar_pow>(),
                                             rhs)}) {
      mul.symbol_map().erase(expr);
      return collapsed(expr_mul) * std::move(*pow);
    }
  }

  mul.push_back(std::move(m_rhs));
  return expr_mul;
}

// (x*y*z)*(x*y*z)
n_ary_mul::expr_holder_t
n_ary_mul::dispatch([[maybe_unused]] scalar_mul const &rhs) {
  auto expr_mul{make_expression<scalar_mul>(m_lhs_node)};

  if (rhs.coeff().is_valid())
    expr_mul *= rhs.coeff();

  for (const auto &expr : rhs.symbol_map() | std::views::values) {
    expr_mul = expr_mul * expr;
  }
  return expr_mul;
}

// ------------------------------------------------------------
// exp_mul
// ------------------------------------------------------------
exp_mul::exp_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<scalar_exp>()} {}

// exp(a)*exp(b) --> exp(a+b)
exp_mul::expr_holder_t exp_mul::dispatch(scalar_exp const &rhs) {
  return exp(m_lhs_node.expr() + rhs.expr());
}

// exp(a)*(x*exp(b)*...) --> x*exp(a+b)*...
exp_mul::expr_holder_t exp_mul::dispatch(scalar_mul const &rhs) {
  auto expr_mul{make_expression<scalar_mul>(rhs)};
  auto &mul{expr_mul.template get<scalar_mul>()};

  const auto exps{get_all<scalar_exp>(rhs)};
  for (const auto &e : exps) {
    mul.symbol_map().erase(e);
    mul.invalidate_hash();
    expr_mul = std::move(expr_mul) *
               exp(m_lhs_node.expr() + e.template get<scalar_exp>().expr());
    return expr_mul;
  }

  mul.push_back(std::move(m_lhs));
  return expr_mul;
}

// ------------------------------------------------------------
// n_ary_mul::dispatch(scalar_exp)
// ------------------------------------------------------------
n_ary_mul::expr_holder_t
n_ary_mul::dispatch([[maybe_unused]] scalar_exp const &rhs) {
  auto expr_mul{make_expression<scalar_mul>(m_lhs_node)};
  auto &mul{expr_mul.template get<scalar_mul>()};

  const auto exps{get_all<scalar_exp>(m_lhs_node)};
  for (const auto &e : exps) {
    mul.symbol_map().erase(e);
    mul.invalidate_hash();
    expr_mul = std::move(expr_mul) *
               exp(e.template get<scalar_exp>().expr() + rhs.expr());
    return expr_mul;
  }

  mul.push_back(m_rhs);
  return expr_mul;
}

scalar_pow_mul::scalar_pow_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<scalar_pow>()} {}

scalar_pow_mul::expr_holder_t
scalar_pow_mul::dispatch([[maybe_unused]] scalar const &rhs) {
  const auto &pow_base{m_lhs_node.expr_lhs()};
  if (pow_base == m_rhs) {
    const auto rhs_expr{m_lhs_node.expr_rhs() + get_scalar_one()};
    return pow(m_lhs_node.expr_lhs(), rhs_expr);
  }

  return get_default();
}

// pow(expr, base_lhs) * pow(expr, base_rhs) --> pow(expr, base_lhs+base_rhs)
// pow(expr_lhs, base) * pow(expr_rhs, base) --> pow(expr_lhs * expr_rhs,
// base)
scalar_pow_mul::expr_holder_t
scalar_pow_mul::dispatch([[maybe_unused]] scalar_pow const &rhs) {
  if (m_lhs_node.expr_lhs() == rhs.expr_lhs()) {
    const auto rhs_expr{m_lhs_node.expr_rhs() + rhs.expr_rhs()};
    return pow(m_lhs_node.expr_lhs(), rhs_expr);
  }

  // x^a * y^a --> (x*y)^a only for integer a (#345; mirrors
  // simplify_scalar_pow_pow_mul's guard)
  if (m_lhs_node.expr_rhs() == rhs.expr_rhs() &&
      is_integer_exponent(m_lhs_node.expr_rhs())) {
    const auto lhs_expr{m_lhs_node.expr_lhs() * rhs.expr_lhs()};
    return pow(lhs_expr, m_lhs_node.expr_rhs());
  }

  return get_default();
}

// pow(x,1) * (x*y*z)
scalar_pow_mul::expr_holder_t
scalar_pow_mul::dispatch([[maybe_unused]] scalar_mul const &rhs) {
  auto expr_mul{make_expression<scalar_mul>(rhs)};
  auto &mul{expr_mul.template get<scalar_mul>()};

  const auto &smap{rhs.symbol_map()};
  if (smap.contains(m_lhs_node.expr_lhs())) {
    mul.symbol_map().erase(m_lhs_node.expr_lhs());
    return collapsed(std::move(expr_mul)) *
           pow(m_lhs_node.expr_lhs(), m_lhs_node.expr_rhs() + get_scalar_one());
  }

  const auto pows{get_all<scalar_pow>(rhs)};
  for (const auto &expr : pows) {
    if (auto pow{simplify_scalar_pow_pow_mul(
            m_lhs_node, expr.template get<scalar_pow>())}) {
      mul.symbol_map().erase(expr);
      return collapsed(std::move(expr_mul)) * std::move(*pow);
    }
  }

  mul.push_back(std::move(m_lhs));
  return expr_mul;
}

symbol_mul::symbol_mul(expr_holder_t lhs, expr_holder_t rhs)
    : base(std::move(lhs), std::move(rhs)),
      m_lhs_node{base::m_lhs.template get<scalar>()} {}

/// x*x --> pow(x,2)
symbol_mul::expr_holder_t symbol_mul::dispatch(scalar const &rhs) {
  // deep compare: distinct nodes may carry the same symbol
  if (m_lhs_node == rhs) {
    return make_expression<scalar_pow>(std::move(m_rhs),
                                       make_expression<scalar_constant>(2));
  }
  return get_default();
}

/// x * pow(x,expr) --> pow(x,expr+1)
symbol_mul::expr_holder_t symbol_mul::dispatch(scalar_pow const &rhs) {
  if (m_lhs == rhs.expr_lhs()) {
    return pow(m_lhs, rhs.expr_rhs() + get_scalar_one());
  }

  return get_default();
}

mul_base::mul_base(expr_holder_t lhs, expr_holder_t rhs)
    : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

mul_base::expr_holder_t mul_base::dispatch(scalar_negative const &lhs) {
  auto expr{lhs.expr() * m_rhs};
  return -expr;
}

mul_base::expr_holder_t mul_base::dispatch(scalar_constant const &) {
  auto &_rhs{m_rhs.template get<scalar_visitable_t>()};
  constant_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

mul_base::expr_holder_t mul_base::dispatch(scalar_mul const &) {
  auto &_rhs{m_rhs.template get<scalar_visitable_t>()};
  n_ary_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

mul_base::expr_holder_t mul_base::dispatch(scalar const &) {
  auto &_rhs{m_rhs.template get<scalar_visitable_t>()};
  symbol_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

mul_base::expr_holder_t mul_base::dispatch(scalar_pow const &) {
  auto &_rhs{m_rhs.template get<scalar_visitable_t>()};
  scalar_pow_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

mul_base::expr_holder_t mul_base::dispatch(scalar_exp const &) {
  auto &_rhs{m_rhs.template get<scalar_visitable_t>()};
  exp_mul visitor(std::move(m_lhs), std::move(m_rhs));
  return _rhs.accept(visitor);
}

// zero * expr --> zero
mul_base::expr_holder_t mul_base::dispatch(scalar_zero const &) {
  return m_lhs;
}

// one * expr --> expr
mul_base::expr_holder_t mul_base::dispatch(scalar_one const &) { return m_rhs; }

} // namespace simplifier
} // namespace numsim::cas
