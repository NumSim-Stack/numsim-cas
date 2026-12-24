#ifndef SIMPLIFIER_MUL_H
#define SIMPLIFIER_MUL_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_pow.h>

#include <algorithm>
#include <optional>
#include <vector>

namespace numsim::cas {
namespace detail {

//==============================================================================
// mul_dispatch<Traits, Derived> — Base algorithm for A * B
//==============================================================================
template <typename Traits, typename Derived = void>
requires arithmetic_expression_domain<typename Traits::expression_type>
class mul_dispatch {
public:
  using expr_holder_t = typename Traits::expr_holder_t;

  mul_dispatch(expr_holder_t lhs, expr_holder_t rhs)
      : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

  expr_holder_t get_default() {
    using mul_type = typename Traits::mul_type;
    using pow_type = typename Traits::pow_type;

    // Same factor: x * x → pow(x, 2), also where NaN makes == false
    if (same_term(m_lhs, m_rhs)) {
      return make_expression<pow_type>(m_lhs,
                                       Traits::make_constant(scalar_number{2}));
    }

    auto lhs_val = Traits::try_numeric(m_lhs);
    auto rhs_val = Traits::try_numeric(m_rhs);

    // Both numeric: multiply directly
    if (lhs_val && rhs_val) {
      if (auto const v = folded(*lhs_val * *rhs_val, *lhs_val, *rhs_val))
        return Traits::make_constant(*v);
      return kept_operation<Traits, mul_type>(m_lhs, m_rhs);
    }

    // Identity: 1 * expr → expr
    if (lhs_val && *lhs_val == scalar_number{1}) {
      return m_rhs;
    }
    if (rhs_val && *rhs_val == scalar_number{1}) {
      return m_lhs;
    }

    // Create mul n_ary tree: numerics as coeff, others as children
    auto mul_new{make_expression<mul_type>()};
    auto &mul{mul_new.template get<mul_type>()};
    if (lhs_val) {
      mul.set_coeff(m_lhs);
    } else {
      mul.push_back(m_lhs);
    }
    if (rhs_val) {
      mul.set_coeff(m_rhs);
    } else {
      mul.push_back(m_rhs);
    }
    return mul_new;
  }

  template <typename Expr> expr_holder_t dispatch(Expr const &) {
    return get_default();
  }

  // expr * 0 → 0
  expr_holder_t dispatch(typename Traits::zero_type const &) { return m_rhs; }

  // expr * 1 → expr
  expr_holder_t dispatch(typename Traits::one_type const &) { return m_lhs; }

  // x * (x*y*z) → merge x into the existing mul (combining a duplicate
  // factor into a pow instead of throwing on duplicate insertion, #346)
  expr_holder_t dispatch(typename Traits::mul_type const &rhs) {
    auto mul{make_expression<typename Traits::mul_type>(rhs)};
    mul.template get<typename Traits::mul_type>().merge_or_insert_mul(m_lhs);
    return mul;
  }

protected:
  expr_holder_t m_lhs;
  expr_holder_t m_rhs;
};

//==============================================================================
// split_shared_pow_product<Traits> — pow(a*b, n) meeting a factor of a*b
//==============================================================================

/// The factor's base: x for pow(x, k), the factor itself otherwise.
template <typename Traits>
typename Traits::expr_holder_t
pow_split_base(typename Traits::expr_holder_t const &factor) {
  using pow_type = typename Traits::pow_type;
  if (is_same<pow_type>(factor))
    return factor.template get<pow_type>().expr_lhs();
  return factor;
}

/// The non-numeric factors of a product, or the expression itself.
template <typename Traits>
std::vector<typename Traits::expr_holder_t>
pow_split_factors(typename Traits::expr_holder_t const &expr) {
  using mul_type = typename Traits::mul_type;
  std::vector<typename Traits::expr_holder_t> out;
  if (is_same<mul_type>(expr)) {
    for (auto const &[key, factor] : expr.template get<mul_type>().symbol_map())
      out.push_back(factor);
  } else if (!Traits::try_numeric(expr)) {
    out.push_back(expr);
  }
  return out;
}

/// pow(M, n) * other with each factor f of M whose base `other` holds split
/// out and multiplied into `other` first, so pow(f, n) meets its partner;
/// nullopt if none is shared or `splits` refuses the split.
template <typename Traits, typename Splits>
std::optional<typename Traits::expr_holder_t>
split_pow_of_product(typename Traits::expr_holder_t const &power,
                     typename Traits::expr_holder_t const &other,
                     std::vector<typename Traits::expr_holder_t> const &bases,
                     Splits const &splits) {
  using mul_type = typename Traits::mul_type;
  using pow_type = typename Traits::pow_type;
  if (!is_same<pow_type>(power))
    return std::nullopt;
  auto const &node{power.template get<pow_type>()};
  if (!is_same<mul_type>(node.expr_lhs()))
    return std::nullopt;
  auto const &product{node.expr_lhs().template get<mul_type>()};
  auto const &n{node.expr_rhs()};
  auto const is_shared = [&bases, &n](typename Traits::expr_holder_t const &f) {
    if (std::ranges::find(bases, pow_split_base<Traits>(f)) == bases.end())
      return false;
    if (is_same<pow_type>(f)) {
      auto const &factor = f.template get<pow_type>();
      return pow_exponents_compose<Traits>(factor.expr_lhs(), factor.expr_rhs(),
                                           n);
    }
    return true;
  };
  bool shared{false};
  for (auto const &[key, factor] : product.symbol_map())
    shared = shared || is_shared(factor);
  if (!shared || !splits(product, n))
    return std::nullopt;
  auto rest{product.coeff().is_valid() ? product.coeff() : Traits::one()};
  auto result{other};
  for (auto const &[key, factor] : product.symbol_map()) {
    if (is_shared(factor))
      result = pow(factor, n) * result;
    else
      rest = rest * factor;
  }
  return pow(rest, n) * result;
}

/// pow(a*b, n), or a product holding one.
template <typename Traits>
bool holds_pow_of_product(typename Traits::expr_holder_t const &expr) {
  using mul_type = typename Traits::mul_type;
  using pow_type = typename Traits::pow_type;
  auto const pow_of_product = [](typename Traits::expr_holder_t const &e) {
    return is_same<pow_type>(e) &&
           is_same<mul_type>(e.template get<pow_type>().expr_lhs());
  };
  if (pow_of_product(expr))
    return true;
  if (!is_same<mul_type>(expr))
    return false;
  auto const &product = expr.template get<mul_type>();
  if (!product.template may_hold<pow_type>())
    return false;
  for (auto const &[key, factor] : product.symbol_map())
    if (pow_of_product(factor))
      return true;
  return false;
}

/// self * other with the first pow(a*b, n) of `self` that shares a base
/// with `other` split; the rest of `self` multiplies in afterwards.
template <typename Traits, typename Splits>
std::optional<typename Traits::expr_holder_t>
split_one_side(typename Traits::expr_holder_t const &self,
               typename Traits::expr_holder_t const &other,
               Splits const &splits) {
  using mul_type = typename Traits::mul_type;
  if (!holds_pow_of_product<Traits>(self))
    return std::nullopt;
  std::vector<typename Traits::expr_holder_t> bases;
  for (auto const &factor : pow_split_factors<Traits>(other))
    bases.push_back(pow_split_base<Traits>(factor));
  if (bases.empty())
    return std::nullopt;
  if (auto split = split_pow_of_product<Traits>(self, other, bases, splits))
    return split;
  if (!is_same<mul_type>(self))
    return std::nullopt;
  auto const &product{self.template get<mul_type>()};
  for (auto const &[key, factor] : product.symbol_map()) {
    auto split = split_pow_of_product<Traits>(factor, other, bases, splits);
    if (!split)
      continue;
    auto result{*split};
    for (auto const &[k, f] : product.symbol_map())
      if (!(f == factor))
        result = f * result;
    return product.coeff().is_valid() ? product.coeff() * result : result;
  }
  return std::nullopt;
}

/// lhs * rhs where one side is, or holds, pow(a*b, n) and the other holds a
/// factor of base a: splitting pow(a, n) out lets a * pow(a, n) merge.
template <typename Traits, typename Splits>
std::optional<typename Traits::expr_holder_t>
split_shared_pow_product(typename Traits::expr_holder_t const &lhs,
                         typename Traits::expr_holder_t const &rhs,
                         Splits const &splits) {
  if (auto result = split_one_side<Traits>(lhs, rhs, splits))
    return result;
  return split_one_side<Traits>(rhs, lhs, splits);
}

} // namespace detail
} // namespace numsim::cas

#endif // SIMPLIFIER_MUL_H
