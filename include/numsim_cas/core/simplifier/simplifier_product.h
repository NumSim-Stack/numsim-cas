#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_PRODUCT_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_PRODUCT_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_pow.h>

#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace numsim::cas::detail {

// Domains whose exponentials merge: exp(a)*exp(b) is exp(a+b).
template <typename Traits>
concept has_exp_type = requires { typename Traits::exp_type; };

// A product in normal form: a number times one factor per base, a factor
// being the base or pow(base, exponent). Operands are flattened into it,
// factors of one base merge by adding exponents, and rebuild() makes the node.
template <typename Traits> class product_form {
public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using mul_type = typename Traits::mul_type;
  using pow_type = typename Traits::pow_type;
  using negative_type = typename Traits::negative_type;

  void absorb(expr_holder_t const &e) {
    if (auto const v = Traits::try_numeric(e)) {
      m_number = m_number * *v;
    } else if (is_same<negative_type>(e)) {
      m_number = -m_number;
      absorb(e.template get<negative_type>().expr());
    } else if (is_same<mul_type>(e)) {
      absorb_product(e.template get<mul_type>());
    } else {
      absorb_factor(e);
    }
  }

  // Stores r, a power of the factor f, if r keeps the base of f: no other
  // factor has that base when the factors come from one normal form.
  bool insert_if_base_kept(expr_holder_t const &f, expr_holder_t const &r) {
    if (Traits::try_numeric(r) || numeric_power(r) || base_of(r) != base_of(f))
      return false;
    m_factors.emplace(r, r);
    return true;
  }

  // Zero, a number, a single factor or a product; the sign stays outside.
  [[nodiscard]] expr_holder_t rebuild() {
    if (m_factors.empty())
      return Traits::make_constant(m_number);
    if (m_number == scalar_number{0})
      return Traits::zero();
    bool const negative = numeric_less(m_number, scalar_number{0});
    auto const magnitude = negative ? -m_number : m_number;
    expr_holder_t body;
    if (magnitude == scalar_number{1} && m_factors.size() == 1) {
      body = m_factors.begin()->second;
    } else {
      body = make_expression<mul_type>();
      auto &mul = body.template get<mul_type>();
      if (magnitude != scalar_number{1})
        mul.set_coeff(Traits::make_constant(magnitude));
      mul.symbol_map() = std::move(m_factors);
      mul.invalidate_hash();
    }
    return negative ? make_expression<negative_type>(std::move(body)) : body;
  }

private:
  using factor_map = std::remove_cvref_t<
      decltype(std::declval<mul_type const &>().symbol_map())>;

  // A product built here already holds one factor per base: the first one
  // is copied whole.
  void absorb_product(mul_type const &mul) {
    if (mul.coeff().is_valid())
      absorb(mul.coeff());
    if (m_factors.empty()) {
      m_factors = mul.symbol_map();
      return;
    }
    for (auto const &f : mul.symbol_map() | std::views::values)
      absorb_factor(f);
  }

  void absorb_factor(expr_holder_t const &f) {
    if (auto const v = numeric_power(f)) {
      m_number = m_number * *v;
      return;
    }
    if (auto merged = merge_same_base(f))
      absorb(*merged);
    else
      m_factors.emplace(f, f);
  }

  // pow(c, k) of numbers with an exact value, such as pow(2,-1).
  static std::optional<scalar_number> numeric_power(expr_holder_t const &f) {
    if (!is_same<pow_type>(f))
      return std::nullopt;
    auto const &p = f.template get<pow_type>();
    auto const b = Traits::try_numeric(p.expr_lhs());
    auto const e = Traits::try_numeric(p.expr_rhs());
    if (!b || !e)
      return std::nullopt;
    return pow(*b, *e);
  }

  static bool is_exp(expr_holder_t const &f) {
    if constexpr (has_exp_type<Traits>)
      return is_same<typename Traits::exp_type>(f);
    else
      return false;
  }

  static expr_holder_t const &base_of(expr_holder_t const &f) {
    return is_same<pow_type>(f) ? f.template get<pow_type>().expr_lhs() : f;
  }

  static expr_holder_t exponent_of(expr_holder_t const &f) {
    return is_same<pow_type>(f) ? f.template get<pow_type>().expr_rhs()
                                : Traits::one();
  }

  // Takes the factor sharing a base with f out of the map and returns the
  // two combined: exponents add, and exponentials add their arguments.
  std::optional<expr_holder_t> merge_same_base(expr_holder_t const &f) {
    auto const take = [&](auto it, expr_holder_t merged) {
      m_factors.erase(it);
      return std::optional<expr_holder_t>{std::move(merged)};
    };
    if constexpr (has_exp_type<Traits>) {
      using exp_type = typename Traits::exp_type;
      if (is_exp(f)) {
        auto const it = std::ranges::find_if(
            m_factors, [](auto const &kv) { return is_exp(kv.second); });
        if (it == m_factors.end())
          return std::nullopt;
        return take(it, exp(it->second.template get<exp_type>().expr() +
                            f.template get<exp_type>().expr()));
      }
    }
    // Every factor has one base, base_of: pow(pow(x,2),k) has the base
    // pow(x,2), not x, so the merge does not depend on the order.
    auto const &base = base_of(f);
    auto const exponent = exponent_of(f);
    if (auto const it = m_factors.find(base);
        it != m_factors.end() && !is_same<pow_type>(it->second))
      return take(it, pow(base, Traits::one() + exponent));
    for (auto it = m_factors.begin(); it != m_factors.end(); ++it) {
      auto const p = is_same_r<pow_type>(it->second);
      if (p && p->get().expr_lhs() == base)
        return take(it, pow(base, p->get().expr_rhs() + exponent));
    }
    return std::nullopt;
  }

  scalar_number m_number{1};
  factor_map m_factors;
};

template <typename Traits>
std::size_t product_size(typename Traits::expr_holder_t const &e) {
  if (is_same<typename Traits::negative_type>(e))
    return product_size<Traits>(
        e.template get<typename Traits::negative_type>().expr());
  if (is_same<typename Traits::mul_type>(e))
    return e.template get<typename Traits::mul_type>().size();
  return 0;
}

// lhs * rhs in normal form; the larger product is absorbed first, so it is
// copied once instead of rebuilt factor by factor.
template <typename Traits>
typename Traits::expr_holder_t
multiply(typename Traits::expr_holder_t const &lhs,
         typename Traits::expr_holder_t const &rhs) {
  bool const rhs_first = product_size<Traits>(rhs) > product_size<Traits>(lhs);
  product_form<Traits> p;
  p.absorb(rhs_first ? rhs : lhs);
  p.absorb(rhs_first ? lhs : rhs);
  return p.rebuild();
}

// pow(product, n) as the product of the factor powers, for an integer n, or
// for any numeric n when the coefficient and every factor are positive.
template <typename Traits, typename Positive>
std::optional<typename Traits::expr_holder_t>
distribute_pow(typename Traits::mul_type const &mul,
               typename Traits::expr_holder_t const &n, Positive is_positive) {
  auto const v = Traits::try_numeric(n);
  if (!v)
    return std::nullopt;
  if (!pow_integer_exponent(*v)) {
    auto const c = Traits::try_numeric(mul.coeff());
    if (mul.coeff().is_valid() && (!c || !numeric_less(scalar_number{0}, *c)))
      return std::nullopt;
    for (auto const &f : mul.symbol_map() | std::views::values)
      if (!is_positive(f))
        return std::nullopt;
  }
  // The factors have distinct bases; a power that keeps its base is stored
  // without a search, the others are absorbed afterwards.
  product_form<Traits> p;
  std::vector<typename Traits::expr_holder_t> rest;
  for (auto const &f : mul.symbol_map() | std::views::values)
    if (auto r = pow(f, n); !p.insert_if_base_kept(f, r))
      rest.push_back(std::move(r));
  if (mul.coeff().is_valid())
    p.absorb(pow(mul.coeff(), n));
  for (auto const &r : rest)
    p.absorb(r);
  return p.rebuild();
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_PRODUCT_H
