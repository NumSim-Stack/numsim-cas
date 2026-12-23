#ifndef STRUCTURAL_MATCH_H
#define STRUCTURAL_MATCH_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/match_strategy.h>

namespace numsim::cas {
namespace detail {

// Structural matching works on exact numbers only.
inline std::optional<scalar_number>
exact_number(std::optional<scalar_number> const &value) {
  if (value && is_exact(*value))
    return value;
  return std::nullopt;
}

inline bool is_integer_number(scalar_number const &value) {
  return std::holds_alternative<std::int64_t>(value.raw());
}

inline bool is_negative_number(scalar_number const &value) {
  return numeric_less(value, scalar_number{std::int64_t{0}});
}

// floor(|value|) of an exact number.
inline std::int64_t floor_abs(scalar_number const &value) {
  if (auto const *i = std::get_if<std::int64_t>(&value.raw()))
    return *i < 0 ? -*i : *i;
  auto const &r = std::get<rational_t>(value.raw());
  return (r.num < 0 ? -r.num : r.num) / r.den;
}

template <class Base>
std::optional<scalar_number> exact_value(expression_holder<Base> const &expr) {
  return exact_number(domain_traits<Base>::try_numeric(expr));
}

} // namespace detail

// Numeric coefficient of a term (2 of 2*x) and the scaling of a term by a
// number. A domain whose scaled terms are not its n-ary product specializes
// this.
template <class Traits> struct term_scaling {
  using holder_t = typename Traits::expr_holder_t;

  static std::optional<scalar_number> coefficient(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    if constexpr (!std::is_void_v<mul_type>) {
      if (is_same<mul_type>(term)) {
        auto const &coeff = term.template get<mul_type>().coeff();
        if (coeff.is_valid())
          return detail::exact_number(Traits::try_numeric(coeff));
      }
    }
    return scalar_number{std::int64_t{1}};
  }

  static holder_t scale(scalar_number const &factor, holder_t const &term) {
    return Traits::make_constant(factor) * term;
  }

  // Equal up to the numeric coefficient: 2*x*y and x*y, 2*x and x.
  static bool same_base(holder_t const &a, holder_t const &b) {
    using mul_type = typename Traits::mul_type;
    if constexpr (!std::is_void_v<mul_type>) {
      auto const fa = factors(a);
      auto const fb = factors(b);
      return std::ranges::equal(
          fa, fb, [](auto const *l, auto const *r) { return *l == *r; });
    } else {
      return a == b;
    }
  }

private:
  static std::vector<holder_t const *> factors(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    std::vector<holder_t const *> out;
    if (is_same<mul_type>(term)) {
      for (auto const &f :
           term.template get<mul_type>().symbol_map() | std::views::values)
        out.push_back(&f);
    } else {
      out.push_back(&term);
    }
    return out;
  }
};

// Sums as multisets of like terms weighted by their coefficients; the
// constant is one more term.
template <class Traits> struct additive_terms {
  using holder_t = typename Traits::expr_holder_t;
  using node_type = typename Traits::add_type;
  using negative_type = typename Traits::negative_type;

  static std::vector<holder_t> elements(node_type const &node) {
    std::vector<holder_t> out;
    if (node.coeff().is_valid())
      out.push_back(node.coeff());
    for (auto const &term : node.symbol_map() | std::views::values)
      out.push_back(term);
    return out;
  }

  static bool same_kind(holder_t const &a, holder_t const &b) {
    bool const numeric_a = Traits::try_numeric(a).has_value();
    if (numeric_a || Traits::try_numeric(b).has_value())
      return numeric_a && Traits::try_numeric(b).has_value();
    return term_scaling<Traits>::same_base(unsigned_core(a), unsigned_core(b));
  }

  static std::optional<scalar_number> ratio(holder_t const &node_term,
                                            holder_t const &pattern_term) {
    auto const wn = weight(node_term);
    auto const wp = weight(pattern_term);
    if (!wn || !wp || *wp == scalar_number{std::int64_t{0}})
      return std::nullopt;
    return *wn / *wp;
  }

  // Every pattern term occurs the same number of times.
  static std::optional<scalar_number>
  multiplicity(std::span<scalar_number const> ratios) {
    auto const k = ratios.front();
    if (k == scalar_number{std::int64_t{0}} ||
        !std::ranges::all_of(ratios, [&](auto const &r) { return r == k; }))
      return std::nullopt;
    return k;
  }

  static bool admissible(holder_t const &, holder_t const &,
                         scalar_number const &) {
    return true;
  }

  static holder_t remainder(holder_t const &, holder_t const &,
                            scalar_number const &) {
    return {};
  }

  static std::optional<holder_t> leftover(node_type const &, node_type const &,
                                          scalar_number const &) {
    return holder_t{};
  }

  static void combine(holder_t &acc, holder_t const &element) {
    if (element.is_valid())
      acc += element;
  }

  // k*t + rest
  static holder_t rebuild(holder_t const &replacement, scalar_number const &k,
                          holder_t const &rest) {
    holder_t out;
    if (k == scalar_number{std::int64_t{1}})
      out = replacement;
    else if (k == scalar_number{std::int64_t{-1}})
      out = -replacement;
    else
      out = term_scaling<Traits>::scale(k, replacement);
    combine(out, rest);
    return out;
  }

private:
  static holder_t const &unsigned_core(holder_t const &term) {
    if (is_same<negative_type>(term))
      return unsigned_core(term.template get<negative_type>().expr());
    return term;
  }

  static std::optional<scalar_number> weight(holder_t const &term) {
    if (auto value = Traits::try_numeric(term))
      return detail::exact_number(value);
    if (is_same<negative_type>(term)) {
      auto w = weight(term.template get<negative_type>().expr());
      if (w)
        return -*w;
      return std::nullopt;
    }
    return term_scaling<Traits>::coefficient(term);
  }
};

// Factors as powers b^e with an exact exponent e; any other factor is its own
// base with e = 1.
template <class Traits> struct factor_powers {
  using holder_t = typename Traits::expr_holder_t;
  using pow_type = typename Traits::pow_type;
  using exponent_holder_t =
      std::decay_t<decltype(std::declval<pow_type const &>().expr_rhs())>;
  using exponent_base = typename exponent_holder_t::expr_type;

  static holder_t const &base(holder_t const &factor) {
    if (is_power(factor))
      return factor.template get<pow_type>().expr_lhs();
    return factor;
  }

  static scalar_number exponent(holder_t const &factor) {
    if (is_power(factor))
      return *detail::exact_value(factor.template get<pow_type>().expr_rhs());
    return scalar_number{std::int64_t{1}};
  }

  static bool same_kind(holder_t const &a, holder_t const &b) {
    return base(a) == base(b);
  }

  static std::optional<scalar_number> ratio(holder_t const &node_factor,
                                            holder_t const &pattern_factor) {
    auto const m = exponent(pattern_factor);
    if (m == scalar_number{std::int64_t{0}})
      return std::nullopt;
    return exponent(node_factor) / m;
  }

  // The largest whole number of copies that fits in every factor.
  static std::optional<scalar_number>
  multiplicity(std::span<scalar_number const> ratios) {
    bool const negative = detail::is_negative_number(ratios.front());
    std::int64_t k = std::numeric_limits<std::int64_t>::max();
    for (auto const &r : ratios) {
      if (detail::is_negative_number(r) != negative)
        return std::nullopt;
      k = std::min(k, detail::floor_abs(r));
    }
    if (k == 0)
      return std::nullopt;
    return scalar_number{negative ? -k : k};
  }

  // b^e = (b^m)^k * b^(e-k*m) must be defined exactly where b^e is: b^m has
  // to exist at b = 0 when k < 0, and for b < 0 whenever b^e does.
  static bool admissible(holder_t const &node_factor,
                         holder_t const &pattern_factor,
                         scalar_number const &k) {
    auto const m = exponent(pattern_factor);
    if (detail::is_negative_number(k) &&
        !numeric_less(scalar_number{std::int64_t{0}}, m))
      return false;
    if (detail::is_integer_number(m) ||
        !detail::is_integer_number(exponent(node_factor)))
      return true;
    if constexpr (requires(holder_t const &b) { Traits::nonnegative(b); })
      return Traits::nonnegative(base(node_factor));
    return false;
  }

  static holder_t remainder(holder_t const &node_factor,
                            holder_t const &pattern_factor,
                            scalar_number const &k) {
    auto const r = exponent(node_factor) - k * exponent(pattern_factor);
    if (r == scalar_number{std::int64_t{0}})
      return {};
    if (r == scalar_number{std::int64_t{1}})
      return base(node_factor);
    return pow(base(node_factor), number(r));
  }

  static void combine(holder_t &acc, holder_t const &element) {
    if (element.is_valid())
      acc *= element;
  }

  // pow(t, k) * rest
  static holder_t rebuild(holder_t const &replacement, scalar_number const &k,
                          holder_t const &rest) {
    holder_t out = k == scalar_number{std::int64_t{1}}
                       ? replacement
                       : holder_t{pow(replacement, number(k))};
    combine(out, rest);
    return out;
  }

private:
  static bool is_power(holder_t const &factor) {
    return is_same<pow_type>(factor) &&
           detail::exact_value(factor.template get<pow_type>().expr_rhs());
  }

  static exponent_holder_t number(scalar_number const &value) {
    return domain_traits<exponent_base>::make_constant(value);
  }
};

// Products as multisets of bases weighted by their exponents; the numeric
// coefficient divides out.
template <class Traits> struct multiplicative_factors : factor_powers<Traits> {
  using holder_t = typename Traits::expr_holder_t;
  using node_type = typename Traits::mul_type;

  static std::vector<holder_t> elements(node_type const &node) {
    std::vector<holder_t> out;
    for (auto const &factor : node.symbol_map() | std::views::values)
      out.push_back(factor);
    return out;
  }

  // c_node / c_pattern^k
  static std::optional<holder_t> leftover(node_type const &node,
                                          node_type const &pattern,
                                          scalar_number const &k) {
    auto const cn = coefficient(node);
    auto const cp = coefficient(pattern);
    if (!cn || !cp)
      return std::nullopt;
    auto const cpk = pow(*cp, k);
    if (!cpk || *cpk == scalar_number{std::int64_t{0}})
      return std::nullopt;
    auto const c = *cn / *cpk;
    if (c == scalar_number{std::int64_t{1}})
      return holder_t{};
    return Traits::make_constant(c);
  }

private:
  static std::optional<scalar_number> coefficient(node_type const &node) {
    if (!node.coeff().is_valid())
      return scalar_number{std::int64_t{1}};
    return detail::exact_number(Traits::try_numeric(node.coeff()));
  }
};

// The pattern's terms (factors) form a sub-multiset of the node's: what is
// left is the remaining terms and the parts of the matched ones that the
// multiplicity does not use up.
template <class Traits, class Algebra>
class sub_multiset_match final : public match_strategy<Traits> {
public:
  using typename match_strategy<Traits>::holder_t;
  using typename match_strategy<Traits>::residual_t;

  [[nodiscard]] std::optional<residual_t>
  match(holder_t const &node, holder_t const &pattern) const override {
    using node_type = typename Algebra::node_type;
    if (!is_same<node_type>(node) || !is_same<node_type>(pattern))
      return std::nullopt;
    auto const &n = node.template get<node_type>();
    auto const &p = pattern.template get<node_type>();
    auto const node_elements = Algebra::elements(n);
    auto const pattern_elements = Algebra::elements(p);
    if (pattern_elements.empty() ||
        pattern_elements.size() > node_elements.size())
      return std::nullopt;

    std::vector<bool> used(node_elements.size(), false);
    std::vector<std::size_t> pick;
    std::vector<scalar_number> ratios;
    for (auto const &pe : pattern_elements) {
      std::size_t i = 0;
      while (i < node_elements.size() &&
             (used[i] || !Algebra::same_kind(node_elements[i], pe)))
        ++i;
      if (i == node_elements.size())
        return std::nullopt;
      auto r = Algebra::ratio(node_elements[i], pe);
      if (!r)
        return std::nullopt;
      used[i] = true;
      pick.push_back(i);
      ratios.push_back(*r);
    }

    auto const k = Algebra::multiplicity(ratios);
    if (!k)
      return std::nullopt;
    auto rest = Algebra::leftover(n, p, *k);
    if (!rest)
      return std::nullopt;
    for (std::size_t j = 0; j < pick.size(); ++j) {
      auto const &ne = node_elements[pick[j]];
      if (!Algebra::admissible(ne, pattern_elements[j], *k))
        return std::nullopt;
      Algebra::combine(*rest, Algebra::remainder(ne, pattern_elements[j], *k));
    }
    for (std::size_t i = 0; i < node_elements.size(); ++i) {
      if (!used[i])
        Algebra::combine(*rest, node_elements[i]);
    }
    return residual_t{std::move(*rest), *k, &Algebra::rebuild};
  }
};

// pow(b, e) against pow(b, m): pow(t, k) * pow(b, e - k*m). Without an n-ary
// product in the domain only whole multiples match.
template <class Traits>
class power_match final : public match_strategy<Traits> {
public:
  using typename match_strategy<Traits>::holder_t;
  using typename match_strategy<Traits>::residual_t;

  [[nodiscard]] std::optional<residual_t>
  match(holder_t const &node, holder_t const &pattern) const override {
    using powers = factor_powers<Traits>;
    using pow_type = typename Traits::pow_type;
    if (!is_same<pow_type>(node) || !is_same<pow_type>(pattern) ||
        !powers::same_kind(node, pattern))
      return std::nullopt;
    auto const r = powers::ratio(node, pattern);
    if (!r)
      return std::nullopt;
    auto const k = powers::multiplicity(std::span(&*r, 1));
    if (!k || !powers::admissible(node, pattern, *k))
      return std::nullopt;
    auto rest = powers::remainder(node, pattern, *k);
    if constexpr (std::is_void_v<typename Traits::mul_type>) {
      if (rest.is_valid())
        return std::nullopt;
    }
    return residual_t{std::move(rest), *k, &powers::rebuild};
  }
};

template <class Traits> match_strategy<Traits> const &structural_match() {
  static exact_node_match<Traits> const exact;
  static sub_multiset_match<Traits, additive_terms<Traits>> const sums;
  static power_match<Traits> const powers;
  if constexpr (std::is_void_v<typename Traits::mul_type>) {
    static match_chain<Traits> const chain{&exact, &sums, &powers};
    return chain;
  } else {
    static sub_multiset_match<Traits, multiplicative_factors<Traits>> const
        products;
    static match_chain<Traits> const chain{&exact, &sums, &products, &powers};
    return chain;
  }
}

} // namespace numsim::cas

#endif // STRUCTURAL_MATCH_H
