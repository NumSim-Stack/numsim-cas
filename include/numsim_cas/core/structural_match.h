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
#include <numsim_cas/core/term_scaling.h>

namespace numsim::cas {
namespace detail {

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

} // namespace detail

// A pattern seen as an n-ary node of an algebra, times a sign.
template <class Node> struct pattern_form {
  Node const *node;
  scalar_number sign;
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

  static std::optional<pattern_form<node_type>>
  as_pattern(holder_t const &pattern) {
    if (!is_same<node_type>(pattern))
      return std::nullopt;
    return pattern_form<node_type>{&pattern.template get<node_type>(),
                                   scalar_number{std::int64_t{1}}};
  }

  static std::optional<holder_t> leftover(node_type const &,
                                          pattern_form<node_type> const &,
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

  // A product, or the negation of one: -(x*y) has coefficient -1.
  static std::optional<pattern_form<node_type>>
  as_pattern(holder_t const &pattern) {
    using negative_type = typename Traits::negative_type;
    if (is_same<node_type>(pattern))
      return pattern_form<node_type>{&pattern.template get<node_type>(),
                                     scalar_number{std::int64_t{1}}};
    if (is_same<negative_type>(pattern)) {
      auto const &inner = pattern.template get<negative_type>().expr();
      if (is_same<node_type>(inner))
        return pattern_form<node_type>{&inner.template get<node_type>(),
                                       scalar_number{std::int64_t{-1}}};
    }
    return std::nullopt;
  }

  // c_node / c_pattern^k; the node's coefficient stays as it is, exact or
  // not, when nothing is divided.
  static std::optional<holder_t>
  leftover(node_type const &node, pattern_form<node_type> const &pattern,
           scalar_number const &k) {
    auto const cp = coefficient(*pattern.node);
    if (!cp)
      return std::nullopt;
    auto const cpk = pow(pattern.sign * *cp, k);
    if (!cpk || *cpk == scalar_number{std::int64_t{0}})
      return std::nullopt;
    if (*cpk == scalar_number{std::int64_t{1}})
      return node.coeff();
    auto const cn = coefficient(node);
    if (!cn)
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
    if (!is_same<node_type>(node))
      return std::nullopt;
    auto const form = Algebra::as_pattern(pattern);
    if (!form)
      return std::nullopt;
    auto const &n = node.template get<node_type>();
    auto const node_elements = Algebra::elements(n);
    auto const pattern_elements = Algebra::elements(*form->node);
    if (pattern_elements.empty() ||
        pattern_elements.size() > node_elements.size())
      return std::nullopt;

    std::vector<bool> used(node_elements.size(), false);
    std::vector<std::size_t> pick;
    std::vector<scalar_number> ratios;
    for (auto const &pe : pattern_elements) {
      auto const i = find(node_elements, used, pe);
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
    auto rest = Algebra::leftover(n, *form, *k);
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

private:
  // An unused element equal to `pe`, else the first of its kind: a product
  // that keeps d and pow(d,-1) apart has two factors of base d.
  static std::size_t find(std::vector<holder_t> const &elements,
                          std::vector<bool> const &used, holder_t const &pe) {
    auto const n = elements.size();
    for (std::size_t i = 0; i < n; ++i) {
      if (!used[i] && elements[i] == pe)
        return i;
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (!used[i] && Algebra::same_kind(elements[i], pe))
        return i;
    }
    return n;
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
