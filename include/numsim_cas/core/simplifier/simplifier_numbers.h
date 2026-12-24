#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/holds_nonfinite.h>
#include <numsim_cas/core/scalar_number.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::cas::detail {

// Numbers fold as reals: an inf or NaN constant is kept as built, and a fold
// to inf or NaN, or one that turns exact values into a double, is not done;
// the operation stays as written, as 1/0 does (docs/definedness.md).
[[nodiscard]] inline bool is_finite(scalar_number const &v) {
  return std::visit(
      [](auto const &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, double>)
          return std::isfinite(x);
        else if constexpr (std::is_same_v<T, std::complex<double>>)
          return std::isfinite(x.real()) && std::isfinite(x.imag());
        else
          return true;
      },
      v.raw());
}

// The result of a fold of numbers, or nothing when the fold is not done.
template <typename... Operands>
[[nodiscard]] std::optional<scalar_number> folded(scalar_number const &result,
                                                  Operands const &...operands) {
  if (!is_finite(result) || !(is_finite(operands) && ...))
    return std::nullopt;
  if ((is_exact(operands) && ...) && !is_exact(result))
    return std::nullopt;
  return result;
}

// Whether a number acts as the identity or annihilator n at the merge step:
// next to a non-number a 0 or 1 of any kind does; next to a number it can fold
// into only an exact one does, so numbers keep their kind (a double stays a
// double).
inline bool acts_as(std::optional<scalar_number> const &v, int n,
                    bool next_to_number) {
  return v && *v == scalar_number{n} && (is_exact(*v) || !next_to_number);
}

[[nodiscard]] inline bool is_nan(scalar_number const &v) {
  return std::visit(
      [](auto const &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, double>)
          return std::isnan(x);
        else if constexpr (std::is_same_v<T, std::complex<double>>)
          return std::isnan(x.real()) || std::isnan(x.imag());
        else
          return false;
      },
      v.raw());
}

// Whether a and b are the same inf, or both NaN: a + b is then a.
[[nodiscard]] inline bool same_nonfinite(scalar_number const &a,
                                         scalar_number const &b) {
  return !is_finite(a) && !is_finite(b) && (is_nan(a) ? is_nan(b) : a == b);
}

// Whether b and not a is kept of two that are the same_nonfinite: of nan and
// -nan the one without a sign, so the kept form does not depend on order.
[[nodiscard]] inline bool kept_instead(scalar_number const &a,
                                       scalar_number const &b) {
  auto const *x = std::get_if<double>(&a.raw());
  auto const *y = std::get_if<double>(&b.raw());
  return x && y && std::signbit(*x) && !std::signbit(*y);
}

// The order kept numbers are stored in: by value, an exact number before a
// double of the same value, NaN last and a NaN without a sign first of them.
[[nodiscard]] inline bool number_before(scalar_number const &a,
                                        scalar_number const &b) {
  if (is_nan(a) || is_nan(b))
    return is_nan(a) != is_nan(b) ? is_nan(b) : kept_instead(b, a);
  if (numeric_less(a, b) || numeric_less(b, a))
    return numeric_less(a, b);
  return is_exact(a) && !is_exact(b);
}

// Numbers, each with how often it occurs.
using counted_numbers = std::vector<std::pair<scalar_number, std::uint64_t>>;

// Joins two numbers of v as join (a fold of a sum or a product) says until no
// two of them join: the first pair in order joins, as often as both occur.
// The result depends only on the numbers, not on the order they came in.
// No two of the first `clean` numbers of v join, as the numbers a join left
// do not; since a pair that does not join never does, only pairs with a new
// number, or one a join made, are tried. An exact 0 or 1 is always tried.
template <typename Join>
void join_all(counted_numbers &v, Join const &join, std::size_t clean = 0) {
  struct entry {
    scalar_number n;
    std::uint64_t k;
    bool fresh;
  };
  auto const special = [](scalar_number const &n) {
    return is_exact(n) && (n == scalar_number{0} || n == scalar_number{1} ||
                           n == scalar_number{-1});
  };
  std::vector<entry> e;
  e.reserve(v.size() + 1);
  for (std::size_t i = 0; i < v.size(); ++i)
    e.push_back({v[i].first, v[i].second, i >= clean || special(v[i].first)});
  // Sorted, each number once; a count that grew can pair with itself.
  auto const merge = [&e] {
    std::ranges::sort(e, number_before, &entry::n);
    std::vector<entry> out;
    out.reserve(e.size());
    for (auto const &x : e)
      if (x.k == 0)
        continue;
      else if (!out.empty() && !number_before(out.back().n, x.n)) {
        out.back().k += x.k;
        out.back().fresh = true;
      } else
        out.push_back(x);
    e = std::move(out);
  };
  auto const try_pair = [&e, &join](std::size_t i, std::size_t j) {
    if (i == j && e[i].k < 2)
      return false;
    auto const r = join(e[i].n, e[j].n);
    if (!r)
      return false;
    auto const m = i == j ? e[i].k / 2 : std::min(e[i].k, e[j].k);
    e[i].k -= m;
    e[j].k -= m;
    e.push_back({*r, m, true});
    return true;
  };
  // The first pair (i, j), i <= j, that joins; one of them is fresh.
  auto const join_one = [&e, &try_pair] {
    std::vector<std::size_t> fresh;
    for (std::size_t i = 0; i < e.size(); ++i)
      if (e[i].fresh)
        fresh.push_back(i);
    for (std::size_t i = 0; i < e.size(); ++i)
      if (e[i].fresh) {
        for (std::size_t j = i; j < e.size(); ++j)
          if (try_pair(i, j))
            return true;
      } else {
        for (auto it = std::ranges::lower_bound(fresh, i); it != fresh.end();
             ++it)
          if (try_pair(i, *it))
            return true;
      }
    return false;
  };
  merge();
  while (join_one())
    merge();
  v.clear();
  for (auto const &x : e)
    v.emplace_back(x.n, x.k);
}

// The join of two magnitudes of a product: an exact 1, and an exact 0 next
// to a finite number, act as they do next to a number (acts_as).
struct product_join {
  std::optional<scalar_number> operator()(scalar_number const &a,
                                          scalar_number const &b) const {
    if ((acts_as(a, 0, true) && is_finite(b)) || acts_as(b, 1, true))
      return a;
    if ((acts_as(b, 0, true) && is_finite(a)) || acts_as(a, 1, true))
      return b;
    return folded(a * b, a, b);
  }
};

// The join of two numbers of a sum; an exact 0 acts as it does next to a
// number, and a zero of any kind next to inf or NaN, which it leaves as is.
struct sum_join {
  std::optional<scalar_number> operator()(scalar_number const &a,
                                          scalar_number const &b) const {
    auto const zero = [](scalar_number const &v) {
      return v == scalar_number{0};
    };
    if (acts_as(b, 0, true) || (zero(b) && !is_finite(a)))
      return a;
    if (acts_as(a, 0, true) || (zero(a) && !is_finite(b)))
      return b;
    return folded(a + b, a, b);
  }
};

// The numbers of a product that do not all fold: whether the product is
// negative, and the magnitudes that are left, none of them an exact 1.
struct kept_product {
  bool negative = false;
  counted_numbers numbers;
};

// The first `clean` numbers are the numbers of one product, which do not
// join (join_all).
[[nodiscard]] inline kept_product join_product(counted_numbers numbers,
                                               std::size_t clean = 0) {
  kept_product p;
  // A NaN with a sign is read back as -(nan), so its sign goes out too.
  for (auto &[v, k] : numbers) {
    if (is_nan(v) ? kept_instead(v, -v) : numeric_less(v, scalar_number{0})) {
      v = -v;
      p.negative = p.negative != (k % 2 == 1);
    }
  }
  join_all(numbers, product_join{}, clean);
  std::erase_if(numbers, [](auto const &n) {
    return is_exact(n.first) && n.first == scalar_number{1};
  });
  p.numbers = std::move(numbers);
  return p;
}

// The numbers of a sum that do not all fold, an exact 0 left out; the same
// inf, or a second NaN, adds once. An inf or NaN joins only with an exact 0,
// which leaves it as it is, so these are taken once after the join. The
// first `clean` numbers are the numbers of one sum, which do not join.
[[nodiscard]] inline counted_numbers join_sum(counted_numbers numbers,
                                              std::size_t clean = 0) {
  join_all(numbers, sum_join{}, clean);
  for (auto &[v, k] : numbers)
    if (!is_finite(v))
      k = 1;
  if (numbers.size() > 1 && is_nan(numbers.back().first) &&
      is_nan(numbers[numbers.size() - 2].first))
    numbers.pop_back();
  std::erase_if(numbers, [](auto const &n) {
    return is_exact(n.first) && n.first == scalar_number{0};
  });
  return numbers;
}

// Whether e is a kept zero product: a product with a zero coefficient, kept
// for a factor that holds inf, NaN or a power that is not real. Its value is
// NaN, so it has no sign and negates to itself.
template <typename Traits>
[[nodiscard]] bool
is_kept_zero_product(typename Traits::expr_holder_t const &e) {
  using mul_type = typename Traits::mul_type;
  if (!is_same<mul_type>(e))
    return false;
  auto const c = Traits::try_numeric(e.template get<mul_type>().coeff());
  return c && *c == scalar_number{0} && holds_nonfinite(e);
}

// The kept numbers of a product as its coefficient, the first finite one
// with the sign, and its other factors; a number that occurs n times is one
// factor pow(v, n).
template <typename Traits> struct kept_factors {
  scalar_number coefficient{1};
  std::vector<typename Traits::expr_holder_t> factors;

  explicit kept_factors(kept_product const &p) {
    bool first = true;
    for (auto [v, k] : p.numbers) {
      if (first && is_finite(v)) {
        coefficient = v;
        first = false;
        if (--k == 0)
          continue;
      }
      auto f = Traits::make_constant(v);
      factors.push_back(
          k == 1 ? f
                 : make_expression<typename Traits::pow_type>(
                       std::move(f),
                       Traits::make_constant(scalar_number{std::int64_t(k)})));
    }
    if (p.negative)
      coefficient = -coefficient;
  }
};

// The number v and count n of a factor pow(v, n) that kept_factors builds: v
// does not fold with itself and n is an integer of at least 2.
template <typename Traits>
std::optional<std::pair<scalar_number, std::uint64_t>>
repeated_number(typename Traits::expr_holder_t const &f) {
  using pow_type = typename Traits::pow_type;
  if (!is_same<pow_type>(f))
    return std::nullopt;
  auto const &p = f.template get<pow_type>();
  auto const v = Traits::try_numeric(p.expr_lhs());
  auto const n = Traits::try_numeric(p.expr_rhs());
  auto const *k = n ? std::get_if<std::int64_t>(&n->raw()) : nullptr;
  if (!v || !k || *k < 2 || folded(*v * *v, *v, *v))
    return std::nullopt;
  return std::pair{*v, std::uint64_t(*k)};
}

// The kept numbers of a sum as its coefficient, the first of them, and its
// other terms.
template <typename Traits>
std::pair<typename Traits::expr_holder_t,
          std::vector<typename Traits::expr_holder_t>>
kept_terms(counted_numbers const &numbers) {
  auto const first = numbers.begin();
  std::vector<typename Traits::expr_holder_t> terms;
  for (auto it = numbers.begin(); it != numbers.end(); ++it)
    for (auto k = it->second - (it == first ? 1 : 0); k > 0; --k)
      terms.push_back(Traits::make_constant(it->first));
  return {Traits::make_constant(first->first), std::move(terms)};
}

// The kept numbers of a product as a number or a product node, its sign
// outside and a coefficient of magnitude 1 left out, as product_form builds.
template <typename Traits>
[[nodiscard]] typename Traits::expr_holder_t
kept_product_node(kept_product const &p) {
  using mul_type = typename Traits::mul_type;
  kept_factors<Traits> k{p};
  if (k.factors.empty())
    return Traits::make_constant(k.coefficient);
  bool const negative = numeric_less(k.coefficient, scalar_number{0});
  auto const magnitude = negative ? -k.coefficient : k.coefficient;
  typename Traits::expr_holder_t body;
  if (magnitude == scalar_number{1} && k.factors.size() == 1) {
    body = k.factors.front();
  } else {
    body = make_expression<mul_type>();
    auto &mul = body.template get<mul_type>();
    if (magnitude != scalar_number{1})
      mul.set_coeff(Traits::make_constant(magnitude));
    for (auto &f : k.factors)
      mul.push_back(std::move(f));
  }
  return negative
             ? make_expression<typename Traits::negative_type>(std::move(body))
             : body;
}

// a op b of two numbers that do not fold: the n-ary node of op in the one
// form of its numbers, so b op a and every grouping of more numbers give it.
template <typename Traits, typename Nary>
[[nodiscard]] typename Traits::expr_holder_t
kept_operation(typename Traits::expr_holder_t const &a,
               typename Traits::expr_holder_t const &b) {
  counted_numbers numbers{{*Traits::try_numeric(a), 1},
                          {*Traits::try_numeric(b), 1}};
  if constexpr (std::is_same_v<Nary, typename Traits::mul_type>) {
    return kept_product_node<Traits>(join_product(std::move(numbers)));
  } else {
    auto const kept = join_sum(std::move(numbers));
    if (kept.empty())
      return Traits::zero();
    auto [coeff, terms] = kept_terms<Traits>(kept);
    if (terms.empty())
      return coeff;
    auto e = make_expression<Nary>();
    auto &n = e.template get<Nary>();
    n.set_coeff(std::move(coeff));
    for (auto &t : terms)
      n.push_back(std::move(t));
    return e;
  }
}

// The numbers of lhs and rhs added, as a number, zero if they cancel, or the
// sum kept as written when it does not fold.
template <typename Traits>
[[nodiscard]] typename Traits::expr_holder_t
add_numbers(typename Traits::expr_holder_t const &lhs,
            typename Traits::expr_holder_t const &rhs) {
  auto const a = *Traits::try_numeric(lhs);
  auto const b = *Traits::try_numeric(rhs);
  if (auto const v = folded(a + b, a, b))
    return *v == scalar_number{0} ? Traits::zero() : Traits::make_constant(*v);
  return kept_operation<Traits, typename Traits::add_type>(lhs, rhs);
}

// Zero by value, of any kind: a cancelled coefficient or term is dropped.
template <typename Traits>
bool is_zero_number(typename Traits::expr_holder_t const &e) {
  auto const v = Traits::try_numeric(e);
  return is_same<typename Traits::zero_type>(e) ||
         (v && *v == scalar_number{0});
}

// The value v of a function whose argument is a zero of any kind, as a number
// of the argument's kind (an exact 0 gives an exact v, a double 0 a double).
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_function_at_zero(typename Traits::expr_holder_t const &e, int v) {
  auto const a = Traits::try_numeric(e);
  if (!a || *a != scalar_number{0})
    return std::nullopt;
  return Traits::make_constant(is_exact(*a) ? scalar_number{v}
                                            : scalar_number{double(v)});
}

// A number, or a sum or product (Nary) holding a number that one folds into.
template <typename Traits, typename Nary>
bool holds_number(std::optional<scalar_number> const &v,
                  typename Traits::expr_holder_t const &e) {
  if (v || !is_same<Nary>(e))
    return v.has_value();
  auto const &coeff = e.template get<Nary>().coeff();
  return coeff.is_valid() && Traits::try_numeric(coeff).has_value();
}

// The number layer of +, - and *, shared by the domains.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_add(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(a, 0, holds_number<Traits, add_type>(b, rhs)))
    return rhs;
  if (acts_as(b, 0, holds_number<Traits, add_type>(a, lhs)))
    return lhs;
  if (a && b) {
    if (auto const v = folded(*a + *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, add_type>(lhs, rhs);
  }
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_sub(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(b, 0, holds_number<Traits, add_type>(a, lhs)))
    return lhs;
  if (acts_as(a, 0, holds_number<Traits, add_type>(b, rhs)))
    return -rhs;
  if (a && b) {
    if (auto const v = folded(*a - *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, add_type>(lhs, Traits::make_constant(-*b));
  }
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_mul(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using mul_type = typename Traits::mul_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  // A zero next to an operand holding inf, NaN or a power that is not real
  // is kept, by the product of the domain.
  if (acts_as(a, 0, b.has_value()) && !holds_nonfinite(rhs))
    return Traits::zero();
  if (acts_as(b, 0, a.has_value()) && !holds_nonfinite(lhs))
    return Traits::zero();
  if (acts_as(a, 1, holds_number<Traits, mul_type>(b, rhs)))
    return rhs;
  if (acts_as(b, 1, holds_number<Traits, mul_type>(a, lhs)))
    return lhs;
  if (a && b) {
    if (auto const v = folded(*a * *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, mul_type>(lhs, rhs);
  }
  return std::nullopt;
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
