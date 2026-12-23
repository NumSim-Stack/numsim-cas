#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_PRODUCT_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_PRODUCT_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/core/simplifier/simplifier_pow.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace numsim::cas::detail {

// Domains whose exponentials merge: exp(a)*exp(b) is exp(a+b).
template <typename Traits>
concept has_exp_type = requires { typename Traits::exp_type; };

// The factors of one base as the sum of their numeric exponents, the sum of
// their symbolic exponents, each kept whole, whether a numeric exponent is not
// an integer (real only for a base >= 0) and whether one is negative (undefined
// at base = 0). The merged form depends only on these, so not on the order in
// which the factors of one group arrive.
template <typename Traits> class power_group {
public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using pow_type = typename Traits::pow_type;

  // b for b and pow(b,e); also for pow(pow(b,a),n) with a non-integer number
  // a and an integer n, which is b^(a*n) for b >= 0 and not real otherwise.
  static expr_holder_t const &base_of(expr_holder_t const &f) {
    if (!is_same<pow_type>(f))
      return f;
    auto const &lhs = f.template get<pow_type>().expr_lhs();
    return root_power(f) ? lhs.template get<pow_type>().expr_lhs() : lhs;
  }

  // A factor with a numeric exponent that is not an integer. A symbolic
  // exponent such as y-1/2 may still be an integer, so it never counts.
  static bool restricted(expr_holder_t const &f) {
    if (!is_same<pow_type>(f))
      return false;
    if (root_power(f))
      return true;
    auto const c = Traits::try_numeric(f.template get<pow_type>().expr_rhs());
    return c && !integer(*c);
  }

  // base^-1, the factor a group keeps when its base may be zero.
  static bool reciprocal(expr_holder_t const &f) {
    if (!is_same<pow_type>(f))
      return false;
    auto const c = Traits::try_numeric(f.template get<pow_type>().expr_rhs());
    return c && *c == scalar_number{-1};
  }

  void add(expr_holder_t const &f) {
    m_restricted = m_restricted || restricted(f);
    if (!is_same<pow_type>(f))
      return add_number(scalar_number{1});
    auto const &p = f.template get<pow_type>();
    if (root_power(f)) {
      auto const &inner = p.expr_lhs().template get<pow_type>();
      auto const a = *Traits::try_numeric(inner.expr_rhs());
      auto const n = *Traits::try_numeric(p.expr_rhs());
      m_negative = m_negative || negative(a) || negative(n);
      return add_number(a * n);
    }
    auto const &e = p.expr_rhs();
    if (auto const v = Traits::try_numeric(e)) {
      m_negative = m_negative || negative(*v);
      return add_number(*v);
    }
    add_symbolic(e);
  }

  // Adds the factors of base in a factor map and takes them out through
  // erase(key); false if the map has none.
  template <typename Map, typename Erase>
  bool collect(Map const &map, expr_holder_t const &base, Erase erase) {
    std::vector<expr_holder_t> keys;
    for (auto const &[key, factor] : map)
      if (base_of(factor) == base)
        keys.push_back(key);
    for (auto const &key : keys) {
      add(map.find(key)->second);
      erase(key);
    }
    return !keys.empty();
  }

  // Hands each merged factor to keep if it is a power of base, else (a
  // number or a factor of another base) to absorb.
  template <typename Keep, typename Absorb>
  void emit(expr_holder_t const &base, Keep keep, Absorb absorb) const {
    for (auto const &r : factors(base)) {
      if (!Traits::try_numeric(r) && base_of(r) == base)
        keep(r);
      else
        absorb(r);
    }
  }

  // base^(S+k) for the symbolic sum S and numeric sum k, with base^-1 kept
  // apart where merging would drop a pole, and the numbers kept apart from
  // base^S where the base may be negative (docs/definedness.md).
  [[nodiscard]] std::vector<expr_holder_t>
  factors(expr_holder_t const &base) const {
    auto number = m_inexact ? m_exact + *m_inexact : m_exact;
    auto symbolic = m_symbolic;
    if (symbolic.is_valid()) {
      if (auto const v = Traits::try_numeric(symbolic)) {
        number = number + *v;
        symbolic = {};
      }
    }
    bool const merged = !m_restricted || nonnegative_power_base<Traits>(base);
    // The numbers alone already hold the pole if they stay apart from
    // base^S and their sum is not positive, or if their sum is negative.
    bool const numbers_hold_pole =
        merged ? !symbolic.is_valid() && negative(number)
               : !negative(scalar_number{0} - number);
    bool const pole = !rule_permits<merge_negative_power<Traits>, Traits>(
        base, m_negative, numbers_hold_pole);
    std::vector<expr_holder_t> out;
    if (pole) {
      // base^-1 takes the kind of the sum, so a double sum stays a double.
      auto const one = is_exact(number) ? scalar_number{1} : scalar_number{1.0};
      number = number + one;
      out.push_back(pow(base, Traits::make_constant(-one)));
    }
    if (merged) {
      out.push_back(symbolic.is_valid()
                        ? pow(base, symbolic + Traits::make_constant(number))
                        : pow(base, Traits::make_constant(number)));
      return out;
    }
    if (symbolic.is_valid())
      out.push_back(pow(base, symbolic));
    // A double sum stays a double, so the factors read back the same sum.
    auto const half =
        is_exact(number) ? scalar_number{1, 2} : scalar_number{0.5};
    if (!integer(number)) {
      out.push_back(pow(base, Traits::make_constant(number)));
    } else if (number == scalar_number{0}) {
      out.push_back(pow(base, Traits::make_constant(half)));
      out.push_back(pow(base, Traits::make_constant(-half)));
    } else {
      out.push_back(pow(pow(base, Traits::make_constant(half)),
                        Traits::make_constant(number * scalar_number{2})));
    }
    return out;
  }

private:
  static bool integer(scalar_number const &v) {
    return pow_integer_exponent(v).has_value();
  }

  static bool negative(scalar_number const &v) {
    return numeric_less(v, scalar_number{0});
  }

  // pow(pow(b,a),n) with a non-integer number a and an integer n.
  static bool root_power(expr_holder_t const &f) {
    auto const &p = f.template get<pow_type>();
    if (!is_same<pow_type>(p.expr_lhs()))
      return false;
    auto const a =
        Traits::try_numeric(p.expr_lhs().template get<pow_type>().expr_rhs());
    auto const n = Traits::try_numeric(p.expr_rhs());
    return a && n && !integer(*a) && integer(*n);
  }

  // Exact numbers are summed apart from doubles, so their sum stays exact.
  void add_number(scalar_number const &v) {
    if (is_exact(v))
      m_exact = m_exact + v;
    else
      m_inexact = m_inexact ? *m_inexact + v : v;
  }

  void add_symbolic(expr_holder_t const &e) {
    m_symbolic = m_symbolic.is_valid() ? m_symbolic + e : e;
  }

  scalar_number m_exact{0};
  std::optional<scalar_number> m_inexact;
  expr_holder_t m_symbolic;
  bool m_restricted{false};
  bool m_negative{false};
};

// c times nonempty factors with the sign outside: -(|c|*f*g) for c < 0, and a
// magnitude of 1 is no coefficient, so -1*f is -f.
template <typename Traits, typename Map>
typename Traits::expr_holder_t signed_product(scalar_number const &c,
                                              Map factors) {
  using mul_type = typename Traits::mul_type;
  bool const negative = numeric_less(c, scalar_number{0});
  auto const magnitude = negative ? -c : c;
  typename Traits::expr_holder_t body;
  if (magnitude == scalar_number{1} && factors.size() == 1) {
    body = factors.begin()->second;
  } else {
    body = make_expression<mul_type>();
    auto &mul = body.template get<mul_type>();
    if (magnitude != scalar_number{1})
      mul.set_coeff(Traits::make_constant(magnitude));
    mul.set_terms(std::move(factors));
  }
  return negative
             ? make_expression<typename Traits::negative_type>(std::move(body))
             : body;
}

// The number a wrapped scalar gives a product: w(c*s) gives c and w(-s) gives
// -1, keeping w(s), split as the scalar sign and abs rules split.
template <typename Inner> struct product_number {
  using holder = typename Inner::expr_holder_t;

  static scalar_number join(scalar_number const &a, scalar_number const &b) {
    return a * b;
  }

  // Whether s has such a number; builds nothing.
  static bool holds(holder const &s) {
    if (is_same<typename Inner::negative_type>(s))
      return true;
    auto const *mul = as<typename Inner::mul_type>(s);
    if (!mul || !mul->coeff().is_valid())
      return false;
    auto const c = Inner::try_numeric(mul->coeff());
    return c && *c != scalar_number{1} && *c != scalar_number{-1};
  }

  static std::pair<scalar_number, holder> split(holder s) {
    scalar_number c{1};
    if (auto const *n = as<typename Inner::negative_type>(s)) {
      c = -c;
      s = holder{n->expr()};
    }
    if (auto const p = split_coefficient<Inner>(s)) {
      c = c * p->first;
      s = p->second;
    }
    return {c, std::move(s)};
  }
};

// The number a wrapped scalar gives a sum: w(c+s) gives c and w(-(c+s))
// gives -c, keeping w(s) or w(-s).
template <typename Inner> struct sum_number {
  using holder = typename Inner::expr_holder_t;
  using add_type = typename Inner::add_type;

  static scalar_number join(scalar_number const &a, scalar_number const &b) {
    return a + b;
  }

  static bool holds(holder const &s) {
    auto const *add = as<add_type>(sum_of(s));
    return add && add->coeff().is_valid() &&
           Inner::try_numeric(add->coeff()).has_value();
  }

  static std::pair<scalar_number, holder> split(holder const &s) {
    auto rest = make_expression<add_type>(sum_of(s).template get<add_type>());
    auto &add = rest.template get<add_type>();
    auto const c = *Inner::try_numeric(add.coeff());
    add.set_coeff({});
    rest = finalize_add<Inner>(std::move(rest));
    if (is_same<typename Inner::negative_type>(s))
      return {-c, -rest};
    return {c, std::move(rest)};
  }

private:
  static holder const &sum_of(holder const &s) {
    auto const *n = as<typename Inner::negative_type>(s);
    return n ? n->expr() : s;
  }
};

// A wrapped scalar w(s) of an n-ary node of the outer domain that holds a
// number for the node, as Number (product_number, sum_number) says: the
// number joins the coefficient of the node and the rest stays wrapped.
template <typename Traits, typename Inner, typename Number>
class wrapped_number {
public:
  using holder = typename Traits::expr_holder_t;
  using wrapper_type = typename Traits::constant_type;

  // Whether f is a number or such a wrapped scalar; builds nothing.
  static bool holds(holder const &f) {
    if (Traits::try_numeric(f))
      return true;
    auto const *w = as<wrapper_type>(f);
    return w && Number::holds(w->expr());
  }

  // The number and the wrapped rest of a wrapped scalar that holds() one.
  static std::pair<scalar_number, holder> split(holder const &f) {
    auto [c, rest] = Number::split(f.template get<wrapper_type>().expr());
    return {c, Traits::from_scalar(std::move(rest))};
  }

  // Joins the numbers of the terms of `tree` into c and puts each rest back
  // with put(tree, rest). A rest can combine into a term that holds a number
  // again, so this repeats until no term holds one; each pass takes one out.
  template <typename Tree, typename Put>
  static scalar_number collect(Tree &tree, scalar_number c, Put &&put) {
    for (bool moved = true; moved;) {
      moved = false;
      for (auto const &[key, f] : tree.symbol_map()) {
        if (!holds(f))
          continue;
        auto const v = Traits::try_numeric(f);
        auto const s = v ? std::nullopt : std::optional{split(f)};
        auto const k = key;
        tree.erase_term(k);
        c = Number::join(c, v ? *v : s->first);
        if (s)
          put(tree, s->second);
        moved = true;
        break;
      }
    }
    return c;
  }

  template <typename Tree> static bool any(Tree const &tree) {
    return std::ranges::any_of(tree.symbol_map() | std::views::values,
                               [](holder const &f) { return holds(f); });
  }
};

// A product in normal form: a number times the factors of each base, merged
// as a power_group. Operands are flattened into it; rebuild() makes the node.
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

  // Stores r, a power of f, if r keeps the base of f: in one normal form only
  // a group with a non-integer or a negative exponent has more factors of a
  // base.
  bool insert_if_base_kept(expr_holder_t const &f, expr_holder_t const &r) {
    if (Traits::try_numeric(r) || numeric_power(r) || group::restricted(f) ||
        group::reciprocal(f) || group::base_of(r) != group::base_of(f))
      return false;
    m_factors.emplace(r, r);
    return true;
  }

  // True if absorbing f into the product mul and rebuilding would store f
  // as a factor of its own and change nothing else. It mirrors the merge
  // rules below (numbers, signs, products, powers, exponentials, sign and
  // abs), so a new rule there must be excluded here too.
  static bool appends_unmerged(mul_type const &mul, expr_holder_t const &f) {
    static_assert(std::is_same_v<function_rules<fn_product>::type,
                                 rule_list<sign_abs_product>>,
                  "a new product rule must be excluded in appends_unmerged");
    if (Traits::try_numeric(f) || is_same<negative_type>(f) ||
        is_same<mul_type>(f) || is_same<pow_type>(f) || is_exp(f))
      return false;
    if (mul.size() == 0 || !kept_coefficient(mul) ||
        mul.template may_hold<pow_type>() || mul.symbol_map().contains(f))
      return false;
    if constexpr (rule_applies<sign_abs_product, Traits>) {
      if (rule_of<sign_abs_product, Traits>::classify(f) ||
          mul.template may_hold<function_node<Traits, fn_sign>>() ||
          mul.template may_hold<function_node<Traits, fn_abs>>())
        return false;
    }
    return true;
  }

  // The factors of mul other than key, without the coefficient, rebuilt:
  // erasing a factor can leave others that now merge, such as sign(b)*|b|
  // once a power of b leaves. One copy of the factor map.
  [[nodiscard]] static expr_holder_t without(mul_type const &mul,
                                             expr_holder_t const &key) {
    product_form p;
    p.m_factors = mul.symbol_map();
    p.m_factors.erase(key);
    return p.rebuild();
  }

  // Zero, a number, a single factor or a product; the sign stays outside.
  [[nodiscard]] expr_holder_t rebuild() {
    normalize_signs();
    if (m_factors.empty())
      return Traits::make_constant(m_number);
    if (m_number == scalar_number{0})
      return Traits::zero();
    return signed_product<Traits>(m_number, std::move(m_factors));
  }

private:
  using group = power_group<Traits>;
  using factor_map = std::remove_cvref_t<
      decltype(std::declval<mul_type const &>().symbol_map())>;

  // A product built here already holds its factors in normal form: the first
  // one is copied whole.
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
    if (auto merged = merge_exp(f))
      absorb(*merged);
    else
      merge_same_base(f);
  }

  // The factors sign(b)^m, |b|^n and b^k of each b in the one form of the
  // product rule. A rewrite can change the parts of another base, so the
  // parts are read again after each one; each removes a sign(b).
  void normalize_signs() {
    if constexpr (rule_applies<sign_abs_product, Traits>)
      while (normalize_one_base()) {
      }
  }

  bool normalize_one_base() {
    using rule = rule_of<sign_abs_product, Traits>;
    struct parts {
      expr_holder_t base;
      std::int64_t m = 0, n = 0;
      std::int64_t lowest = std::numeric_limits<std::int64_t>::max();
      bool overflow = false;
      std::vector<expr_holder_t> keys{};
    };
    std::vector<parts> found;
    for (auto const &[key, f] : m_factors) {
      auto const part = rule::classify(f);
      if (!part)
        continue;
      auto it = std::ranges::find(found, part->base, &parts::base);
      if (it == found.end())
        it = found.insert(found.end(), parts{part->base});
      auto &sum = part->is_sign ? it->m : it->n;
      it->overflow = it->overflow || !add_checked(sum, part->exponent);
      it->lowest = std::min(it->lowest, part->exponent);
      it->keys.push_back(key);
    }
    for (auto &p : found) {
      if (p.overflow || !kept_whole(p.base))
        continue;
      auto const k = base_exponent(p.base, p.keys);
      if (!k)
        continue;
      auto r = apply_rule<rule, Traits>(p.base, p.m, p.n, *k, p.lowest);
      if (!r)
        continue;
      for (auto const &key : p.keys)
        m_factors.erase(key);
      absorb(*r);
      return true;
    }
    return false;
  }

  // No coefficient, or one rebuild keeps on the node: a number above zero
  // other than one (the sign of a product stays outside it).
  static bool kept_coefficient(mul_type const &mul) {
    if (!mul.coeff().is_valid())
      return true;
    auto const c = Traits::try_numeric(mul.coeff());
    return c && numeric_less(scalar_number{0}, *c) && *c != scalar_number{1};
  }

  static bool add_checked(std::int64_t &sum, std::int64_t e) {
    using limits = std::numeric_limits<std::int64_t>;
    if ((e > 0 && sum > limits::max() - e) ||
        (e < 0 && sum < limits::min() - e))
      return false;
    sum += e;
    return true;
  }

  // A base that absorb stores as one factor and that is its own power base,
  // so its power b^k is found again.
  static bool kept_whole(expr_holder_t const &b) {
    return !Traits::try_numeric(b) && !is_same<mul_type>(b) &&
           !is_same<negative_type>(b) && group::base_of(b) == b;
  }

  // k of the one factor b or b^k of base b (added to keys), 0 for none; null
  // for more than one or another exponent.
  std::optional<std::int64_t> base_exponent(expr_holder_t const &b,
                                            std::vector<expr_holder_t> &keys) {
    std::optional<std::int64_t> k = 0;
    int count = 0;
    for (auto const &[key, f] : m_factors) {
      if (group::base_of(f) != b)
        continue;
      if (++count > 1)
        return std::nullopt;
      if (f == b)
        k = 1;
      else if (auto const *p = as<pow_type>(f); p && p->expr_lhs() == b)
        k = integer_exponent<Traits>(p->expr_rhs());
      else
        return std::nullopt;
      keys.push_back(key);
    }
    return k;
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

  // For an exponential f, takes the one in the map out and returns the two
  // combined: the arguments add.
  std::optional<expr_holder_t> merge_exp(expr_holder_t const &f) {
    if constexpr (has_exp_type<Traits>) {
      using exp_type = typename Traits::exp_type;
      if (!is_exp(f))
        return std::nullopt;
      auto const it = std::ranges::find_if(
          m_factors, [](auto const &kv) { return is_exp(kv.second); });
      if (it == m_factors.end())
        return std::nullopt;
      auto merged = exp(it->second.template get<exp_type>().expr() +
                        f.template get<exp_type>().expr());
      m_factors.erase(it);
      return merged;
    }
    return std::nullopt;
  }

  // f and the factors of its base merge as one power_group, so the result
  // depends only on these factors; a factor alone is kept as it is.
  void merge_same_base(expr_holder_t const &f) {
    auto const &base = group::base_of(f);
    group g;
    if (!g.collect(m_factors, base,
                   [this](auto const &key) { m_factors.erase(key); })) {
      m_factors.emplace(f, f);
      return;
    }
    g.add(f);
    g.emit(
        base, [this](auto const &r) { m_factors.emplace(r, r); },
        [this](auto const &r) { absorb(r); });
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

// product * f, with f appended to the product node when the product form
// stores f as it is (appends_unmerged): in place when no other handle sees
// the node, else in a copy. lhs is moved from only on success.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
append_unmerged(typename Traits::expr_holder_t &lhs,
                typename Traits::expr_holder_t const &f) {
  using mul_type = typename Traits::mul_type;
  if (!is_same<mul_type>(lhs) ||
      !product_form<Traits>::appends_unmerged(lhs.template get<mul_type>(), f))
    return std::nullopt;
  return edited<mul_type>(lhs, [&f](mul_type &mul) { mul.push_back(f); });
}

// lhs * rhs in normal form; the larger product is absorbed first, so it is
// copied once instead of rebuilt factor by factor.
// lhs is moved from only when the result is returned, so a throw leaves it
// unchanged.
template <typename Traits>
typename Traits::expr_holder_t
multiply(typename Traits::expr_holder_t &&lhs,
         typename Traits::expr_holder_t const &rhs) {
  if (auto appended = append_unmerged<Traits>(lhs, rhs))
    return std::move(*appended);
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
  // A power that keeps its base is stored without a search, the others are
  // absorbed afterwards.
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
