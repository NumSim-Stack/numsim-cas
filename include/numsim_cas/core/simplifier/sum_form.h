#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/functions.h>

#include <algorithm>
#include <bit>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::cas {

namespace detail {
// One more coefficient c of a sum whose content so far is g (0 at first):
// g becomes the largest number of which g and c are integer multiples.
inline void join_content(scalar_number &g, scalar_number const &c) {
  auto const *a = std::get_if<std::int64_t>(&g.raw());
  auto const *b = std::get_if<std::int64_t>(&c.raw());
  if (a && b && *b != std::numeric_limits<std::int64_t>::min())
    g = scalar_number{std::gcd(*a, *b)};
  else
    g = *exact_gcd(g, c);
}

// Calls fn on each factor of a term without its sign and number: x and
// log(x) for -(2*x*log(x)); a wrapped product w(x*y) gives w(x) and w(y).
template <typename Traits, typename Fn>
void for_each_factor(typename Traits::expr_holder_t e, Fn const &fn) {
  using holder_t = typename Traits::expr_holder_t;
  using mul_type = typename Traits::mul_type;
  while (is_same<typename Traits::negative_type>(e)) {
    auto inner = e.template get<typename Traits::negative_type>().expr();
    e = std::move(inner);
  }
  auto const take = [&fn](holder_t const &f) {
    if constexpr (requires { Traits::wrapped_factors(f); })
      if (is_same<typename Traits::constant_type>(f)) {
        for (auto const &w : Traits::wrapped_factors(f))
          fn(w);
        return;
      }
    fn(f);
  };
  if (is_same<mul_type>(e))
    for (auto const &f :
         e.template get<mul_type>().symbol_map() | std::views::values)
      take(f);
  else
    take(e);
}

// The factors of a term, as for_each_factor gives them.
template <typename Traits>
std::vector<typename Traits::expr_holder_t>
term_factors(typename Traits::expr_holder_t e) {
  std::vector<typename Traits::expr_holder_t> out;
  for_each_factor<Traits>(std::move(e),
                          [&out](auto const &f) { out.push_back(f); });
  return out;
}

} // namespace detail

// What the normal form of a sum asks of a domain. The primary serves a domain
// whose scaled term is its n-ary product with a number as the coefficient; a
// domain with another scaled term or a finish step specializes it.
template <typename Traits> struct normal_form_traits {
  using holder_t = typename Traits::expr_holder_t;
  using coeff_t = scalar_number;

  // A term as coeff * core.
  struct split_term {
    coeff_t coeff;
    holder_t core;
  };

  // c*T is (c, T), -(u) is (-c_u, T_u), T is (1, T). A product whose
  // coefficient is not a number is a core as a whole.
  static split_term split(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    if (auto const inner = detail::negated_core<Traits>(term)) {
      auto s = split(*inner);
      s.coeff = -s.coeff;
      return s;
    }
    if (is_same<mul_type>(term)) {
      auto const &mul = term.template get<mul_type>();
      if (auto const c = mul.coeff().is_valid()
                             ? Traits::try_numeric(mul.coeff())
                             : std::nullopt) {
        holder_t core;
        if (mul.size() == 1) {
          core = mul.symbol_map().begin()->second;
        } else {
          core = make_expression<mul_type>(mul);
          core.template get<mul_type>().set_coeff({});
        }
        return {*c, std::move(core)};
      }
    }
    return {scalar_number{1}, term};
  }

  // Joins the like term y into x: their coefficients add as numbers do, inf
  // and NaN included.
  static void join(split_term &x, split_term const &y) {
    x.coeff = x.coeff + y.coeff;
  }

  static bool is_zero(coeff_t const &c) { return c == scalar_number{0}; }

  // Whether the coefficient of a joined term is zero.
  static bool is_zero(split_term const &s) { return is_zero(s.coeff); }

  // A joined term whose coefficient is zero: dropped where the core may be
  // dropped, else zero*core as the product builds it.
  static holder_t cancelled(split_term const &s) {
    if (detail::may_drop<Traits>(s.core))
      return {};
    auto zero =
        detail::zero_product<Traits>(Traits::make_constant(s.coeff), s.core);
    return Traits::try_numeric(zero) ? holder_t{} : zero;
  }

  // A kept zero 0*K, also a wrapped one w(0*K).
  static bool zero_term(holder_t const &t) {
    if (detail::is_kept_zero<Traits>(t))
      return true;
    if constexpr (requires { Traits::wraps_kept_zero(t); })
      return is_same<typename Traits::constant_type>(t) &&
             Traits::wraps_kept_zero(t);
    return false;
  }

  // Whether the factors of the kept zero are all factors of the term t,
  // which has no value where they have none: t covers it.
  static bool covers(holder_t const &zero, holder_t const &t) {
    auto const of_t = detail::term_factors<Traits>(t);
    return std::ranges::all_of(
        detail::term_factors<Traits>(zero), [&of_t](holder_t const &f) {
          return std::ranges::find(of_t, f) != of_t.end();
        });
  }

  // Appends the hashes of the factors that covers compares.
  static void factor_hashes(holder_t const &t, std::vector<std::size_t> &out) {
    detail::for_each_factor<Traits>(
        t, [&out](holder_t const &f) { out.push_back(f.get().hash_value()); });
  }

  // Whether the sum may hold a kept zero that the term t covers, looked up
  // by the products of the factors of t that may not be dropped, as a kept
  // zero keeps only such factors; a wrapped zero is not looked up.
  static bool may_hold_covered(typename Traits::add_type const &sum,
                               holder_t const &t) {
    using mul_type = typename Traits::mul_type;
    if constexpr (requires { Traits::wraps_kept_zero(t); })
      if (sum.template may_hold<typename Traits::constant_type>())
        return true;
    std::vector<holder_t> kept;
    for (auto &f : detail::term_factors<Traits>(t))
      if (!detail::may_drop<Traits>(f))
        kept.push_back(std::move(f));
    if (kept.size() > 4)
      return true;
    for (unsigned mask = 1; mask < (1u << kept.size()); ++mask) {
      holder_t q;
      if (std::has_single_bit(mask)) {
        q = kept[static_cast<std::size_t>(std::countr_zero(mask))];
      } else {
        q = make_expression<mul_type>();
        for (std::size_t i = 0; i < kept.size(); ++i)
          if (mask & (1u << i))
            q.template get<mul_type>().push_back(kept[i]);
      }
      if (sum.find_like(q, zero_term) != sum.symbol_map().end())
        return true;
    }
    return false;
  }

  // A sum without terms, of the shape of `like`.
  static holder_t empty_sum(holder_t const &) {
    return make_expression<typename Traits::add_type>();
  }

  static bool is_negative(coeff_t const &c) {
    return numeric_less(c, scalar_number{0});
  }

  // coeff * core, the only builder of a scaled term: the sign is outside,
  // a magnitude of exact 1 is no coefficient, and a NaN takes the core with
  // it.
  static holder_t scale(coeff_t const &coeff, holder_t const &core) {
    if (detail::is_nan(coeff))
      return Traits::make_constant(coeff);
    bool const negative = is_negative(coeff);
    auto const magnitude = negative ? -coeff : coeff;
    auto body = is_one(magnitude)
                    ? core
                    : with_coefficient(Traits::make_constant(magnitude), core);
    return negative ? -body : body;
  }

  // The term a split one stands for.
  static holder_t scale(split_term const &s) { return scale(s.coeff, s.core); }

  // The numeric content of a sum: the largest number of which every
  // coefficient, the number of the sum included, is an integer multiple; a
  // kept zero, which a number leaves as it is, has none. Nothing if it is 1
  // or the sum is not plain. It builds no node.
  static std::optional<coeff_t>
  content_number(typename Traits::add_type const &sum, bool whole = false) {
    coeff_t g{0};
    auto const take = [&g](std::optional<coeff_t> const &c) {
      if (c)
        detail::join_content(g, *c);
      return c.has_value();
    };
    if (sum.coeff().is_valid() && !take(plain_number(sum.coeff())))
      return std::nullopt;
    for (auto const &term : sum.symbol_map() | std::views::values) {
      if (zero_term(term))
        continue;
      // At a content of 1 only a fraction can lower it: the terms are then
      // only scanned for one, and the sum is read as a whole if one is there.
      if (!whole && is_one(g)) {
        if (!integer_coefficient(term))
          return content_number(sum, true);
      } else if (!take(plain_coefficient(term))) {
        return std::nullopt;
      }
    }
    // S and g*S' are one product then and may cancel: a term that may lack
    // a value stays as a kept zero, as any cancelled term does.
    if (is_one(g) || is_zero(g))
      return std::nullopt;
    return g;
  }

  // Whether the coefficient of a term is a 64-bit integer, or 1.
  static bool integer_coefficient(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    using negative_type = typename Traits::negative_type;
    if (is_same<negative_type>(term))
      return integer_coefficient(term.template get<negative_type>().expr());
    if (wrapped(term))
      return false;
    if (!is_same<mul_type>(term) ||
        !term.template get<mul_type>().coeff().is_valid())
      return true;
    auto const c = Traits::try_numeric(term.template get<mul_type>().coeff());
    return c && std::holds_alternative<std::int64_t>(c->raw());
  }

  // Whether every coefficient of the sum is an exact number other than 0 on
  // a core that takes one, or a kept zero: no scaled sum, no number or
  // wrapped scalar, and no product that keeps a coefficient or a number as a
  // factor.
  static bool plain(typename Traits::add_type const &sum) {
    return (!sum.coeff().is_valid() || plain_number(sum.coeff())) &&
           std::ranges::all_of(
               sum.symbol_map() | std::views::values, [](holder_t const &t) {
                 return zero_term(t) || plain_coefficient(t).has_value();
               });
  }

  // The number e is, if it is exact and not 0.
  static std::optional<coeff_t> plain_number(holder_t const &e) {
    auto c = Traits::try_numeric(e);
    if (c && (!is_exact(*c) || is_zero(*c)))
      c.reset();
    return c;
  }

  // The coefficient of a term of a plain sum, read without building its
  // core; nothing for a term that makes the sum not plain.
  static std::optional<coeff_t> plain_coefficient(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    if constexpr (requires { typename Traits::inner_traits; })
      if (wrapped(term))
        return wrapped_coefficient(
            term.template get<typename Traits::constant_type>().expr());
    auto const single = [](holder_t const &f) {
      return !is_same<typename Traits::add_type>(f) &&
             !is_same<typename Traits::constant_type>(f) &&
             !Traits::try_numeric(f);
    };
    if (!is_same<mul_type>(term)) {
      // a negated node only: another negated form is a wrapped scalar
      if (is_same<typename Traits::negative_type>(term)) {
        auto c = plain_coefficient(
            term.template get<typename Traits::negative_type>().expr());
        if (c)
          c = -*c;
        return c;
      }
      return single(term) ? std::optional{coeff_t{1}} : std::nullopt;
    }
    auto const &mul = term.template get<mul_type>();
    auto const factors = mul.symbol_map() | std::views::values;
    if (std::ranges::any_of(factors, [](holder_t const &f) {
          return Traits::try_numeric(f).has_value();
        }))
      return std::nullopt;
    if (!mul.coeff().is_valid())
      return coeff_t{1};
    if (mul.size() == 1 && !single(*factors.begin()))
      return std::nullopt;
    return plain_number(mul.coeff());
  }

  // Whether t is a wrapped scalar that is no number.
  static bool wrapped(holder_t const &t) {
    if constexpr (requires { typename Traits::inner_traits; })
      return is_same<typename Traits::constant_type>(t) &&
             !Traits::try_numeric(t);
    else
      return false;
  }

  // The coefficient of a wrapped scalar s as a term.
  template <typename Inner>
  static std::optional<coeff_t> wrapped_coefficient(Inner const &s) {
    return normal_form_traits<
        typename Traits::inner_traits>::scaling_coefficient(s);
  }

  // The number a scalar e gives the term it scales, as a wrapped scalar or a
  // tensor coefficient: its coefficient as a term, the content of a plain sum.
  static std::optional<coeff_t> scaling_coefficient(holder_t const &e) {
    using add_type = typename Traits::add_type;
    if (!is_same<add_type>(e))
      return plain_coefficient(e);
    auto const &sum = e.template get<add_type>();
    if (!plain(sum))
      return std::nullopt;
    return content_number(sum).value_or(coeff_t{1});
  }

  // A sum as g*S for its content g: S holds each term with its coefficient
  // divided by g.
  static std::optional<std::pair<coeff_t, holder_t>>
  content(typename Traits::add_type const &sum) {
    auto const g = content_number(sum);
    if (!g)
      return std::nullopt;
    return std::pair{*g, rescaled(sum, scalar_number{1} / *g)};
  }

  // The plain sum with each coefficient times the exact number k other than
  // 0. The cores stay distinct, so it is filled without a search, and
  // without an operator of the domain.
  static holder_t rescaled(typename Traits::add_type const &sum,
                           coeff_t const &k) {
    auto scaled{detail::make_empty_like(sum)};
    auto &tree{scaled.template get<typename Traits::add_type>()};
    if (sum.coeff().is_valid())
      tree.set_coeff(
          Traits::make_constant(*Traits::try_numeric(sum.coeff()) * k));
    for (auto const &term : sum.symbol_map() | std::views::values) {
      // k*0*K is 0*K
      if (zero_term(term)) {
        tree.push_back(term);
        continue;
      }
      // a number goes into a wrapped scalar: w(k*s)
      if constexpr (requires { typename Traits::inner_traits; })
        if (wrapped(term)) {
          tree.push_back(Traits::from_scalar(Traits::inner_product(
              Traits::inner_traits::make_constant(k),
              term.template get<typename Traits::constant_type>().expr())));
          continue;
        }
      auto const s = split(term);
      auto const q = s.coeff * k;
      auto const magnitude = is_negative(q) ? -q : q;
      auto body =
          is_one(magnitude)
              ? s.core
              : bare_with_coefficient(Traits::make_constant(magnitude), s.core);
      tree.push_back(is_negative(q) ? -body : body);
    }
    tree.invalidate_hash();
    return scaled;
  }

  // The product core with coeff as its coefficient. A core that has a
  // coefficient of its own keeps it: coeff is then one more factor.
  static holder_t with_coefficient(holder_t coeff, holder_t const &core) {
    if (has_coefficient(core))
      return coeff * core;
    return bare_with_coefficient(std::move(coeff), core);
  }

  static bool has_coefficient(holder_t const &core) {
    using mul_type = typename Traits::mul_type;
    return is_same<mul_type>(core) &&
           core.template get<mul_type>().coeff().is_valid();
  }

  // with_coefficient for a core without a coefficient, built without an
  // operator of the domain.
  static holder_t bare_with_coefficient(holder_t coeff, holder_t const &core) {
    using mul_type = typename Traits::mul_type;
    holder_t body;
    if (is_same<mul_type>(core)) {
      body = make_expression<mul_type>(core.template get<mul_type>());
    } else {
      body = make_expression<mul_type>();
      body.template get<mul_type>().push_back(core);
    }
    body.template get<mul_type>().set_coeff(std::move(coeff));
    return body;
  }

  // Runs on the sum node after its terms are in normal form.
  static void finish(typename Traits::add_type &) {}
};

namespace detail {

// A sum in normal form: operands are collected into one add node, like terms
// joined as they come; rebuild() applies the sum rules, joins the numbers and
// returns a number, a single term or the node.
template <typename Traits> class sum_form {
public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using add_type = typename Traits::add_type;

  // A sum first is the node collected into: itself if no other handle holds
  // it, else a copy.
  explicit sum_form(expr_holder_t first) {
    if (is_same<add_type>(first)) {
      m_sum = editable_node<add_type>(std::move(first));
      // a coefficient that is not a number is a term like any other
      if (auto coeff = node().coeff();
          coeff.is_valid() && !Traits::try_numeric(coeff)) {
        node().set_coeff({});
        absorb(coeff);
      }
    } else {
      m_sum = form::empty_sum(first);
      absorb(first);
    }
  }

  void absorb(expr_holder_t const &e) {
    if (detail::is_nan_form<Traits>(e)) {
      m_nan = e;
      return;
    }
    if (set_aside(e))
      return;
    if (is_number(e)) {
      if constexpr (has_numbers)
        m_numbers.push_back(e);
    } else if (is_same<add_type>(e)) {
      absorb_sum(e.template get<add_type>(), false);
    } else {
      insert(e);
    }
  }

  // Absorbs -e; a sum flips term by term.
  void absorb_negated(expr_holder_t const &e) {
    if (is_number(e)) {
      if constexpr (has_numbers)
        m_numbers.push_back(Traits::make_constant(-*Traits::try_numeric(e)));
    } else if (is_same<add_type>(e)) {
      absorb_sum(e.template get<add_type>(), true);
    } else {
      absorb(-e);
    }
  }

  // Zero, a number, a single term or the sum.
  [[nodiscard]] expr_holder_t rebuild() {
    // a NaN takes the whole sum with it: nan+x is nan
    if (m_nan.is_valid())
      return std::move(m_nan);
    pair_by_key();
    if (auto whole = join_set_aside())
      return std::move(*whole);
    if (!m_new_zeros.empty() || !m_new_covering.empty())
      drop_covered_zeros();
    join_numbers();
    if (auto const c = node().coeff();
        c.is_valid() && detail::is_nan_form<Traits>(c))
      return c;
    form::finish(node());
    return finalize_add<Traits>(std::move(m_sum));
  }

private:
  using form = normal_form_traits<Traits>;
  using sum_rules = typename function_rules<fn_sum>::type;

  // A domain without a constant node has no numbers.
  static constexpr bool has_numbers =
      !std::is_void_v<typename Traits::constant_type>;

  // The two ways a sum rule finds its pairs; see fn_sum.
  template <typename Entry>
  static constexpr bool pairs_by_key =
      requires(expr_holder_t const &t) { rule_of<Entry, Traits>::partners(t); };
  template <typename Entry>
  static constexpr bool sets_aside = requires(expr_holder_t const &t) {
    rule_of<Entry, Traits>::set_aside(t);
  };
  static_assert(
      []<typename... Entries>(rule_list<Entries...>) {
        return ((!rule_applies<Entries, Traits> || pairs_by_key<Entries> ||
                 sets_aside<Entries>) &&
                ...);
      }(sum_rules{}),
      "a sum rule names partners or set_aside");
  // What the rules set aside give is absorbed after the pairs by key are
  // found, so a domain has rules of one of the two ways only.
  static_assert(
      []<typename... Entries>(rule_list<Entries...>) {
        return !((rule_applies<Entries, Traits> && pairs_by_key<Entries>) ||
                 ...) ||
               !((rule_applies<Entries, Traits> && sets_aside<Entries>) || ...);
      }(sum_rules{}),
      "a domain with both kinds of sum rule must pair again after the join");

  add_type &node() { return m_sum.template get<add_type>(); }

  // Whether e is no term of the sum: a number, or the zero of a domain
  // without numbers.
  static bool is_number(expr_holder_t const &e) {
    if constexpr (has_numbers)
      return Traits::try_numeric(e).has_value();
    else
      return is_same<typename Traits::zero_type>(e);
  }

  // The numbers absorbed, joined into the sum.
  void join_numbers() {
    if constexpr (has_numbers) {
      auto &add = node();
      if (lone_number(add)) {
        add.set_coeff(std::move(m_numbers.front()));
      } else {
        for (auto const &n : m_numbers)
          number_policy<Traits>::join_sum(add, *Traits::try_numeric(n));
      }
      m_numbers.clear();
    }
  }

  void absorb_sum(add_type const &sum, bool negated) {
    auto const take = [&](expr_holder_t const &e) {
      negated ? absorb_negated(e) : absorb(e);
    };
    if (sum.coeff().is_valid())
      take(sum.coeff());
    for (auto const &term : sum.symbol_map() | std::views::values)
      take(term);
  }

  // Whether the one number absorbed is the coefficient as it came: a sum
  // without a number takes one that is not zero.
  bool lone_number(add_type const &add) const {
    return m_numbers.size() == 1 && !add.coeff().is_valid() &&
           *Traits::try_numeric(m_numbers.front()) != scalar_number{0};
  }

  // Stores a term that is no number, no sum and not set aside, joined with a
  // like term the sum already has. A joined term is absorbed again: it has
  // another key than the two it came from.
  void insert(expr_holder_t const &entry) {
    auto &add = node();
    std::optional<expr_holder_t> joined;
    auto const joins = [&](expr_holder_t const &stored) {
      joined = join(stored, entry);
      return joined.has_value();
    };
    auto pos = add.find_like(entry, joins);
    // a negation and its like terms have another key: 2*x for -(3*x); a
    // term that is its own negation, as nan*x, is looked up as one too
    if (pos == add.symbol_map().end()) {
      pos = add.find_like(
          detail::has_no_sign<Traits>(entry)
              ? make_expression<typename Traits::negative_type>(entry)
              : -entry,
          joins);
    }
    if (pos == add.symbol_map().end()) {
      note_rule_term(entry);
      // a kept zero, or a term that may cover one, is compared in the pass
      if (form::zero_term(entry))
        m_new_zeros.push_back(entry);
      if (!detail::may_drop<Traits>(entry) &&
          form::may_hold_covered(add, entry))
        m_new_covering.push_back(entry);
      add.push_back(entry);
      return;
    }
    add.erase_term(pos);
    if (joined->is_valid())
      absorb(*joined);
  }

  // The like terms a and b as one term, an invalid holder if they cancel,
  // nothing if they are not like terms.
  static std::optional<expr_holder_t> join(expr_holder_t const &a,
                                           expr_holder_t const &b) {
    auto x = form::split(a);
    auto const y = form::split(b);
    if (x.core != y.core)
      return std::nullopt;
    form::join(x, y);
    return form::is_zero(x) ? form::cancelled(x) : form::scale(x);
  }

  // A stored term that a rule with partners takes is noted, so a sum that
  // takes no such term is not searched in rebuild.
  void note_rule_term(expr_holder_t const &term) {
    auto const taken = [&]<typename... Entries>(rule_list<Entries...>) {
      return (takes<Entries>(term) || ...);
    }(sum_rules{});
    if (taken)
      m_rule_terms.push_back(term);
  }

  template <typename Entry> static bool takes(expr_holder_t const &term) {
    if constexpr (pairs_by_key<Entry>)
      return static_cast<bool>(rule_of<Entry, Traits>::classify(term));
    else
      return false;
  }

  // Each noted term the sum still holds is joined with the first partner of
  // its rule the sum holds too. What a pair gives is a term like any other.
  void pair_by_key() {
    while (!m_rule_terms.empty())
      for (auto const &term : std::exchange(m_rule_terms, {}))
        [&]<typename... Entries>(rule_list<Entries...>) {
          [[maybe_unused]] bool const paired =
              (pair_by_key<Entries>(term) || ...);
        }(sum_rules{});
  }

  template <typename Entry> bool pair_by_key(expr_holder_t const &term) {
    if constexpr (pairs_by_key<Entry>) {
      using rule = rule_of<Entry, Traits>;
      auto &add = node();
      if (!add.symbol_map().contains(term) || !rule::classify(term))
        return false;
      for (auto const &partner : rule::partners(term)) {
        auto const it = add.symbol_map().find(partner);
        if (it == add.symbol_map().end())
          continue;
        auto const sum = apply_rule<rule, Traits>(term, it->second);
        if (!sum)
          continue;
        add.erase_term(it);
        add.erase_term(term);
        absorb(*sum);
        return true;
      }
    }
    return false;
  }

  // Keeps the term a rule sets aside for e out of the sum; false if no rule
  // does. A term set aside that the rule does not take is absorbed.
  bool set_aside(expr_holder_t const &e) {
    return [&]<typename... Entries>(rule_list<Entries...>) {
      return (set_aside<Entries>(e) || ...);
    }(sum_rules{});
  }

  template <typename Entry> bool set_aside(expr_holder_t const &e) {
    if constexpr (sets_aside<Entry>) {
      using rule = rule_of<Entry, Traits>;
      auto term = rule::set_aside(e);
      if (!term)
        return false;
      if (rule::classify(*term))
        m_set_aside.push_back(std::move(*term));
      else
        absorb(*term);
      return true;
    } else {
      return false;
    }
  }

  // The terms set aside go back to the sum, joined by their rule; a rule may
  // give the whole sum as one term, which is returned.
  std::optional<expr_holder_t> join_set_aside() {
    return [&]<typename... Entries>(rule_list<Entries...>) {
      std::optional<expr_holder_t> whole;
      [[maybe_unused]] bool const done =
          ((whole = join_set_aside<Entries>()).has_value() || ...);
      return whole;
    }(sum_rules{});
  }

  template <typename Entry> std::optional<expr_holder_t> join_set_aside() {
    if constexpr (sets_aside<Entry>) {
      using rule = rule_of<Entry, Traits>;
      static_assert(
          []<typename... Entries>(rule_list<Entries...>) {
            return (int{sets_aside<Entries>} + ...) == 1;
          }(sum_rules{}),
          "m_set_aside holds the terms of one rule");
      auto &add = node();
      if (auto whole = rule::whole(std::as_const(add), m_numbers, m_set_aside))
        return whole;
      if (m_set_aside.empty())
        return std::nullopt;
      auto terms = std::exchange(m_set_aside, {});
      for (auto &stored : rule::held(std::as_const(add))) {
        add.erase_term(stored);
        terms.push_back(std::move(stored));
      }
      // Each term joins the first one before it that the rule pairs it with.
      // What a pair gives is joined on if the rule takes it, else absorbed.
      std::vector<expr_holder_t> joined;
      for (auto &term : terms) {
        while (true) {
          std::optional<expr_holder_t> pair;
          auto const partner =
              std::ranges::find_if(joined, [&](expr_holder_t const &j) {
                return (pair = apply_rule<rule, Traits>(j, term)).has_value();
              });
          if (partner == joined.end()) {
            joined.push_back(std::move(term));
            break;
          }
          joined.erase(partner);
          if (!rule::classify(*pair)) {
            absorb(*pair);
            break;
          }
          term = std::move(*pair);
        }
      }
      for (auto &term : joined)
        for (auto &part : rule::parts(std::move(term))) {
          if (rule::classify(part)) {
            if (form::zero_term(part)) {
              m_new_zeros.push_back(part);
              m_new_covering.push_back(part);
            }
            add.push_back(std::move(part));
          } else
            absorb(part);
        }
    }
    return std::nullopt;
  }

  // A kept zero whose factors are all factors of another term goes, as that
  // term has no value where it has none: 0*log(x) + y*log(x) is y*log(x).
  // Only the zeros and covering terms stored by this form are compared, each
  // pair through the first factor of the zero, so the pass is linear.
  void drop_covered_zeros() {
    auto &add = node();
    auto const gone = [&add](expr_holder_t const &t) {
      auto const it = add.symbol_map().find(t);
      return it == add.symbol_map().end() || &it->second.get() != &t.get();
    };
    std::erase_if(m_new_zeros, gone);
    std::erase_if(m_new_covering, gone);
    std::vector<expr_holder_t> dropped;
    std::unordered_set<void const *> is_dropped;
    auto const test = [&](expr_holder_t const &z, expr_holder_t const &t) {
      if (&z.get() != &t.get() && !is_dropped.contains(&z.get()) &&
          !is_dropped.contains(&t.get()) && form::covers(z, t)) {
        is_dropped.insert(&z.get());
        dropped.push_back(z);
      }
    };
    std::vector<std::size_t> hashes;
    auto const read = [&hashes](expr_holder_t const &t) -> auto const & {
      hashes.clear();
      form::factor_hashes(t, hashes);
      return hashes;
    };
    auto const &terms = add.symbol_map() | std::views::values;
    // each new zero against the terms that hold its first factor
    std::unordered_multimap<std::size_t, expr_holder_t const *> zeros;
    for (auto const &z : m_new_zeros) {
      if (auto const &h = read(z); !h.empty())
        zeros.emplace(h.front(), &z);
      else
        for (auto const &t : terms)
          test(z, t);
    }
    if (!zeros.empty())
      for (auto const &t : terms)
        for (auto const h : read(t)) {
          auto const [first, last] = zeros.equal_range(h);
          for (auto it = first; it != last; ++it)
            test(*it->second, t);
        }
    // each zero against the new terms that hold its first factor
    std::unordered_multimap<std::size_t, expr_holder_t const *> covering;
    for (auto const &t : m_new_covering)
      for (auto const h : read(t))
        covering.emplace(h, &t);
    if (!m_new_covering.empty())
      for (auto const &z : terms) {
        if (!form::zero_term(z))
          continue;
        if (auto const &h = read(z); !h.empty()) {
          auto const [first, last] = covering.equal_range(h.front());
          for (auto it = first; it != last; ++it)
            test(z, *it->second);
        } else {
          for (auto const &t : m_new_covering)
            test(z, t);
        }
      }
    for (auto const &z : dropped)
      add.erase_term(add.symbol_map().find(z));
    m_new_zeros.clear();
    m_new_covering.clear();
  }

  std::vector<expr_holder_t> m_new_zeros;
  std::vector<expr_holder_t> m_new_covering;
  expr_holder_t m_sum;
  expr_holder_t m_nan;
  std::vector<expr_holder_t> m_numbers;
  std::vector<expr_holder_t> m_rule_terms;
  std::vector<expr_holder_t> m_set_aside;
};

template <typename Traits>
std::size_t sum_size(typename Traits::expr_holder_t const &e) {
  using add_type = typename Traits::add_type;
  return is_same<add_type>(e) ? e.template get<add_type>().size() + 1 : 0;
}

// lhs + rhs in normal form. The larger sum is the node collected into; lhs is
// edited in place when it is that sum and no other handle holds it. rhs must
// not be lhs. The operands are in normal form: a sum node built by hand is
// adopted as it is and not normalised.
template <typename Traits>
typename Traits::expr_holder_t
add_terms(typename Traits::expr_holder_t &&lhs,
          typename Traits::expr_holder_t const &rhs) {
  if (sum_size<Traits>(rhs) > sum_size<Traits>(lhs)) {
    sum_form<Traits> s{rhs};
    s.absorb(lhs);
    return s.rebuild();
  }
  sum_form<Traits> s{std::move(lhs)};
  s.absorb(rhs);
  return s.rebuild();
}

// c*S for a number c other than 0 and a sum S: the sum of c*t over the
// terms t of S and c times its number, each built as the product builds it.
// A plain sum and an exact c are rescaled without a search.
template <typename Traits>
typename Traits::expr_holder_t
distributed(scalar_number const &c, typename Traits::add_type const &sum) {
  using form = normal_form_traits<Traits>;
  if (is_exact(c) && form::plain(sum))
    return form::rescaled(sum, c);
  // through the operators of the domain, whose sum may be built out of line;
  // the sum collected into is edited in place
  auto const k = Traits::make_constant(c);
  typename Traits::expr_holder_t out;
  auto const take = [&out](typename Traits::expr_holder_t t) {
    out = out.is_valid() ? std::move(out) + std::move(t) : std::move(t);
  };
  if (sum.coeff().is_valid())
    take(k * sum.coeff());
  for (auto const &term : sum.symbol_map() | std::views::values)
    take(k * term);
  return out;
}

// lhs - rhs in normal form; see add_terms. A larger sum rhs is flipped term
// by term and collects lhs.
template <typename Traits>
typename Traits::expr_holder_t
sub_terms(typename Traits::expr_holder_t &&lhs,
          typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  if (is_same<add_type>(rhs) && sum_size<Traits>(rhs) > sum_size<Traits>(lhs)) {
    sum_form<Traits> s{negate_terms(rhs.template get<add_type>())};
    s.absorb(lhs);
    return s.rebuild();
  }
  sum_form<Traits> s{std::move(lhs)};
  s.absorb_negated(rhs);
  return s.rebuild();
}

} // namespace detail
} // namespace numsim::cas

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H
