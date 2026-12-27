#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/functions.h>

#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <type_traits>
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
} // namespace detail

// What the normal form of a sum asks of a domain. The primary serves a domain
// whose scaled term is its n-ary product with a number as the coefficient; a
// domain with another scaled term or a finish step specializes it.
template <typename Traits> struct normal_form_traits {
  using holder_t = typename Traits::expr_holder_t;
  using coeff_t = scalar_number;

  // A term as coeff * core, or as coeff * kept * core with coeff 1 or -1 when
  // the coefficient is a sum of numbers kept as written.
  struct split_term {
    coeff_t coeff;
    holder_t core;
    holder_t kept{};
  };

  // c*T is (c, T), -(u) is (-c_u, T_u), T is (1, T). A product whose
  // coefficient is neither a number nor a sum of numbers is a core as a whole.
  static split_term split(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    if (auto const inner = detail::negated_core<Traits>(term)) {
      auto s = split(*inner);
      s.coeff = -s.coeff;
      return s;
    }
    if (is_same<mul_type>(term)) {
      auto const &mul = term.template get<mul_type>();
      if (mul.coeff().is_valid()) {
        auto const c = Traits::try_numeric(mul.coeff());
        if (c || each_number(mul.coeff(), false, [](coeff_t const &) {})) {
          holder_t core;
          if (mul.size() == 1) {
            core = mul.symbol_map().begin()->second;
          } else {
            core = make_expression<mul_type>(mul);
            core.template get<mul_type>().set_coeff({});
          }
          if (c)
            return {*c, std::move(core)};
          return {scalar_number{1}, std::move(core), mul.coeff()};
        }
      }
    }
    return {scalar_number{1}, term};
  }

  // The coefficient of two like terms, or nothing if the numbers do not fold.
  static std::optional<coeff_t> join(coeff_t const &a, coeff_t const &b) {
    return a + b;
  }

  // Joins the like term y into x; false if they stay apart: a number of
  // theirs is not finite, or a sum past the range of a double meets a number
  // of the other sign.
  // Coefficients whose sum does not fold join as well: of all their numbers
  // those that fold are folded and the rest is a sum kept as written, built
  // in ascending order, whatever order or grouping the terms came in.
  static bool join(split_term &x, split_term const &y) {
    if (!x.kept.is_valid() && !y.kept.is_valid()) {
      if (auto const c = join(x.coeff, y.coeff)) {
        x.coeff = *c;
        return true;
      }
    }
    std::vector<coeff_t> numbers;
    bool finite = true;
    auto const take = [&](coeff_t const &v) {
      finite = finite && detail::is_finite(v);
      numbers.push_back(v);
    };
    for (split_term const *s : {&std::as_const(x), &y}) {
      if (s->kept.is_valid())
        each_number(s->kept, is_negative(s->coeff), take);
      else
        take(s->coeff);
    }
    if (!finite)
      return false;
    // A kept sum past the range of a double is not a real number: it takes
    // numbers of its own sign only, and none cancels in it.
    auto const overflowed = [](split_term const &s) {
      return s.kept.is_valid() && detail::holds_nonfinite(s.kept);
    };
    if ((overflowed(x) || overflowed(y)) &&
        std::ranges::any_of(numbers, [&](coeff_t const &v) {
          return is_negative(v) != is_negative(numbers.front());
        }))
      return false;
    cancel_opposites(numbers);
    // The sign of the number of largest magnitude is outside, so a term and
    // its negation have one kept sum.
    auto const magnitude = [](coeff_t const &v) {
      return is_negative(v) ? -v : v;
    };
    auto const largest =
        std::ranges::max_element(numbers, [&](auto const &a, auto const &b) {
          return numeric_less(magnitude(a), magnitude(b));
        });
    bool const negative = largest != numbers.end() && is_negative(*largest);
    if (negative)
      for (auto &v : numbers)
        v = -v;
    fold_pairs(numbers);
    holder_t sum = Traits::make_constant(scalar_number{0});
    for (auto const &v : numbers)
      sum = std::move(sum) + Traits::make_constant(v);
    if (auto const v = Traits::try_numeric(sum)) {
      x.coeff = negative ? -*v : *v;
      x.kept = {};
    } else {
      x.coeff = scalar_number{negative ? -1 : 1};
      x.kept = std::move(sum);
    }
    return true;
  }

  static bool is_zero(coeff_t const &c) { return c == scalar_number{0}; }

  // Whether the coefficient of a joined term is zero.
  static bool is_zero(split_term const &s) {
    return !s.kept.is_valid() && is_zero(s.coeff);
  }

  // Whether a term joins no like term because of a number that is not
  // finite. A coefficient that is inf or NaN adds as any number does, and a
  // kept sum of finite numbers as the coefficient is no such number, unless
  // the core is a number too: that product is kept as a whole.
  static bool stays_apart(holder_t const &term, split_term const &s) {
    if (!s.kept.is_valid())
      return detail::holds_nonfinite(detail::is_finite(s.coeff) ? term
                                                                : s.core);
    return detail::holds_nonfinite(s.core) ||
           Traits::try_numeric(s.core).has_value();
  }

  // term + term for a term that joins no like term.
  static holder_t twice(holder_t const &term) {
    return Traits::make_constant(scalar_number{2}) * term;
  }

  // A sum without terms, of the shape of `like`.
  static holder_t empty_sum(holder_t const &) {
    return make_expression<typename Traits::add_type>();
  }

  static bool is_negative(coeff_t const &c) {
    return numeric_less(c, scalar_number{0});
  }

  // coeff * core, the only builder of a scaled term: the sign is outside,
  // and a magnitude of 1 is no coefficient.
  static holder_t scale(coeff_t const &coeff, holder_t const &core) {
    bool const negative = is_negative(coeff);
    auto const magnitude = negative ? -coeff : coeff;
    auto body = magnitude == scalar_number{1}
                    ? core
                    : with_coefficient(Traits::make_constant(magnitude), core);
    return negative ? -body : body;
  }

  // The term a split one stands for; a kept sum is the coefficient as it is.
  static holder_t scale(split_term const &s) {
    if (!s.kept.is_valid())
      return scale(s.coeff, s.core);
    auto body = with_coefficient(s.kept, s.core);
    return is_negative(s.coeff) ? -body : body;
  }

  // The numeric content of a sum: the largest number of which every
  // coefficient, the number of the sum included, is an integer multiple.
  // Nothing if it is 1, the sum is not plain, or a term is not defined
  // everywhere. It builds no node.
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
      // At a content of 1 only a fraction can lower it: the terms are then
      // only scanned for one, and the sum is read as a whole if one is there.
      if (!whole && g == scalar_number{1}) {
        if (!integer_coefficient(term))
          return content_number(sum, true);
      } else if (!take(plain_coefficient(term))) {
        return std::nullopt;
      }
    }
    // S and g*S' are one product then, and cancel against each other: only
    // where no term can lack a value, so that no such term is dropped.
    if (g == scalar_number{1} ||
        !std::ranges::all_of(
            sum.symbol_map() | std::views::values,
            [](holder_t const &t) { return Traits::defined(t); }))
      return std::nullopt;
    return g;
  }

  // Whether the coefficient of a term is a 64-bit integer, or 1.
  static bool integer_coefficient(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    using negative_type = typename Traits::negative_type;
    if (is_same<negative_type>(term))
      return integer_coefficient(term.template get<negative_type>().expr());
    if (!is_same<mul_type>(term) ||
        !term.template get<mul_type>().coeff().is_valid())
      return true;
    auto const c = Traits::try_numeric(term.template get<mul_type>().coeff());
    return c && std::holds_alternative<std::int64_t>(c->raw());
  }

  // Whether every coefficient of the sum is an exact number other than 0 on
  // a core that takes one: no scaled sum, no number or wrapped scalar, and no
  // product that keeps a coefficient or a number as a factor.
  static bool plain(typename Traits::add_type const &sum) {
    return (!sum.coeff().is_valid() || plain_number(sum.coeff())) &&
           std::ranges::all_of(sum.symbol_map() | std::views::values,
                               [](holder_t const &t) {
                                 return plain_coefficient(t).has_value();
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

  // A sum as g*S for its content g: S holds each term with its coefficient
  // divided by g.
  static std::optional<std::pair<coeff_t, holder_t>>
  content(typename Traits::add_type const &sum) {
    auto const g = content_number(sum);
    if (!g)
      return std::nullopt;
    return std::pair{*g, rescaled(sum, scalar_number{1} / *g)};
  }

  // g*S term by term for a plain sum S and an exact number g other than 0.
  static holder_t with_content(coeff_t const &g,
                               typename Traits::add_type const &sum) {
    return rescaled(sum, g);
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
      auto const s = split(term);
      auto const q = s.coeff * k;
      auto const magnitude = is_negative(q) ? -q : q;
      auto body =
          magnitude == scalar_number{1}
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

  // Calls f on each number of e times the sign, for e a number or a sum of
  // numbers kept as written; false if e is anything else.
  template <typename F>
  static bool each_number(holder_t const &e, bool negated, F const &f) {
    using add_type = typename Traits::add_type;
    if (auto const v = Traits::try_numeric(e)) {
      f(negated ? -*v : *v);
      return true;
    }
    if (auto const inner = detail::negated_core<Traits>(e))
      return each_number(*inner, !negated, f);
    if (!is_same<add_type>(e))
      return false;
    auto const &sum = e.template get<add_type>();
    if (sum.coeff().is_valid() && !each_number(sum.coeff(), negated, f))
      return false;
    return std::ranges::all_of(
        sum.symbol_map() | std::views::values,
        [&](holder_t const &t) { return each_number(t, negated, f); });
  }

  // Drops each pair v and -v: their sum is zero whatever stands between.
  static void cancel_opposites(std::vector<coeff_t> &numbers) {
    for (auto it = numbers.begin(); it != numbers.end();) {
      auto const opposite = [&](coeff_t const &v) { return v == -*it; };
      auto const other = std::find_if(std::next(it), numbers.end(), opposite);
      if (other == numbers.end()) {
        ++it;
        continue;
      }
      numbers.erase(other);
      it = numbers.erase(it);
    }
  }

  // Folds, in ascending order, each pair of numbers that folds until none
  // does: what is left is kept, whichever numbers came first.
  static void fold_pairs(std::vector<coeff_t> &numbers) {
    auto const ascending = [](coeff_t const &a, coeff_t const &b) {
      return numeric_less(a, b) ||
             (!numeric_less(b, a) && is_exact(a) && !is_exact(b));
    };
    auto const fold_one = [&] {
      for (auto a = numbers.begin(); a != numbers.end(); ++a)
        for (auto b = std::next(a); b != numbers.end(); ++b)
          if (auto const sum = join(*a, *b)) {
            *a = *sum;
            numbers.erase(b);
            return true;
          }
      return false;
    };
    do
      std::sort(numbers.begin(), numbers.end(), ascending);
    while (fold_one());
  }

  // Whether a slot that cancelled stays as 0*core, because dropping the core
  // would make the sum defined on more points.
  static bool keeps_cancelled(holder_t const &) { return false; }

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
    pair_by_key();
    if (auto whole = join_set_aside())
      return std::move(*whole);
    join_numbers();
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
  // without numbers takes a finite one that is not zero.
  bool lone_number(add_type const &add) const {
    if (m_numbers.size() != 1 || add.coeff().is_valid() ||
        add.template may_hold<typename Traits::constant_type>())
      return false;
    auto const v = *Traits::try_numeric(m_numbers.front());
    return is_finite(v) && v != scalar_number{0};
  }

  // Stores a term that is no number, no sum and not set aside, joined with a
  // like term the sum already has: the first that joins it, since like terms
  // that stay apart share its key. A joined term is absorbed again: it has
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
      // twice the same term is 2*T; other terms that do not join stay apart
      if (add.symbol_map().contains(entry)) {
        add.erase_term(entry);
        return absorb(form::twice(entry));
      }
      note_rule_term(entry);
      add.push_back(entry);
      return;
    }
    add.erase_term(pos);
    if (joined->is_valid())
      absorb(*joined);
  }

  // The like terms a and b as one term, an invalid holder if they cancel,
  // nothing if they do not join and each keeps its own slot.
  static std::optional<expr_holder_t> join(expr_holder_t const &a,
                                           expr_holder_t const &b) {
    auto x = form::split(a);
    auto const y = form::split(b);
    if (x.core != y.core || form::stays_apart(a, x) ||
        form::stays_apart(b, y) || !form::join(x, y))
      return std::nullopt;
    if (form::is_zero(x) && !form::keeps_cancelled(x.core))
      return expr_holder_t{};
    return form::scale(x);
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
          if (rule::classify(part))
            add.push_back(std::move(part));
          else
            absorb(part);
        }
    }
    return std::nullopt;
  }

  expr_holder_t m_sum;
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

// c*S - S for a sum S as (c-1)*S, else nothing: a like term of the whole sum
// is not split into its terms.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
scaled_sum_minus_sum(typename Traits::expr_holder_t const &lhs,
                     typename Traits::expr_holder_t const &rhs) {
  // Only a domain whose scaled term is its n-ary product has the fold.
  if constexpr (std::is_void_v<typename Traits::mul_type>) {
    return std::nullopt;
  } else {
    using form = normal_form_traits<Traits>;
    auto const *mul = as<typename Traits::mul_type>(lhs);
    if (!mul || mul->size() != 1 || holds_nonfinite(lhs))
      return std::nullopt;
    auto c = form::split(lhs);
    if (c.core != rhs || !form::join(c, {scalar_number{-1}, rhs}))
      return std::nullopt;
    if (form::is_zero(c))
      return Traits::zero(lhs);
    return form::scale(c);
  }
}

// lhs - rhs in normal form; see add_terms. A larger sum rhs is flipped term
// by term and collects lhs.
template <typename Traits>
typename Traits::expr_holder_t
sub_terms(typename Traits::expr_holder_t &&lhs,
          typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  if (is_same<add_type>(rhs)) {
    if (auto scaled = scaled_sum_minus_sum<Traits>(lhs, rhs))
      return std::move(*scaled);
    if (sum_size<Traits>(rhs) > sum_size<Traits>(lhs)) {
      sum_form<Traits> s{negate_terms(rhs.template get<add_type>())};
      s.absorb(lhs);
      return s.rebuild();
    }
  }
  sum_form<Traits> s{std::move(lhs)};
  s.absorb_negated(rhs);
  return s.rebuild();
}

} // namespace detail
} // namespace numsim::cas

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H
