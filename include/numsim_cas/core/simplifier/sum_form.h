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
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace numsim::cas {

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
    return detail::folded(a + b, a, b);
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

  // The product core with coeff as its coefficient. A core that has a
  // coefficient of its own keeps it: coeff is then one more factor.
  static holder_t with_coefficient(holder_t coeff, holder_t const &core) {
    using mul_type = typename Traits::mul_type;
    holder_t body;
    if (is_same<mul_type>(core)) {
      if (core.template get<mul_type>().coeff().is_valid())
        return coeff * core;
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
      m_sum = make_expression<add_type>();
      absorb(first);
    }
  }

  void absorb(expr_holder_t const &e) {
    if (auto const inner = negated_wrapped(e))
      return absorb(-*inner);
    if (Traits::try_numeric(e))
      m_numbers.push_back(e);
    else if (is_same<add_type>(e))
      absorb_sum(e.template get<add_type>(), false);
    else
      insert(e);
  }

  // Absorbs -e; a sum flips term by term.
  void absorb_negated(expr_holder_t const &e) {
    if (auto const v = Traits::try_numeric(e))
      m_numbers.push_back(Traits::make_constant(-*v));
    else if (is_same<add_type>(e))
      absorb_sum(e.template get<add_type>(), true);
    else
      insert(-e);
  }

  // Zero, a number, a single term or the sum.
  [[nodiscard]] expr_holder_t rebuild() {
    apply_rules();
    if (auto scalars = join_wrapped())
      return std::move(*scalars);
    auto &add = node();
    if (lone_number(add)) {
      add.set_coeff(std::move(m_numbers.front()));
    } else {
      for (auto const &n : m_numbers)
        number_policy<Traits>::join_sum(add, *Traits::try_numeric(n));
    }
    m_numbers.clear();
    form::finish(add);
    return finalize_add<Traits>(std::move(m_sum));
  }

private:
  using form = normal_form_traits<Traits>;

  add_type &node() { return m_sum.template get<add_type>(); }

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

  // Stores a term, joined with a like term the sum already has: the first
  // that joins it, since like terms that stay apart share its key. A joined
  // term is looked up again: it has another key than the two it came from.
  void insert(expr_holder_t entry) {
    auto &add = node();
    while (true) {
      if (is_same<add_type>(entry) || Traits::try_numeric(entry))
        return absorb(expr_holder_t{entry});
      if (wrapped(entry))
        return m_wrapped.push_back(std::move(entry));
      std::optional<expr_holder_t> joined;
      auto const joins = [&](expr_holder_t const &stored) {
        joined = join(stored, entry);
        return joined.has_value();
      };
      auto pos = add.find_like(entry, joins);
      // a negation and its like terms have another key: 2*x for -(3*x)
      if (pos == add.symbol_map().end())
        pos = add.find_like(-entry, joins);
      if (pos == add.symbol_map().end()) {
        // twice the same term is 2*T; other terms that do not join stay apart
        if (add.symbol_map().contains(entry)) {
          add.erase_term(entry);
          entry = Traits::make_constant(scalar_number{2}) * entry;
          continue;
        }
        note_rule_term(entry);
        add.push_back(std::move(entry));
        return;
      }
      add.erase_term(pos);
      if (!joined->is_valid())
        return;
      entry = std::move(*joined);
    }
  }

  // The like terms a and b as one term, an invalid holder if they cancel,
  // nothing if they do not join and each keeps its own slot.
  static std::optional<expr_holder_t> join(expr_holder_t const &a,
                                           expr_holder_t const &b) {
    auto x = form::split(a);
    auto const y = form::split(b);
    if (x.core != y.core || stays_apart(a, x) || stays_apart(b, y) ||
        !form::join(x, y))
      return std::nullopt;
    if (!x.kept.is_valid() && form::is_zero(x.coeff) &&
        !form::keeps_cancelled(x.core))
      return expr_holder_t{};
    return form::scale(x);
  }

  // Whether a term joins no like term because of a number that is not
  // finite. A kept sum of finite numbers as the coefficient is no such
  // number, unless the core is a number too: that product is kept as a whole.
  static bool stays_apart(expr_holder_t const &term,
                          typename form::split_term const &s) {
    if (!s.kept.is_valid())
      return holds_nonfinite(term);
    return holds_nonfinite(s.core) || Traits::try_numeric(s.core).has_value();
  }

  // The rules of function_rules<fn_sum>, each on the terms stored since the
  // last rebuild, so a sum that takes no such term is not searched.
  void note_rule_term([[maybe_unused]] expr_holder_t const &term) {
    if constexpr (rule_applies<pythagorean_sum, Traits>)
      if (rule_of<pythagorean_sum, Traits>::classify(term))
        m_rule_terms.push_back(term);
  }

  void apply_rules() {
    static_assert(
        std::is_same_v<function_rules<fn_sum>::type,
                       rule_list<pythagorean_sum, wrapped_scalar_sum>>,
        "a new sum rule must be applied in apply_rules or join_wrapped");
    if constexpr (rule_applies<pythagorean_sum, Traits>) {
      using rule = rule_of<pythagorean_sum, Traits>;
      for (auto const &term : std::exchange(m_rule_terms, {})) {
        auto &add = node();
        if (!add.symbol_map().contains(term))
          continue;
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
          break;
        }
      }
    }
  }

  // The w(s) of a negative node -w(s), which the operators never build: it
  // is taken as w(-s).
  static std::optional<expr_holder_t>
  negated_wrapped([[maybe_unused]] expr_holder_t const &e) {
    if constexpr (rule_applies<wrapped_scalar_sum, Traits>)
      if (auto const *n = as<typename Traits::negative_type>(e);
          n && is_same<typename Traits::constant_type>(n->expr()))
        return n->expr();
    return std::nullopt;
  }

  // Whether the rule wrapped_scalar_sum takes the term: such terms are set
  // aside and joined in rebuild, so they meet no like term.
  static bool wrapped([[maybe_unused]] expr_holder_t const &term) {
    if constexpr (rule_applies<wrapped_scalar_sum, Traits>)
      return rule_of<wrapped_scalar_sum, Traits>::classify(term) != nullptr;
    else
      return false;
  }

  // The rule wrapped_scalar_sum on the wrapped scalars absorbed and the one
  // the node holds. Without another term they and the numbers are the sum,
  // one wrapped scalar, which is returned. Else they are one term, whose
  // number goes to the numbers of the sum.
  std::optional<expr_holder_t> join_wrapped() {
    if constexpr (rule_applies<wrapped_scalar_sum, Traits>) {
      using rule = rule_of<wrapped_scalar_sum, Traits>;
      using constant_type = typename Traits::constant_type;
      auto &add = node();
      auto const terms = add.symbol_map() | std::views::values;
      // Only a sum that ever held a wrapped scalar is searched for one.
      bool const holds = add.template may_hold<constant_type>();
      if (m_wrapped.empty() && !holds)
        return std::nullopt;
      bool const alone = std::ranges::all_of(terms, [](expr_holder_t const &t) {
        return is_same<constant_type>(t);
      });
      // Kept numbers alone are no wrapped scalar: they stay numbers.
      if (alone &&
          (!m_wrapped.empty() || std::ranges::any_of(terms, wrapped))) {
        auto s = rule::inner::make_constant(scalar_number{0});
        auto const take = [&](expr_holder_t const &t) {
          s = std::move(s) + rule::scalar_of(t);
        };
        if (add.coeff().is_valid())
          take(add.coeff());
        std::ranges::for_each(m_numbers, take);
        std::ranges::for_each(terms, take);
        std::ranges::for_each(m_wrapped, take);
        return Traits::from_scalar(std::move(s));
      }
      if (m_wrapped.empty())
        return std::nullopt;
      if (holds) {
        std::vector<expr_holder_t> stored;
        std::ranges::copy_if(terms, std::back_inserter(stored), wrapped);
        for (auto const &w : stored)
          add.erase_term(w);
        std::ranges::move(stored, std::back_inserter(m_wrapped));
      }
      expr_holder_t joined;
      for (auto &w : std::exchange(m_wrapped, {})) {
        if (!joined.is_valid()) {
          joined = std::move(w);
          continue;
        }
        joined = *apply_rule<rule, Traits>(joined, w);
        if (!wrapped(joined))
          m_numbers.push_back(std::exchange(joined, {}));
      }
      if (!joined.is_valid())
        return std::nullopt;
      if (auto n = rule::number(joined)) {
        m_numbers.push_back(Traits::make_constant(n->first));
        joined = std::move(n->second);
      }
      if (wrapped(joined))
        add.push_back(std::move(joined));
      else
        m_numbers.push_back(std::move(joined));
    }
    return std::nullopt;
  }

  expr_holder_t m_sum;
  std::vector<expr_holder_t> m_numbers;
  std::vector<expr_holder_t> m_rule_terms;
  std::vector<expr_holder_t> m_wrapped;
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
  using form = normal_form_traits<Traits>;
  auto const *mul = as<typename Traits::mul_type>(lhs);
  if (!mul || mul->size() != 1 || holds_nonfinite(lhs))
    return std::nullopt;
  auto c = form::split(lhs);
  if (c.core != rhs || !form::join(c, {scalar_number{-1}, rhs}))
    return std::nullopt;
  if (!c.kept.is_valid() && form::is_zero(c.coeff))
    return Traits::zero(lhs);
  return form::scale(c);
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
