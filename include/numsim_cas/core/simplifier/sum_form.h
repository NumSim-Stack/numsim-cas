#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_SUM_FORM_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/functions.h>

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

  struct split_term {
    coeff_t coeff;
    holder_t core;
  };

  // A term as coeff * core: c*T is (c, T), -(u) is (-c_u, T_u), T is (1, T).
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
        if (mul.size() == 1)
          return {*c, mul.symbol_map().begin()->second};
        auto core = make_expression<mul_type>(mul);
        core.template get<mul_type>().set_coeff({});
        return {*c, std::move(core)};
      }
    }
    return {scalar_number{1}, term};
  }

  // The coefficient of two like terms, or nothing if the numbers do not fold.
  static std::optional<coeff_t> join(coeff_t const &a, coeff_t const &b) {
    return detail::folded(a + b, a, b);
  }

  static bool is_zero(coeff_t const &c) { return c == scalar_number{0}; }

  // coeff * core, the only builder of a scaled term: the sign is outside,
  // and a magnitude of 1 is no coefficient.
  static holder_t scale(coeff_t const &coeff, holder_t const &core) {
    bool const negative = numeric_less(coeff, scalar_number{0});
    auto const magnitude = negative ? -coeff : coeff;
    auto body = magnitude == scalar_number{1}
                    ? core
                    : with_coefficient(Traits::make_constant(magnitude), core);
    return negative ? -body : body;
  }

  // (a + b) * core for two coefficients whose sum does not fold: the sum is
  // kept as written and is the coefficient, the sign of two negative ones
  // outside.
  static holder_t scale_kept(coeff_t const &a, coeff_t const &b,
                             holder_t const &core) {
    scalar_number const zero{0};
    bool const negative = numeric_less(a, zero) && numeric_less(b, zero);
    auto const number = [negative](coeff_t const &c) {
      return Traits::make_constant(negative ? -c : c);
    };
    auto body = with_coefficient(
        detail::add_numbers<Traits>(number(a), number(b)), core);
    return negative ? -body : body;
  }

  // The product core with coeff as its coefficient.
  static holder_t with_coefficient(holder_t coeff, holder_t const &core) {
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
    } else {
      m_sum = make_expression<add_type>();
      absorb(first);
    }
  }

  void absorb(expr_holder_t const &e) {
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

  // Stores a term, joined with the like term the sum already has. A joined
  // term is looked up again: it has another key than the two it came from.
  void insert(expr_holder_t entry) {
    auto &add = node();
    while (true) {
      if (is_same<add_type>(entry) || Traits::try_numeric(entry))
        return absorb(expr_holder_t{entry});
      auto pos = add.find_like(entry);
      // a negation and its like terms have another key: 2*x for -(3*x)
      if (pos == add.symbol_map().end())
        pos = add.find_like(-entry);
      if (pos == add.symbol_map().end()) {
        note_rule_term(entry);
        add.push_back(std::move(entry));
        return;
      }
      auto joined = join(pos->second, entry);
      if (!joined) {
        // twice the same term is 2*T; other terms that do not join stay apart
        if (!add.symbol_map().contains(entry))
          return add.push_back(std::move(entry));
        add.erase_term(entry);
        entry = Traits::make_constant(scalar_number{2}) * entry;
        continue;
      }
      add.erase_term(pos);
      if (!joined->is_valid())
        return;
      entry = std::move(*joined);
    }
  }

  // The like terms a and b as one term, an invalid holder if they cancel,
  // nothing if they do not join: a term that holds a number that is not
  // finite keeps its own slot. Coefficients whose sum overflows join into
  // one term with that sum kept as its coefficient.
  static std::optional<expr_holder_t> join(expr_holder_t const &a,
                                           expr_holder_t const &b) {
    if (holds_nonfinite(a) || holds_nonfinite(b))
      return std::nullopt;
    auto const x = form::split(a);
    auto const y = form::split(b);
    if (x.core != y.core)
      return std::nullopt;
    auto const c = form::join(x.coeff, y.coeff);
    if (!c)
      return form::scale_kept(x.coeff, y.coeff, x.core);
    if (form::is_zero(*c) && !form::keeps_cancelled(x.core))
      return expr_holder_t{};
    return form::scale(*c, x.core);
  }

  // The rules of function_rules<fn_sum>, each on the terms stored since the
  // last rebuild, so a sum that takes no such term is not searched.
  void note_rule_term([[maybe_unused]] expr_holder_t const &term) {
    if constexpr (rule_applies<pythagorean_sum, Traits>)
      if (rule_of<pythagorean_sum, Traits>::classify(term))
        m_rule_terms.push_back(term);
  }

  void apply_rules() {
    static_assert(std::is_same_v<function_rules<fn_sum>::type,
                                 rule_list<pythagorean_sum>>,
                  "a new sum rule must be applied in apply_rules");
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

  expr_holder_t m_sum;
  std::vector<expr_holder_t> m_numbers;
  std::vector<expr_holder_t> m_rule_terms;
};

template <typename Traits>
std::size_t sum_size(typename Traits::expr_holder_t const &e) {
  using add_type = typename Traits::add_type;
  return is_same<add_type>(e) ? e.template get<add_type>().size() + 1 : 0;
}

// lhs + rhs in normal form. The larger sum is the node collected into; lhs is
// edited in place when it is that sum and no other handle holds it. rhs must
// not be lhs.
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
  if (!mul || mul->size() != 1 || mul->symbol_map().begin()->second != rhs ||
      holds_nonfinite(lhs))
    return std::nullopt;
  auto const c =
      form::join(get_coefficient<Traits>(*mul, 1), scalar_number{-1});
  if (!c)
    return std::nullopt;
  if (form::is_zero(*c))
    return Traits::zero(lhs);
  return form::scale(*c, rhs);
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
