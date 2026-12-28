#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_PRODUCT_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_PRODUCT_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/holds_nonfinite.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_pow.h>
#include <numsim_cas/core/simplifier/sum_form.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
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

// exp(a+b) for two exponentials; nothing otherwise.
template <typename Traits>
requires has_exp_type<Traits>
std::optional<typename Traits::expr_holder_t>
merged_exponentials(typename Traits::expr_holder_t const &lhs,
                    typename Traits::expr_holder_t const &rhs) {
  using exp_type = typename Traits::exp_type;
  if (!is_same<exp_type>(lhs) || !is_same<exp_type>(rhs))
    return std::nullopt;
  auto const &a = lhs.template get<exp_type>().expr();
  auto const &b = rhs.template get<exp_type>().expr();
  // the sum keeps a cancelled term that may have no value: exp(0*log(x))
  return exp(a + b);
}

// sum += e; false, with sum unchanged, if that overflows.
inline bool add_checked(std::int64_t &sum, std::int64_t e) {
  using limits = std::numeric_limits<std::int64_t>;
  if ((e > 0 && sum > limits::max() - e) || (e < 0 && sum < limits::min() - e))
    return false;
  sum += e;
  return true;
}

// The factors of one base as the sum of their numeric exponents, the sum of
// their symbolic exponents, each kept whole, the exponents that do not add to
// each other (keeps_power_apart) with their counts, whether a numeric exponent
// is not an integer (real only for a base >= 0) and whether one is negative
// (undefined at base = 0). A symbolic exponent that may be negative stays apart
// where the base may be zero. The merged form depends only on these, so not on
// the order in which the factors of one group arrive.
template <typename Traits> class power_group {
public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using pow_type = typename Traits::pow_type;
  using view = power_view<Traits>;

  // b for b, pow(b,e) and sqrt(b); also for pow(pow(b,a),n) with a
  // non-integer number a and an integer n, which is b^(a*n) for b >= 0 and
  // not real otherwise, and so for pow(sqrt(b),n), and for a counted
  // exponent that stays apart, pow(pow(b,e),n).
  static expr_holder_t const &base_of(expr_holder_t const &f) {
    if (!view::is_power(f))
      return f;
    auto const &lhs = view::base(f);
    return root_power(f) || counted_power(f) ? view::base(lhs) : lhs;
  }

  // A factor with a numeric exponent that is not an integer. A symbolic
  // exponent such as y-1/2 may still be an integer, so it never counts.
  static bool restricted(expr_holder_t const &f) {
    if (!view::is_power(f))
      return false;
    if (root_power(f))
      return true;
    auto const c = view::numeric_exponent(f);
    return c && !integer(*c);
  }

  // base^-1, the factor a group keeps when its base may be zero.
  static bool reciprocal(expr_holder_t const &f) {
    if (!is_same<pow_type>(f))
      return false;
    auto const c = Traits::try_numeric(f.template get<pow_type>().expr_rhs());
    return c && *c == scalar_number{-1};
  }

  // What carries the domain of a factor beside a kept zero: a power of a
  // symbolic base with a numeric exponent k leaves base^-1 if k < 0 and
  // base^(k - floor(k)) if k is no integer, so 0*pow(x,4/3) is
  // 0*pow(x,1/3) and 0*pow(x,-2) is 0/x. Other factors carry themselves.
  static std::vector<expr_holder_t> domain_carriers(expr_holder_t const &f) {
    if constexpr (requires { Traits::zero_carriers(f); })
      if (is_same<typename Traits::constant_type>(f))
        return {Traits::zero_carriers(f)};
    // a sum holding inf or NaN stays whole: its terms lose their numbers
    if (is_same<typename Traits::add_type>(f))
      return holds_nonfinite(f)
                 ? std::vector<expr_holder_t>{f}
                 : sum_carriers(f.template get<typename Traits::add_type>());
    if (!view::is_power(f))
      return {f};
    bool const root = root_power(f);
    auto const &base = root ? view::base(view::base(f)) : view::base(f);
    auto const k = view::numeric_exponent(f);
    if (!k && !Traits::try_numeric(base))
      if (auto bare = without_integer_addend(view::exponent(f), base))
        return {view::node(base, std::move(*bare))};
    // a base of numbers alone keeps its power whole: pow(-2,-1/2)
    if (Traits::try_numeric(base) || !k || !is_finite(*k) ||
        numbers_alone_real(base))
      return {f};
    auto const a = root ? *view::numeric_exponent(view::base(f)) : *k;
    auto const exponent = root ? a * *k : *k;
    bool const exact = is_exact(exponent);
    std::vector<expr_holder_t> out;
    auto const pole = pole_base(base);
    // the reciprocal of a sum or product is no normal form: 1/(-x+y)
    if ((negative(a) || negative(*k)) &&
        (is_same<typename Traits::add_type>(pole) ||
         is_same<typename Traits::mul_type>(pole)))
      return {f};
    if (negative(a) || negative(*k))
      out.push_back(
          view::node(pole, Traits::make_constant(exact ? scalar_number{-1}
                                                       : scalar_number{-1.0})));
    if (root || !integer(exponent)) {
      auto part =
          exact ? exponent - *exact_floor(exponent)
                : exponent - scalar_number{std::floor(*as_double(exponent))};
      if (part == scalar_number{0})
        part = exact ? scalar_number{1, 2} : scalar_number{0.5};
      out.push_back(view::node(base, Traits::make_constant(part)));
    }
    if (out.empty() || (out.size() == 1 && out.front() == f))
      return {f};
    return out;
  }

  // A sum has no value where a term has none: its carriers are those of the
  // factors of its terms that may not be dropped, 0*(x+y*log(z)) is
  // 0*log(z). Nothing if every term may be dropped.
  static std::vector<expr_holder_t>
  sum_carriers(typename Traits::add_type const &sum) {
    std::vector<expr_holder_t> out;
    for (auto const &t : sum.symbol_map() | std::views::values)
      for (auto const &f : term_factors<Traits>(t))
        if (!may_drop<Traits>(f))
          std::ranges::move(domain_carriers(f), std::back_inserter(out));
    return out;
  }

  // A symbolic exponent without its integer number, for a base that is not
  // zero or an exponent of constants without a value: pow(n,1+y) has a value
  // where pow(n,y) has one.
  static std::optional<expr_holder_t>
  without_integer_addend(expr_holder_t const &e, expr_holder_t const &base) {
    using add_type = typename Traits::add_type;
    auto const *sum = as<add_type>(e);
    if (!sum || !sum->coeff().is_valid())
      return std::nullopt;
    auto const c = Traits::try_numeric(sum->coeff());
    if (!c || !is_exact(*c) || !integer(*c))
      return std::nullopt;
    expr_holder_t bare;
    if (sum->size() == 1) {
      bare = sum->symbol_map().begin()->second;
    } else {
      bare = make_expression<add_type>(*sum);
      bare.template get<add_type>().set_coeff({});
    }
    bool nonzero = false;
    if constexpr (requires { Traits::nonzero(base); })
      nonzero = Traits::nonzero(base);
    // an exponent of constants without a value: no power has one
    if (nonzero || (!may_drop<Traits>(bare) && !holds_symbol(bare)))
      return bare;
    return std::nullopt;
  }

  // The base of a pole without its number and sign: -0.5*x has the pole of
  // x, and pow(-0.5*x,-1) is no normal form.
  static expr_holder_t pole_base(expr_holder_t const &base) {
    if (auto const *n = as<typename Traits::negative_type>(base))
      return pole_base(n->expr());
    auto const *m = as<typename Traits::mul_type>(base);
    if (!m || !m->coeff().is_valid() || !Traits::try_numeric(m->coeff()))
      return base;
    if (m->size() == 1)
      return m->symbol_map().begin()->second;
    auto bare = make_expression<typename Traits::mul_type>(*m);
    bare.template get<typename Traits::mul_type>().set_coeff({});
    return bare;
  }

  void add(expr_holder_t const &f) {
    if (counted_power(f)) {
      auto const &p = f.template get<pow_type>();
      add_atom(m_atoms, p.expr_lhs().template get<pow_type>().expr_rhs(),
               *integer_exponent<Traits>(p.expr_rhs()));
      return;
    }
    if (keeps_power_apart<Traits>(f)) {
      add_atom(m_atoms, f.template get<pow_type>().expr_rhs(), 1);
      return;
    }
    m_restricted = m_restricted || restricted(f);
    m_numbers = m_numbers || !is_same<pow_type>(f) ||
                view::numeric_exponent(f).has_value();
    if (!view::is_power(f))
      return add_number(scalar_number{1});
    if (root_power(f)) {
      auto const a = *view::numeric_exponent(view::base(f));
      auto const n = *view::numeric_exponent(f);
      m_negative = m_negative || negative(a) || negative(n);
      return add_number(a * n);
    }
    if (auto const v = view::numeric_exponent(f)) {
      m_negative = m_negative || negative(*v);
      return add_number(*v);
    }
    add_symbolic(f.template get<pow_type>().expr_rhs());
  }

  // Adds the factors of base in a factor map and takes them out through
  // erase(key); false if the map has none. A base is matched as the map keys
  // it, so a factor whose NaN makes == false still meets its partner.
  template <typename Map, typename Erase>
  bool collect(Map const &map, expr_holder_t const &base, Erase erase) {
    std::vector<expr_holder_t> keys;
    for (auto const &[key, factor] : map)
      if (same_term(base_of(factor), base))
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
  // base^S where the base may be negative (docs/definedness.md). One exponent
  // that stays apart joins S; several are each a factor of their own.
  [[nodiscard]] std::vector<expr_holder_t>
  factors(expr_holder_t const &base) const {
    auto number = m_inexact ? m_exact + *m_inexact : m_exact;
    std::vector<expr_holder_t> out;
    auto exponents = m_symbolic;
    bool has_numbers = m_numbers;
    bool has_signed = m_signed;
    auto atoms = split_atoms(base, number, has_numbers, exponents, has_signed);
    bool const apart = !rule_permits<merge_signed_power<Traits>, Traits>(
        base, has_signed, m_negative);
    expr_holder_t symbolic;
    std::vector<expr_holder_t> signed_exponents;
    for (auto const &[e, may_be] : exponents) {
      if (apart && may_be)
        signed_exponents.push_back(e);
      else
        symbolic = symbolic.is_valid() ? symbolic + e : e;
    }
    if (symbolic.is_valid()) {
      if (auto const v = Traits::try_numeric(symbolic)) {
        number = number + *v;
        symbolic = {};
        has_numbers = true;
      }
    }
    // Over a base that may be zero no number below zero is read back, so a
    // kept exponent holding one, or met by one past the pole, stays as it is.
    if (atoms.size() == 1 && !m_restricted &&
        (nonzero(base) ||
         adds_no_pole(number, symbolic, atoms.front().first)) &&
        rule_permits<merge_signed_power<Traits>, Traits>(
            base, may_be_negative<Traits>(atoms.front().first), m_negative)) {
      auto &[e, count] = atoms.front();
      if (count == 1) {
        symbolic = symbolic.is_valid() ? symbolic + e : e;
        atoms.clear();
      } else if (has_numbers && !symbolic.is_valid() &&
                 signed_exponents.empty() && (!m_negative || nonzero(base))) {
        // (b^(e+j))^count holds an integer sum count*j.
        auto const k = scalar_number{count};
        auto const j = number / k;
        if (is_integer_exponent_number(j) && j * k == number) {
          e = e + Traits::make_constant(j);
          number = scalar_number{0};
          has_numbers = false;
        }
      }
    }
    for (auto const &e : merged_by_sign(std::move(signed_exponents)))
      out.push_back(pow(base, e));
    for (auto const &[e, count] : atoms)
      out.push_back(count == 1 ? pow(base, e)
                               : pow(pow(base, e), Traits::make_constant(
                                                       scalar_number{count})));
    if (!has_numbers && !symbolic.is_valid())
      return out;
    if (symbolic.is_valid()) {
      if (auto const v = Traits::try_numeric(symbolic)) {
        number = number + *v;
        symbolic = {};
      }
    }
    bool const merged = !m_restricted || nonnegative_power_base<Traits>(base);
    // Numbers that stay apart take the whole part of S too, so x^(n+1) and
    // x^n*x read the same whether the root came before them or after.
    if (!merged && symbolic.is_valid()) {
      auto parts = split_exponent<Traits>(symbolic);
      // S holds integers only, so next to a pole they read back either way.
      if (m_negative || exact_split(base, parts)) {
        number = number + parts.number;
        symbolic = std::move(parts.rest);
      }
    }
    // The numbers alone already hold the pole if they stay apart from
    // base^S and their sum is not positive, or if their sum is negative.
    bool const numbers_hold_pole =
        merged ? !symbolic.is_valid() && negative(number)
               : !negative(scalar_number{0} - number);
    bool const cancel =
        merged && !symbolic.is_valid() && number == scalar_number{0};
    bool const pole = !rule_permits<merge_negative_power<Traits>, Traits>(
                          base, m_negative, numbers_hold_pole) ||
                      !rule_permits<cancel_negative_power<Traits>, Traits>(
                          base, m_negative, cancel);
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
  using atom_list = std::vector<std::pair<expr_holder_t, std::int64_t>>;

  // pow(pow(b,e),n) with an integer n >= 2 and an e that stays apart.
  static bool counted_power(expr_holder_t const &f) {
    if (!is_same<pow_type>(f))
      return false;
    auto const &p = f.template get<pow_type>();
    auto const n = integer_exponent<Traits>(p.expr_rhs());
    return n && *n >= 2 && keeps_power_apart<Traits>(p.expr_lhs());
  }

  static void add_atom(atom_list &atoms, expr_holder_t const &e,
                       std::int64_t count) {
    for (auto &[f, n] : atoms)
      if (same_term(f, e)) {
        if (!add_checked(n, count))
          throw internal_error("power_group: the count of a factor overflows");
        return;
      }
    atoms.emplace_back(e, count);
  }

  static bool nonzero(expr_holder_t const &base) {
    return rule_permits<merge_signed_power<Traits>, Traits>(base, true, false);
  }

  // Whether the number of the factors, wherever it stands (in S or next to
  // it), is not below -1 and the kept exponent holds none below zero.
  static bool adds_no_pole(scalar_number number, expr_holder_t const &symbolic,
                           expr_holder_t const &kept) {
    if (symbolic.is_valid())
      number = number + split_exponent<Traits>(symbolic).number;
    return !negative(number + scalar_number{1}) &&
           !negative(split_exponent<Traits>(kept).number);
  }

  // The terms of a sum without a number, e itself, or none if e is invalid.
  static std::vector<expr_holder_t> terms_of(expr_holder_t const &e) {
    using add_type = typename Traits::add_type;
    if (!e.is_valid())
      return {};
    if (!is_same<add_type>(e))
      return {e};
    std::vector<expr_holder_t> out;
    for (auto const &t :
         e.template get<add_type>().symbol_map() | std::views::values)
      out.push_back(t);
    return out;
  }

  // Whether b^(rest+number+symbolic) may be read as the product of its parts:
  // for a nonzero base, or for a number that adds no pole, next to a kept
  // pole or with parts that are all nonnegative. A root does not change it.
  bool exact_split(expr_holder_t const &base,
                   exponent_parts<Traits> const &s) const {
    return nonzero(base) ||
           (!negative(s.number) &&
            (m_negative || (!may_be_negative<Traits>(s.rest) &&
                            (!s.symbolic.is_valid() ||
                             !may_be_negative<Traits>(s.symbolic)))));
  }

  // The exponents that stay apart, with the integers of each moved into the
  // number and symbolic sums where that is exact, so that x^(y+1) is read as
  // x^y*x.
  atom_list split_atoms(expr_holder_t const &base, scalar_number &number,
                        bool &has_numbers,
                        std::vector<std::pair<expr_holder_t, bool>> &exponents,
                        bool &has_signed) const {
    atom_list out;
    if (m_atoms.empty())
      return out;
    // The integer powers of a number are numbers, not factors of the base, so
    // its exponents keep their number.
    bool const numeric_base = Traits::try_numeric(base).has_value();
    for (auto const &[e, count] : m_atoms) {
      auto s = split_exponent<Traits>(e);
      if (numeric_base && s.number != scalar_number{0}) {
        s.rest = s.rest + Traits::make_constant(s.number);
        s.number = scalar_number{0};
      }
      if (!exact_split(base, s)) {
        add_atom(out, e, count);
        continue;
      }
      auto const k = scalar_number{count};
      if (s.number != scalar_number{0}) {
        number = number + k * s.number;
        has_numbers = true;
      }
      // term by term, so that 2*(m+n) and 2*m+2*n do not both arise
      for (auto const &t : terms_of(s.symbolic)) {
        auto const i = count == 1 ? t : Traits::make_constant(k) * t;
        bool const may_be = may_be_negative<Traits>(i);
        has_signed = has_signed || may_be;
        exponents.emplace_back(i, may_be);
      }
      add_atom(out, s.rest, count);
    }
    return out;
  }

  static bool integer(scalar_number const &v) {
    return is_integer_exponent_number(v);
  }

  static bool negative(scalar_number const &v) {
    return numeric_less(v, scalar_number{0});
  }

  // The number and the rest of a term: (2, y) for 2*y, (-1, y) for -y.
  static std::pair<scalar_number, expr_holder_t>
  coefficient_of(expr_holder_t const &e) {
    using negative_type = typename Traits::negative_type;
    if (is_same<negative_type>(e)) {
      auto [c, rest] = coefficient_of(e.template get<negative_type>().expr());
      return {-c, std::move(rest)};
    }
    if (auto split = split_coefficient<Traits>(e))
      return std::move(*split);
    return {scalar_number{1}, e};
  }

  // A sum over its smallest coefficient magnitude g > 0, so S and k*S with
  // k > 0 give one sum: -2+2*y and -1+y both give -1+y. The numbers are read
  // by value, as exact numbers, so 1.0*y+z and 2*y+2.0*z give y+z too.
  static expr_holder_t primitive_sum(expr_holder_t const &e) {
    using add_type = typename Traits::add_type;
    auto const *sum = as<add_type>(e);
    if (!sum || sum->symbol_map().empty())
      return e;
    bool had_double = false;
    auto const exact = [&had_double](scalar_number const &c) {
      had_double = had_double || !is_exact(c);
      return exact_value(c);
    };
    std::optional<scalar_number> number;
    if (sum->coeff().is_valid()) {
      auto const n = Traits::try_numeric(sum->coeff());
      number = n ? exact(*n) : std::nullopt;
      if (!number)
        return e;
    }
    std::vector<std::pair<scalar_number, expr_holder_t>> terms;
    for (auto const &t : sum->symbol_map() | std::views::values) {
      auto [c, rest] = coefficient_of(t);
      auto const v = exact(c);
      if (!v)
        return e;
      terms.emplace_back(*v, std::move(rest));
    }
    auto g = terms.front().first.abs();
    for (auto const &term : terms)
      if (numeric_less(term.first.abs(), g))
        g = term.first.abs();
    if (g == scalar_number{0} || (is_one(g) && !had_double))
      return e;
    expr_holder_t out;
    if (number)
      out = Traits::make_constant(*number / g);
    for (auto const &[c, rest] : terms) {
      auto const scaled = Traits::make_constant(c / g) * rest;
      out = out.is_valid() ? out + scaled : scaled;
    }
    return out;
  }

  // c*T for c > 0 as (false, T), c*T for c < 0 as (true, T), with a sum T
  // taken over its smallest coefficient magnitude.
  static std::pair<bool, expr_holder_t> sign_class(expr_holder_t const &e) {
    auto const [c, rest] = coefficient_of(e);
    return {negative(c), primitive_sum(rest)};
  }

  // Exponents of one sign class add: c*T and d*T with c, d > 0 are negative
  // at the same points as their sum, so x = 0 gains nothing. Each class
  // leaves one exponent, whatever the order of the factors.
  static std::vector<expr_holder_t>
  merged_by_sign(std::vector<expr_holder_t> exponents) {
    while (merge_one_pair(exponents)) {
    }
    return exponents;
  }

  static bool merge_one_pair(std::vector<expr_holder_t> &exponents) {
    for (auto i = exponents.begin(); i != exponents.end(); ++i)
      for (auto j = std::next(i); j != exponents.end(); ++j)
        if (sign_class(*i) == sign_class(*j)) {
          *i = *i + *j;
          exponents.erase(j);
          return true;
        }
    return false;
  }

  // pow(pow(b,a),n) or pow(sqrt(b),n) with a non-integer number a and an
  // integer n.
  static bool root_power(expr_holder_t const &f) {
    if (!is_same<pow_type>(f))
      return false;
    auto const &p = f.template get<pow_type>();
    if (!view::is_power(p.expr_lhs()))
      return false;
    auto const a = view::numeric_exponent(p.expr_lhs());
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
    bool const may_be = may_be_negative<Traits>(e);
    m_signed = m_signed || may_be;
    m_symbolic.emplace_back(e, may_be);
  }

  scalar_number m_exact{0};
  std::optional<scalar_number> m_inexact;
  // Each exponent that stays apart, and how often it occurs.
  atom_list m_atoms;
  // Each symbolic exponent, and whether it may be negative.
  std::vector<std::pair<expr_holder_t, bool>> m_symbolic;
  bool m_restricted{false};
  bool m_negative{false};
  bool m_signed{false};
  bool m_numbers{false};
};

// c times nonempty factors with the sign outside: -(|c|*f*g) for c < 0, and a
// magnitude of exact 1 is no coefficient, so -1*f is -f and -1*S flips the
// sum S; a double 1.0 stays the coefficient.
template <typename Traits, typename Map>
typename Traits::expr_holder_t signed_product(scalar_number const &c,
                                              Map factors) {
  using mul_type = typename Traits::mul_type;
  bool const negative = numeric_less(c, scalar_number{0});
  auto const magnitude = negative ? -c : c;
  typename Traits::expr_holder_t body;
  if (is_one(magnitude) && factors.size() == 1) {
    body = factors.begin()->second;
  } else {
    body = make_expression<mul_type>();
    auto &mul = body.template get<mul_type>();
    if (!is_one(magnitude))
      mul.set_coeff(Traits::make_constant(magnitude));
    mul.set_terms(std::move(factors));
  }
  if (!negative)
    return body;
  // a sum is stored flat, with each term negated
  if (is_same<typename Traits::add_type>(body))
    return negate_terms(body.template get<typename Traits::add_type>());
  return make_expression<typename Traits::negative_type>(std::move(body));
}

// A product in normal form: a number times the factors of each base, merged
// as a power_group. Operands are flattened into it; rebuild() joins the
// factors a product rule set aside and makes the node.
template <typename Traits> class product_form {
public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using mul_type = typename Traits::mul_type;
  using pow_type = typename Traits::pow_type;
  using negative_type = typename Traits::negative_type;

  void absorb(expr_holder_t const &e) {
    if (auto const v = Traits::try_numeric(e)) {
      absorb_number(*v);
    } else if (is_same<negative_type>(e)) {
      absorb_number(scalar_number{-1});
      absorb(e.template get<negative_type>().expr());
    } else if (auto const sum = sum_operand<Traits>(e)) {
      bool const negative = numeric_less(sum->first, scalar_number{0});
      if (negative)
        absorb_number(scalar_number{-1});
      auto const g = negative ? -sum->first : sum->first;
      if (m_content_settled)
        absorb_number(g);
      else
        m_content = m_content * g;
      absorb_factor(sum->second);
    } else if (is_same<mul_type>(e)) {
      absorb_product(e.template get<mul_type>());
    } else if (!set_aside(e)) {
      absorb_factor(e);
    }
  }

  // A sum factor gives its sign and its numeric content to the product, so
  // S*f and (-S)*f are opposites and (c*S)*f is c*(S*f).
  static bool gives_sign(expr_holder_t const &e) {
    using add_type = typename Traits::add_type;
    if (!is_same<add_type>(e))
      return false;
    auto const &sum = e.template get<add_type>();
    return pulls_sign_out(sum) ||
           normal_form_traits<Traits>::content_number(sum).has_value();
  }

  // Stores r, a power of f, if r keeps the base of f: in one normal form only
  // a group with a non-integer or a negative exponent, or with a symbolic
  // exponent that may be negative, has more factors of a base. A power of a
  // base whose powers stay apart is counted with its equals, so not stored.
  bool insert_if_base_kept(expr_holder_t const &f, expr_holder_t const &r) {
    if (Traits::try_numeric(r) || numeric_power(r) || group::restricted(f) ||
        group::reciprocal(f) || group::base_of(r) != group::base_of(f) ||
        apart_count(r))
      return false;
    m_factors.emplace(r, r);
    return true;
  }

  // True if absorbing f into the product mul and rebuilding would store f
  // as a factor of its own and change nothing else. It mirrors the merge
  // rules below (numbers, signs, products, powers, exponentials, sign and
  // abs, factors set aside), so a new rule there must be excluded here too.
  static bool appends_unmerged(mul_type const &mul, expr_holder_t const &f) {
    static_assert(
        std::is_same_v<function_rules<fn_product>::type,
                       rule_list<sign_abs_product, wrapped_scalar_product>>,
        "a new product rule must be excluded in appends_unmerged");
    if (Traits::try_numeric(f) || is_same<negative_type>(f) ||
        is_same<mul_type>(f) || group::view::is_power(f) || is_exp(f) ||
        gives_sign(f) || sets_aside(f))
      return false;
    if (mul.size() == 0 || !kept_coefficient(mul) ||
        (mul.size() == 1 && gives_sign(mul.symbol_map().begin()->second)) ||
        mul.template may_hold<pow_type>() || holds_root(mul) ||
        mul.symbol_map().contains(f))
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
    // The content of the sum factors is a number of the product, unless the
    // product without it is one sum: decided on the finished product, so
    // every grouping of the operands decides alike.
    m_content_settled = true;
    if (auto const content = std::exchange(m_content, scalar_number{1});
        !is_one(content)) {
      if (auto whole = alone(content, product_form{*this}.rebuild()))
        return std::move(*whole);
      absorb_number(content);
    }
    if (auto whole = join_set_aside())
      return std::move(*whole);
    normalize_signs();
    if (!m_set_aside.empty())
      throw internal_error("product_form: a factor set aside was not joined");
    // a NaN number takes the factors with it: nan*x is nan
    if (m_factors.empty() || is_nan(m_number))
      return Traits::make_constant(m_number);
    if (m_number == scalar_number{0})
      return kept_zero();
    return signed_product<Traits>(m_number, std::move(m_factors));
  }

private:
  using group = power_group<Traits>;

  // A zero product keeps the factors that may not be dropped, each as what
  // carries its domain, and no sign: 0*x*log(x) and -(0*log(x)) are
  // 0*log(x). Without such a factor it is the number.
  expr_holder_t kept_zero() {
    factor_map kept;
    for (auto const &f : m_factors | std::views::values) {
      if (may_drop<Traits>(f))
        continue;
      // a carrier that is defined everywhere goes too: sqrt(norm(A))
      auto carriers = group::domain_carriers(f);
      std::erase_if(carriers,
                    [](auto const &c) { return may_drop<Traits>(c); });
      if (carriers.empty())
        carriers.push_back(f);
      for (auto &c : carriers)
        kept.emplace(c, c);
    }
    if (kept.empty())
      return Traits::make_constant(m_number);
    if constexpr (requires {
                    Traits::wrapped_zero(m_number, kept.begin()->second);
                  })
      if (kept.size() == 1 &&
          is_same<typename Traits::constant_type>(kept.begin()->second))
        return Traits::wrapped_zero(m_number, kept.begin()->second);
    return signed_product<Traits>(m_number, std::move(kept));
  }

  // Whether the powers of base merge. A domain may keep those of a number
  // and of a constant_type node apart.
  static bool groups_powers(expr_holder_t const &base) {
    if constexpr (requires { requires Traits::keeps_constant_powers_apart; })
      return !Traits::try_numeric(base) &&
             !is_same<typename Traits::constant_type>(base);
    else
      return true;
  }
  using product_rules = typename function_rules<fn_product>::type;
  using factor_map = std::remove_cvref_t<
      decltype(std::declval<mul_type const &>().symbol_map())>;

  // A rule that keeps its factors out of the product until rebuild; see
  // fn_product.
  template <typename Entry>
  static constexpr bool sets_aside_by = requires(expr_holder_t const &f) {
    rule_of<Entry, Traits>::set_aside(f);
  };
  // What normalize_signs absorbs comes after the join, so a domain with the
  // sign rule sets no factor aside.
  static_assert(
      []<typename... Entries>(rule_list<Entries...>) {
        return !rule_applies<sign_abs_product, Traits> ||
               !(sets_aside_by<Entries> || ...);
      }(product_rules{}),
      "a domain with both must join again after normalize_signs");

  // Whether a rule keeps f out of the factors.
  static bool sets_aside(expr_holder_t const &f) {
    return
        []<typename... Entries>(expr_holder_t const &e, rule_list<Entries...>) {
          return (sets_aside<Entries>(e) || ...);
        }(f, product_rules{});
  }

  template <typename Entry> static bool sets_aside(expr_holder_t const &f) {
    if constexpr (sets_aside_by<Entry>)
      return rule_of<Entry, Traits>::set_aside(f).has_value();
    else
      return false;
  }

  // Keeps the factor a rule sets aside for e out of the product; false if no
  // rule does.
  bool set_aside(expr_holder_t const &e) {
    return [&]<typename... Entries>(rule_list<Entries...>) {
      return (set_aside<Entries>(e) || ...);
    }(product_rules{});
  }

  template <typename Entry> bool set_aside(expr_holder_t const &e) {
    if constexpr (sets_aside_by<Entry>) {
      auto factor = rule_of<Entry, Traits>::set_aside(e);
      if (!factor)
        return false;
      m_set_aside.push_back(std::move(*factor));
      return true;
    } else {
      return false;
    }
  }

  // The factors set aside go back to the product, joined by their rule with
  // those the factors hold; a rule may give the whole product as one factor,
  // which is returned.
  std::optional<expr_holder_t> join_set_aside() {
    return [&]<typename... Entries>(rule_list<Entries...>) {
      std::optional<expr_holder_t> whole;
      [[maybe_unused]] bool const done =
          ((whole = join_set_aside<Entries>()).has_value() || ...);
      return whole;
    }(product_rules{});
  }

  template <typename Entry> std::optional<expr_holder_t> join_set_aside() {
    if constexpr (sets_aside_by<Entry>) {
      using rule = rule_of<Entry, Traits>;
      static_assert(
          []<typename... Entries>(rule_list<Entries...>) {
            return (int{sets_aside_by<Entries>} + ...) == 1;
          }(product_rules{}),
          "m_set_aside holds the factors of one rule");
      // A factor kept in normal form next to others has nothing to join.
      if (m_set_aside.empty() && m_factors.size() != 1)
        return std::nullopt;
      auto kept = std::exchange(m_set_aside, {});
      for (auto &stored : rule::held(std::as_const(m_factors))) {
        m_factors.erase(stored);
        kept.push_back(std::move(stored));
      }
      // Each factor joins the one before it. What a pair gives is joined on
      // if the rule takes it, else absorbed: a number.
      expr_holder_t joined;
      for (auto &f : kept) {
        if (joined.is_valid()) {
          auto pair = apply_rule<rule, Traits>(joined, f);
          if (!pair)
            throw internal_error(
                "product_form: two factors set aside do not join");
          f = std::move(*pair);
        }
        if (rule::classify(f)) {
          joined = std::move(f);
        } else {
          joined = expr_holder_t{};
          absorb(f);
        }
      }
      if (!joined.is_valid())
        return std::nullopt;
      if (m_factors.empty())
        if (auto whole = rule::whole(m_number, joined))
          return whole;
      for (auto &part : rule::parts(std::move(joined))) {
        if (rule::classify(part))
          m_factors.emplace(part, part);
        else
          absorb(part);
      }
    }
    return std::nullopt;
  }

  // A product built here already holds its factors in normal form: the first
  // one is copied whole.
  void absorb_product(mul_type const &mul) {
    if (mul.coeff().is_valid())
      absorb(mul.coeff());
    // a lone sum factor may hold content: it is read as an operand is
    if (m_factors.empty() && mul.size() != 1) {
      m_factors = mul.symbol_map();
      return;
    }
    for (auto const &f : mul.symbol_map() | std::views::values)
      absorb(f);
  }

  // Numbers fold as they come, as C computes them.
  void absorb_number(scalar_number const &v) {
    m_number = *joined_product(m_number, v);
  }

  // content*e for the product e the other operands make, where e is a plain
  // sum S, alone or as the one factor of c*S or -(c*S): the content goes
  // back into S, so a number times one sum keeps the flat sum whatever the
  // grouping of its numbers. Nothing for another e.
  static std::optional<expr_holder_t> alone(scalar_number const &content,
                                            expr_holder_t const &e) {
    using add_type = typename Traits::add_type;
    using form = normal_form_traits<Traits>;
    auto const restored = [&](expr_holder_t const &f) {
      return is_same<add_type>(f) && form::plain(f.template get<add_type>())
                 ? std::optional{form::with_content(content,
                                                    f.template get<add_type>())}
                 : std::nullopt;
    };
    if (is_same<negative_type>(e)) {
      auto inner = alone(content, e.template get<negative_type>().expr());
      return inner ? std::optional{make_expression<negative_type>(*inner)}
                   : std::nullopt;
    }
    if (!is_same<mul_type>(e))
      return restored(e);
    auto const &mul = e.template get<mul_type>();
    if (mul.size() != 1 || !mul.coeff().is_valid() ||
        !Traits::try_numeric(mul.coeff()))
      return std::nullopt;
    auto sum = restored(mul.symbol_map().begin()->second);
    if (!sum)
      return std::nullopt;
    auto body = make_expression<mul_type>();
    body.template get<mul_type>().set_coeff(mul.coeff());
    body.template get<mul_type>().push_back(std::move(*sum));
    return body;
  }

  void absorb_factor(expr_holder_t const &f) {
    if (auto const v = numeric_power(f)) {
      absorb_number(*v);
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

  // Whether mul may hold a sqrt, which merges with powers of its radicand.
  static bool holds_root(mul_type const &mul) {
    if constexpr (requires { typename Traits::sqrt_type; })
      return mul.template may_hold<typename Traits::sqrt_type>();
    else
      return false;
  }

  // No coefficient, or one rebuild keeps on the node: a number above zero
  // other than the exact one (the sign of a product stays outside it).
  static bool kept_coefficient(mul_type const &mul) {
    if (!mul.coeff().is_valid())
      return true;
    auto const c = Traits::try_numeric(mul.coeff());
    return c && numeric_less(scalar_number{0}, *c) && !is_one(*c);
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
    if (!group::view::is_power(f))
      return std::nullopt;
    auto const b = Traits::try_numeric(group::view::base(f));
    auto const e = group::view::numeric_exponent(f);
    if (!b || !e)
      return std::nullopt;
    return number_power(*b, *e);
  }

  static bool is_exp(expr_holder_t const &f) {
    if constexpr (has_exp_type<Traits>)
      return is_same<typename Traits::exp_type>(f);
    else
      return false;
  }

  // For an exponential f, takes the one in the map it merges with out and
  // returns the two combined: the arguments add.
  std::optional<expr_holder_t> merge_exp(expr_holder_t const &f) {
    if constexpr (has_exp_type<Traits>) {
      if (!is_exp(f))
        return std::nullopt;
      for (auto it = m_factors.begin(); it != m_factors.end(); ++it) {
        if (auto merged = merged_exponentials<Traits>(it->second, f)) {
          m_factors.erase(it);
          return merged;
        }
      }
    }
    return std::nullopt;
  }

  // Whether f is counted with its equals and meets no other exponent: also a
  // power of a power that stays apart, which is no power of its base.
  static bool counted(expr_holder_t const &f) {
    auto const &base = group::base_of(f);
    return !groups_powers(base) || keeps_power_apart<Traits>(base);
  }

  // f as g^k for such a factor g and a count
  // k >= 1: g itself, or pow(g,k) with an integer k >= 2. Nothing for any
  // other factor.
  static std::optional<std::pair<expr_holder_t, std::int64_t>>
  apart_count(expr_holder_t const &f) {
    if (auto const *p = as<pow_type>(f)) {
      auto const k = integer_exponent<Traits>(p->expr_rhs());
      if (k && *k >= 2 && counted(p->expr_lhs()))
        return std::pair{p->expr_lhs(), *k};
    }
    if (counted(f))
      return std::pair{f, std::int64_t{1}};
    return std::nullopt;
  }

  // Stores g^k joined with the count of g the factors hold, as g or as
  // pow(g,n) kept as written: repeating a factor n times widens nothing,
  // and no other power of its base meets it.
  void merge_apart(expr_holder_t const &g, std::int64_t k) {
    for (auto it = m_factors.begin(); it != m_factors.end(); ++it) {
      auto const stored = apart_count(it->second);
      if (!stored || !same_term(stored->first, g))
        continue;
      if (!add_checked(k, stored->second))
        throw internal_error("product_form: the count of a factor overflows");
      m_factors.erase(it);
      break;
    }
    auto r = k == 1 ? g
                    : make_expression<pow_type>(
                          g, Traits::make_constant(scalar_number{k}));
    m_factors.emplace(r, r);
  }

  // f and the factors of its base merge as one power_group, so the result
  // depends only on these factors; a factor alone is kept as it is.
  void merge_same_base(expr_holder_t const &f) {
    auto const &base = group::base_of(f);
    if (auto const repeated = apart_count(f)) {
      merge_apart(repeated->first, repeated->second);
      return;
    }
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
  // The content of the sum factors, a number of the product from rebuild on.
  scalar_number m_content{1};
  bool m_content_settled = false;
  factor_map m_factors;
  std::vector<expr_holder_t> m_set_aside;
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

template <typename Traits>
typename Traits::expr_holder_t
zero_product(typename Traits::expr_holder_t const &zero,
             typename Traits::expr_holder_t const &e) {
  product_form<Traits> p;
  p.absorb(zero);
  p.absorb(e);
  return p.rebuild();
}

// The sum s without its kept zeros, and the kept zeros; nothing for a sum
// with none or another s. A kept zero is zero where it has a value, so a
// product or power takes it out of the sum: c*(r+0*e) is c*r + 0*e.
template <typename Traits>
std::optional<std::pair<typename Traits::expr_holder_t,
                        std::vector<typename Traits::expr_holder_t>>>
split_kept_zeros(typename Traits::expr_holder_t const &s) {
  using add_type = typename Traits::add_type;
  auto const *add = as<add_type>(s);
  if (!add)
    return std::nullopt;
  std::vector<typename Traits::expr_holder_t> keys, zeros;
  for (auto const &[key, t] : add->symbol_map())
    if (normal_form_traits<Traits>::zero_term(t)) {
      keys.push_back(key);
      zeros.push_back(t);
    }
  if (zeros.empty())
    return std::nullopt;
  auto rest = make_expression<add_type>(*add);
  for (auto const &key : keys)
    rest.template get<add_type>().erase_term(key);
  return std::pair{finalize_add<Traits>(std::move(rest)), std::move(zeros)};
}

// s*c of a sum s holding kept zeros: the rest of s times c, which keeps c,
// plus the kept zeros, so they stay terms of the sum in any grouping:
// y*(1+0*log(x)) is y+0*log(x), log(x)*(1+0*log(x)) is log(x).
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
times_kept_zeros(typename Traits::expr_holder_t const &s,
                 typename Traits::expr_holder_t const &c) {
  // a zero c makes a kept zero of the product, which keeps what carries the
  // domain of the sum's terms
  if (normal_form_traits<Traits>::zero_term(c) || is_zero_number<Traits>(c))
    return std::nullopt;
  auto split = split_kept_zeros<Traits>(s);
  if (!split)
    return std::nullopt;
  auto out = split->first * c;
  for (auto const &z : split->second)
    out = std::move(out) + z;
  return out;
}

// lhs * rhs in normal form; the larger product is absorbed first, so it is
// copied once instead of rebuilt factor by factor.
// lhs is moved from only when the result is returned, so a throw leaves it
// unchanged.
template <typename Traits>
typename Traits::expr_holder_t
multiply(typename Traits::expr_holder_t &&lhs,
         typename Traits::expr_holder_t const &rhs) {
  if (auto out = times_kept_zeros<Traits>(lhs, rhs))
    return std::move(*out);
  if (auto out = times_kept_zeros<Traits>(rhs, lhs))
    return std::move(*out);
  if (auto appended = append_unmerged<Traits>(lhs, rhs))
    return std::move(*appended);
  bool const rhs_first = product_size<Traits>(rhs) > product_size<Traits>(lhs);
  product_form<Traits> p;
  p.absorb(rhs_first ? rhs : lhs);
  p.absorb(rhs_first ? lhs : rhs);
  return p.rebuild();
}

// pow(S, n) for an integer n and a sum S that gives a number c (sum_operand):
// pow(c, n)*pow(S', n), as the written product gives it. A sum that gives
// only its sign gives it to an odd power.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
sum_power(typename Traits::expr_holder_t const &base,
          typename Traits::expr_holder_t const &n) {
  auto const k = integer_exponent<Traits>(n);
  if (!k)
    return std::nullopt;
  // pow(r+0*e, n) is pow(r, n)+0*e, as the product of the n factors gives it
  if (auto split = split_kept_zeros<Traits>(base)) {
    auto out = pow(split->first, n);
    for (auto const &z : split->second)
      out = std::move(out) + z;
    return out;
  }
  auto const signed_power = [&](auto p, bool negative) {
    return negative && *k % 2 != 0 ? -p : p;
  };
  if (auto const sum = sum_operand<Traits>(base)) {
    bool const negative = numeric_less(sum->first, scalar_number{0});
    auto const g = negative ? -sum->first : sum->first;
    if (is_one(g))
      return signed_power(pow(sum->second, n), negative);
    return signed_power(pow(Traits::make_constant(g), n) * pow(sum->second, n),
                        negative);
  }
  if (auto const flipped = flipped_sum<Traits>(base))
    return signed_power(pow(*flipped, n), true);
  return std::nullopt;
}

// pow(product, n) as the product of the factor powers, for an integer n, or
// for any numeric n when the coefficient and every factor are positive; the
// coefficient power folds as C computes it. Nothing for a non-finite n or a
// kept zero coefficient.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
distribute_pow(typename Traits::mul_type const &mul,
               typename Traits::expr_holder_t const &n) {
  auto const v = Traits::try_numeric(n);
  if (!v || !is_finite(*v))
    return std::nullopt;
  typename Traits::expr_holder_t coeff_power;
  if (mul.coeff().is_valid()) {
    auto const c = Traits::try_numeric(mul.coeff());
    if (!c || *c == scalar_number{0})
      return std::nullopt;
    coeff_power = pow(mul.coeff(), n);
    if (!is_integer_exponent_number(*v) && !numeric_less(scalar_number{0}, *c))
      return std::nullopt;
  }
  if (!is_integer_exponent_number(*v))
    for (auto const &f : mul.symbol_map() | std::views::values)
      if (!Traits::positive(f))
        return std::nullopt;
  // A power that keeps its base is stored without a search, the others are
  // absorbed afterwards.
  product_form<Traits> p;
  std::vector<typename Traits::expr_holder_t> rest;
  for (auto const &f : mul.symbol_map() | std::views::values)
    if (auto r = pow(f, n); !p.insert_if_base_kept(f, r))
      rest.push_back(std::move(r));
  if (coeff_power.is_valid())
    p.absorb(coeff_power);
  for (auto const &r : rest)
    p.absorb(r);
  return p.rebuild();
}

// pow(lhs, n) of a product lhs in normal form: the product of the factor
// powers where distribute_pow gives it, else the power node. A split numeric
// power takes its whole part back from the coefficient first, so its
// exponents compose instead of the coefficient being raised.
template <typename Traits>
typename Traits::expr_holder_t
pow_of_product(typename Traits::expr_holder_t &&lhs,
               typename Traits::expr_holder_t &&n) {
  using mul_type = typename Traits::mul_type;
  auto const &mul = lhs.template get<mul_type>();
  auto const joined = rejoined_powers<Traits>::of(mul);
  if (joined && !is_same<mul_type>(*joined))
    return pow(*joined, n);
  auto const &product = joined ? joined->template get<mul_type>() : mul;
  if (auto r = distribute_pow<Traits>(product, n))
    return std::move(*r);
  return make_expression<typename Traits::pow_type>(std::move(lhs),
                                                    std::move(n));
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_PRODUCT_H
