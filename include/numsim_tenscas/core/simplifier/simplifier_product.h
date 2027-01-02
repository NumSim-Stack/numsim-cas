#ifndef NUMSIM_TENSCAS_CORE_SIMPLIFIER_PRODUCT_H
#define NUMSIM_TENSCAS_CORE_SIMPLIFIER_PRODUCT_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/domain_traits.h>
#include <numsim_tenscas/core/holds_nonfinite.h>
#include <numsim_tenscas/core/scalar_number.h>
#include <numsim_tenscas/core/simplifier/function_rules.h>
#include <numsim_tenscas/core/simplifier/simplifier_pow.h>
#include <numsim_tenscas/core/simplifier/sum_form.h>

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

namespace numsim::tenscas::detail {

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
// sum S; a double 1.0 stays the coefficient. A number other than 0 times one
// sum is the flat sum: 2*(x+y) is 2*x+2*y.
template <typename Traits, typename Map>
typename Traits::expr_holder_t signed_product(scalar_number const &c,
                                              Map factors) {
  using mul_type = typename Traits::mul_type;
  using add_type = typename Traits::add_type;
  bool const negative = numeric_less(c, scalar_number{0});
  auto const magnitude = negative ? -c : c;
  if (factors.size() == 1 && !is_one(magnitude) && c != scalar_number{0} &&
      is_same<add_type>(factors.begin()->second))
    return distributed<Traits>(
        c, factors.begin()->second.template get<add_type>());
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
  if (is_same<add_type>(body))
    return negate_terms(body.template get<add_type>());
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
    // The content of the sum factors is a number of the product; next to one
    // sum alone it goes back into it, as signed_product distributes it.
    m_content_settled = true;
    if (auto const content = std::exchange(m_content, scalar_number{1});
        !is_one(content))
      absorb_number(content);
    if (auto whole = join_set_aside())
      return std::move(*whole);
    normalize_signs();
    if (!m_set_aside.empty())
      throw internal_error("product_form: a factor set aside was not joined");
    // The numbers have joined. A NaN takes the factors with it, nan*x is
    // nan, and so does a zero, of its kind: 0*log(x) is 0, 0*(inf*x) is nan.
    if (m_factors.empty() || is_nan(m_number) || m_number == scalar_number{0})
      return Traits::make_constant(m_number);
    return signed_product<Traits>(m_number, std::move(m_factors));
  }

private:
  using group = power_group<Traits>;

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

  // The factors sign(b)^m, |b|^n and the powers of each b in the one form of
  // the product rule. The parts are read again after each rewrite; each base
  // is read once.
  void normalize_signs() {
    if constexpr (rule_applies<sign_abs_product, Traits>) {
      std::vector<expr_holder_t> done;
      while (normalize_one_base(done)) {
      }
    }
  }

  // The sign and abs factors of one base b: the sums m and n of those with an
  // integer exponent >= 1, c of each |b|^c, whether a sign exponent is a
  // double, the keys of the other powers of |b| and of the kept sign(b)^k,
  // and the |b|^r split_magnitude leaves for the form.
  struct sign_abs_parts {
    expr_holder_t base;
    std::int64_t m = 0, n = 0;
    bool overflow = false;
    bool inexact_sign = false;
    std::vector<expr_holder_t> keys{};
    std::vector<expr_holder_t> magnitudes{};
    std::vector<expr_holder_t> kept{};
    std::vector<expr_holder_t> remainders{};
    std::vector<std::pair<expr_holder_t, std::int64_t>> sign_poles{};
  };

  // Whether b is known not to be 0.
  static bool nonzero(expr_holder_t const &b) {
    return rule_permits<merge_signed_power<Traits>, Traits>(b, true, false);
  }

  // |b|^E with a number whole part w >= 1 as |b|^w·|b|^(E-w), where E-w keeps
  // the value at b = 0: |b|^w joins the parts, |b|^(E-w) the form.
  bool split_magnitude(sign_abs_parts &p, expr_holder_t const &key,
                       expr_holder_t const &f) {
    auto const *pw = as<pow_type>(f);
    if (!pw || !is_same<function_node<Traits, fn_abs>>(pw->expr_lhs()))
      return false;
    auto const &e = pw->expr_rhs();
    std::optional<scalar_number> whole;
    if (auto const c = Traits::try_numeric(e)) {
      if (is_integer_exponent_number(*c))
        return false;
      if (is_exact(*c))
        whole = exact_floor(*c);
      else if (auto const *d = std::get_if<double>(&c->raw()))
        whole = scalar_number{std::floor(*d)};
    } else {
      whole = split_exponent<Traits>(e).number;
    }
    if (!whole || numeric_less(*whole, scalar_number{1}))
      return false;
    auto const w = pow_integer_exponent(*whole);
    if (!w)
      return false;
    auto rest = e + Traits::make_constant(-*whole);
    if (!nonzero(p.base) && may_be_negative<Traits>(rest))
      return false;
    p.overflow = p.overflow || !add_checked(p.n, *w);
    p.keys.push_back(key);
    p.magnitudes.push_back(Traits::make_constant(*whole));
    p.remainders.push_back(pow(pw->expr_lhs(), std::move(rest)));
    return true;
  }

  bool normalize_one_base(std::vector<expr_holder_t> &done) {
    using rule = rule_of<sign_abs_product, Traits>;
    using abs_node = function_node<Traits, fn_abs>;
    std::vector<sign_abs_parts> found;
    auto entry = [&found](expr_holder_t const &b) -> sign_abs_parts & {
      auto it = std::ranges::find(found, b, &sign_abs_parts::base);
      return it == found.end() ? found.emplace_back(sign_abs_parts{b}) : *it;
    };
    auto const is_done = [&done](expr_holder_t const &b) {
      return std::ranges::find(done, b) != done.end();
    };
    for (auto const &[key, f] : m_factors) {
      auto const part = rule::classify(f);
      if (!part) {
        // Only a power of |b| is read; the peel spares others base_of.
        auto const *inner = &f;
        while (group::view::is_power(*inner))
          inner = &group::view::base(*inner);
        if (!is_same<abs_node>(*inner))
          continue;
      }
      auto const *power = as<pow_type>(f);
      auto const c =
          power ? Traits::try_numeric(power->expr_rhs()) : std::nullopt;
      bool const dbl = c && !is_exact(*c);
      // An exponent below 1 keeps its pole at b = 0. A power of |b| to a
      // double stays apart too: it merges with the other powers of |b| into
      // a double the rule would read in another order as an exact part.
      bool const pole = part && part->exponent < 1;
      if (!part || pole || (dbl && !part->is_sign)) {
        if (pole && part->is_sign) {
          // A sign(b)^k kept for its pole takes an exact k where the rule
          // rewrites b, as sign(b)^2.0 may leave it merged or not.
          if (dbl && !is_done(part->base))
            entry(part->base).sign_poles.emplace_back(key, part->exponent);
        } else if (auto const *a = as<abs_node>(group::base_of(f));
                   a && !is_done(a->expr())) {
          auto &p = entry(a->expr());
          if (!split_magnitude(p, key, f))
            p.kept.push_back(key);
        }
        continue;
      }
      if (is_done(part->base))
        continue;
      auto &p = entry(part->base);
      auto &sum = part->is_sign ? p.m : p.n;
      p.overflow = p.overflow || !add_checked(sum, part->exponent);
      p.keys.push_back(key);
      p.inexact_sign = p.inexact_sign || dbl;
      if (!part->is_sign)
        p.magnitudes.push_back(power ? power->expr_rhs() : expr_holder_t{});
    }
    // A base is read once: a rewrite of one base changes no other.
    for (auto &p : found) {
      done.push_back(p.base);
      if (p.overflow ||
          (p.m == 0 && p.n == 0 && p.kept.empty() && p.remainders.empty()) ||
          !kept_whole(p.base))
        continue;
      auto powers = powers_of(p);
      if (!powers)
        continue;
      auto r = apply_rule<rule, Traits>(p.base, p.m, p.n, std::move(*powers));
      if (!r)
        continue;
      r->insert(r->end(), p.remainders.begin(), p.remainders.end());
      if (holds_exactly(*r, p.keys))
        continue;
      for (auto const &[key, k] : p.sign_poles) {
        m_factors.erase(key);
        r->push_back(pow(fn_sign::call(p.base),
                         Traits::make_constant(scalar_number{k})));
      }
      for (auto const &key : p.keys)
        m_factors.erase(key);
      for (auto const &f : *r)
        absorb(f);
      return true;
    }
    return false;
  }

  // Whether the factors at keys are factors, in some order.
  bool holds_exactly(std::vector<expr_holder_t> const &factors,
                     std::vector<expr_holder_t> const &keys) const {
    if (factors.size() != keys.size())
      return false;
    std::vector<bool> used(keys.size(), false);
    return std::ranges::all_of(factors, [&](expr_holder_t const &f) {
      for (std::size_t i = 0; i < keys.size(); ++i)
        if (!used[i] && m_factors.find(keys[i])->second == f) {
          used[i] = true;
          return true;
        }
      return false;
    });
  }

  // The powers of b (their keys added to the keys of p) merged with b^c of
  // each |b|^c, and what the rule reads of them; nothing where the rule has
  // nothing to change. Where the powers are real only for b >= 0, every
  // other power |b|^r is b^r too and joins them. A number exponent below
  // zero keeps the value at b = 0 undefined, so next to one any b may be
  // taken out.
  std::optional<sign_abs_powers<expr_holder_t>> powers_of(sign_abs_parts &p) {
    auto const &b = p.base;
    auto const parts = p.keys.size();
    bool restricted = false;
    std::vector<expr_holder_t> powers;
    for (auto const &[key, f] : m_factors)
      if (same_term(group::base_of(f), b)) {
        powers.push_back(f);
        restricted = restricted || group::restricted(f);
        p.keys.push_back(key);
      }
    if (stays(p, parts, powers, restricted))
      return std::nullopt;
    group g;
    std::size_t count = 0;
    expr_holder_t lone;
    auto add = [&](expr_holder_t const &f) {
      g.add(f);
      lone = f;
      ++count;
    };
    for (auto const &f : powers)
      add(f);
    for (auto const &e : p.magnitudes)
      add(e.is_valid() ? pow(b, e) : b);
    // A factor alone is kept as it is, as merge_same_base keeps it.
    auto merged = [&] {
      return count == 1 ? std::vector<expr_holder_t>{lone} : g.factors(b);
    };
    sign_abs_powers<expr_holder_t> out{merged()};
    out.inexact_sign = p.inexact_sign;
    out.nonnegative = std::ranges::any_of(out.merged, &group::restricted);
    if (out.nonnegative && (!p.kept.empty() || !p.remainders.empty())) {
      std::vector<expr_holder_t> symbolic;
      auto read = [&](expr_holder_t const &f) {
        auto [number, rest] = number_of_magnitude(b, f);
        if (number.is_valid())
          add(std::move(number));
        if (rest.is_valid())
          symbolic.push_back(std::move(rest));
      };
      for (auto const &key : p.kept) {
        auto const &f = m_factors.find(key)->second;
        if (!number_of_magnitude(b, f).first.is_valid())
          continue;
        read(f);
        p.keys.push_back(key);
      }
      for (auto const &f : std::exchange(p.remainders, {}))
        read(f);
      p.remainders = std::move(symbolic);
      out.merged = merged();
    }
    if (out.nonnegative || (p.m == 0 && p.n == 0))
      return out;
    // A nonzero base has no pole at b = 0 to hold the value undefined.
    bool const may_be_zero = !nonzero(b);
    bool pole = false;
    for (auto const &f : out.merged) {
      auto const *pw = as<pow_type>(f);
      auto const c = pw ? Traits::try_numeric(pw->expr_rhs()) : std::nullopt;
      pole = pole || (may_be_zero && c && numeric_less(*c, scalar_number{0}));
    }
    // An even m+n reads only whether merged vanishes, an odd one only the
    // trade. sign(b)^2 is 1 for a nonzero b, so it drops next to any power.
    if ((p.m % 2 + p.n % 2) % 2 == 0) {
      out.vanishes = pole || (!may_be_zero && !out.merged.empty()) ||
                     std::ranges::any_of(out.merged, [&b](auto const &f) {
                       return zero_at_zero(b, f);
                     });
      return out;
    }
    for (std::size_t i = 0; i < out.merged.size() && !out.traded; ++i) {
      auto less = one_b_less(b, out.merged[i], pole);
      if (!less)
        continue;
      group h;
      for (std::size_t j = 0; j < out.merged.size(); ++j)
        if (j != i)
          h.add(out.merged[j]);
      if (!Traits::try_numeric(*less))
        h.add(*less);
      out.traded = h.factors(b);
    }
    return out;
  }

  // Whether the rule gives back the factors of b as they are, read without
  // merging them: no power of b next to |b|^n, a lone sign(b) or sign(b)^m;
  // sign(b)^2 next to one power of b that has a value at b = 0 other than 0;
  // kept powers of |b| next to no root of b; sign(b) next to one power of b
  // with no b to give up; |b| next to one power of b that takes a b and
  // gives it back.
  bool stays(sign_abs_parts const &p, std::size_t parts,
             std::vector<expr_holder_t> const &powers, bool restricted) const {
    if (p.m == 0 && p.n == 0)
      return !restricted;
    bool const plain =
        parts == 1 &&
        !group::view::is_power(m_factors.find(p.keys.front())->second);
    if (powers.empty())
      return p.m == 0 || plain ||
             (parts == 1 && p.n == 0 && p.sign_poles.empty());
    if (parts != 1 || powers.size() != 1 || restricted || !p.kept.empty() ||
        !p.remainders.empty() || !p.sign_poles.empty())
      return false;
    auto const &f = powers.front();
    if (!plain) {
      // sign(b)^2·f stays where f is neither 0 nor undefined at b = 0.
      if (p.m != 2 || p.n != 0 || nonzero(p.base))
        return false;
      auto const *pw = as<pow_type>(f);
      auto const c = pw ? Traits::try_numeric(pw->expr_rhs()) : std::nullopt;
      return !(c && numeric_less(*c, scalar_number{0})) &&
             !zero_at_zero(p.base, f);
    }
    if (p.m == 1)
      return !one_b_less(p.base, f, false);
    // |b|·f is sign(b)·b·f: it stays where b·f gives its b back as f. For
    // a nonzero b, b·b^S merges into b^(S+1).
    auto const *pw = as<pow_type>(f);
    auto const c = pw ? Traits::try_numeric(pw->expr_rhs()) : std::nullopt;
    if (!c)
      return !nonzero(p.base);
    if (!is_exact(*c) || !is_integer_exponent_number(*c))
      return false;
    // |b|/b stays for a b that may be 0 and is sign(b) for a nonzero one.
    return !numeric_less(*c, scalar_number{1}) ||
           (is_one(-*c) != nonzero(p.base));
  }

  // A power f of |b| with a number exponent c as b^c, and of |b|^(c+S) for
  // a symbolic S that keeps the value at b = 0 as b^c and |b|^S: powers of
  // |b| merge by their exponents, and b^c does so too, but b^S need not.
  static std::pair<expr_holder_t, expr_holder_t>
  number_of_magnitude(expr_holder_t const &b, expr_holder_t const &f) {
    auto const *pw = as<pow_type>(f);
    if (!pw || (Traits::try_numeric(pw->expr_rhs()) &&
                (!group::view::is_power(pw->expr_lhs()) ||
                 group::view::numeric_exponent(pw->expr_lhs()))))
      return {over_base(f, b), {}};
    if (group::view::is_power(pw->expr_lhs()))
      return {{}, f};
    auto const *sum = as<typename Traits::add_type>(pw->expr_rhs());
    auto const c = sum && sum->coeff().is_valid()
                       ? Traits::try_numeric(sum->coeff())
                       : std::nullopt;
    if (!c)
      return {{}, f};
    auto rest = pw->expr_rhs() + Traits::make_constant(-*c);
    if (!nonzero(b) &&
        (numeric_less(*c, scalar_number{0}) || may_be_negative<Traits>(rest)))
      return {{}, f};
    return {pow(b, Traits::make_constant(*c)),
            pow(pw->expr_lhs(), std::move(rest))};
  }

  // A power f of |b| as the same power of b.
  static expr_holder_t over_base(expr_holder_t const &f,
                                 expr_holder_t const &b) {
    if (!group::view::is_power(f))
      return b;
    auto inner = over_base(group::view::base(f), b);
    if (group::view::is_root(f))
      return pow(std::move(inner), Traits::make_constant(scalar_number{1, 2}));
    return pow(std::move(inner), f.template get<pow_type>().expr_rhs());
  }

  // Whether a power f of b is 0 at b = 0: one with a b to give up, or a
  // power of one to an integer k >= 1, such as pow(pow(b,1+q),2) for q >= 0.
  static bool zero_at_zero(expr_holder_t const &b, expr_holder_t const &f) {
    if (one_b_less(b, f, false))
      return true;
    auto const *p = as<pow_type>(f);
    auto const k = p ? integer_exponent<Traits>(p->expr_rhs()) : std::nullopt;
    return k && *k >= 1 && p->expr_lhs() != b && zero_at_zero(b, p->expr_lhs());
  }

  // f/b for a power f of b with a b to give up: b itself, b^k for an integer
  // k >= 2 (any k for a nonzero b), or b^E with a whole part >= 1 where
  // b^(E-1) has a value at b = 0 exactly where b^E has (E-1 >= 0, b nonzero,
  // or a pole next to it).
  static std::optional<expr_holder_t>
  one_b_less(expr_holder_t const &b, expr_holder_t const &f, bool pole) {
    if (f == b)
      return Traits::one();
    auto const *p = as<pow_type>(f);
    if (!p || p->expr_lhs() != b)
      return std::nullopt;
    bool const known_nonzero = nonzero(b);
    auto const &e = p->expr_rhs();
    // The number as written less one, of its kind and without a bound; b^1.0
    // gives up its b as b does.
    if (auto const c = Traits::try_numeric(e)) {
      if (!is_integer_exponent_number(*c))
        return std::nullopt;
      if (*c == one_of_kind(*c))
        return Traits::make_constant(*c - one_of_kind(*c));
      if (!known_nonzero && numeric_less(*c, scalar_number{2}))
        return std::nullopt;
      return pow(b, Traits::make_constant(*c - one_of_kind(*c)));
    }
    if (numeric_less(split_exponent<Traits>(e).number, scalar_number{1}))
      return std::nullopt;
    auto less = e + Traits::make_constant(scalar_number{-1});
    if (!pole && !known_nonzero && may_be_negative<Traits>(less))
      return std::nullopt;
    return pow(b, std::move(less));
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
  // so its powers are found again.
  static bool kept_whole(expr_holder_t const &b) {
    return !Traits::try_numeric(b) && !is_same<mul_type>(b) &&
           !is_same<negative_type>(b) && group::base_of(b) == b;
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
// coefficient power folds as C computes it. Nothing for a non-finite n.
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
    if (!c)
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

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_SIMPLIFIER_PRODUCT_H
