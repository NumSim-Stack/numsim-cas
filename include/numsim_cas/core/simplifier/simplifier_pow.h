#ifndef SIMPLIFIER_POW_H
#define SIMPLIFIER_POW_H

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/piecewise_kernel.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/rule_facts.h>
#include <numsim_cas/core/simplifier/simplifier_common.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <optional>
#include <ranges>
#include <variant>
#include <vector>

namespace numsim::cas {
namespace detail {

// Exact integer value of a numeric exponent (int64 or whole double).
inline std::optional<std::int64_t>
pow_integer_exponent(scalar_number const &v) {
  if (auto const *i = std::get_if<std::int64_t>(&v.raw()))
    return *i;
  if (auto const *d = std::get_if<double>(&v.raw())) {
    if (*d == std::round(*d) && std::abs(*d) < 9.007199254740992e15)
      return static_cast<std::int64_t>(*d);
  }
  return std::nullopt;
}

// The canonical spelling of x^(1/2) is sqrt(x) (docs/canonical-spellings.md):
// pow(x, 1/2) is built as sqrt(x), and the power rules read sqrt(x) as the
// power (x, 1/2) through this view, without changing the node.
template <typename Traits> struct power_view {
  using holder = typename Traits::expr_holder_t;
  using pow_type = typename Traits::pow_type;

  static bool is_root(holder const &f) {
    if constexpr (requires { typename Traits::sqrt_type; })
      return is_same<typename Traits::sqrt_type>(f);
    else
      return false;
  }

  // pow(b, e) or sqrt(b).
  static bool is_power(holder const &f) {
    return is_same<pow_type>(f) || is_root(f);
  }

  // b of a power.
  static holder const &base(holder const &f) {
    if constexpr (requires { typename Traits::sqrt_type; })
      if (is_root(f))
        return f.template get<typename Traits::sqrt_type>().expr();
    return f.template get<pow_type>().expr_lhs();
  }

  // The exponent of a power if it is a number.
  static std::optional<scalar_number> numeric_exponent(holder const &f) {
    if (is_root(f))
      return scalar_number{1, 2};
    return Traits::try_numeric(f.template get<pow_type>().expr_rhs());
  }

  // The exponent of a power.
  static holder exponent(holder const &f) {
    if (is_root(f))
      return Traits::make_constant(scalar_number{1, 2});
    return f.template get<pow_type>().expr_rhs();
  }

  // The powers among the factors of a product.
  template <typename Product> static std::vector<holder> of(Product const &p) {
    auto out = get_all<pow_type>(p);
    if constexpr (requires { typename Traits::sqrt_type; })
      std::ranges::copy(get_all<typename Traits::sqrt_type>(p),
                        std::back_inserter(out));
    return out;
  }

  // The exponent that is spelled as sqrt: exactly 1/2, not the double 0.5.
  static bool is_half(holder const &e) {
    auto const v = Traits::try_numeric(e);
    return v && is_exact(*v) && *v == scalar_number{1, 2};
  }

  // pow(b, e) as a node in its canonical spelling.
  static holder node(holder b, holder e) {
    if constexpr (requires { typename Traits::sqrt_type; })
      if (is_half(e))
        return make_expression<typename Traits::sqrt_type>(std::move(b));
    return make_expression<pow_type>(std::move(b), std::move(e));
  }
};

// Whether a numeric exponent is an integer: pow_integer_exponent's values
// and exact integers past int64.
inline bool is_integer_exponent_number(scalar_number const &v) {
  return pow_integer_exponent(v).has_value() || is_integer(v);
}

// (x^a)^b = x^(a·b) holds for every real x only when a and b are integers:
// a fractional exponent can change the value ((x²)^(1/2) is |x|) or leave the
// reals ((x^(1/2))² is undefined for x < 0). A nonnegative base makes the fold
// sound for any exponents.
template <typename Traits>
bool numeric_integer_exponent(typename Traits::expr_holder_t const &e) {
  auto v = Traits::try_numeric(e);
  return v.has_value() && is_integer_exponent_number(*v);
}

template <typename Traits>
bool nonnegative_numeric_base(typename Traits::expr_holder_t const &base) {
  auto v = Traits::try_numeric(base);
  return v.has_value() && !numeric_less(*v, scalar_number{0});
}

// With an integer n, (x^a)^n = x^(a·n) wherever the left side is real, unless
// a·n is an integer while a is not: (x^(1/2))^2 is undefined for x < 0, x not.
inline bool integer_power_composes(scalar_number const &a,
                                   scalar_number const &n) {
  if (!is_integer_exponent_number(n))
    return false;
  return is_integer_exponent_number(a) || !is_integer_exponent_number(a * n);
}

// Whether a base is known nonnegative, so all its powers merge into one.
template <typename Traits>
bool nonnegative_power_base(typename Traits::expr_holder_t const &base) {
  if constexpr (requires { Traits::nonnegative(base); })
    return Traits::nonnegative(base);
  else
    return nonnegative_numeric_base<Traits>(base);
}

// An exponent that is a number below zero, or not known to be >= 0.
template <typename Traits>
bool may_be_negative(typename Traits::expr_holder_t const &e) {
  if (auto const v = Traits::try_numeric(e))
    return numeric_less(*v, scalar_number{0});
  return !nonnegative_power_base<Traits>(e);
}

// Whether e is an integer at every point: a number, a fact of the domain, or a
// sum, product or natural power of such. The facts of a sum or product hold no
// integer, so x^n*x^n -> x^(2*n) would else lose it.
template <typename Traits>
bool integer_valued(typename Traits::expr_holder_t const &e) {
  if (auto const v = Traits::try_numeric(e))
    return is_integer_exponent_number(*v);
  auto const all = [](auto const &node) {
    return (!node.coeff().is_valid() || integer_valued<Traits>(node.coeff())) &&
           std::ranges::all_of(
               node.symbol_map() | std::views::values,
               [](auto const &c) { return integer_valued<Traits>(c); });
  };
  if (is_same<typename Traits::negative_type>(e))
    return integer_valued<Traits>(
        e.template get<typename Traits::negative_type>().expr());
  if (is_same<typename Traits::add_type>(e))
    return all(e.template get<typename Traits::add_type>());
  if (is_same<typename Traits::mul_type>(e))
    return all(e.template get<typename Traits::mul_type>());
  if (is_same<typename Traits::pow_type>(e)) {
    auto const &p = e.template get<typename Traits::pow_type>();
    auto const k = Traits::try_numeric(p.expr_rhs());
    if (k && is_integer_exponent_number(*k) &&
        !numeric_less(*k, scalar_number{0}))
      return integer_valued<Traits>(p.expr_lhs());
  }
  return Traits::integer(e);
}

// Whether the power f has a symbolic exponent not known to be an integer over
// a base not known nonnegative. Two such exponents do not add: x^y*x^y is real
// only for an integer y, x^(2*y) also for y = 1/2. One of them and integers do.
template <typename Traits>
bool keeps_power_apart(typename Traits::expr_holder_t const &f) {
  using view = power_view<Traits>;
  if (!view::is_power(f) || view::numeric_exponent(f))
    return false;
  return !nonnegative_power_base<Traits>(view::base(f)) &&
         !integer_valued<Traits>(
             f.template get<typename Traits::pow_type>().expr_rhs());
}

// (x^a)^n -> x^(a*n) with a possibly negative and n not known positive: the
// input is undefined at x = 0 where the result may not be.
template <typename Traits> struct compose_negative_powers {
  using facts = needs<fact_nonzero>;
  using holder = typename Traits::expr_holder_t;

  static std::optional<rule_guard<holder>>
  match(holder const &base, holder const &inner_exp, holder const &outer_exp) {
    if (may_be_negative<Traits>(inner_exp) &&
        !fact_holds<fact_positive, Traits>(outer_exp))
      return rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

// x^a * x^b -> x^(a+b) with an exponent < 0 whose pole at x = 0 the merged
// numbers no longer hold. x/x -> 1 is the case a+b = 0.
template <typename Traits> struct merge_negative_power {
  using facts = needs<fact_nonzero>;
  using holder = typename Traits::expr_holder_t;

  static std::optional<rule_guard<holder>>
  match(holder const &base, bool negative_exponent, bool numbers_hold_pole) {
    if (negative_exponent && !numbers_hold_pole)
      return rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

// x^a * x^b -> x^(a+b) with a symbolic exponent that may be negative: the sum
// may be >= 0 where an exponent is not, so x = 0 would gain a value
// (x^y * x^-y -> 1). A numeric exponent < 0 keeps the pole in the merged form.
template <typename Traits> struct merge_signed_power {
  using facts = needs<fact_nonzero>;
  using holder = typename Traits::expr_holder_t;

  static std::optional<rule_guard<holder>>
  match(holder const &base, bool signed_exponent, bool pole_kept) {
    if (signed_exponent && !pole_kept)
      return rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

// x^a * x^b -> 1 with a+b = 0 and an exponent < 0 drops x, so x must be
// defined: exp(log(x))/exp(log(x)) has no value at x <= 0.
template <typename Traits> struct cancel_negative_power {
  using facts = needs<fact_defined>;
  using holder = typename Traits::expr_holder_t;

  static std::optional<rule_guard<holder>>
  match(holder const &base, bool negative_exponent, bool exponents_cancel) {
    if (negative_exponent && exponents_cancel)
      return rule_guard<holder>{{{base}}};
    return std::nullopt;
  }
};

template <typename Traits>
bool pow_exponents_compose(typename Traits::expr_holder_t const &base,
                           typename Traits::expr_holder_t const &inner_exp,
                           typename Traits::expr_holder_t const &outer_exp) {
  if (!rule_permits<compose_negative_powers<Traits>, Traits>(base, inner_exp,
                                                             outer_exp))
    return false;
  if constexpr (requires {
                  Traits::power_exponents_compose(base, inner_exp, outer_exp);
                })
    return Traits::power_exponents_compose(base, inner_exp, outer_exp);
  if (nonnegative_numeric_base<Traits>(base))
    return true;
  auto const a = Traits::try_numeric(inner_exp);
  auto const n = Traits::try_numeric(outer_exp);
  return a && n && integer_power_composes(*a, *n);
}

// pow(pow(x,a),n) that does not compose because a > 0 is a non-integer and
// a*n an integer: x^(a*n) for x >= 0 and undefined for x < 0, spelled
// pow(sqrt(x), 2*a*n) as the product normal form does (power_group). With
// a < 0 the nesting stays, as in pow(pow(x,a),-n), the reciprocal it prints as.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
root_power_normal_form(typename Traits::expr_holder_t const &base,
                       typename Traits::expr_holder_t const &inner_exp,
                       typename Traits::expr_holder_t const &outer_exp) {
  auto const a = Traits::try_numeric(inner_exp);
  auto const n = Traits::try_numeric(outer_exp);
  if (!a || !n || !is_exact(*a) || !is_exact(*n) ||
      numeric_less(*a, scalar_number{0}) || is_integer_exponent_number(*a) ||
      !is_integer_exponent_number(*n) || !is_integer_exponent_number(*a * *n) ||
      !rule_permits<compose_negative_powers<Traits>, Traits>(base, inner_exp,
                                                             outer_exp))
    return std::nullopt;
  auto const half = Traits::make_constant(scalar_number{1, 2});
  return pow(pow(base, half),
             Traits::make_constant(*a * *n * scalar_number{2}));
}

// An exact, non-integer rational q as floor(q) + r with 0 < r < 1.
class rational_exponent_split {
public:
  // Nothing for an integer, a double or a complex number.
  static std::optional<rational_exponent_split> of(scalar_number const &q) {
    if (!is_exact(q) || is_integer(q))
      return std::nullopt;
    auto const whole = *exact_floor(q);
    return rational_exponent_split{whole, q - whole};
  }

  [[nodiscard]] scalar_number const &whole() const { return m_whole; }
  [[nodiscard]] scalar_number const &remainder() const { return m_remainder; }

private:
  rational_exponent_split(scalar_number const &whole,
                          scalar_number const &remainder)
      : m_whole(whole), m_remainder(remainder) {}

  scalar_number m_whole;
  scalar_number m_remainder;
};

// An exponent as rest + number + symbolic: the whole part of the number of a
// sum and its integer-valued terms next to a term that is none. rest is the
// exponent itself where nothing splits off.
template <typename Traits> struct exponent_parts {
  typename Traits::expr_holder_t rest;
  scalar_number number{0};
  typename Traits::expr_holder_t symbolic{};
};

template <typename Traits>
exponent_parts<Traits> split_exponent(typename Traits::expr_holder_t const &e) {
  using holder = typename Traits::expr_holder_t;
  // a domain that wraps scalars splits the wrapped one
  if constexpr (requires { Traits::split_wrapped_exponent(e); })
    if (is_same<typename Traits::constant_type>(e)) {
      auto [rest, number, symbolic] = Traits::split_wrapped_exponent(e);
      return {std::move(rest), number, std::move(symbolic)};
    }
  if (!is_same<typename Traits::add_type>(e))
    return {e};
  auto const &sum = e.template get<typename Traits::add_type>();
  scalar_number number{0};
  holder rest, symbolic;
  if (sum.coeff().is_valid()) {
    auto const c = Traits::try_numeric(sum.coeff());
    if (!c || !is_finite(*c))
      return {e};
    if (is_integer_exponent_number(*c)) {
      number = *c;
    } else if (auto const split = rational_exponent_split::of(*c)) {
      number = split->whole();
      rest = Traits::make_constant(split->remainder());
    } else if (auto const *d = std::get_if<double>(&c->raw())) {
      number = scalar_number{std::floor(*d)};
      rest = Traits::make_constant(*c - number);
    } else {
      return {e};
    }
  }
  std::vector<holder> others, integers;
  for (auto const &t : sum.symbol_map() | std::views::values)
    (integer_valued<Traits>(t) ? integers : others).push_back(t);
  if (others.empty())
    others.swap(integers);
  if (number == scalar_number{0} && integers.empty())
    return {e};
  // The terms of a settled sum do not combine, so the parts are built node by
  // node: adding them one at a time copies the sum for every term.
  auto const sum_of = [](std::vector<holder> const &terms,
                         holder const &coeff) -> holder {
    if (terms.empty())
      return coeff;
    auto out = make_expression<typename Traits::add_type>();
    auto &node = out.template get<typename Traits::add_type>();
    for (auto const &t : terms)
      node.push_back(t);
    if (coeff.is_valid())
      node.set_coeff(coeff);
    return finalize_add<Traits>(std::move(out));
  };
  return {sum_of(others, rest), number, sum_of(integers, {})};
}

// pow(c, z) of a number c and a zero z is the one of z's kind, also for an
// inf or NaN c (as SymEngine): a number has no domain to keep.
template <typename Traits> struct zero_exponent_fold {
  static std::optional<typename Traits::expr_holder_t>
  apply([[maybe_unused]] scalar_number const &base,
        scalar_number const &exponent) {
    if (exponent != scalar_number{0})
      return std::nullopt;
    return Traits::make_constant(one_of_kind(exponent));
  }
};

// pow(c, k) of a number and an integer exponent, of any number kind, is the
// number the power evaluates to.
template <typename Traits> struct integer_exponent_fold {
  static std::optional<typename Traits::expr_holder_t>
  apply(scalar_number const &base, scalar_number const &exponent) {
    if (auto const value = number_power(base, exponent))
      return Traits::make_constant(*value);
    return std::nullopt;
  }
};

// pow(c, q) of an exact c > 0 and an exact non-integer q is
// c^floor(q) * pow(c, r) with 0 < r < 1, the form a product of powers of c
// merges to. A negative base is not real there and keeps its form.
template <typename Traits> struct rational_power_fold {
  // The fact of the base that makes a fractional power of it real.
  using facts = needs<fact_positive>;

  static std::optional<typename Traits::expr_holder_t>
  apply(scalar_number const &base, scalar_number const &exponent) {
    if (!is_exact(base) || !facts::admit(base) || is_one(base))
      return std::nullopt;
    auto const split = rational_exponent_split::of(exponent);
    if (!split || split->whole() == scalar_number{0})
      return std::nullopt;
    // A whole part too large to hold exactly leaves the power whole.
    auto const factor = pow(base, split->whole());
    if (!factor || !is_exact(*factor))
      return std::nullopt;
    return Traits::make_constant(*factor) *
           power_view<Traits>::node(Traits::make_constant(base),
                                    Traits::make_constant(split->remainder()));
  }
};

// pow(a, b) of two real numbers with a double among them is the value the
// evaluator gives the power without asking its policy: no pole, inside
// values_of_power, NaN for a NaN operand. The table is asked on the exact
// numbers' classes, as a double can lose them: a negative exact base that
// underflows stays negative, an exact non-integer exponent stays one, and the
// sign of a negative base to an exact integer is the integer's parity. A zero
// exponent is left to zero_exponent_fold, and the exact exponent 1/2 to
// the rules of the sqrt node it is spelled as.
template <typename Traits> struct double_power_fold {
  static std::optional<typename Traits::expr_holder_t>
  apply(scalar_number const &base, scalar_number const &exponent) {
    if ((is_exact(base) && is_exact(exponent)) ||
        exponent == scalar_number{0} ||
        (is_exact(exponent) && exponent == scalar_number{1, 2}))
      return std::nullopt;
    auto const a = as_double(base);
    auto const b = as_double(exponent);
    // an exact exponent whose double underflows to 0 is no zero power
    if (!a || !b || *b == 0.0)
      return std::nullopt;
    bool const negative =
        is_exact(base) ? numeric_less(base, scalar_number{0}) : *a < 0.0;
    bool const exact_integer = is_exact(exponent) && is_integer(exponent);
    double const a_class =
        negative && *a == 0.0 ? -std::numeric_limits<double>::denorm_min() : *a;
    double const b_class =
        is_exact(exponent) && !exact_integer ? (*b < 0.0 ? -0.5 : 0.5) : *b;
    using poles = function_properties<fn_pow>::poles;
    piecewise_kernel<double> const kernel;
    if (poles::at(*a, *b) || poles::at(a_class, b_class) ||
        !kernel.apply_inside_domain<fn_pow>(a_class, b_class))
      return std::nullopt;
    auto value = kernel.apply_inside_domain<fn_pow>(*a, *b);
    if (!value)
      return std::nullopt;
    if (negative && exact_integer)
      value = is_integer(exponent / scalar_number{2}) ? std::abs(*value)
                                                      : -std::abs(*value);
    return Traits::make_constant(*value);
  }
};

// How often an exact c > 0, c != 1 divides an exact m > 0: m = c^k * rest
// with an integer k. Exact division of numerators and denominators only.
class base_multiplicity {
public:
  // Nothing unless both numbers are exact and positive and c is not 1.
  static std::optional<base_multiplicity> of(scalar_number const &m,
                                             scalar_number const &c) {
    auto rest = fraction::of(m);
    auto const base = fraction::of(c);
    if (!rest || !base || base->num == base->den)
      return std::nullopt;
    std::int64_t k = 0;
    while (rest->take(*base))
      ++k;
    if (k == 0)
      while (rest->take(fraction{base->den, base->num}))
        --k;
    return base_multiplicity{k, rest->num / rest->den};
  }

  [[nodiscard]] std::int64_t exponent() const { return m_exponent; }
  [[nodiscard]] scalar_number const &rest() const { return m_rest; }

private:
  struct fraction {
    scalar_number num;
    scalar_number den;

    static std::optional<fraction> of(scalar_number const &v) {
      if (!is_exact(v) || !needs<fact_positive>::admit(v))
        return std::nullopt;
      return fraction{*exact_numerator(v), *exact_denominator(v)};
    }

    // Divides by d if numerator and denominator both divide.
    bool take(fraction const &d) {
      auto const n = num / d.num;
      auto const m = den / d.den;
      if (!is_integer(n) || !is_integer(m))
        return false;
      num = n;
      den = m;
      return true;
    }
  };

  base_multiplicity(std::int64_t exponent, scalar_number const &rest)
      : m_exponent(exponent), m_rest(rest) {}

  std::int64_t m_exponent;
  scalar_number m_rest;
};

// A product as rational_power_fold leaves it holds whole powers of c in its
// coefficient next to a factor pow(c, r). Here each such factor is read back
// as the one power pow(c, k+r), so that raising the product composes.
template <typename Traits> struct rejoined_powers {
  using expr_holder_t = typename Traits::expr_holder_t;
  using mul_type = typename Traits::mul_type;
  using pow_type = typename Traits::pow_type;

  // The single power, or the product with the rest of the coefficient;
  // nothing if no factor takes a power out of the coefficient.
  static std::optional<expr_holder_t> of(mul_type const &mul) {
    if (!mul.coeff().is_valid())
      return std::nullopt;
    auto coeff = Traits::try_numeric(mul.coeff());
    if (!coeff)
      return std::nullopt;
    auto factors = mul.symbol_map();
    bool rejoined = false;
    for (auto const &f : mul.symbol_map() | std::views::values) {
      auto whole = joined(f, *coeff);
      if (!whole)
        continue;
      factors.erase(f);
      factors.emplace(*whole, *whole);
      rejoined = true;
    }
    if (!rejoined)
      return std::nullopt;
    if (is_one(*coeff) && factors.size() == 1)
      return factors.begin()->second;
    auto out = make_expression<mul_type>();
    auto &product = out.template get<mul_type>();
    if (!is_one(*coeff))
      product.set_coeff(Traits::make_constant(*coeff));
    product.set_terms(std::move(factors));
    return out;
  }

private:
  // pow(c, k+r) for a factor pow(c, r) with 0 < r < 1 whose base divides the
  // coefficient k != 0 times; the coefficient keeps the rest.
  static std::optional<expr_holder_t> joined(expr_holder_t const &f,
                                             scalar_number &coeff) {
    using view = power_view<Traits>;
    if (!view::is_power(f))
      return std::nullopt;
    auto const &power_base = view::base(f);
    auto const c = Traits::try_numeric(power_base);
    auto const r = view::numeric_exponent(f);
    if (!c || !r)
      return std::nullopt;
    auto const split = rational_exponent_split::of(*r);
    if (!split || split->whole() != scalar_number{0})
      return std::nullopt;
    auto const taken = base_multiplicity::of(coeff, *c);
    if (!taken || taken->exponent() == 0)
      return std::nullopt;
    auto const exponent = scalar_number{taken->exponent()} + *r;
    coeff = taken->rest();
    return make_expression<pow_type>(power_base,
                                     Traits::make_constant(exponent));
  }
};

// The normal form of pow(base, exponent) for two numbers: the result of the
// first fold that applies. Another numeric form is one more fold in the list.
template <typename Traits, template <typename> class... Folds>
struct numeric_power_folds {
  using expr_holder_t = typename Traits::expr_holder_t;

  static std::optional<expr_holder_t> apply(expr_holder_t const &base,
                                            expr_holder_t const &exponent) {
    auto const b = Traits::try_numeric(base);
    auto const e = Traits::try_numeric(exponent);
    std::optional<expr_holder_t> folded;
    if (b && e) {
      [[maybe_unused]] bool const found =
          ((folded = Folds<Traits>::apply(*b, *e)).has_value() || ...);
    }
    return folded;
  }
};

template <typename Traits>
using numeric_power_normal_form =
    numeric_power_folds<Traits, zero_exponent_fold, integer_exponent_fold,
                        rational_power_fold, double_power_fold>;

//==============================================================================
// pow_dispatch<Traits, Derived> — Base algorithm for pow(A, B)
//==============================================================================
template <typename Traits, typename Derived = void>
requires arithmetic_expression_domain<typename Traits::expression_type>
class pow_dispatch {
public:
  using expr_holder_t = typename Traits::expr_holder_t;

  pow_dispatch(expr_holder_t lhs, expr_holder_t rhs)
      : m_lhs(std::move(lhs)), m_rhs(std::move(rhs)) {}

  expr_holder_t get_default() {
    using negative_type = typename Traits::negative_type;
    using pow_type = typename Traits::pow_type;

    // pow(-expr, p): sign pull-out only for provably integer exponents
    // (pow(x, -y) is NOT x/y — the former division-style rules here were
    // unsound, #344)
    if (auto expr_neg{is_same_r<negative_type>(m_lhs)}) {
      if (auto val = Traits::try_numeric(m_rhs)) {
        if (auto n = pow_integer_exponent(*val)) {
          // Recurse through pow() so nested bases keep canonicalizing
          // (pow(-pow(x,2),2) must reach pow(x,4); review on #344).
          // Numeric bases stay structural: pow(2,-1) must keep printing
          // as a division, not fold to the rational 1/2.
          auto inner{expr_neg->get().expr()};
          auto p{Traits::try_numeric(inner)
                     ? make_expression<pow_type>(std::move(inner),
                                                 std::move(m_rhs))
                     : pow(std::move(inner), std::move(m_rhs))};
          return (*n % 2 == 0) ? p : -p;
        }
      }
    }
    return make_expression<pow_type>(std::move(m_lhs), std::move(m_rhs));
  }

  template <typename Expr> expr_holder_t dispatch(Expr const &) {
    return get_default();
  }

protected:
  expr_holder_t m_lhs;
  expr_holder_t m_rhs;
};

//==============================================================================
// pow_pow_dispatch<Traits> — LHS is pow: pow(pow(x,a),b) → pow(x,a*b)
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class pow_pow_dispatch : public pow_dispatch<Traits, pow_pow_dispatch<Traits>> {
  using base = pow_dispatch<Traits, pow_pow_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;
  using base::get_default;

  pow_pow_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::pow_type>()} {}

  /// pow(pow(x,a),b) --> pow(x,a*b)
  template <typename Expr> expr_holder_t dispatch(Expr const &) {
    return compose();
  }

  expr_holder_t dispatch(typename Traits::negative_type const &) {
    return compose();
  }

protected:
  expr_holder_t compose() {
    if (pow_exponents_compose<Traits>(lhs.expr_lhs(), lhs.expr_rhs(),
                                      this->m_rhs))
      return pow(lhs.expr_lhs(), lhs.expr_rhs() * this->m_rhs);
    if (auto root = root_power_normal_form<Traits>(lhs.expr_lhs(),
                                                   lhs.expr_rhs(), this->m_rhs))
      return std::move(*root);
    return this->get_default();
  }

  typename Traits::pow_type const &lhs;
};

} // namespace detail
} // namespace numsim::cas

#endif // SIMPLIFIER_POW_H
