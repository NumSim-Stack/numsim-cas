#ifndef SIMPLIFIER_POW_H
#define SIMPLIFIER_POW_H

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/rule_facts.h>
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

// Extracting pow(z,c) out of pow(x*pow(z,c), n) composes c with n, so each
// nested factor needs the same real-domain check.
template <typename Traits, typename PowList>
bool pow_factors_compose(PowList const &pows,
                         typename Traits::expr_holder_t const &outer_exp) {
  using view = power_view<Traits>;
  for (auto const &entry : pows)
    if (!pow_exponents_compose<Traits>(view::base(entry), view::exponent(entry),
                                       outer_exp))
      return false;
  return true;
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

// pow(c, k) of a number and an integer exponent, of any number kind, is the
// number the power evaluates to.
template <typename Traits> struct integer_exponent_fold {
  static std::optional<typename Traits::expr_holder_t>
  apply(scalar_number const &base, scalar_number const &exponent) {
    if (auto const value = pow(base, exponent))
      if (auto const v = folded(*value, base, exponent))
        return Traits::make_constant(*v);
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
    if (!is_exact(base) || !facts::admit(base) || base == scalar_number{1})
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
    if (*coeff == scalar_number{1} && factors.size() == 1)
      return factors.begin()->second;
    auto out = make_expression<mul_type>();
    auto &product = out.template get<mul_type>();
    if (*coeff != scalar_number{1})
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
    numeric_power_folds<Traits, integer_exponent_fold, rational_power_fold>;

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

//==============================================================================
// mul_pow_dispatch<Traits> — LHS is mul
//==============================================================================
template <typename Traits>
requires arithmetic_expression_domain<typename Traits::expression_type>
class mul_pow_dispatch : public pow_dispatch<Traits, mul_pow_dispatch<Traits>> {
  using base = pow_dispatch<Traits, mul_pow_dispatch<Traits>>;

public:
  using expr_holder_t = typename Traits::expr_holder_t;
  using base::dispatch;
  using base::get_default;

  mul_pow_dispatch(expr_holder_t lhs_in, expr_holder_t rhs)
      : base(std::move(lhs_in), std::move(rhs)),
        lhs{base::m_lhs.template get<typename Traits::mul_type>()} {}

  // (a*b)^n = a^n * b^n only holds for all reals when n is an integer (#345)
  [[nodiscard]] bool integer_outer_exponent() const {
    auto val = Traits::try_numeric(this->m_rhs);
    return val && is_integer_exponent_number(*val);
  }

  // pow(mul, -rhs)
  expr_holder_t dispatch(typename Traits::negative_type const &rhs) {
    auto inner_val = Traits::try_numeric(rhs.expr());
    const bool int_exp{integer_outer_exponent() ||
                       (inner_val && is_integer_exponent_number(*inner_val))};
    auto mul_expr{make_expression<typename Traits::mul_type>(lhs)};
    auto &mul{mul_expr.template get<typename Traits::mul_type>()};
    // pow(x*y*pow(z,base), rhs) --> pow(x*y, rhs) * pow(z,base*rhs)
    const auto pows{power_view<Traits>::of(lhs)};
    if (!pows.empty() && int_exp &&
        pow_factors_compose<Traits>(pows, this->m_rhs)) {
      expr_holder_t result;
      for (const auto &expr : pows) {
        mul.erase_term(expr);
        mul.invalidate_hash();
        auto pow_n{pow(power_view<Traits>::base(expr),
                       power_view<Traits>::exponent(expr) * this->m_rhs)};
        if (!result.is_valid()) {
          result = std::move(pow_n);
        } else {
          result = result * std::move(pow_n);
        }
      }
      // If mul has only coeff left (no children), collapse to coeff
      if (mul.symbol_map().empty()) {
        if (mul.coeff().is_valid())
          return pow(mul.coeff(), this->m_rhs) * result;
        return result;
      }
      // single remaining child: pow(mul{y}, n) is non-canonical and never
      // cancels against pow(y, n) (round-2 review on #345)
      if (mul.symbol_map().size() == 1 && !mul.coeff().is_valid()) {
        return pow(mul.symbol_map().begin()->second, this->m_rhs) * result;
      }
      return pow(mul_expr, this->m_rhs) * result;
    }

    return this->get_default();
  }

  template <typename Expr>
  expr_holder_t dispatch([[maybe_unused]] Expr const &rhs) {
    auto mul_expr{make_expression<typename Traits::mul_type>(lhs)};
    auto &mul{mul_expr.template get<typename Traits::mul_type>()};

    // pow(x*y*pow(z,base), rhs) --> pow(x*y, rhs) * pow(z,base*rhs)
    const auto pows{power_view<Traits>::of(lhs)};
    if (!pows.empty() && integer_outer_exponent() &&
        pow_factors_compose<Traits>(pows, this->m_rhs)) {
      expr_holder_t result;
      for (const auto &expr : pows) {
        mul.erase_term(expr);
        mul.invalidate_hash();
        auto pow_n{pow(power_view<Traits>::base(expr),
                       power_view<Traits>::exponent(expr) * this->m_rhs)};
        if (!result.is_valid()) {
          result = std::move(pow_n);
        } else {
          result = result * std::move(pow_n);
        }
      }
      // If mul has only coeff left (no children), collapse to coeff
      if (mul.symbol_map().empty()) {
        if (mul.coeff().is_valid())
          return pow(mul.coeff(), this->m_rhs) * result;
        return result;
      }
      // single remaining child: pow(mul{y}, n) is non-canonical and never
      // cancels against pow(y, n) (round-2 review on #345)
      if (mul.symbol_map().size() == 1 && !mul.coeff().is_valid()) {
        return pow(mul.symbol_map().begin()->second, this->m_rhs) * result;
      }
      return pow(mul_expr, this->m_rhs) * result;
    }

    return this->get_default();
  }

protected:
  typename Traits::mul_type const &lhs;
};

} // namespace detail
} // namespace numsim::cas

#endif // SIMPLIFIER_POW_H
