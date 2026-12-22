#include <numsim_cas/scalar/simplifier/scalar_function_rules.h>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/simplifier/rule_facts.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/core/simplifier/simplifier_pow.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>

namespace numsim::cas::scalar_rules {

namespace {
using traits = domain_traits<scalar_expression>;

template <typename Rule> std::optional<holder> apply(holder const &e) {
  return detail::apply_rule<Rule, traits>(e);
}

// sign(e) → Value for an e of that sign; e is dropped, so it must be defined.
template <typename Sign, int Value> struct sign_of_signed {
  using facts = detail::needs<Sign, detail::fact_defined>;
  static std::optional<detail::rule_match<traits>> match(holder const &e) {
    return detail::rule_match<traits>{e, Value > 0 ? get_scalar_one()
                                                   : -get_scalar_one()};
  }
};

struct fact_negative {
  static bool admits(scalar_number const &v) {
    return numeric_less(v, scalar_number{0});
  }
  template <typename Traits> static bool known(holder const &e) {
    return is_negative(e);
  }
};

// The operand of a node of one of the types Nodes, if e is one.
template <typename... Nodes> holder const *unary_operand(holder const &e) {
  holder const *out = nullptr;
  ((is_same<Nodes>(e) ? void(out = &e.template get<Nodes>().expr()) : void()),
   ...);
  return out;
}

template <typename... Nodes> bool binary_operands_defined(holder const &e) {
  return ((is_same<Nodes>(e) &&
           defined_everywhere(e.template get<Nodes>().expr_lhs()) &&
           defined_everywhere(e.template get<Nodes>().expr_rhs())) ||
          ...);
}

template <typename Nary> bool terms_defined(Nary const &n) {
  for (auto const &kv : n.symbol_map())
    if (!defined_everywhere(kv.second))
      return false;
  return true;
}

// x^a as evaluated: x > 0; x >= 0 with a >= 0; any x with an integer a >= 0;
// x != 0 with an integer a.
bool power_defined(scalar_pow const &p) {
  auto const &b = p.expr_lhs();
  if (is_positive(b))
    return true;
  auto const a = traits::try_numeric(p.expr_rhs());
  if (!a)
    return false;
  bool const nonneg = !numeric_less(*a, scalar_number{0});
  if (detail::pow_integer_exponent(*a))
    return nonneg || traits::nonzero(b);
  return nonneg && traits::nonnegative(b);
}
} // namespace

bool defined_everywhere(holder const &e) {
  if (traits::try_numeric(e) || is_same<scalar>(e))
    return true;
  if (is_same<scalar_add>(e))
    return terms_defined(e.get<scalar_add>());
  if (is_same<scalar_mul>(e))
    return terms_defined(e.get<scalar_mul>());
  if (auto const *x =
          unary_operand<scalar_negative, scalar_exp, scalar_sin, scalar_cos,
                        scalar_tan, scalar_atan, scalar_abs, scalar_sign,
                        scalar_sinh, scalar_cosh, scalar_tanh>(e))
    return defined_everywhere(*x);
  if (auto const *x = unary_operand<scalar_log>(e))
    return is_positive(*x) && defined_everywhere(*x);
  if (auto const *x = unary_operand<scalar_sqrt>(e))
    return traits::nonnegative(*x) && defined_everywhere(*x);
  if (auto const *x = unary_operand<scalar_asin, scalar_acos>(e))
    return detail::fact_holds<detail::fact_unit_interval, traits>(*x);
  if (is_same<scalar_pow>(e)) {
    auto const &p = e.get<scalar_pow>();
    return power_defined(p) && defined_everywhere(p.expr_lhs()) &&
           defined_everywhere(p.expr_rhs());
  }
  // Piecewise nodes and named expressions are not followed.
  return binary_operands_defined<scalar_lt, scalar_gt, scalar_le, scalar_ge,
                                 scalar_eq, scalar_ne, scalar_max, scalar_min>(
      e);
}

std::optional<holder> try_value_at_zero(holder const &e, int value) {
  return detail::fold_function_at_zero<domain_traits<scalar_expression>>(e,
                                                                         value);
}

// ── sin ──────────────────────────────────────────────────────────────
std::optional<holder> try_sin_zero(holder const &e) {
  return try_value_at_zero(e, 0);
}
std::optional<holder> try_sin_inverse(holder const &e) {
  return apply<sin_of_asin>(e);
}
std::optional<holder> try_sin_odd(holder const &e) {
  if (is_same<scalar_negative>(e))
    return -sin(e.get<scalar_negative>().expr());
  return {};
}
std::optional<holder> try_sin_of_acos(holder const &e) {
  // sin(acos x) = √(1-x²); acos maps into [0,π] where sin ≥ 0.
  if (is_same<scalar_acos>(e)) {
    auto const &x = e.get<scalar_acos>().expr();
    return sqrt(get_scalar_one() - pow(x, 2));
  }
  return {};
}
std::optional<holder> try_sin_of_atan(holder const &e) {
  if (is_same<scalar_atan>(e)) {
    auto const &x = e.get<scalar_atan>().expr();
    auto den = sqrt(get_scalar_one() + pow(x, 2));
    return x / std::move(den);
  }
  return {};
}

// ── cos ──────────────────────────────────────────────────────────────
std::optional<holder> try_cos_zero(holder const &e) {
  return try_value_at_zero(e, 1);
}
std::optional<holder> try_cos_inverse(holder const &e) {
  return apply<cos_of_acos>(e);
}
std::optional<holder> try_cos_even(holder const &e) {
  if (is_same<scalar_negative>(e))
    return cos(e.get<scalar_negative>().expr());
  return {};
}
std::optional<holder> try_cos_of_asin(holder const &e) {
  // cos(asin x) = √(1-x²); asin maps into [-π/2,π/2] where cos ≥ 0.
  if (is_same<scalar_asin>(e)) {
    auto const &x = e.get<scalar_asin>().expr();
    return sqrt(get_scalar_one() - pow(x, 2));
  }
  return {};
}
std::optional<holder> try_cos_of_atan(holder const &e) {
  if (is_same<scalar_atan>(e)) {
    auto const &x = e.get<scalar_atan>().expr();
    auto den = sqrt(get_scalar_one() + pow(x, 2));
    return get_scalar_one() / std::move(den);
  }
  return {};
}

// ── tan ──────────────────────────────────────────────────────────────
std::optional<holder> try_tan_zero(holder const &e) {
  return try_value_at_zero(e, 0);
}
std::optional<holder> try_tan_inverse(holder const &e) {
  return apply<tan_of_atan>(e);
}
std::optional<holder> try_tan_odd(holder const &e) {
  if (is_same<scalar_negative>(e))
    return -tan(e.get<scalar_negative>().expr());
  return {};
}
std::optional<holder> try_tan_of_asin(holder const &e) {
  if (is_same<scalar_asin>(e)) {
    auto const &x = e.get<scalar_asin>().expr();
    auto den = sqrt(get_scalar_one() - pow(x, 2));
    return x / std::move(den);
  }
  return {};
}

// ── asin/acos/atan ───────────────────────────────────────────────────
std::optional<holder> try_asin_zero(holder const &e) {
  return try_value_at_zero(e, 0);
}
std::optional<holder> try_asin_odd(holder const &e) {
  if (is_same<scalar_negative>(e))
    return -asin(e.get<scalar_negative>().expr());
  return {};
}
std::optional<holder> try_acos_one(holder const &e) {
  if (is_constant_one(e))
    return get_scalar_zero();
  return {};
}
std::optional<holder> try_atan_zero(holder const &e) {
  return try_value_at_zero(e, 0);
}
std::optional<holder> try_atan_odd(holder const &e) {
  if (is_same<scalar_negative>(e))
    return -atan(e.get<scalar_negative>().expr());
  return {};
}

// ── exp/log ──────────────────────────────────────────────────────────
std::optional<holder> try_exp_zero(holder const &e) {
  return try_value_at_zero(e, 1);
}
std::optional<holder> try_exp_of_log(holder const &e) {
  return apply<exp_of_log>(e);
}
std::optional<holder> try_log_one(holder const &e) {
  if (is_constant_one(e))
    return get_scalar_zero();
  return {};
}
std::optional<holder> try_log_of_exp(holder const &e) {
  return apply<log_of_exp>(e);
}
std::optional<holder> try_log_of_sqrt(holder const &e) {
  if (is_same<scalar_sqrt>(e)) {
    auto half = make_expression<scalar_constant>(scalar_number{1, 2});
    return log(e.get<scalar_sqrt>().expr()) * half;
  }
  return {};
}
std::optional<holder> try_log_of_pow(holder const &e) {
  if (is_same<scalar_pow>(e)) {
    auto const &p = e.get<scalar_pow>();
    if (is_positive(p.expr_lhs()))
      return p.expr_rhs() * log(p.expr_lhs());
  }
  return {};
}

// ── sqrt ─────────────────────────────────────────────────────────────
std::optional<holder> try_sqrt_zero(holder const &e) {
  return try_value_at_zero(e, 0);
}
std::optional<holder> try_sqrt_one(holder const &e) {
  if (is_constant_one(e))
    return get_scalar_one();
  return {};
}
std::optional<holder> try_sqrt_of_square(holder const &e) {
  if (is_same<scalar_pow>(e)) {
    auto const &p = e.get<scalar_pow>();
    if (is_same<scalar_constant>(p.expr_rhs()) &&
        p.expr_rhs().get<scalar_constant>().value() == scalar_number{2}) {
      if (is_nonnegative(p.expr_lhs()) || is_positive(p.expr_lhs()))
        return p.expr_lhs();
    }
  }
  return {};
}
std::optional<holder> try_sqrt_of_exp(holder const &e) {
  // pow(exp x, 1/2): pow_base rewrites it to exp(x/2)
  if (is_same<scalar_exp>(e)) {
    auto half = make_expression<scalar_constant>(scalar_number{1, 2});
    return binary_scalar_pow_simplify(e, std::move(half));
  }
  return {};
}

// ── abs/sign ─────────────────────────────────────────────────────────
std::optional<holder> try_abs_nonneg(holder const &e) {
  if (is_positive(e) || is_nonnegative(e))
    return e;
  return {};
}
std::optional<holder> try_abs_nonpos(holder const &e) {
  if (is_negative(e) || is_nonpositive(e))
    return -e;
  return {};
}
std::optional<holder> try_sign_zero(holder const &e) {
  return try_value_at_zero(e, 0);
}
std::optional<holder> try_sign_positive(holder const &e) {
  return apply<sign_of_signed<detail::fact_positive, 1>>(e);
}
std::optional<holder> try_sign_negative(holder const &e) {
  return apply<sign_of_signed<fact_negative, -1>>(e);
}

} // namespace numsim::cas::scalar_rules
