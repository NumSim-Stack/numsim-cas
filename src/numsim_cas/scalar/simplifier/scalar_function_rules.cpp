#include <numsim_cas/scalar/simplifier/scalar_function_rules.h>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>

namespace numsim::cas::scalar_rules {

template <typename Fn> std::optional<holder> fold(holder const &e) {
  return detail::apply_function_rules<traits, Fn>(e);
}

template std::optional<holder> fold<detail::fn_exp>(holder const &);
template std::optional<holder> fold<detail::fn_log>(holder const &);
template std::optional<holder> fold<detail::fn_sqrt>(holder const &);
template std::optional<holder> fold<detail::fn_sin>(holder const &);
template std::optional<holder> fold<detail::fn_cos>(holder const &);
template std::optional<holder> fold<detail::fn_tan>(holder const &);
template std::optional<holder> fold<detail::fn_asin>(holder const &);
template std::optional<holder> fold<detail::fn_acos>(holder const &);
template std::optional<holder> fold<detail::fn_atan>(holder const &);
template std::optional<holder> fold<detail::fn_asinh>(holder const &);
template std::optional<holder> fold<detail::fn_acosh>(holder const &);
template std::optional<holder> fold<detail::fn_atanh>(holder const &);
template std::optional<holder> fold<detail::fn_hypot1>(holder const &);
template std::optional<holder> fold<detail::fn_abs>(holder const &);
template std::optional<holder> fold<detail::fn_sign>(holder const &);

std::optional<holder> fold_power(holder const &b, holder const &n) {
  return detail::apply_function_rules<traits, detail::fn_pow>(b, n);
}

std::optional<holder> try_value_at_zero(holder const &e, int value) {
  return detail::fold_function_at_zero<traits>(e, value);
}

namespace {
template <typename Entry> std::optional<holder> apply(holder const &e) {
  return detail::apply_rule<detail::rule_of<Entry, traits>, traits>(e);
}
} // namespace

template <typename Fn> std::optional<holder> try_parity(holder const &e) {
  return apply<detail::parity<Fn>>(e);
}

template std::optional<holder> try_parity<detail::fn_sinh>(holder const &);
template std::optional<holder> try_parity<detail::fn_cosh>(holder const &);
template std::optional<holder> try_parity<detail::fn_tanh>(holder const &);

// ── sin ──────────────────────────────────────────────────────────────
std::optional<holder> try_sin_zero(holder const &e) {
  return apply<detail::value_at_zero<0>>(e);
}
std::optional<holder> try_sin_inverse(holder const &e) {
  return apply<detail::inverse_of<detail::fn_asin>>(e);
}
std::optional<holder> try_sin_odd(holder const &e) {
  return apply<detail::parity<detail::fn_sin>>(e);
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
  return apply<detail::value_at_zero<1>>(e);
}
std::optional<holder> try_cos_inverse(holder const &e) {
  return apply<detail::inverse_of<detail::fn_acos>>(e);
}
std::optional<holder> try_cos_even(holder const &e) {
  return apply<detail::parity<detail::fn_cos>>(e);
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
  return apply<detail::value_at_zero<0>>(e);
}
std::optional<holder> try_tan_inverse(holder const &e) {
  return apply<detail::inverse_of<detail::fn_atan>>(e);
}
std::optional<holder> try_tan_odd(holder const &e) {
  return apply<detail::parity<detail::fn_tan>>(e);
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
  return apply<detail::value_at_zero<0>>(e);
}
std::optional<holder> try_asin_odd(holder const &e) {
  return apply<detail::parity<detail::fn_asin>>(e);
}
std::optional<holder> try_acos_one(holder const &e) {
  return apply<detail::value_at_one<0>>(e);
}
std::optional<holder> try_atan_zero(holder const &e) {
  return apply<detail::value_at_zero<0>>(e);
}
std::optional<holder> try_atan_odd(holder const &e) {
  return apply<detail::parity<detail::fn_atan>>(e);
}

// ── exp/log ──────────────────────────────────────────────────────────
std::optional<holder> try_exp_zero(holder const &e) {
  return apply<detail::value_at_zero<1>>(e);
}
std::optional<holder> try_exp_of_log(holder const &e) {
  return apply<detail::inverse_of<detail::fn_log>>(e);
}
std::optional<holder> try_log_one(holder const &e) {
  return apply<detail::value_at_one<0>>(e);
}
std::optional<holder> try_log_of_exp(holder const &e) {
  return apply<detail::inverse_of<detail::fn_exp>>(e);
}
std::optional<holder> try_log_of_sqrt(holder const &e) {
  return apply<detail::log_of_sqrt>(e);
}
std::optional<holder> try_log_of_pow(holder const &e) {
  return apply<detail::log_of_power>(e);
}

// ── sqrt ─────────────────────────────────────────────────────────────
std::optional<holder> try_sqrt_zero(holder const &e) {
  return apply<detail::value_at_zero<0>>(e);
}
std::optional<holder> try_sqrt_one(holder const &e) {
  return apply<detail::value_at_one<1>>(e);
}
std::optional<holder> try_sqrt_of_square(holder const &e) {
  return apply<detail::sqrt_of_square>(e);
}
std::optional<holder> try_sqrt_of_exp(holder const &e) {
  return apply<detail::sqrt_of_exp>(e);
}

// ── abs/sign ─────────────────────────────────────────────────────────
std::optional<holder> try_abs_nonneg(holder const &e) {
  return apply<detail::abs_of_signed<detail::fact_nonnegative, 1>>(e);
}
std::optional<holder> try_abs_nonpos(holder const &e) {
  return apply<detail::abs_of_signed<detail::fact_nonpositive, -1>>(e);
}
std::optional<holder> try_sign_zero(holder const &e) {
  return apply<detail::value_at_zero<0>>(e);
}
std::optional<holder> try_sign_positive(holder const &e) {
  return apply<detail::sign_of_signed<detail::fact_positive, 1>>(e);
}
std::optional<holder> try_sign_negative(holder const &e) {
  return apply<detail::sign_of_signed<detail::fact_negative, -1>>(e);
}

} // namespace numsim::cas::scalar_rules
