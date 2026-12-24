#ifndef SCALAR_FUNCTION_RULES_H
#define SCALAR_FUNCTION_RULES_H

#include <optional>

#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/core/simplifier/function_rules.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <numsim_cas/scalar/scalar_function_domains.h>

// Fold rules for the scalar unary functions; nullopt means no rule fires.
// Bodies live in the .cpp, where the operators they call resolve.

namespace numsim::cas::scalar_rules {

using holder = expression_holder<scalar_expression>;

using traits = domain_traits<scalar_expression>;

// The folds of the scalar function Fn, tried in the order of its rule list
// in core/simplifier/function_rules.h.
template <typename Fn> std::optional<holder> fold(holder const &e);

// pow(b, n) for a function node b: |b|^2 = b^2, sign(b)^3 = sign(b), ...
std::optional<holder> fold_power(holder const &b, holder const &n);

// The rules as types of the domain, for the definedness tests: the same types
// as detail::rule_of<Entry, traits>, named without completing the traits.
template <typename Inner>
using inverse_pair =
    detail::inverse_pair_rule<traits, Inner, scalar_argument_facts<Inner>>;
using sin_of_asin = inverse_pair<scalar_asin>;
using cos_of_acos = inverse_pair<scalar_acos>;
using tan_of_atan = inverse_pair<scalar_atan>;
using exp_of_log = inverse_pair<scalar_log>;
using log_of_exp = inverse_pair<scalar_exp>;
using sign_of_positive =
    detail::sign_of_signed<detail::fact_positive, 1>::rule<traits>;
using sign_of_negative =
    detail::sign_of_signed<detail::fact_negative, -1>::rule<traits>;

// f(-x) = ±f(x) by the parity the function table gives Fn: sinh, cosh and
// tanh, whose factories have no rule list.
template <typename Fn> std::optional<holder> try_parity(holder const &e);

// f(0) = value for a function with that value at a zero of any kind; the
// result has the argument's number kind (a double 0 gives a double).
std::optional<holder> try_value_at_zero(holder const &e, int value);

// The rules one by one, as entries of the rule lists; each gives nullopt
// where it does not fire.
// ── sin [trig] ───────────────────────────────────────────────────────
std::optional<holder> try_sin_zero(holder const &e);    // sin(0) → 0
std::optional<holder> try_sin_inverse(holder const &e); // sin(asin x) → x
std::optional<holder> try_sin_odd(holder const &e);     // sin(-x) → -sin(x)

// ── cos [trig] ───────────────────────────────────────────────────────
std::optional<holder> try_cos_zero(holder const &e);    // cos(0) → 1
std::optional<holder> try_cos_inverse(holder const &e); // cos(acos x) → x
std::optional<holder> try_cos_even(holder const &e);    // cos(-x) → cos(x)

// ── tan [trig] ───────────────────────────────────────────────────────
std::optional<holder> try_tan_zero(holder const &e);    // tan(0) → 0
std::optional<holder> try_tan_inverse(holder const &e); // tan(atan x) → x
std::optional<holder> try_tan_odd(holder const &e);     // tan(-x) → -tan(x)

// ── asin/acos/atan [trig-inverse] ────────────────────────────────────
std::optional<holder> try_asin_zero(holder const &e); // asin(0) → 0
std::optional<holder> try_asin_odd(holder const &e);  // asin(-x) → -asin(x)
std::optional<holder> try_acos_one(holder const &e);  // acos(1) → 0
std::optional<holder> try_atan_zero(holder const &e); // atan(0) → 0
std::optional<holder> try_atan_odd(holder const &e);  // atan(-x) → -atan(x)

// ── exp/log [exp-log] ────────────────────────────────────────────────
std::optional<holder> try_exp_zero(holder const &e);   // exp(0) → 1
std::optional<holder> try_exp_of_log(holder const &e); // exp(log x) → x
std::optional<holder> try_log_one(holder const &e);    // log(1) → 0
std::optional<holder> try_log_of_exp(holder const &e); // log(exp x) → x
std::optional<holder>
try_log_of_sqrt(holder const &e); // log(sqrt x) → log(x)/2
std::optional<holder>
try_log_of_pow(holder const &e); // log(x^n) → n·log(x), x>0

// ── sqrt [sqrt] ──────────────────────────────────────────────────────
std::optional<holder> try_sqrt_zero(holder const &e);      // sqrt(0) → 0
std::optional<holder> try_sqrt_one(holder const &e);       // sqrt(1) → 1
std::optional<holder> try_sqrt_of_square(holder const &e); // sqrt(x^2) → x, x≥0
std::optional<holder>
try_sqrt_of_exp(holder const &e); // sqrt(exp x) → exp(x/2)

// ── abs/sign [sign-cone] ─────────────────────────────────────────────
std::optional<holder> try_abs_nonneg(holder const &e);    // |x| → x,  x≥0
std::optional<holder> try_abs_nonpos(holder const &e);    // |x| → -x, x≤0
std::optional<holder> try_sign_zero(holder const &e);     // sign(0) → 0
std::optional<holder> try_sign_positive(holder const &e); // sign(x) → 1,  x>0
std::optional<holder> try_sign_negative(holder const &e); // sign(x) → -1, x<0

// ── mixed inverse-trig [opt-in] ──────────────────────────────────────
// Only applied by scalar_function_simplifier: they expand node count.
std::optional<holder> try_cos_of_asin(holder const &e); // cos(asin x) → √(1-x²)
std::optional<holder> try_sin_of_acos(holder const &e); // sin(acos x) → √(1-x²)
std::optional<holder>
try_tan_of_asin(holder const &e); // tan(asin x) → x/√(1-x²)
std::optional<holder>
try_sin_of_atan(holder const &e); // sin(atan x) → x/√(1+x²)
std::optional<holder>
try_cos_of_atan(holder const &e); // cos(atan x) → 1/√(1+x²)

} // namespace numsim::cas::scalar_rules

#endif // SCALAR_FUNCTION_RULES_H
