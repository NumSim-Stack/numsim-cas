#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/holds_nonfinite.h>
#include <numsim_cas/core/scalar_number.h>

#include <cmath>
#include <complex>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

namespace numsim::cas::detail {

// A fold with a double among its numbers is the IEEE-754 double result, so
// inf and NaN are numbers like any other (docs/definedness.md). Exact numbers
// are unbounded, so their folds are exact.
[[nodiscard]] inline bool is_finite(scalar_number const &v) {
  return std::visit(
      [](auto const &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, double>)
          return std::isfinite(x);
        else if constexpr (std::is_same_v<T, std::complex<double>>)
          return std::isfinite(x.real()) && std::isfinite(x.imag());
        else
          return true;
      },
      v.raw());
}

// The nearest double of a real number; nothing for a complex one.
[[nodiscard]] inline std::optional<double> as_double(scalar_number const &v) {
  return std::visit(
      [](auto const &x) -> std::optional<double> {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, std::complex<double>>)
          return std::nullopt;
        else if constexpr (std::is_same_v<T, rational_t> ||
                           std::is_same_v<T, big_exact>)
          return x.to_double();
        else
          return static_cast<double>(x);
      },
      v.raw());
}

// Whether v is the zero of + that drops next to other: a zero of any kind
// does; of two, the exact zero drops and a double zero stays.
[[nodiscard]] inline bool drops_next_to(scalar_number const &v,
                                        scalar_number const &other) {
  return v == scalar_number{0} && (is_exact(v) || other != scalar_number{0});
}

// v joined into the running sum or product acc: v drops if it is the
// identity (a zero of any kind of a sum, the exact one of a product), a zero
// absorbs a product of finite numbers and keeps its kind (a double if either
// zero is), else the fold: zero times inf or NaN is NaN.
[[nodiscard]] inline scalar_number joined_sum(scalar_number const &acc,
                                              scalar_number const &v) {
  if (drops_next_to(v, acc))
    return acc;
  return acc + v;
}

[[nodiscard]] inline std::optional<scalar_number>
joined_product(scalar_number const &acc, scalar_number const &v) {
  if (acc == scalar_number{0} || v == scalar_number{0}) {
    if (!is_finite(acc) || !is_finite(v))
      return acc * v;
    if (acc != scalar_number{0})
      return v;
    return v == scalar_number{0} && is_exact(acc) ? v : acc;
  }
  if (is_one(v))
    return acc;
  return acc * v;
}

// pow(base, exponent) of numbers where it folds. The zero power of inf or NaN
// is left to the rule for pow(e,0), as that of any base.
[[nodiscard]] inline std::optional<scalar_number>
number_power(scalar_number const &base, scalar_number const &exponent) {
  if (exponent == scalar_number{0} && !is_finite(base))
    return std::nullopt;
  return pow(base, exponent);
}

// a * b of two operands: the exact one drops on either side.
[[nodiscard]] inline std::optional<scalar_number>
number_product(scalar_number const &a, scalar_number const &b) {
  if (a != scalar_number{0} && b != scalar_number{0} && is_one(a))
    return b;
  return joined_product(a, b);
}

// Whether a fold may drop e; rule_facts.h defines it on top of this header.
template <typename Traits>
bool may_drop(typename Traits::expr_holder_t const &e);

// zero*e as the product form builds it, where the numbers fold first:
// 0.0*(inf*x) is nan. simplifier_product.h defines it.
template <typename Traits>
typename Traits::expr_holder_t
zero_product(typename Traits::expr_holder_t const &zero,
             typename Traits::expr_holder_t const &e);

// zero*e after the fold: the number zero, of its kind, when e may be dropped,
// else the product, which has no value where e has none. It is flat, so the
// kept zero is a like term of every c*e.
template <typename Traits>
requires(!std::is_void_v<typename Traits::mul_type>)
[[nodiscard]] typename Traits::expr_holder_t
kept_zero(typename Traits::expr_holder_t const &zero,
          typename Traits::expr_holder_t const &e) {
  if (may_drop<Traits>(e))
    return Traits::make_constant(*Traits::try_numeric(zero));
  return zero_product<Traits>(zero, e);
}

// The one of a fold that drops e, such as pow(e,0): the 1 of the kind of zero
// plus the kept zero, so pow(e,0.0) is 1.0+0.0*e. Defined for the scalar and
// tensor-to-scalar traits in one_keeping.cpp, where their sums are declared.
template <typename Traits>
[[nodiscard]] typename Traits::expr_holder_t
one_keeping(typename Traits::expr_holder_t const &e,
            typename Traits::expr_holder_t const &zero = Traits::zero());

// A product whose number is zero: the kept zero 0*e of a scalar or
// tensor-to-scalar e.
template <typename Traits>
requires(!std::is_void_v<typename Traits::mul_type>)
bool is_kept_zero(typename Traits::expr_holder_t const &e) {
  using mul_type = typename Traits::mul_type;
  if (!is_same<mul_type>(e) || !e.template get<mul_type>().coeff().is_valid())
    return false;
  auto const v = Traits::try_numeric(e.template get<mul_type>().coeff());
  return v && *v == scalar_number{0};
}

// Zero by value, of any kind: a cancelled coefficient or term is dropped.
template <typename Traits>
bool is_zero_number(typename Traits::expr_holder_t const &e) {
  auto const v = Traits::try_numeric(e);
  return is_same<typename Traits::zero_type>(e) ||
         (v && *v == scalar_number{0});
}

// The value v of a function whose argument is a zero of any kind, as a number
// of the argument's kind (an exact 0 gives an exact v, a double 0 a double).
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_function_at_zero(typename Traits::expr_holder_t const &e, int v) {
  auto const a = Traits::try_numeric(e);
  if (!a || *a != scalar_number{0})
    return std::nullopt;
  return Traits::make_constant(is_exact(*a) ? scalar_number{v}
                                            : scalar_number{double(v)});
}

// Whether a number is n by value, of any kind: a zero of any kind is the
// identity of a sum and the annihilator of a product.
inline bool acts_as(std::optional<scalar_number> const &v, int n) {
  return v && *v == scalar_number{n};
}

// The number layer of +, - and *, shared by the domains.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_add(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(a, 0) && (!b || drops_next_to(*a, *b)))
    return rhs;
  if (acts_as(b, 0))
    return lhs;
  if (a && b)
    return Traits::make_constant(*a + *b);
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_sub(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(b, 0) && (!a || drops_next_to(*b, *a)))
    return lhs;
  if (acts_as(a, 0))
    return -rhs;
  if (a && b)
    return Traits::make_constant(*a - *b);
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_mul(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (a && b && (acts_as(a, 0) || acts_as(b, 0)))
    return Traits::make_constant(*number_product(*a, *b));
  // A zero factor keeps its own kind: 0.0*x is 0.0.
  if (acts_as(a, 0))
    return kept_zero<Traits>(lhs, rhs);
  if (acts_as(b, 0))
    return kept_zero<Traits>(rhs, lhs);
  if (a && is_one(*a))
    return rhs;
  if (b && is_one(*b))
    return lhs;
  if (a && b)
    return Traits::make_constant(*a * *b);
  return std::nullopt;
}

// a*b in a derivative: a zero factor beside an expression gives the zero, so
// F'(u)*u' is 0 for a constant u also where F'(u) has no value; a derivative
// is that of the real extension (docs/definedness.md, Derivatives).
template <typename Traits>
[[nodiscard]] typename Traits::expr_holder_t
derivative_times(typename Traits::expr_holder_t const &a,
                 typename Traits::expr_holder_t const &b) {
  auto const x = Traits::try_numeric(a);
  auto const y = Traits::try_numeric(b);
  if (acts_as(x, 0) && !y)
    return a;
  if (acts_as(y, 0) && !x)
    return b;
  return a * b;
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
