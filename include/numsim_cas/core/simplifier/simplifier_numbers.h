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

// Numbers fold as reals: an inf or NaN constant is kept as built, and a fold
// to inf or NaN, or one that turns exact values into a double, is not done;
// the operation stays as written, as 1/0 does (docs/definedness.md).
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

// The result of a fold of numbers, or nothing when the fold is not done.
template <typename... Operands>
[[nodiscard]] std::optional<scalar_number> folded(scalar_number const &result,
                                                  Operands const &...operands) {
  if (!is_finite(result) || !(is_finite(operands) && ...))
    return std::nullopt;
  if ((is_exact(operands) && ...) && !is_exact(result))
    return std::nullopt;
  return result;
}

// Whether a and b are the same inf, or both NaN: a + b is then a.
[[nodiscard]] inline bool same_nonfinite(scalar_number const &a,
                                         scalar_number const &b) {
  auto const nan = [](scalar_number const &v) {
    return std::visit(
        [](auto const &x) {
          using T = std::decay_t<decltype(x)>;
          if constexpr (std::is_same_v<T, double>)
            return std::isnan(x);
          else if constexpr (std::is_same_v<T, std::complex<double>>)
            return std::isnan(x.real()) || std::isnan(x.imag());
          else
            return false;
        },
        v.raw());
  };
  return !is_finite(a) && !is_finite(b) && (nan(a) ? nan(b) : a == b);
}

// Whether b and not a is kept of two that are the same_nonfinite: of nan and
// -nan the one without a sign, so the kept form does not depend on order.
[[nodiscard]] inline bool kept_instead(scalar_number const &a,
                                       scalar_number const &b) {
  auto const *x = std::get_if<double>(&a.raw());
  auto const *y = std::get_if<double>(&b.raw());
  return x && y && std::signbit(*x) && !std::signbit(*y);
}

// a op b kept as written: the n-ary node of op with the number a and the
// term b. Two numbers go in term order, so b op a gives the same node, and
// a sum of the same inf or of two NaN is the first of them.
template <typename Traits, typename Nary>
[[nodiscard]] typename Traits::expr_holder_t
kept_operation(typename Traits::expr_holder_t a,
               typename Traits::expr_holder_t b) {
  auto const x = Traits::try_numeric(a);
  auto const y = Traits::try_numeric(b);
  if (x && y && b < a)
    std::swap(a, b);
  if constexpr (std::is_same_v<Nary, typename Traits::add_type>)
    if (x && y && same_nonfinite(*x, *y))
      return kept_instead(*Traits::try_numeric(a), *Traits::try_numeric(b)) ? b
                                                                            : a;
  auto e = make_expression<Nary>();
  auto &n = e.template get<Nary>();
  n.set_coeff(std::move(a));
  n.push_back(std::move(b));
  return e;
}

// The numbers of lhs and rhs added, as a number, zero if they cancel, or the
// sum kept as written when it does not fold.
template <typename Traits>
[[nodiscard]] typename Traits::expr_holder_t
add_numbers(typename Traits::expr_holder_t const &lhs,
            typename Traits::expr_holder_t const &rhs) {
  auto const a = *Traits::try_numeric(lhs);
  auto const b = *Traits::try_numeric(rhs);
  if (auto const v = folded(a + b, a, b))
    return *v == scalar_number{0} ? Traits::zero() : Traits::make_constant(*v);
  return kept_operation<Traits, typename Traits::add_type>(lhs, rhs);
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

// Whether a number acts as the identity or annihilator n at the merge step:
// next to a non-number a 0 or 1 of any kind does; next to a number it can fold
// into only an exact one does, so numbers keep their kind (a double stays a
// double).
inline bool acts_as(std::optional<scalar_number> const &v, int n,
                    bool next_to_number) {
  return v && *v == scalar_number{n} && (is_exact(*v) || !next_to_number);
}

// A number, or a sum or product (Nary) holding a number that one folds into.
template <typename Traits, typename Nary>
bool holds_number(std::optional<scalar_number> const &v,
                  typename Traits::expr_holder_t const &e) {
  if (v || !is_same<Nary>(e))
    return v.has_value();
  auto const &coeff = e.template get<Nary>().coeff();
  return coeff.is_valid() && Traits::try_numeric(coeff).has_value();
}

// The number layer of +, - and *, shared by the domains.
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_add(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(a, 0, holds_number<Traits, add_type>(b, rhs)))
    return rhs;
  if (acts_as(b, 0, holds_number<Traits, add_type>(a, lhs)))
    return lhs;
  if (a && b) {
    if (auto const v = folded(*a + *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, add_type>(lhs, rhs);
  }
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_sub(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using add_type = typename Traits::add_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(b, 0, holds_number<Traits, add_type>(a, lhs)))
    return lhs;
  if (acts_as(a, 0, holds_number<Traits, add_type>(b, rhs)))
    return -rhs;
  if (a && b) {
    if (auto const v = folded(*a - *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, add_type>(lhs, Traits::make_constant(-*b));
  }
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_mul(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using mul_type = typename Traits::mul_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(a, 0, b.has_value()))
    return holds_nonfinite(rhs) ? kept_operation<Traits, mul_type>(lhs, rhs)
                                : Traits::zero();
  if (acts_as(b, 0, a.has_value()))
    return holds_nonfinite(lhs) ? kept_operation<Traits, mul_type>(rhs, lhs)
                                : Traits::zero();
  if (acts_as(a, 1, holds_number<Traits, mul_type>(b, rhs)))
    return rhs;
  if (acts_as(b, 1, holds_number<Traits, mul_type>(a, lhs)))
    return lhs;
  if (a && b) {
    if (auto const v = folded(*a * *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, mul_type>(lhs, rhs);
  }
  return std::nullopt;
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
