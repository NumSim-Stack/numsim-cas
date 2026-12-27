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
// to inf or NaN is not done; the operation stays as written, as 1/0 does
// (docs/definedness.md). Exact numbers are unbounded, so their folds are exact.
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

// The result of a fold of numbers, or nothing when the fold is not done.
template <typename... Operands>
[[nodiscard]] std::optional<scalar_number> folded(scalar_number const &result,
                                                  Operands const &...operands) {
  if (!is_finite(result) || !(is_finite(operands) && ...))
    return std::nullopt;
  return result;
}

// Whether v is the identity n (0 of +, 1 of *) that drops next to other: a
// 0 or 1 of any kind does, so a double one never changes the kind of the
// other operand; of two, the exact one drops and a double one stays.
[[nodiscard]] inline bool drops_next_to(scalar_number const &v, int n,
                                        scalar_number const &other) {
  return v == scalar_number{n} && (is_exact(v) || other != scalar_number{n});
}

// v joined into the running sum or product acc: v drops if it is the
// identity, a zero absorbs a product and keeps its kind (a double if either
// zero is), else the fold; nothing when it is not done. acc never drops, so a
// running 0 or 1 does not adopt an inf or NaN.
[[nodiscard]] inline std::optional<scalar_number>
joined_sum(scalar_number const &acc, scalar_number const &v) {
  if (drops_next_to(v, 0, acc))
    return acc;
  return folded(acc + v, acc, v);
}

[[nodiscard]] inline std::optional<scalar_number>
joined_product(scalar_number const &acc, scalar_number const &v) {
  if (acc == scalar_number{0} || v == scalar_number{0}) {
    if (!is_finite(acc) || !is_finite(v))
      return std::nullopt;
    if (acc != scalar_number{0})
      return v;
    return v == scalar_number{0} && is_exact(acc) ? v : acc;
  }
  if (drops_next_to(v, 1, acc))
    return acc;
  return folded(acc * v, acc, v);
}

// a + b and a * b of two operands: either may drop as the identity.
[[nodiscard]] inline std::optional<scalar_number>
number_sum(scalar_number const &a, scalar_number const &b) {
  return drops_next_to(a, 0, b) ? b : joined_sum(a, b);
}

[[nodiscard]] inline std::optional<scalar_number>
number_product(scalar_number const &a, scalar_number const &b) {
  if (a != scalar_number{0} && b != scalar_number{0} && drops_next_to(a, 1, b))
    return b;
  return joined_product(a, b);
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

// Whether a fold may drop e; rule_facts.h defines it on top of this header.
template <typename Traits>
bool may_drop(typename Traits::expr_holder_t const &e);

// zero*e after the fold: the number zero, of its kind, when e may be dropped,
// else the product kept as written, which has no value where e has none.
template <typename Traits>
requires(!std::is_void_v<typename Traits::mul_type>)
[[nodiscard]] typename Traits::expr_holder_t
kept_zero(typename Traits::expr_holder_t const &zero,
          typename Traits::expr_holder_t const &e) {
  if (may_drop<Traits>(e))
    return Traits::make_constant(*Traits::try_numeric(zero));
  return kept_operation<Traits, typename Traits::mul_type>(zero, e);
}

// The one of a fold that drops e, such as pow(e,0): 1 plus the kept zero.
template <typename Traits>
[[nodiscard]] typename Traits::expr_holder_t
one_keeping(typename Traits::expr_holder_t const &e) {
  return Traits::one() + kept_zero<Traits>(Traits::zero(), e);
}

// The numbers of lhs and rhs added, as a number, zero if they cancel, or the
// sum kept as written when it does not fold.
template <typename Traits>
[[nodiscard]] typename Traits::expr_holder_t
add_numbers(typename Traits::expr_holder_t const &lhs,
            typename Traits::expr_holder_t const &rhs) {
  auto const a = *Traits::try_numeric(lhs);
  auto const b = *Traits::try_numeric(rhs);
  if (auto const v = number_sum(a, b))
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

// The exact integer v in the number kind of a: a double a gives a double.
inline scalar_number in_kind_of(scalar_number const &a, int v) {
  return is_exact(a) ? scalar_number{v} : scalar_number{double(v)};
}

// The value v of a function whose argument is the number `at` of any kind, as a
// number of the argument's kind (an exact argument gives an exact v).
template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_function_at(typename Traits::expr_holder_t const &e, int at, int v) {
  auto const a = Traits::try_numeric(e);
  if (!a || *a != scalar_number{at})
    return std::nullopt;
  return Traits::make_constant(in_kind_of(*a, v));
}

// Whether a number is the identity or annihilator n, of any kind.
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
  if (acts_as(a, 0) && (!b || drops_next_to(*a, 0, *b)))
    return rhs;
  if (acts_as(b, 0))
    return lhs;
  if (a && b) {
    if (auto const v = folded(*a + *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, typename Traits::add_type>(lhs, rhs);
  }
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_sub(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(b, 0) && (!a || drops_next_to(*b, 0, *a)))
    return lhs;
  if (acts_as(a, 0))
    return -rhs;
  if (a && b) {
    if (auto const v = folded(*a - *b, *a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, typename Traits::add_type>(
        lhs, Traits::make_constant(-*b));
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
  if (a && b && (acts_as(a, 0) || acts_as(b, 0))) {
    if (auto const v = number_product(*a, *b))
      return Traits::make_constant(*v);
    return kept_operation<Traits, mul_type>(lhs, rhs);
  }
  // A zero factor keeps its own kind: 0.0*x is 0.0.
  if (acts_as(a, 0))
    return kept_zero<Traits>(lhs, rhs);
  if (acts_as(b, 0))
    return kept_zero<Traits>(rhs, lhs);
  if (acts_as(a, 1) && (!b || drops_next_to(*a, 1, *b)))
    return rhs;
  if (acts_as(b, 1))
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
