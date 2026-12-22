#ifndef NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
#define NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/scalar_number.h>

#include <optional>

namespace numsim::cas::detail {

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
  if (a && b)
    return Traits::make_constant(*a + *b);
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
  if (a && b)
    return Traits::make_constant(*a - *b);
  return std::nullopt;
}

template <typename Traits>
std::optional<typename Traits::expr_holder_t>
fold_numbers_mul(typename Traits::expr_holder_t const &lhs,
                 typename Traits::expr_holder_t const &rhs) {
  using mul_type = typename Traits::mul_type;
  auto const a = Traits::try_numeric(lhs);
  auto const b = Traits::try_numeric(rhs);
  if (acts_as(a, 0, b.has_value()) || acts_as(b, 0, a.has_value()))
    return Traits::zero();
  if (acts_as(a, 1, holds_number<Traits, mul_type>(b, rhs)))
    return rhs;
  if (acts_as(b, 1, holds_number<Traits, mul_type>(a, lhs)))
    return lhs;
  if (a && b)
    return Traits::make_constant(*a * *b);
  return std::nullopt;
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_SIMPLIFIER_NUMBERS_H
