#ifndef NUMSIM_CAS_CORE_HOLDS_NONFINITE_H
#define NUMSIM_CAS_CORE_HOLDS_NONFINITE_H

#include <numsim_cas/numsim_cas_forward.h>

#include <optional>

namespace numsim::cas::detail {

// Whether e holds, in an operand of any domain, an inf or NaN number, a
// power of numbers that is not real (sqrt(-2)) or not finite as a double
// (pow(3,100000)), or a function of a number outside its domain, such as
// asin(2) or log(-1): a rewrite that drops or cancels e then does not fire.
template <typename Expr>
[[nodiscard]] bool holds_nonfinite(expression_holder<Expr> const &e);

// Whether e holds an inf or NaN number, in an operand of any domain. A part
// without a value, such as sqrt(-2) or asin(2), does not count.
template <typename Expr>
[[nodiscard]] bool holds_nonfinite_number(expression_holder<Expr> const &e);

// For an e built of numbers alone that does not fold, such as
// pow(-2,pow(2,100)) or log(2): whether it is a real number. Nothing for an
// e with a symbol or a pole in it, for a function of a computed argument and
// for a sum holding a function value, whose double may hide a zero.
template <typename Expr>
[[nodiscard]] std::optional<bool>
numbers_alone_real(expression_holder<Expr> const &e);

// Whether e holds a symbol of any domain: x in log(x), A in tr(A).
template <typename Expr>
[[nodiscard]] bool holds_symbol(expression_holder<Expr> const &e);

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_HOLDS_NONFINITE_H
