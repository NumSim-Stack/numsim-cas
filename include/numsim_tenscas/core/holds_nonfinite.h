#ifndef NUMSIM_TENSCAS_CORE_HOLDS_NONFINITE_H
#define NUMSIM_TENSCAS_CORE_HOLDS_NONFINITE_H

#include <numsim_tenscas/numsim_tenscas_forward.h>

namespace numsim::tenscas::detail {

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

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_HOLDS_NONFINITE_H
