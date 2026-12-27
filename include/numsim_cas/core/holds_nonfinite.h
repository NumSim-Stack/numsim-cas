#ifndef NUMSIM_CAS_CORE_HOLDS_NONFINITE_H
#define NUMSIM_CAS_CORE_HOLDS_NONFINITE_H

#include <numsim_cas/numsim_cas_forward.h>

namespace numsim::cas::detail {

// Whether e holds, in an operand of any domain, an inf or NaN number or a
// power of numbers that is not real (sqrt(-2)) or not finite as a double
// (pow(3,100000)): a rewrite that drops or cancels e then does not fire.
template <typename Expr>
[[nodiscard]] bool holds_nonfinite(expression_holder<Expr> const &e);

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_HOLDS_NONFINITE_H
