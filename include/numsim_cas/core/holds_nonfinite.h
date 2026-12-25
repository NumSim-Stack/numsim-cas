#ifndef NUMSIM_CAS_CORE_HOLDS_NONFINITE_H
#define NUMSIM_CAS_CORE_HOLDS_NONFINITE_H

#include <numsim_cas/numsim_cas_forward.h>

#include <optional>

namespace numsim::cas::detail {

// Whether e holds, in an operand of any domain, an inf or NaN number or a
// kept fold of numbers that is not real (an exact one kept for its size is):
// a rewrite that drops or cancels e then does not fire.
template <typename Expr>
[[nodiscard]] bool holds_nonfinite(expression_holder<Expr> const &e);

// The value of e as a double if e is built of numbers alone, a kept fold of
// numbers included; a value past the range of a double is 0 or inf.
template <typename Expr>
[[nodiscard]] std::optional<double>
numbers_value(expression_holder<Expr> const &e);

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_CORE_HOLDS_NONFINITE_H
