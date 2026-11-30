#ifndef EXACT_LITERALS_H
#define EXACT_LITERALS_H

#include <cstdint>
#include <optional>

#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/numsim_cas_forward.h>

namespace numsim::cas {

// The number a literal is read as: a whole double as that integer, any other
// as its shortest decimal (0.1 is 1/10). Empty when it does not fit.
std::optional<scalar_number> exact_value(double value);

// Rewrites the double literals of an expression to exact numbers where they
// fit. Returns the expression itself when there is nothing to rewrite, or when
// rewriting would overflow.
template <class Domain>
expression_holder<Domain>
with_exact_literals(expression_holder<Domain> const &expr);

template <>
expression_holder<scalar_expression>
with_exact_literals(expression_holder<scalar_expression> const &expr);
template <>
expression_holder<tensor_expression>
with_exact_literals(expression_holder<tensor_expression> const &expr);
template <>
expression_holder<tensor_to_scalar_expression>
with_exact_literals(expression_holder<tensor_to_scalar_expression> const &expr);

// True for a floating-point number.
bool is_inexact(scalar_number const &value);

} // namespace numsim::cas

#endif // EXACT_LITERALS_H
