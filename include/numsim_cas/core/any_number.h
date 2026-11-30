#ifndef ANY_NUMBER_H
#define ANY_NUMBER_H

#include <functional>

#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/numsim_cas_forward.h>

namespace numsim::cas {

using number_predicate = std::function<bool(scalar_number const &)>;

// Whether any numeric literal in the expression satisfies the predicate. A
// template, so that overload resolution never needs another domain's type.
template <class Domain>
bool any_number(expression_holder<Domain> const &expr,
                number_predicate const &pred);

template <>
bool any_number(expression_holder<scalar_expression> const &expr,
                number_predicate const &pred);
template <>
bool any_number(expression_holder<tensor_expression> const &expr,
                number_predicate const &pred);
template <>
bool any_number(expression_holder<tensor_to_scalar_expression> const &expr,
                number_predicate const &pred);

// True for NaN and the infinities.
bool is_non_finite(scalar_number const &value);

} // namespace numsim::cas

#endif // ANY_NUMBER_H
