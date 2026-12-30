#ifndef SCALAR_FUNCTIONS_H
#define SCALAR_FUNCTIONS_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/numsim_tenscas_type_traits.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

bool is_scalar_constant(
    expression_holder<scalar_expression> const &expr) noexcept;

std::optional<scalar_number>
get_scalar_number(expression_holder<scalar_expression> const &expr);

// Returns integer value if the expression is exactly an integer constant.
// Supports: scalar_zero, scalar_one, scalar_constant(k),
// scalar_negative(constant/one/zero).
std::optional<long long>
try_int_constant(expression_holder<scalar_expression> const &e);

bool is_integer_exponent(expression_holder<scalar_expression> const &exp);

// Numeric constant (zero, one or a constant), possibly negated.
bool is_constant(expression_holder<scalar_expression> const &expr);

// template <std::integral I>
// inline std::optional<I>
// integer_constant_canonical(expression_holder<scalar_expression> const& expr)
// noexcept {
//   if (is_same<scalar_zero>(expr)) return I{0};
//   if (is_same<scalar_one>(expr))  return I{1};
//   return integer_constant<I>(expr); // strict scalar_constant integer
// }

// template <typename StreamType>
// void
// print(StreamType &out,
//       expression_holder<scalar_expression> const &expr,
//       Precedence precedence = Precedence::None) {
//   scalar_printer<StreamType> eval(out);
//   eval.apply(expr, precedence);
// }

} // namespace numsim::tenscas
#endif // SCALAR_FUNCTIONS_H
