#ifndef SCALAR_ROUNDING_H
#define SCALAR_ROUNDING_H

#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/scalar/scalar_expression.h>

namespace numsim::cas {

// An expression computed from literals, with what rounding may have changed.
// Literals count as exact; every rounded operation adds to the bound.
struct rounded_expr {
  expression_holder<scalar_expression> expr;
  double error{0};        // absolute bound, for a numeric expression
  bool rounded{false};    // some literal of a symbolic expression is rounded
  bool unreliable{false}; // a symbolic expression lost literal information
};

rounded_expr add(rounded_expr const &a, rounded_expr const &b);
rounded_expr subtract(rounded_expr const &a, rounded_expr const &b);
rounded_expr multiply(rounded_expr const &a, rounded_expr const &b);
rounded_expr negate(rounded_expr const &a);

// Whether rounding cannot have changed the sign, or whether it is zero.
bool is_sign_reliable(rounded_expr const &a);

} // namespace numsim::cas

#endif // SCALAR_ROUNDING_H
