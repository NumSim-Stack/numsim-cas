#ifndef SCALAR_IO_H
#define SCALAR_IO_H

#include <ostream>

namespace numsim::tenscas {

class print_order;

class scalar_expression;
template <class ExprBase> class expression_holder;

std::ostream &operator<<(std::ostream &os,
                         expression_holder<scalar_expression> const &expr);

/// Prints `expr` with the operands of sums and products in `order`;
/// operator<< uses default_print_order().
void print(std::ostream &os, expression_holder<scalar_expression> const &expr,
           print_order const &order);
} // namespace numsim::tenscas

#endif // SCALAR_IO_H
