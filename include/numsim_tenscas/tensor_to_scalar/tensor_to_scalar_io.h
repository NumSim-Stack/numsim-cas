#ifndef TENSOR_TO_SCALAR_IO_H
#define TENSOR_TO_SCALAR_IO_H

#include <ostream>

namespace numsim::tenscas {

class print_order;

class tensor_to_scalar_expression;
template <class ExprBase> class expression_holder;

std::ostream &
operator<<(std::ostream &os,
           expression_holder<tensor_to_scalar_expression> const &expr);

/// Prints `expr` with the operands of sums and products in `order`;
/// operator<< uses default_print_order().
void print(std::ostream &os,
           expression_holder<tensor_to_scalar_expression> const &expr,
           print_order const &order);
} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_IO_H
