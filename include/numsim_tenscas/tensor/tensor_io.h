#ifndef TENSOR_IO_H
#define TENSOR_IO_H

#include <numsim_tenscas/tensor/tensor_expression.h>

namespace numsim::tenscas {

class print_order;

template <class ExprBase> class expression_holder;

std::ostream &operator<<(std::ostream &os,
                         expression_holder<tensor_expression> const &expr);

/// Prints `expr` with the operands of sums and products in `order`;
/// operator<< uses default_print_order().
void print(std::ostream &os, expression_holder<tensor_expression> const &expr,
           print_order const &order);
} // namespace numsim::tenscas

#endif // TENSOR_IO_H
