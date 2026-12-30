#ifndef TENSOR_LATEX_IO_H
#define TENSOR_LATEX_IO_H

#include <numsim_tenscas/latex_config.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <string>

namespace numsim::tenscas {

class print_order;

template <class ExprBase> class expression_holder;

std::string to_latex(expression_holder<tensor_expression> const &expr,
                     latex_config const &cfg = latex_config::default_config());

/// LaTeX of `expr` with the operands of sums and products in `order`.
std::string to_latex(expression_holder<tensor_expression> const &expr,
                     latex_config const &cfg, print_order const &order);

} // namespace numsim::tenscas

#endif // TENSOR_LATEX_IO_H
