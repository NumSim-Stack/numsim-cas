#ifndef SCALAR_LATEX_IO_H
#define SCALAR_LATEX_IO_H

#include <string>

namespace numsim::tenscas {

class print_order;
struct latex_config;

class scalar_expression;
template <class ExprBase> class expression_holder;

std::string to_latex(expression_holder<scalar_expression> const &expr);

/// LaTeX of `expr` with the operands of sums and products in `order`.
std::string to_latex(expression_holder<scalar_expression> const &expr,
                     latex_config const &cfg, print_order const &order);

} // namespace numsim::tenscas

#endif // SCALAR_LATEX_IO_H
