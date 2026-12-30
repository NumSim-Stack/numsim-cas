#include <numsim_tenscas/tensor/tensor_latex_io.h>
#include <numsim_tenscas/tensor/visitors/tensor_latex_printer.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_latex_printer.h>
#include <sstream>

namespace numsim::tenscas {

std::string to_latex(expression_holder<tensor_expression> const &expr,
                     latex_config const &cfg) {
  std::stringstream ss;
  tensor_latex_printer<std::stringstream> p(ss, cfg);
  p.apply(expr);
  return ss.str();
}

std::string to_latex(expression_holder<tensor_expression> const &expr,
                     latex_config const &cfg, print_order const &order) {
  std::stringstream ss;
  tensor_latex_printer<std::stringstream> p(ss, cfg, order);
  p.apply(expr);
  return ss.str();
}

// Cross-domain apply for tensor_to_scalar_expression
template <typename StreamType>
void tensor_latex_printer<StreamType>::apply(
    expression_holder<tensor_to_scalar_expression> const &expr,
    Precedence parent_precedence) {
  tensor_to_scalar_latex_printer<StreamType> p(m_out, m_config, this->m_order);
  p.apply(expr, parent_precedence);
}

template class tensor_latex_printer<std::ostream>;
template class tensor_latex_printer<std::stringstream>;

} // namespace numsim::tenscas
