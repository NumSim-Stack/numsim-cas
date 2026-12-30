#include <numsim_tenscas/scalar/scalar_latex_io.h>
#include <numsim_tenscas/scalar/visitors/scalar_latex_printer.h>
#include <sstream>

namespace numsim::tenscas {

std::string to_latex(expression_holder<scalar_expression> const &expr) {
  std::stringstream ss;
  scalar_latex_printer<std::stringstream> p(ss);
  p.apply(expr);
  return ss.str();
}

std::string to_latex(expression_holder<scalar_expression> const &expr,
                     latex_config const &cfg, print_order const &order) {
  std::stringstream ss;
  scalar_latex_printer<std::stringstream> p(ss, cfg, order);
  p.apply(expr);
  return ss.str();
}

} // namespace numsim::tenscas
