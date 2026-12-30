#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_io.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_printer.h>

namespace numsim::tenscas {
std::ostream &
operator<<(std::ostream &os,
           expression_holder<tensor_to_scalar_expression> const &expr) {
  print(os, expr, default_print_order());
  return os;
}

void print(std::ostream &os,
           expression_holder<tensor_to_scalar_expression> const &expr,
           print_order const &order) {
  tensor_to_scalar_printer<std::ostream> p(os, order);
  p.apply(expr);
}
} // namespace numsim::tenscas
