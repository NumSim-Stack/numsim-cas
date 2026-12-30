#include <numsim_tenscas/tensor/tensor_io.h>
#include <numsim_tenscas/tensor/visitors/tensor_printer.h>
#include <ostream>

namespace numsim::tenscas {
std::ostream &operator<<(std::ostream &os,
                         expression_holder<tensor_expression> const &expr) {
  print(os, expr, default_print_order());
  return os;
}

void print(std::ostream &os, expression_holder<tensor_expression> const &expr,
           print_order const &order) {
  tensor_printer<std::ostream> p(os, order);
  p.apply(expr);
}
} // namespace numsim::tenscas
