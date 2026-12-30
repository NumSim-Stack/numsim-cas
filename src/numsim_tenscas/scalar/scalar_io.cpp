#include <numsim_tenscas/scalar/scalar_io.h>
#include <numsim_tenscas/scalar/visitors/scalar_printer.h>
#include <ostream>

namespace numsim::tenscas {
std::ostream &operator<<(std::ostream &os,
                         expression_holder<scalar_expression> const &expr) {
  print(os, expr, default_print_order());
  return os;
}

void print(std::ostream &os, expression_holder<scalar_expression> const &expr,
           print_order const &order) {
  scalar_printer<std::ostream> p(os, order);
  p.apply(expr);
}
} // namespace numsim::tenscas
