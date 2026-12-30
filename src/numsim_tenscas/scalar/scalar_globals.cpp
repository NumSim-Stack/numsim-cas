#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/scalar/scalar_globals.h>
#include <numsim_tenscas/scalar/scalar_one.h>
#include <numsim_tenscas/scalar/scalar_zero.h>

namespace numsim::tenscas {

expression_holder<scalar_expression> const &get_scalar_zero() {
  static auto const z = make_expression<scalar_zero>();
  return z;
}

expression_holder<scalar_expression> const &get_scalar_one() {
  static auto const o = make_expression<scalar_one>();
  return o;
}

} // namespace numsim::tenscas
