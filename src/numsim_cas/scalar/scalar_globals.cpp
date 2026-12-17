#include <numsim_cas/basic_functions.h>
#include <numsim_cas/scalar/scalar_globals.h>
#include <numsim_cas/scalar/scalar_one.h>
#include <numsim_cas/scalar/scalar_zero.h>

namespace numsim::cas {

expression_holder<scalar_expression> const &get_scalar_zero() {
  static auto const z = make_expression<scalar_zero>();
  return z;
}

expression_holder<scalar_expression> const &get_scalar_one() {
  static auto const o = make_expression<scalar_one>();
  return o;
}

} // namespace numsim::cas
