#include <numsim_cas/basic_functions.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/scalar/scalar_globals.h>
#include <numsim_cas/scalar/scalar_one.h>
#include <numsim_cas/scalar/scalar_zero.h>

namespace numsim::cas {

expression_holder<scalar_expression> const &get_scalar_zero() {
  // Hash and assumptions are set here, so threads sharing it only read them.
  static auto const z = [] {
    auto e{make_expression<scalar_zero>()};
    (void)e.get().hash_value();
    infer_assumptions(e);
    return e;
  }();
  return z;
}

expression_holder<scalar_expression> const &get_scalar_one() {
  static auto const o = [] {
    auto e{make_expression<scalar_one>()};
    (void)e.get().hash_value();
    infer_assumptions(e);
    return e;
  }();
  return o;
}

} // namespace numsim::cas
