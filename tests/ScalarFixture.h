#ifndef SCALARFIXTURE_H
#define SCALARFIXTURE_H

#include "numsim_tenscas/numsim_tenscas.h"
#include "gtest/gtest.h"

#include <cmath>
#include <tuple>

//
// Scalar fixture (NON templated)
//
struct ScalarFixture : ::testing::Test {
  using scalar_expr =
      numsim::tenscas::expression_holder<numsim::tenscas::scalar_expression>;

  scalar_expr x, y, z;
  scalar_expr a, b, c, d;
  scalar_expr _1, _2, _3;

  scalar_expr _zero{numsim::tenscas::get_scalar_zero()};
  scalar_expr _one{numsim::tenscas::get_scalar_one()};

  ScalarFixture() {
    std::tie(x, y, z) = numsim::tenscas::make_scalar_variable("x", "y", "z");
    std::tie(a, b, c, d) =
        numsim::tenscas::make_scalar_variable("a", "b", "c", "d");
    std::tie(_1, _2, _3) = numsim::tenscas::make_scalar_constant(1, 2, 3);
  }
};

// Bring numeric overloads (ADL will pick CAS overloads for expressions)
using std::abs;
using std::acos;
using std::asin;
using std::atan;
using std::cos;
using std::exp;
using std::log;
using std::pow;
using std::sin;
using std::sqrt;
using std::tan;

// NOTE: there is no std::sign; use numsim::tenscas::sign(...) if you have a
// free function, or test sign via make_expression<scalar_sign>(...).

#endif // SCALARFIXTURE_H
