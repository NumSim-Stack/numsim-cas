// The product form of the tensor-to-scalar domain where no scalar operator is
// declared, as in the core headers and the units that only differentiate.
#include <numsim_tenscas/core/product_rule.h>
#include <numsim_tenscas/scalar/scalar.h>
#include <numsim_tenscas/scalar/scalar_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>

#include "gtest/gtest.h"

namespace numsim::tenscas {

// The product of two wrapped scalars is built by the domain, out of line.
TEST(TensorToScalarProductForm, BuildsWithoutTheScalarOperators) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  using S = expression_holder<scalar_expression>;
  auto const x = make_expression<scalar>("x");
  auto const y = make_expression<scalar>("y");
  auto const w = [](S const &s) {
    return make_expression<tensor_to_scalar_scalar_wrapper>(s);
  };
  auto const p = detail::multiply<traits>(w(x), w(y));
  ASSERT_TRUE(is_same<tensor_to_scalar_scalar_wrapper>(p));
  auto const &s = p.get<tensor_to_scalar_scalar_wrapper>().expr();
  ASSERT_TRUE(is_same<scalar_mul>(s));
  EXPECT_EQ(s.get<scalar_mul>().size(), 2u);
}

} // namespace numsim::tenscas
