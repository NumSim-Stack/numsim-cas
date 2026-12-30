#include <numsim_tenscas/scalar/scalar_definitions.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/simplifier/scalar_simplifier_mul.h>

#include <algorithm>

namespace numsim::tenscas {
namespace simplifier {

// pow(a*b, n) = pow(a, n)*pow(b, n) for integer n; otherwise only for a
// numeric n with every factor positive.
std::optional<expression_holder<scalar_expression>>
split_shared_pow_product(expression_holder<scalar_expression> const &lhs,
                         expression_holder<scalar_expression> const &rhs) {
  auto const splits = [](scalar_mul const &product,
                         expression_holder<scalar_expression> const &n) {
    if (try_int_constant(n))
      return true;
    if (!scalar_traits::try_numeric(n) ||
        (product.coeff().is_valid() && !is_positive(product.coeff())))
      return false;
    return std::ranges::all_of(product.symbol_map(), [](auto const &entry) {
      return is_positive(entry.second);
    });
  };
  return detail::split_shared_pow_product<scalar_traits>(lhs, rhs, splits);
}

} // namespace simplifier
} // namespace numsim::tenscas
