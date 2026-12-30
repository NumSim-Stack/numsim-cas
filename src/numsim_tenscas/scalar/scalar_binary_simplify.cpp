#include <numsim_tenscas/core/simplifier/simplifier_product.h>
#include <numsim_tenscas/core/simplifier/sum_form.h>
#include <numsim_tenscas/scalar/scalar_binary_simplify_fwd.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>
#include <numsim_tenscas/scalar/simplifier/scalar_simplifier_pow.h>

namespace numsim::tenscas {

expression_holder<scalar_expression>
binary_scalar_pow_simplify(expression_holder<scalar_expression> lhs,
                           expression_holder<scalar_expression> rhs) {
  auto result = [&] {
    if (auto r = scalar_rules::fold_power(lhs, rhs))
      return std::move(*r);
    // an integer power of a sum takes its sign and numeric content out; here,
    // so that x/S (built as x*pow(S,-1)) gets it too
    if (auto p = detail::sum_power<domain_traits<scalar_expression>>(lhs, rhs))
      return std::move(*p);
    auto &_lhs{lhs.template get<scalar_visitable_t>()};
    simplifier::pow_base visitor(std::move(lhs), std::move(rhs));
    return _lhs.accept(visitor);
  }();
  // pow(e, 1/2) is spelled sqrt(e) (docs/canonical-spellings.md).
  using view = detail::power_view<domain_traits<scalar_expression>>;
  if (auto const *p = detail::as<scalar_pow>(result);
      p && view::is_half(p->expr_rhs()))
    return scalar_rules::make_function<detail::fn_sqrt>(p->expr_lhs());
  return result;
}

std::optional<expression_holder<scalar_expression>>
fold_scalar_numeric_pow(expression_holder<scalar_expression> const &lhs,
                        expression_holder<scalar_expression> const &rhs) {
  return detail::numeric_power_normal_form<
      domain_traits<scalar_expression>>::apply(lhs, rhs);
}

expression_holder<scalar_expression>
binary_scalar_mul_simplify(expression_holder<scalar_expression> &&lhs,
                           expression_holder<scalar_expression> const &rhs) {
  return detail::multiply<domain_traits<scalar_expression>>(std::move(lhs),
                                                            rhs);
}

expression_holder<scalar_expression>
binary_scalar_add_simplify(expression_holder<scalar_expression> &&lhs,
                           expression_holder<scalar_expression> const &rhs) {
  return detail::add_terms<domain_traits<scalar_expression>>(std::move(lhs),
                                                             rhs);
}

expression_holder<scalar_expression>
binary_scalar_sub_simplify(expression_holder<scalar_expression> &&lhs,
                           expression_holder<scalar_expression> const &rhs) {
  return detail::sub_terms<domain_traits<scalar_expression>>(std::move(lhs),
                                                             rhs);
}

// zero_product is used also where the product form's header is not
// included.
template domain_traits<scalar_expression>::expr_holder_t
detail::zero_product<domain_traits<scalar_expression>>(
    domain_traits<scalar_expression>::expr_holder_t const &,
    domain_traits<scalar_expression>::expr_holder_t const &);

} // namespace numsim::tenscas
