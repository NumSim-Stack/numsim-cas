#include <algorithm>
#include <numsim_tenscas/core/operators.h>
#include <numsim_tenscas/core/simplifier/simplifier_product.h>
#include <numsim_tenscas/scalar/scalar_mul.h>
#include <numsim_tenscas/scalar/scalar_negative.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/simplifier/tensor_to_scalar_simplifier_mul.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>
#include <ranges>

namespace numsim::tenscas {

bool domain_traits<tensor_to_scalar_expression>::nonnegative(
    expr_holder_t const &base) {
  auto const tags = positivity::read(base);
  return tags.contains(tenscas::nonnegative{}) ||
         tags.contains(tenscas::positive{});
}

bool domain_traits<tensor_to_scalar_expression>::positive(
    expr_holder_t const &e) {
  return positivity::read(e).contains(tenscas::positive{});
}

bool domain_traits<tensor_to_scalar_expression>::nonzero(
    expr_holder_t const &e) {
  auto const tags = positivity::read(e);
  return tags.contains(tenscas::nonzero{}) ||
         tags.contains(tenscas::positive{}) ||
         tags.contains(tenscas::negative{});
}

// A wrapped scalar is read as a scalar, which also sees a sum of integers.
bool domain_traits<tensor_to_scalar_expression>::integer(
    expr_holder_t const &e) {
  if (auto const *w = detail::as<tensor_to_scalar_scalar_wrapper>(e))
    return detail::integer_valued<domain_traits<scalar_expression>>(w->expr());
  return positivity::read(e).contains(tenscas::integer{});
}

std::tuple<expression_holder<tensor_to_scalar_expression>, scalar_number,
           expression_holder<tensor_to_scalar_expression>>
domain_traits<tensor_to_scalar_expression>::split_wrapped_exponent(
    expr_holder_t const &e) {
  auto const s = detail::split_exponent<domain_traits<scalar_expression>>(
      e.template get<tensor_to_scalar_scalar_wrapper>().expr());
  return {from_scalar(s.rest), s.number,
          s.symbolic.is_valid() ? from_scalar(s.symbolic) : expr_holder_t{}};
}

namespace tensor_to_scalar_detail {
namespace simplifier {

using t2s_traits = domain_traits<tensor_to_scalar_expression>;
using scalar_traits = domain_traits<scalar_expression>;
using holder_t = expression_holder<tensor_to_scalar_expression>;

// A product without coefficient and with one child is that child; without
// children it is its coefficient.
static holder_t collapse_unit_product(holder_t product) {
  auto const &mul{product.template get<tensor_to_scalar_mul>()};
  if (!mul.coeff().is_valid() && mul.size() == 1)
    return mul.symbol_map().begin()->second;
  if (mul.size() == 0)
    return mul.coeff().is_valid() ? mul.coeff() : t2s_traits::one();
  return product;
}

holder_t multiply(holder_t lhs, holder_t const &rhs) {
  return detail::multiply<t2s_traits>(std::move(lhs), rhs);
}

std::pair<expression_holder<scalar_expression>, holder_t>
scalar_factor(holder_t const &e) {
  if (auto const *n = detail::as<tensor_to_scalar_negative>(e);
      n && !t2s_traits::try_numeric(e)) {
    auto [s, rest] = scalar_factor(n->expr());
    return {s.is_valid() ? -s : scalar_traits::make_constant(-1),
            std::move(rest)};
  }
  auto const *mul = detail::as<tensor_to_scalar_mul>(e);
  if (!mul ||
      (mul->coeff().is_valid() && !t2s_traits::try_numeric(mul->coeff())))
    return {{}, e};
  auto const wrapped =
      std::ranges::find_if(mul->symbol_map(), [](auto const &f) {
        return is_same<tensor_to_scalar_scalar_wrapper>(f.second);
      });
  bool const has_wrapped = wrapped != mul->symbol_map().end();
  if (!mul->coeff().is_valid() && !has_wrapped)
    return {{}, e};
  auto s = scalar_traits::make_constant(
      get_coefficient<t2s_traits>(*mul, scalar_number{1}));
  auto rest{make_expression<tensor_to_scalar_mul>(*mul)};
  auto &terms{rest.template get<tensor_to_scalar_mul>()};
  terms.set_coeff({});
  if (has_wrapped) {
    s = s * wrapped->second.get<tensor_to_scalar_scalar_wrapper>().expr();
    terms.erase_term(wrapped->first);
  }
  return {s, collapse_unit_product(std::move(rest))};
}

} // namespace simplifier
} // namespace tensor_to_scalar_detail
// zero_product is used also where the product form's header is not
// included.
template domain_traits<tensor_to_scalar_expression>::expr_holder_t
detail::zero_product<domain_traits<tensor_to_scalar_expression>>(
    domain_traits<tensor_to_scalar_expression>::expr_holder_t const &,
    domain_traits<tensor_to_scalar_expression>::expr_holder_t const &);

} // namespace numsim::tenscas
