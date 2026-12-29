#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/simplifier/sum_form.h>
#include <numsim_cas/core/tag_invoke.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_add.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_negative.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
#include <numsim_cas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_assumption_inference.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_expression.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <ranges>
#include <vector>

namespace numsim::cas {

std::optional<expression_holder<tensor_to_scalar_expression>>
domain_traits<tensor_to_scalar_expression>::negated_core(
    expr_holder_t const &e) {
  if (is_same<tensor_to_scalar_negative>(e))
    return e.get<tensor_to_scalar_negative>().expr();
  if (is_same<tensor_to_scalar_scalar_wrapper>(e)) {
    auto const &s{e.get<tensor_to_scalar_scalar_wrapper>().expr()};
    // a wrapped scalar sum is signed as the scalar sum is, so w(S) and
    // w(-S) read as opposites
    if (auto const u =
            detail::unsigned_operand<domain_traits<scalar_expression>>(s))
      return from_scalar(*u);
  }
  return std::nullopt;
}

expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::neg_fn, std::type_identity<tensor_to_scalar_expression>,
           expression_holder<tensor_to_scalar_expression> const &e) {
  if (is_same<tensor_to_scalar_zero>(e))
    return make_expression<tensor_to_scalar_zero>();

  // -(-x) = x — preserves x's existing assumptions automatically.
  if (is_same<tensor_to_scalar_negative>(e)) {
    return e.get<tensor_to_scalar_negative>().expr();
  }

  // -1 is the canonical constant, like every other number
  if (is_same<tensor_to_scalar_one>(e))
    return domain_traits<tensor_to_scalar_expression>::make_constant(
        scalar_number{-1});

  // -w(s) = w(-s): a negative wrapper and a wrapped negative are the same
  // value; normalize to one shape so identity checks agree (round-7 review).
  if (is_same<tensor_to_scalar_scalar_wrapper>(e)) {
    return domain_traits<tensor_to_scalar_expression>::from_scalar(
        -e.get<tensor_to_scalar_scalar_wrapper>().expr());
  }

  if (detail::has_no_sign<domain_traits<tensor_to_scalar_expression>>(e))
    return e;

  // a sum is stored flat: -S flips each term
  auto result = is_same<tensor_to_scalar_add>(e)
                    ? detail::negate_terms(e.get<tensor_to_scalar_add>())
                    : make_expression<tensor_to_scalar_negative>(e);
  // stored for direct reads of the facts
  infer_assumptions(result);
  return result;
}

expression_holder<scalar_expression>
domain_traits<tensor_to_scalar_expression>::inner_product(
    expression_holder<scalar_expression> const &s,
    expression_holder<scalar_expression> const &t) {
  return s * t;
}

expression_holder<tensor_to_scalar_expression>
domain_traits<tensor_to_scalar_expression>::zero_carriers(
    expression_holder<tensor_to_scalar_expression> const &w) {
  auto const kept =
      get_scalar_zero() * w.get<tensor_to_scalar_scalar_wrapper>().expr();
  auto const *mul = detail::as<scalar_mul>(kept);
  if (!mul || !domain_traits<scalar_expression>::try_numeric(mul->coeff()))
    return w;
  if (mul->size() == 1)
    return make_expression<tensor_to_scalar_scalar_wrapper>(
        mul->symbol_map().begin()->second);
  auto factors = make_expression<scalar_mul>(*mul);
  factors.get<scalar_mul>().set_coeff({});
  return make_expression<tensor_to_scalar_scalar_wrapper>(std::move(factors));
}

expression_holder<tensor_to_scalar_expression>
domain_traits<tensor_to_scalar_expression>::wrapped_zero(
    scalar_number const &zero,
    expression_holder<tensor_to_scalar_expression> const &w) {
  return from_scalar(make_scalar_constant(zero) *
                     w.get<tensor_to_scalar_scalar_wrapper>().expr());
}

bool domain_traits<tensor_to_scalar_expression>::wraps_kept_zero(
    expression_holder<tensor_to_scalar_expression> const &w) {
  return detail::is_kept_zero<domain_traits<scalar_expression>>(
      w.get<tensor_to_scalar_scalar_wrapper>().expr());
}

std::vector<expression_holder<tensor_to_scalar_expression>>
domain_traits<tensor_to_scalar_expression>::wrapped_factors(
    expression_holder<tensor_to_scalar_expression> const &w) {
  auto const &s = w.get<tensor_to_scalar_scalar_wrapper>().expr();
  auto const *mul = detail::as<scalar_mul>(s);
  if (!mul)
    return {w};
  std::vector<expression_holder<tensor_to_scalar_expression>> out;
  for (auto const &f : mul->symbol_map() | std::views::values)
    out.push_back(make_expression<tensor_to_scalar_scalar_wrapper>(f));
  return out;
}

namespace tensor_to_scalar_detail::simplifier {

expression_holder<tensor_to_scalar_expression>
add_terms(expression_holder<tensor_to_scalar_expression> &&lhs,
          expression_holder<tensor_to_scalar_expression> const &rhs) {
  return detail::add_terms<domain_traits<tensor_to_scalar_expression>>(
      std::move(lhs), rhs);
}

expression_holder<tensor_to_scalar_expression>
sub_terms(expression_holder<tensor_to_scalar_expression> &&lhs,
          expression_holder<tensor_to_scalar_expression> const &rhs) {
  return detail::sub_terms<domain_traits<tensor_to_scalar_expression>>(
      std::move(lhs), rhs);
}

expression_holder<scalar_expression>
wrapped_scalar(expression_holder<tensor_to_scalar_expression> const &e) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  if (auto const v = traits::try_numeric(e))
    return traits::inner_traits::make_constant(*v);
  if (is_same<tensor_to_scalar_scalar_wrapper>(e))
    return e.template get<tensor_to_scalar_scalar_wrapper>().expr();
  return {};
}

std::optional<expression_holder<tensor_to_scalar_expression>>
wrapped_power(expression_holder<tensor_to_scalar_expression> const &lhs,
              expression_holder<tensor_to_scalar_expression> const &rhs) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  auto const base = wrapped_scalar(lhs);
  auto const exponent = wrapped_scalar(rhs);
  if (!base.is_valid() || !exponent.is_valid())
    return std::nullopt;
  return traits::from_scalar(pow(base, exponent));
}

} // namespace tensor_to_scalar_detail::simplifier

} // namespace numsim::cas
