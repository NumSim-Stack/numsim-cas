#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/tag_invoke.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_add.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_negative.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/operators/tensor_to_scalar_add.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_expression.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>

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

  // #260 — capture operand sign before building the node, then flip it.
  const auto operand_tags = positivity::read(e);
  // a sum is stored flat: -S flips each term
  auto result = is_same<tensor_to_scalar_add>(e)
                    ? detail::negate_terms(e.get<tensor_to_scalar_add>())
                    : make_expression<tensor_to_scalar_negative>(e);
  positivity::propagate_neg(operand_tags, result);
  return result;
}

} // namespace numsim::cas
