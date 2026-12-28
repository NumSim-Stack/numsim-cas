#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/tag_invoke.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_cas/tensor/operators/tensor/tensor_add.h>
#include <numsim_cas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_negative.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_zero.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <limits>

namespace numsim::cas {

bool domain_traits<tensor_expression>::has_no_sign(expr_holder_t const &e) {
  // the zero tensor beside tensor-to-scalar factors is a kept zero
  if (auto const *g = detail::as<tensor_to_scalar_with_tensor_mul>(e))
    return is_same<tensor_zero>(g->expr_lhs());
  auto const *scaled = detail::as<tensor_scalar_mul>(e);
  if (!scaled)
    return false;
  // s times the zero tensor is a kept zero
  if (is_same<tensor_zero>(scaled->expr_rhs()))
    return true;
  using scalar_traits = domain_traits<scalar_expression>;
  auto const v = scalar_traits::try_numeric(scaled->expr_lhs());
  return v ? detail::is_nan(*v) || *v == scalar_number{0}
           : detail::has_no_sign<scalar_traits>(scaled->expr_lhs());
}

expression_holder<tensor_expression>
domain_traits<tensor_expression>::nan_form(expr_holder_t const &like) {
  return make_expression<tensor_scalar_mul>(
      domain_traits<scalar_expression>::make_constant(
          scalar_number{std::numeric_limits<double>::quiet_NaN()}),
      make_expression<tensor_zero>(like.get().dim(), like.get().rank()));
}

bool domain_traits<tensor_expression>::is_nan_form(expr_holder_t const &e) {
  auto const *scaled = detail::as<tensor_scalar_mul>(e);
  if (!scaled || !is_same<tensor_zero>(scaled->expr_rhs()))
    return false;
  auto const v =
      domain_traits<scalar_expression>::try_numeric(scaled->expr_lhs());
  return v && detail::is_nan(*v);
}

expression_holder<tensor_expression>
tag_invoke(detail::neg_fn, std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &e) {
  if (is_same<tensor_zero>(e))
    return e;

  // -(-x) = x
  if (is_same<tensor_negative>(e)) {
    return e.get<tensor_negative>().expr();
  }

  // a sum is stored flat: -S flips each term
  if (is_same<tensor_add>(e))
    return detail::negate_terms(e.get<tensor_add>());

  if (domain_traits<tensor_expression>::has_no_sign(e))
    return e;

  return make_expression<tensor_negative>(e);
}

namespace detail {
namespace {
expression_holder<tensor_expression>
times_zero_term(expression_holder<tensor_to_scalar_expression> const &f,
                expression_holder<tensor_expression> t) {
  using t2s_traits = domain_traits<tensor_to_scalar_expression>;
  if (auto const *n = as<tensor_negative>(t))
    t = n->expr();
  if (auto const *m = as<tensor_scalar_mul>(t))
    return zero_tensor_times<t2s_traits>(
        t2s_traits::from_scalar(m->expr_lhs()) * f, m->expr_rhs(),
        t2s_beside_zero);
  auto const &g = t.get<tensor_to_scalar_with_tensor_mul>();
  return zero_tensor_times<t2s_traits>(g.expr_rhs() * f, g.expr_lhs(),
                                       t2s_beside_zero);
}
} // namespace

expression_holder<tensor_expression>
zero_term_times(expression_holder<scalar_expression> const &f,
                expression_holder<tensor_expression> t) {
  if (auto const *n = as<tensor_negative>(t))
    t = n->expr();
  if (auto const *m = as<tensor_scalar_mul>(t))
    return zero_tensor_times<domain_traits<scalar_expression>>(
        f * m->expr_lhs(), m->expr_rhs(), [](auto factors, auto zero) {
          return make_expression<tensor_scalar_mul>(std::move(factors),
                                                    std::move(zero));
        });
  return times_zero_term(
      domain_traits<tensor_to_scalar_expression>::from_scalar(f), t);
}

expression_holder<tensor_expression>
unsigned_sum(expression_holder<tensor_expression> const &t) {
  if (!is_same<tensor_add>(t))
    return t;
  auto scaled =
      domain_traits<scalar_expression>::make_constant(scalar_number{2}) * t;
  if (auto const *n = as<tensor_negative>(scaled))
    scaled = n->expr();
  if (auto const *m = as<tensor_scalar_mul>(scaled);
      m && is_same<tensor_add>(m->expr_rhs()))
    return m->expr_rhs();
  return t;
}

expression_holder<tensor_expression>
zero_term_times(expression_holder<tensor_to_scalar_expression> const &f,
                expression_holder<tensor_expression> t) {
  return times_zero_term(f, std::move(t));
}
} // namespace detail

} // namespace numsim::cas
