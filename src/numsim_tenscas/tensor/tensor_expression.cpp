#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/tag_invoke.h>
#include <numsim_tenscas/functions.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_tenscas/tensor/operators/tensor/tensor_add.h>
#include <numsim_tenscas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_tenscas/tensor/tensor_domain_traits.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor/tensor_negative.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_zero.h>
#include <numsim_tenscas/tensor/wrappers/inner_product_wrapper.h>
#include <numsim_tenscas/tensor/wrappers/outer_product_wrapper.h>
#include <numsim_tenscas/tensor/wrappers/simple_outer_product.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_operators.h>

#include <limits>

namespace numsim::tenscas {

bool domain_traits<tensor_expression>::has_no_sign(expr_holder_t const &e) {
  if (is_same<tensor_zero>(e))
    return true;
  auto const *scaled = detail::as<tensor_scalar_mul>(e);
  if (!scaled)
    return false;
  using scalar_traits = domain_traits<scalar_expression>;
  auto const v = scalar_traits::try_numeric(scaled->expr_lhs());
  return v ? detail::is_nan(*v)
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
using scalar_traits = domain_traits<scalar_expression>;
using t2s_traits = domain_traits<tensor_to_scalar_expression>;
using tensor_holder_t = expression_holder<tensor_expression>;

// The scalar and tensor-to-scalar factors beside a zero tensor or a zero
// number; an invalid factor is 1.
struct zero_factors {
  expression_holder<scalar_expression> scalar;
  expression_holder<tensor_to_scalar_expression> t2s;

  template <typename Holder> static void times(Holder &a, Holder const &b) {
    a = a.is_valid() ? a * b : b;
  }

  // A zero number adds nothing: the result is zero anyway.
  void take(expression_holder<scalar_expression> const &f) {
    if (auto const v = scalar_traits::try_numeric(f);
        !v || *v != scalar_number{0})
      times(scalar, f);
  }

  void take(expression_holder<tensor_to_scalar_expression> const &f) {
    if (auto const *w = as<tensor_to_scalar_scalar_wrapper>(f))
      take(w->expr());
    else
      times(t2s, f);
  }

  // The factors of t, read through its sign, scalings and tensor-to-scalar
  // factors; a sum gives its sign and numeric content.
  void read(tensor_holder_t t) {
    for (;;) {
      if (auto const *n = as<tensor_negative>(t)) {
        t = n->expr();
      } else if (auto const *m = as<tensor_scalar_mul>(t)) {
        take(m->expr_lhs());
        t = m->expr_rhs();
      } else if (auto const *g = as<tensor_to_scalar_with_tensor_mul>(t)) {
        take(g->expr_rhs());
        t = g->expr_lhs();
      } else if (auto const sum = tensor_detail::simplifier::sum_factor(t)) {
        take(scalar_traits::make_constant(sum->first));
        t = sum->second;
      } else {
        return;
      }
    }
  }

  // Zero times the factors: the NaN tensor where their numbers give NaN,
  // else the zero tensor, of the shape of t.
  [[nodiscard]] tensor_holder_t zero(tensor_holder_t const &t) const {
    std::optional<scalar_number> v;
    if (t2s.is_valid()) {
      auto const all =
          scalar.is_valid() ? t2s_traits::from_scalar(scalar) * t2s : t2s;
      v = t2s_traits::try_numeric(zero_product<t2s_traits>(
          t2s_traits::make_constant(scalar_number{0}), all));
    } else if (scalar.is_valid()) {
      v = scalar_traits::try_numeric(zero_product<scalar_traits>(
          scalar_traits::make_constant(scalar_number{0}), scalar));
    }
    auto result = zero_tensor_like(t);
    return v && is_nan(*v) ? domain_traits<tensor_expression>::nan_form(result)
                           : result;
  }
};

template <typename Factor>
tensor_holder_t zero_times_factor(Factor const &f, tensor_holder_t const &t) {
  zero_factors factors;
  factors.read(t);
  factors.take(f);
  return factors.zero(t);
}

} // namespace

bool is_scaled_zero(tensor_holder_t const &t) {
  for (auto const *e = &t;;) {
    if (auto const *n = as<tensor_negative>(*e))
      e = &n->expr();
    else if (auto const *m = as<tensor_scalar_mul>(*e))
      e = &m->expr_rhs();
    else if (auto const *g = as<tensor_to_scalar_with_tensor_mul>(*e))
      e = &g->expr_lhs();
    else
      return is_same<tensor_zero>(*e);
  }
}

tensor_holder_t zero_times(expression_holder<scalar_expression> const &f,
                           tensor_holder_t const &t) {
  return zero_times_factor(f, t);
}

tensor_holder_t
zero_times(expression_holder<tensor_to_scalar_expression> const &f,
           tensor_holder_t const &t) {
  return zero_times_factor(f, t);
}
} // namespace detail

} // namespace numsim::tenscas
