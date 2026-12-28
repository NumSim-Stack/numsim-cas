#ifndef TENSOR_TO_SCALAR_DOMAIN_TRAITS_H
#define TENSOR_TO_SCALAR_DOMAIN_TRAITS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/definedness.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_definitions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_function_domains.h>
#include <optional>
#include <tuple>
#include <vector>

namespace numsim::cas {

template <> struct domain_traits<tensor_to_scalar_expression> {
  using expression_type = tensor_to_scalar_expression;
  using expr_holder_t = expression_holder<tensor_to_scalar_expression>;
  using add_type = tensor_to_scalar_add;
  using mul_type = tensor_to_scalar_mul;
  using negative_type = tensor_to_scalar_negative;
  using zero_type = tensor_to_scalar_zero;
  using one_type = tensor_to_scalar_one;
  using constant_type = tensor_to_scalar_scalar_wrapper;
  using pow_type = tensor_to_scalar_pow;
  using exp_type = tensor_to_scalar_exp;
  using log_type = tensor_to_scalar_log;
  using sqrt_type = tensor_to_scalar_sqrt;
  using sinh_type = tensor_to_scalar_sinh;
  using cosh_type = tensor_to_scalar_cosh;
  using tanh_type = tensor_to_scalar_tanh;
  using asinh_type = tensor_to_scalar_asinh;
  using acosh_type = tensor_to_scalar_acosh;
  using atanh_type = tensor_to_scalar_atanh;
  using hypot1_type = tensor_to_scalar_hypot1;
  using function_table = tensor_to_scalar_function_table;
  using symbol_type = void; // no single symbol type
  // The domain of the scalars a constant_type node wraps.
  using inner_traits = domain_traits<scalar_expression>;
  using visitable_t = tensor_to_scalar_visitable_t;
  using visitor_return_expr_t = tensor_to_scalar_visitor_return_expr_t;
  static expr_holder_t zero() {
    return make_expression<tensor_to_scalar_zero>();
  }
  static expr_holder_t zero(expr_holder_t const &) { return zero(); }
  static expr_holder_t one() { return make_expression<tensor_to_scalar_one>(); }

  // Sign facts of an expression, inferred on query (infer_assumptions).
  static bool nonnegative(expr_holder_t const &base);
  static bool positive(expr_holder_t const &e);
  static bool nonzero(expr_holder_t const &e);
  static bool integer(expr_holder_t const &e);
  // The parts of a wrapped scalar exponent (detail::split_exponent).
  static std::tuple<expr_holder_t, scalar_number, expr_holder_t>
  split_wrapped_exponent(expr_holder_t const &e);

  // Whether an expression has a value at every point of its symbols.
  static bool defined(expr_holder_t const &e);
  // Besides sums, products, powers and functions: the nodes defined_everywhere
  // follows. Eigenvalues and divided differences are not.
  using defined_nodes = type_list<
      detail::defined_where<tensor_trace>, detail::defined_where<tensor_dot>,
      detail::defined_where<tensor_det>, detail::defined_where<tensor_norm>,
      detail::defined_where<tensor_inner_product_to_scalar>,
      detail::defined_where<tensor_to_scalar_scalar_wrapper>,
      detail::defined_where<tensor_to_scalar_if_then_else>>;

  // A term without its outer sign, for the sign rule of a sum: -u gives u,
  // and a wrapped negative w(-s) gives w(s).
  static std::optional<expr_holder_t> negated_core(expr_holder_t const &e);

  // s * t of two wrapped scalars, for the product of the domain. Out of
  // line: the scalar operators are not visible in the core headers.
  static expression_holder<scalar_expression>
  inner_product(expression_holder<scalar_expression> const &s,
                expression_holder<scalar_expression> const &t);

  // What a zero keeps beside the wrapped scalar w(s), wrapped again:
  // w(pow(x,2)/x) leaves w(1/x). Out of line, as inner_product.
  static expr_holder_t zero_carriers(expr_holder_t const &w);
  // zero*w(s) as the wrapped scalar w(zero*s), the one form of a product of
  // a number and a wrapped scalar.
  static expr_holder_t wrapped_zero(scalar_number const &zero,
                                    expr_holder_t const &w);
  // Whether w wraps a kept zero 0*s, and the factors of the wrapped scalar,
  // each wrapped: w(x*y) gives w(x) and w(y). For the kept zeros of a sum.
  static bool wraps_kept_zero(expr_holder_t const &w);
  static std::vector<expr_holder_t> wrapped_factors(expr_holder_t const &w);

  // The powers of a number or of a wrapped scalar do not merge in a product:
  // pow(-2,tr(A))*pow(-2,det(A)) is not pow(-2,tr(A)+det(A)), which has a
  // value where the two factors have none.
  static constexpr bool keeps_constant_powers_apart = true;

  static std::optional<scalar_number> try_numeric(expr_holder_t const &expr) {
    if (!expr.is_valid())
      return std::nullopt;
    if (is_same<tensor_to_scalar_zero>(expr))
      return scalar_number{0};
    if (is_same<tensor_to_scalar_one>(expr))
      return scalar_number{1};
    if (is_same<tensor_to_scalar_scalar_wrapper>(expr)) {
      return domain_traits<scalar_expression>::try_numeric(
          expr.template get<tensor_to_scalar_scalar_wrapper>().expr());
    }
    if (is_same<tensor_to_scalar_negative>(expr)) {
      auto inner =
          try_numeric(expr.template get<tensor_to_scalar_negative>().expr());
      if (inner)
        return -(*inner);
    }
    return std::nullopt;
  }

  // Canonical constant, parallel to the scalar domain: 0 and 1 are the t2s
  // singletons, every other number wraps the canonical scalar constant.
  static expr_holder_t make_constant(scalar_number const &value) {
    if (is_exact(value) && value == scalar_number{0})
      return zero();
    if (is_one(value))
      return one();
    return make_expression<tensor_to_scalar_scalar_wrapper>(
        detail::tag_invoke(detail::make_constant_fn{},
                           std::type_identity<scalar_expression>{}, value));
  }

  // Scalar as a t2s expression: numbers take the canonical constant form,
  // symbolic scalars are wrapped.
  static expr_holder_t from_scalar(expression_holder<scalar_expression> s) {
    if (auto const v = domain_traits<scalar_expression>::try_numeric(s))
      return make_constant(*v);
    return make_expression<tensor_to_scalar_scalar_wrapper>(std::move(s));
  }
};

static_assert(arithmetic_expression_domain<tensor_to_scalar_expression>);

} // namespace numsim::cas

#endif // TENSOR_TO_SCALAR_DOMAIN_TRAITS_H
