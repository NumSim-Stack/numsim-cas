#ifndef SCALAR_DOMAIN_TRAITS_H
#define SCALAR_DOMAIN_TRAITS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/definedness.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_constant_recognition.h>
#include <numsim_cas/scalar/scalar_function_domains.h>
#include <numsim_cas/scalar/scalar_globals.h>
#include <optional>

namespace numsim::cas {

template <> struct domain_traits<scalar_expression> {
  using expression_type = scalar_expression;
  using expr_holder_t = expression_holder<scalar_expression>;
  using add_type = scalar_add;
  using mul_type = scalar_mul;
  using negative_type = scalar_negative;
  using zero_type = scalar_zero;
  using one_type = scalar_one;
  using constant_type = scalar_constant;
  using pow_type = scalar_pow;
  using exp_type = scalar_exp;
  using log_type = scalar_log;
  using sqrt_type = scalar_sqrt;
  using sin_type = scalar_sin;
  using cos_type = scalar_cos;
  using tan_type = scalar_tan;
  using asin_type = scalar_asin;
  using acos_type = scalar_acos;
  using atan_type = scalar_atan;
  using sinh_type = scalar_sinh;
  using cosh_type = scalar_cosh;
  using tanh_type = scalar_tanh;
  using asinh_type = scalar_asinh;
  using acosh_type = scalar_acosh;
  using atanh_type = scalar_atanh;
  using hypot1_type = scalar_hypot1;
  using abs_type = scalar_abs;
  using sign_type = scalar_sign;
  using function_table = scalar_function_table;
  using symbol_type = scalar;
  using visitable_t = scalar_visitable_t;
  using visitor_return_expr_t = scalar_visitor_return_expr_t;
  static expr_holder_t zero() { return get_scalar_zero(); }
  static expr_holder_t zero(expr_holder_t const &) { return zero(); }
  static expr_holder_t one() { return get_scalar_one(); }

  static bool power_exponents_compose(expr_holder_t const &base,
                                      expr_holder_t const &inner,
                                      expr_holder_t const &outer);

  // Sign facts of an expression, from its assumptions.
  static bool nonnegative(expr_holder_t const &base);
  static bool positive(expr_holder_t const &e);
  static bool negative(expr_holder_t const &e);
  static bool integer(expr_holder_t const &e);
  static bool nonpositive(expr_holder_t const &e);
  static bool nonzero(expr_holder_t const &e);

  // Whether an expression has a value at every point of its symbols.
  static bool defined(expr_holder_t const &e);
  // Whether a fold that drops an operand needs it defined (may_drop); off, a
  // fold keeps only an operand that holds an inf or NaN number.
  static constexpr bool drop_needs_defined = false;
  // Besides sums, products, powers and functions: the nodes defined_everywhere
  // follows. Named expressions are not followed.
  using defined_nodes = type_list<
      detail::defined_leaf<scalar>, detail::defined_where<scalar_lt>,
      detail::defined_where<scalar_gt>, detail::defined_where<scalar_le>,
      detail::defined_where<scalar_ge>, detail::defined_where<scalar_eq>,
      detail::defined_where<scalar_ne>, detail::defined_where<scalar_max>,
      detail::defined_where<scalar_min>,
      detail::defined_where<scalar_if_then_else>>;

  // A comparison, whose value is 0 or 1.
  static bool indicator(expr_holder_t const &e);

  static std::optional<scalar_number> try_numeric(expr_holder_t const &expr) {
    return detail::try_extract_scalar_number(expr);
  }

  static expr_holder_t make_constant(scalar_number const &value) {
    return detail::tag_invoke(detail::make_constant_fn{},
                              std::type_identity<scalar_expression>{}, value);
  }
};

static_assert(arithmetic_expression_domain<scalar_expression>);

} // namespace numsim::cas

#endif // SCALAR_DOMAIN_TRAITS_H
