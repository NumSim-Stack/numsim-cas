#ifndef TENSOR_DOMAIN_TRAITS_H
#define TENSOR_DOMAIN_TRAITS_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/domain_traits.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_fact_inference.h>
#include <optional>

namespace numsim::tenscas {

namespace tensor_rules {
struct projector_pair;
}

template <> struct domain_traits<tensor_expression> {
  using expression_type = tensor_expression;
  using expr_holder_t = expression_holder<tensor_expression>;
  using add_type = tensor_add;
  using mul_type = void; // tensor_scalar_mul is not n_ary_tree-based
  using negative_type = tensor_negative;
  using zero_type = tensor_zero;
  using one_type = void;      // no generic tensor one
  using constant_type = void; // no tensor constant type
  using pow_type = tensor_pow;
  using symbol_type = tensor;
  using visitable_t = tensor_visitable_t;
  using visitor_return_expr_t = tensor_visitor_return_expr_t;
  // The rule of a sum on two projector contractions.
  using projector_pair_rule = tensor_rules::projector_pair;

  static expr_holder_t zero(expr_holder_t const &ref) {
    return make_expression<tensor_zero>(ref.get().dim(), ref.get().rank());
  }

  static std::optional<scalar_number> try_numeric(expr_holder_t const &) {
    return std::nullopt;
  }

  // A tensor with an inverse wherever it is defined: positive definite,
  // orthogonal, or itself an inverse.
  static bool invertible(expr_holder_t const &e) {
    auto const &a = tensor_facts(e).algebra;
    return is_same<tensor_inv>(e) || a.contains(positive_definite{}) ||
           a.contains(orthogonal{}) || a.contains(proper_rotation{}) ||
           a.contains(improper_rotation{});
  }

  // Whether e is its own negation: s*T for a NaN or zero s or one without a
  // sign, and the zero tensor.
  static bool has_no_sign(expr_holder_t const &e);

  // The NaN of a shape: nan times the zero tensor. A NaN coefficient takes
  // its tensor with it and keeps only the shape, as nan*x is nan.
  static expr_holder_t nan_form(expr_holder_t const &like);
  static bool is_nan_form(expr_holder_t const &e);
};

static_assert(basic_expression_domain<tensor_expression>);

} // namespace numsim::tenscas

// Scaled tensor terms for structural matching.
#include <numsim_tenscas/tensor/tensor_term_scaling.h>

#endif // TENSOR_DOMAIN_TRAITS_H
