#ifndef TENSOR_DOMAIN_TRAITS_H
#define TENSOR_DOMAIN_TRAITS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/definedness.h>
#include <numsim_cas/core/domain_traits.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_fact_inference.h>
#include <optional>

namespace numsim::cas {

namespace tensor_rules {
struct projector_pair;
}

namespace detail {
// exp(A) has a value wherever A has one; log(A) and sqrt(A) need the
// eigenvalues of A in their domains, which a positive definite A gives.
struct defined_isotropic : defined_where<tensor_isotropic_function> {
  static bool admits(auto const &f) {
    return f.kind() == isotropic_kind::exp ||
           tensor_facts(f.expr()).algebra.contains(positive_definite{});
  }
};
} // namespace detail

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
  // sign, and s times the zero tensor (a kept zero).
  static bool has_no_sign(expr_holder_t const &e);

  // The NaN of a shape: nan times the zero tensor. A NaN coefficient takes
  // its tensor with it and keeps only the shape, as nan*x is nan.
  static expr_holder_t nan_form(expr_holder_t const &like);
  static bool is_nan_form(expr_holder_t const &e);

  // Whether an expression has a value at every point of its symbols.
  static bool defined(expr_holder_t const &e);
  // Whether a fold that drops an operand needs it defined (may_drop); off, a
  // fold keeps only an operand that holds an inf or NaN number.
  static constexpr bool drop_needs_defined = false;
  // Besides sums and powers: the nodes defined_everywhere follows. Spectral
  // and spectral-guard nodes are not: E_i(A) has no unique value where
  // eigenvalues of A coincide. log(A), sqrt(A) need a positive definite A.
  using defined_nodes =
      type_list<detail::defined_leaf<tensor>, detail::defined_leaf<tensor_zero>,
                detail::defined_leaf<tensor_projector>,
                detail::defined_leaf<identity_tensor>,
                detail::defined_leaf<levi_civita_tensor>,
                detail::defined_where<tensor_mul>,
                detail::defined_where<tensor_negative>,
                detail::defined_where<inner_product_wrapper>,
                detail::defined_where<permute_indices_wrapper>,
                detail::defined_where<outer_product_wrapper>,
                detail::defined_where<simple_outer_product>,
                detail::defined_where<tensor_scalar_mul>,
                detail::defined_where<tensor_to_scalar_with_tensor_mul>,
                detail::defined_isotropic, detail::defined_where<tensor_cof>,
                detail::defined_where<tensor_if_then_else_scalar>,
                detail::defined_where<tensor_if_then_else_t2s>,
                detail::defined_where<tensor_inv,
                                      detail::needs<detail::fact_invertible>>>;
};

static_assert(basic_expression_domain<tensor_expression>);

} // namespace numsim::cas

// Scaled tensor terms for structural matching.
#include <numsim_cas/tensor/tensor_term_scaling.h>

#endif // TENSOR_DOMAIN_TRAITS_H
