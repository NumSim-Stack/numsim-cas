#ifndef TENSOR_TERM_SCALING_H
#define TENSOR_TERM_SCALING_H

#include <cstdint>
#include <optional>

#include <numsim_tenscas/core/term_scaling.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/tensor/tensor_domain_traits.h>

namespace numsim::tenscas {

// A scaled tensor term is tensor_scalar_mul, not an n-ary product.
template <> struct term_scaling<domain_traits<tensor_expression>> {
  using holder_t = expression_holder<tensor_expression>;

  static std::optional<scalar_number> coefficient(holder_t const &term) {
    if (is_same<tensor_scalar_mul>(term)) {
      auto const &factor = term.get<tensor_scalar_mul>().expr_lhs();
      if (auto value = detail::exact_value(factor))
        return value;
      if (domain_traits<scalar_expression>::try_numeric(factor))
        return std::nullopt;
    }
    return scalar_number{std::int64_t{1}};
  }

  // A template, so that the scalar-times-tensor operator, declared after the
  // traits, is looked up where it is used.
  template <class Holder = holder_t>
  static Holder scale(scalar_number const &factor, Holder const &term) {
    return domain_traits<scalar_expression>::make_constant(factor) * term;
  }

  static bool same_base(holder_t const &a, holder_t const &b) {
    return unscaled(a) == unscaled(b);
  }

private:
  static holder_t const &unscaled(holder_t const &term) {
    if (is_same<tensor_scalar_mul>(term)) {
      auto const &mul = term.get<tensor_scalar_mul>();
      if (domain_traits<scalar_expression>::try_numeric(mul.expr_lhs()))
        return mul.expr_rhs();
    }
    return term;
  }
};

} // namespace numsim::tenscas

#endif // TENSOR_TERM_SCALING_H
