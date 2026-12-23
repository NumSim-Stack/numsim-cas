#ifndef TENSOR_SUBSTITUTION_H
#define TENSOR_SUBSTITUTION_H

#include <optional>

#include <numsim_cas/core/structural_match.h>
#include <numsim_cas/core/substitute.h>
#include <numsim_cas/scalar/visitors/scalar_substitution.h>
#include <numsim_cas/substitution_guard.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/visitors/tensor_rebuild_visitor.h>

namespace numsim::cas {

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

  static holder_t scale(scalar_number const &factor, holder_t const &term) {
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

// Forward declare tensor tag_invoke overloads.
template <class TargetBase>
expression_holder<tensor_expression>
tag_invoke(detail::substitute_fn, std::type_identity<tensor_expression>,
           substitution_context<TargetBase> &,
           expression_holder<tensor_expression> const &);

template <typename TargetBase>
class tensor_substitution final : public tensor_rebuild_visitor {
public:
  using target_holder_t = expression_holder<TargetBase>;
  using context_t = substitution_context<TargetBase>;

  // A pass of its own with the structural strategies.
  tensor_substitution(target_holder_t const &old_val,
                      target_holder_t const &new_val)
      : m_own(std::in_place, old_val, new_val,
              structural_match<domain_traits<TargetBase>>()),
        m_ctx(&*m_own) {}

  explicit tensor_substitution(context_t &ctx) : m_ctx(&ctx) {}

  tensor_substitution(tensor_substitution const &) = delete;
  tensor_substitution &operator=(tensor_substitution const &) = delete;

  tensor_holder_t apply(tensor_holder_t const &expr) override {
    if constexpr (std::is_same_v<TargetBase, tensor_expression>) {
      if (expr.is_valid()) {
        if (auto replaced =
                m_ctx->replace(expr, [this](tensor_holder_t const &rest) {
                  return apply(rest);
                }))
          return std::move(*replaced);
      }
    }
    return tensor_rebuild_visitor::apply(expr);
  }

  scalar_holder_t apply_scalar(scalar_holder_t const &expr) override {
    if constexpr (std::is_same_v<TargetBase, scalar_expression>) {
      return substitute(std::type_identity<scalar_expression>{}, *m_ctx, expr);
    } else {
      return expr;
    }
  }

  t2s_holder_t apply_t2s(t2s_holder_t const &expr) override {
    return substitute(std::type_identity<tensor_to_scalar_expression>{}, *m_ctx,
                      expr);
  }

private:
  std::optional<context_t> m_own;
  context_t *m_ctx;
};

template <class TargetBase>
inline expression_holder<tensor_expression>
tag_invoke(detail::substitute_fn, std::type_identity<tensor_expression>,
           substitution_context<TargetBase> &ctx,
           expression_holder<tensor_expression> const &expr) {
  tensor_substitution<TargetBase> visitor(ctx);
  return visitor.apply(expr);
}

} // namespace numsim::cas

#endif // TENSOR_SUBSTITUTION_H
