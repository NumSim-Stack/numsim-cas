#ifndef TENSOR_TO_SCALAR_SUBSTITUTION_H
#define TENSOR_TO_SCALAR_SUBSTITUTION_H

#include <optional>

#include <numsim_tenscas/core/structural_match.h>
#include <numsim_tenscas/core/substitute.h>
#include <numsim_tenscas/scalar/visitors/scalar_substitution.h>
#include <numsim_tenscas/substitution_guard.h>
#include <numsim_tenscas/tensor/visitors/tensor_substitution.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_rebuild_visitor.h>

namespace numsim::tenscas {

// Forward declare t2s tag_invoke overloads.
template <class TargetBase>
expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::substitute_fn,
           std::type_identity<tensor_to_scalar_expression>,
           substitution_context<TargetBase> &,
           expression_holder<tensor_to_scalar_expression> const &);

template <typename TargetBase>
class tensor_to_scalar_substitution final
    : public tensor_to_scalar_rebuild_visitor {
public:
  using target_holder_t = expression_holder<TargetBase>;
  using context_t = substitution_context<TargetBase>;

  // A pass of its own with the structural strategies.
  tensor_to_scalar_substitution(target_holder_t const &old_val,
                                target_holder_t const &new_val)
      : m_own(std::in_place, old_val, new_val,
              structural_match<domain_traits<TargetBase>>()),
        m_ctx(&*m_own) {}

  explicit tensor_to_scalar_substitution(context_t &ctx) : m_ctx(&ctx) {}

  tensor_to_scalar_substitution(tensor_to_scalar_substitution const &) = delete;
  tensor_to_scalar_substitution &
  operator=(tensor_to_scalar_substitution const &) = delete;

  t2s_holder_t apply(t2s_holder_t const &expr) override {
    if (!expr.is_valid())
      return tensor_to_scalar_rebuild_visitor::apply(expr);
    return m_ctx->once(expr, [&]() -> t2s_holder_t {
      if constexpr (std::is_same_v<TargetBase, tensor_to_scalar_expression>) {
        if (auto replaced = m_ctx->replace(
                expr, [this](t2s_holder_t const &rest) { return apply(rest); }))
          return std::move(*replaced);
      }
      return rebuild(expr);
    });
  }

  scalar_holder_t apply_scalar(scalar_holder_t const &expr) override {
    if constexpr (std::is_same_v<TargetBase, scalar_expression>) {
      return substitute(std::type_identity<scalar_expression>{}, *m_ctx, expr);
    } else {
      return expr;
    }
  }

  // Unconditional: a tensor subtree can carry scalar and t2s children, so a
  // needle of any domain may hide inside it.
  tensor_holder_t apply_tensor(tensor_holder_t const &expr) override {
    return substitute(std::type_identity<tensor_expression>{}, *m_ctx, expr);
  }

private:
  std::optional<context_t> m_own;
  context_t *m_ctx;
};

template <class TargetBase>
inline expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::substitute_fn,
           std::type_identity<tensor_to_scalar_expression>,
           substitution_context<TargetBase> &ctx,
           expression_holder<tensor_to_scalar_expression> const &expr) {
  tensor_to_scalar_substitution<TargetBase> visitor(ctx);
  return visitor.apply(expr);
}

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_SUBSTITUTION_H
