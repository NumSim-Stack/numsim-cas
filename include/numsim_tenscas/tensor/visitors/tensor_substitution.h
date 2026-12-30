#ifndef TENSOR_SUBSTITUTION_H
#define TENSOR_SUBSTITUTION_H

#include <optional>

#include <numsim_tenscas/core/structural_match.h>
#include <numsim_tenscas/core/substitute.h>
#include <numsim_tenscas/scalar/visitors/scalar_substitution.h>
#include <numsim_tenscas/substitution_guard.h>
#include <numsim_tenscas/tensor/tensor_domain_traits.h>
#include <numsim_tenscas/tensor/visitors/tensor_rebuild_visitor.h>

namespace numsim::tenscas {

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
    if (!expr.is_valid())
      return tensor_rebuild_visitor::apply(expr);
    return m_ctx->once(expr, [&]() -> tensor_holder_t {
      if constexpr (std::is_same_v<TargetBase, tensor_expression>) {
        if (auto replaced =
                m_ctx->replace(expr, [this](tensor_holder_t const &rest) {
                  return apply(rest);
                }))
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

} // namespace numsim::tenscas

#endif // TENSOR_SUBSTITUTION_H
