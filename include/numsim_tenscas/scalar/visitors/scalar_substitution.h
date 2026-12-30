#ifndef SCALAR_SUBSTITUTION_H
#define SCALAR_SUBSTITUTION_H

#include <optional>

#include <numsim_tenscas/core/structural_match.h>
#include <numsim_tenscas/core/substitute.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/visitors/scalar_rebuild_visitor.h>
#include <numsim_tenscas/substitution_guard.h>

namespace numsim::tenscas {

// Forward declare the tag_invoke overload for scalar/scalar substitution.
expression_holder<scalar_expression>
tag_invoke(detail::substitute_fn, std::type_identity<scalar_expression>,
           substitution_context<scalar_expression> &,
           expression_holder<scalar_expression> const &);

class scalar_substitution final : public scalar_rebuild_visitor {
public:
  using context_t = substitution_context<scalar_expression>;

  // A pass of its own with the structural strategies.
  scalar_substitution(expr_holder_t const &old_val,
                      expr_holder_t const &new_val)
      : m_own(std::in_place, old_val, new_val,
              structural_match<domain_traits<scalar_expression>>()),
        m_ctx(&*m_own) {}

  explicit scalar_substitution(context_t &ctx) : m_ctx(&ctx) {}

  scalar_substitution(scalar_substitution const &) = delete;
  scalar_substitution &operator=(scalar_substitution const &) = delete;

  expr_holder_t apply(expr_holder_t const &expr) override {
    if (!expr.is_valid())
      return scalar_rebuild_visitor::apply(expr);
    return m_ctx->once(expr, [&]() -> expr_holder_t {
      if (auto replaced = m_ctx->replace(
              expr, [this](expr_holder_t const &rest) { return apply(rest); }))
        return std::move(*replaced);
      return rebuild(expr);
    });
  }

private:
  std::optional<context_t> m_own;
  context_t *m_ctx;
};

inline expression_holder<scalar_expression>
tag_invoke(detail::substitute_fn, std::type_identity<scalar_expression>,
           substitution_context<scalar_expression> &ctx,
           expression_holder<scalar_expression> const &expr) {
  scalar_substitution visitor(ctx);
  return visitor.apply(expr);
}

} // namespace numsim::tenscas

#endif // SCALAR_SUBSTITUTION_H
