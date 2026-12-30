#ifndef SUBSTITUTE_H
#define SUBSTITUTE_H

#include <cstddef>
#include <type_traits>
#include <utility>

#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/match_strategy.h>
#include <numsim_tenscas/core/structural_match.h>
#include <numsim_tenscas/core/tag_invoke.h>
#include <numsim_tenscas/numsim_tenscas_forward.h>

namespace numsim::tenscas {

// substitute(expr, old, new, exact_match) replaces whole nodes only.
struct exact_match_t {
  explicit constexpr exact_match_t() = default;
};
inline constexpr exact_match_t exact_match{};

// The substituted expression and the number of occurrences replaced; a
// count of 0 means the pattern did not occur.
template <class Base> struct substitution_result {
  expression_holder<Base> expr;
  std::size_t count{0};
};

} // namespace numsim::tenscas

namespace numsim::tenscas::detail {

// Domains that attach assumptions to symbols overload this for their holder
// type (found by ADL); this fallback covers the rest.
template <class TargetBase>
inline void validate_substitution(expression_holder<TargetBase> const &,
                                  expression_holder<TargetBase> const &) {}

struct substitute_fn {
  // one pass with a given context; the substitution visitors use it to
  // recurse into children of another domain
  template <class ExprBase, class TargetBase>
  auto operator()(std::type_identity<ExprBase>,
                  substitution_context<TargetBase> &ctx,
                  expression_holder<ExprBase> const &expr) const
      -> tag_invoke_result_t<substitute_fn, std::type_identity<ExprBase>,
                             substitution_context<TargetBase> &,
                             expression_holder<ExprBase> const &>
  requires tag_invocable<substitute_fn, std::type_identity<ExprBase>,
                         substitution_context<TargetBase> &,
                         expression_holder<ExprBase> const &>
  {
    require_valid("substitute", expr, ctx.old_value(), ctx.new_value());
    return tag_invoke(*this, std::type_identity<ExprBase>{}, ctx, expr);
  }

  // explicit typed call — skips the assumption check
  template <class ExprBase, class TargetBase>
  auto operator()(std::type_identity<ExprBase>, std::type_identity<TargetBase>,
                  expression_holder<ExprBase> const &expr,
                  expression_holder<TargetBase> const &old_val,
                  expression_holder<TargetBase> const &new_val) const
      -> decltype((*this)(std::type_identity<ExprBase>{},
                          std::declval<substitution_context<TargetBase> &>(),
                          expr)) {
    substitution_context<TargetBase> ctx(
        old_val, new_val, structural_match<domain_traits<TargetBase>>());
    return (*this)(std::type_identity<ExprBase>{}, ctx, expr);
  }

  // ergonomic call: substitute(expr, old, new) — the public entry, which
  // rejects a replacement that does not carry the assumptions of the
  // pattern it replaces (substitution_guard.h)
  template <class ExprBase, class TargetBase>
  auto operator()(expression_holder<ExprBase> const &expr,
                  expression_holder<TargetBase> const &old_val,
                  expression_holder<TargetBase> const &new_val) const
      -> decltype((*this)(std::type_identity<ExprBase>{},
                          std::type_identity<TargetBase>{}, expr, old_val,
                          new_val)) {
    validate_substitution(old_val, new_val);
    return (*this)(std::type_identity<ExprBase>{},
                   std::type_identity<TargetBase>{}, expr, old_val, new_val);
  }

  // whole nodes only
  template <class ExprBase, class TargetBase>
  auto operator()(expression_holder<ExprBase> const &expr,
                  expression_holder<TargetBase> const &old_val,
                  expression_holder<TargetBase> const &new_val,
                  exact_match_t) const
      -> decltype((*this)(std::type_identity<ExprBase>{},
                          std::declval<substitution_context<TargetBase> &>(),
                          expr)) {
    return (*this)(expr, old_val, new_val,
                   exact_match_strategy<domain_traits<TargetBase>>());
  }

  // with a strategy of the caller's
  template <class ExprBase, class TargetBase>
  auto operator()(
      expression_holder<ExprBase> const &expr,
      expression_holder<TargetBase> const &old_val,
      expression_holder<TargetBase> const &new_val,
      std::type_identity_t<match_strategy<domain_traits<TargetBase>>> const
          &strategy) const
      -> decltype((*this)(std::type_identity<ExprBase>{},
                          std::declval<substitution_context<TargetBase> &>(),
                          expr)) {
    validate_substitution(old_val, new_val);
    substitution_context<TargetBase> ctx(old_val, new_val, strategy);
    return (*this)(std::type_identity<ExprBase>{}, ctx, expr);
  }
};

// substitute, also reporting how many occurrences were replaced
struct substitute_counted_fn {
  template <class ExprBase, class TargetBase>
  substitution_result<ExprBase>
  operator()(expression_holder<ExprBase> const &expr,
             expression_holder<TargetBase> const &old_val,
             expression_holder<TargetBase> const &new_val) const {
    return run(expr, old_val, new_val,
               structural_match<domain_traits<TargetBase>>());
  }

  template <class ExprBase, class TargetBase>
  substitution_result<ExprBase>
  operator()(expression_holder<ExprBase> const &expr,
             expression_holder<TargetBase> const &old_val,
             expression_holder<TargetBase> const &new_val,
             exact_match_t) const {
    return run(expr, old_val, new_val,
               exact_match_strategy<domain_traits<TargetBase>>());
  }

  template <class ExprBase, class TargetBase>
  substitution_result<ExprBase> operator()(
      expression_holder<ExprBase> const &expr,
      expression_holder<TargetBase> const &old_val,
      expression_holder<TargetBase> const &new_val,
      std::type_identity_t<match_strategy<domain_traits<TargetBase>>> const
          &strategy) const {
    return run(expr, old_val, new_val, strategy);
  }

private:
  template <class ExprBase, class TargetBase>
  static substitution_result<ExprBase>
  run(expression_holder<ExprBase> const &expr,
      expression_holder<TargetBase> const &old_val,
      expression_holder<TargetBase> const &new_val,
      match_strategy<domain_traits<TargetBase>> const &strategy) {
    validate_substitution(old_val, new_val);
    substitution_context<TargetBase> ctx(old_val, new_val, strategy);
    auto result = substitute_fn{}(std::type_identity<ExprBase>{}, ctx, expr);
    return {std::move(result), ctx.count()};
  }
};

inline constexpr substitute_fn substitute{};
inline constexpr substitute_counted_fn substitute_counted{};

} // namespace numsim::tenscas::detail

namespace numsim::tenscas {
using detail::substitute;
using detail::substitute_counted;
} // namespace numsim::tenscas

#endif // SUBSTITUTE_H
