#ifndef BINARY_OPS_H
#define BINARY_OPS_H

#include <memory>
#include <numsim_tenscas/core/require_valid.h>
#include <numsim_tenscas/core/tag_invoke.h>
#include <type_traits>
#include <utility>

namespace numsim::tenscas::detail {

// tag_invoke with the operands forwarded, or as two const lvalues when they
// are one object (s += s passes *this as both): an overload that moves from
// an rvalue operand would otherwise empty the other one.
template <class Cpo, class L, class R>
constexpr auto invoke_unaliased(Cpo const &cpo, L &&l,
                                R &&r) -> tag_invoke_result_t<Cpo, L &&, R &&> {
  if constexpr (std::is_same_v<std::remove_cvref_t<L>,
                               std::remove_cvref_t<R>> &&
                tag_invocable<Cpo, L const &, R const &>) {
    if (std::addressof(l) == std::addressof(r))
      return tag_invoke(cpo, std::as_const(l), std::as_const(r));
  }
  return tag_invoke(cpo, std::forward<L>(l), std::forward<R>(r));
}

struct add_fn {
  template <class L, class R>
  requires tag_invocable<add_fn, L &&, R &&>
  constexpr auto
  operator()(L &&l, R &&r) const -> tag_invoke_result_t<add_fn, L &&, R &&> {
    require_valid("operator+", l, r);
    return invoke_unaliased(*this, std::forward<L>(l), std::forward<R>(r));
  }
};
struct sub_fn {
  template <class L, class R>
  requires tag_invocable<sub_fn, L &&, R &&>
  constexpr auto
  operator()(L &&l, R &&r) const -> tag_invoke_result_t<sub_fn, L &&, R &&> {
    require_valid("operator-", l, r);
    return invoke_unaliased(*this, std::forward<L>(l), std::forward<R>(r));
  }
};
struct mul_fn {
  template <class L, class R>
  requires tag_invocable<mul_fn, L &&, R &&>
  constexpr auto
  operator()(L &&l, R &&r) const -> tag_invoke_result_t<mul_fn, L &&, R &&> {
    require_valid("operator*", l, r);
    return invoke_unaliased(*this, std::forward<L>(l), std::forward<R>(r));
  }
};
struct div_fn {
  template <class L, class R>
  requires tag_invocable<div_fn, L &&, R &&>
  constexpr auto
  operator()(L &&l, R &&r) const -> tag_invoke_result_t<div_fn, L &&, R &&> {
    require_valid("operator/", l, r);
    return invoke_unaliased(*this, std::forward<L>(l), std::forward<R>(r));
  }
};

inline constexpr add_fn binary_add{};
inline constexpr sub_fn binary_sub{};
inline constexpr mul_fn binary_mul{};
inline constexpr div_fn binary_div{};

} // namespace numsim::tenscas::detail

#endif // BINARY_OPS_H
