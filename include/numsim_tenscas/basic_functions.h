#ifndef BASIC_FUNCTIONS_H
#define BASIC_FUNCTIONS_H

#include "numsim_tenscas_forward.h"
#include "numsim_tenscas_type_traits.h"
#include "scalar/scalar_constant.h"
#include <numsim_tenscas/core/require_valid.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <ranges>
#include <string>
#include <tuple>
#include <utility>

namespace numsim::tenscas {

template <typename Type, typename Expr>
[[nodiscard]] inline bool is_same(Expr const &expr) noexcept {
  if (!expr.is_valid())
    return false;
  return Type::get_id() == expr.get().id();
}

template <typename Type, typename Expr>
[[nodiscard]] inline std::optional<std::reference_wrapper<const Type>>
is_same_r(Expr const &expr) noexcept {
  if (!expr.is_valid())
    return {};
  if (Type::get_id() == expr.get().id()) {
    return std::cref(expr.template get<Type>());
  } else {
    return {};
  }
}

template <typename Type, typename Base>
inline auto get_all(n_ary_tree<Base> const &tree) {
  using expr_holder_t = typename Base::expr_holder_t;
  std::vector<expr_holder_t> result;
  for (const auto &expr : tree.symbol_map() | std::views::values) {
    if (is_same<Type>(expr)) {
      result.push_back(expr);
    }
  }
  return result;
}

template <typename Type, typename Base>
inline auto get_all(n_ary_vector<Base> const &tree) {
  using expr_holder_t = typename Base::expr_holder_t;
  std::vector<expr_holder_t> result;
  for (const auto &expr : tree.data()) {
    if (is_same<Type>(expr)) {
      result.push_back(expr);
    }
  }
  return result;
}

template <typename T, typename... Args>
[[nodiscard]] auto make_expression(Args &&...args) {
  return expression_holder<typename T::expr_t>(
      std::make_shared<T>(std::forward<Args>(args)...));
}

namespace detail {
// True if no other handle can see an edit of the node of `holder`: no other
// shared handle holds it and it was never an operand. A weak_ptr or a raw
// node pointer taken earlier does see it.
template <typename Holder> [[nodiscard]] bool sole_owner(Holder const &holder) {
  return holder.data().use_count() == 1 && !holder.get().seal().closed();
}

// The T node of `holder`, ready for an edit: the node itself when holder is
// its sole owner, else a copy. Value semantics hold, so n appends cost O(n).
template <typename T, typename Holder>
[[nodiscard]] Holder editable_node(Holder holder) {
  if (sole_owner(holder))
    return holder;
  return make_expression<T>(std::as_const(holder).template get<T>());
}

// edit applied to the T node of holder when holder is its sole owner, else
// to a copy. holder is moved from only after the edit returns, so an edit
// that leaves the node unchanged when it throws leaves holder unchanged.
template <typename T, typename Holder, typename Edit>
[[nodiscard]] Holder edited(Holder &holder, Edit edit) {
  if (sole_owner(holder)) {
    edit(holder.template get<T>());
    return std::move(holder);
  }
  auto copy = make_expression<T>(std::as_const(holder).template get<T>());
  edit(copy.template get<T>());
  return copy;
}

template <typename T>
concept scalar_variable_spec =
    std::is_convertible_v<std::remove_cvref_t<T> const &, std::string>;
template <typename T>
concept tensor_variable_spec =
    requires { std::tuple_size<std::remove_cvref_t<T>>::value; };

// Variable factories take the specs first and then the facts; the number of
// leading specs, or ~0 if a spec follows a fact.
template <bool... IsSpec> consteval std::size_t leading_specs() {
  constexpr bool is_spec[] = {IsSpec..., false};
  std::size_t n = 0;
  while (is_spec[n])
    ++n;
  return n == (std::size_t{IsSpec} + ... + 0) ? n : ~std::size_t{0};
}

// One variable per spec, each declared with all the facts before any use.
template <std::size_t N, typename Make, typename Args, std::size_t... I,
          std::size_t... F>
auto make_variables(Make make, Args const &args, std::index_sequence<I...>,
                    std::index_sequence<F...>) {
  auto vars = std::make_tuple(make(std::get<I>(args))...);
  if constexpr (sizeof...(F) > 0)
    std::apply(
        [&](auto &...v) { (v.assumption(std::get<N + F>(args)...), ...); },
        vars);
  return vars;
}
} // namespace detail

// make_scalar_variable("x", "y") gives a tuple of new symbols. Facts after the
// names hold for each of them: make_scalar_variable("x", positive{}).
template <typename... Args> auto make_scalar_variable(Args &&...args) {
  constexpr auto names =
      detail::leading_specs<detail::scalar_variable_spec<Args>...>();
  static_assert(names != ~std::size_t{0},
                "make_scalar_variable: give all names first, then the facts");
  return detail::make_variables<names>(
      [](auto const &name) { return make_expression<scalar>(name); },
      std::forward_as_tuple(args...), std::make_index_sequence<names>{},
      std::make_index_sequence<sizeof...(Args) - names>{});
}

} // namespace numsim::tenscas

// scalar_make_constant supplies the arithmetic→canonical-form
// `tag_invoke(make_constant_fn, type_identity<scalar_expression>, T)`
// dispatch used by `make_scalar_constant` for arithmetic args (#184
// canonical-form fix). Included AFTER `make_expression` is declared
// (it depends on that), but BEFORE the `make_scalar_constant`
// overloads that depend on it.
#include "scalar/scalar_make_constant.h"

namespace numsim::tenscas {

namespace detail {
// Anything but an arithmetic type that cas_number refuses (bool, >64-bit ints).
template <class T>
concept constant_operand =
    !std::is_arithmetic_v<std::remove_cvref_t<T>> || cas_number<T>;

// Single-value factory shared by the 1-arg and N-arg `make_scalar_constant`
// overloads: numbers of every type go through the canonical constant factory.
template <typename T>
requires(detail::constant_operand<T>)
auto make_one_scalar_constant(T &&v) {
  if constexpr (detail::cas_number<T>) {
    return tag_invoke(make_constant_fn{},
                      std::type_identity<scalar_expression>{},
                      std::forward<T>(v));
  } else {
    return tag_invoke(make_constant_fn{},
                      std::type_identity<scalar_expression>{},
                      scalar_number{std::forward<T>(v)});
  }
}
} // namespace detail

template <typename A, typename B, typename... Rest>
requires(detail::constant_operand<A> && detail::constant_operand<B> &&
         (detail::constant_operand<Rest> && ...))
auto make_scalar_constant(A &&a, B &&b, Rest &&...rest) {
  return std::make_tuple(
      detail::make_one_scalar_constant(std::forward<A>(a)),
      detail::make_one_scalar_constant(std::forward<B>(b)),
      detail::make_one_scalar_constant(std::forward<Rest>(rest))...);
}

template <typename Args>
requires(detail::constant_operand<Args>)
auto make_scalar_constant(Args &&args) {
  return detail::make_one_scalar_constant(std::forward<Args>(args));
}

template <typename Expr>
auto make_scalar_named_expression(std::string &&name, Expr &&expr) {
  require_valid("make_scalar_named_expression", expr);
  return make_expression<scalar_named_expression>(std::move(name),
                                                  std::forward<Expr>(expr));
}

// make_tensor_variable(std::tuple{"A", 3, 2}, ...) gives a tuple of new
// tensor symbols (name, dim, rank). Facts after the tuples hold for each of
// them: make_tensor_variable(std::tuple{"A", 3, 2}, Symmetric{}).
template <typename... Args> auto make_tensor_variable(Args &&...args) {
  constexpr auto specs =
      detail::leading_specs<detail::tensor_variable_spec<Args>...>();
  static_assert(specs != ~std::size_t{0},
                "make_tensor_variable: give all tuples first, then the facts");
  return detail::make_variables<specs>(
      [](auto const &spec) {
        return make_expression<tensor>(std::get<0>(spec), std::get<1>(spec),
                                       std::get<2>(spec));
      },
      std::forward_as_tuple(args...), std::make_index_sequence<specs>{},
      std::make_index_sequence<sizeof...(Args) - specs>{});
}

} // namespace numsim::tenscas

#endif // BASIC_FUNCTIONS_H
