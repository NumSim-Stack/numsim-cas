#ifndef LIMIT_SIGN_H
#define LIMIT_SIGN_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/limit_result.h>
#include <numsim_tenscas/core/scalar_number.h>
#include <numsim_tenscas/core/simplifier/simplifier_numbers.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <ranges>
#include <type_traits>
#include <variant>

// Domain-generic sign queries of the limit visitors. A Context names the
// limit variable and the domain's facts:
//   is_limit_var(e), limit_var_sign(), target_is_zero(), depends(e),
//   fact_sign(e), nonnegative_by_construction(e), finite_nonzero(e).
namespace numsim::tenscas::limit_sign {

// The limit variable's sign on its way to the target.
inline int target_side(limit_target t) {
  using pt = limit_target::point;
  return t.target == pt::zero_plus || t.target == pt::pos_infinity ? 1 : -1;
}

inline bool target_is_zero(limit_target t) {
  using pt = limit_target::point;
  return t.target == pt::zero_plus || t.target == pt::zero_minus;
}

// The target lies on a side the limit variable's facts exclude, such as 0- for
// a nonnegative variable: no expression has a limit along that path.
template <typename Holder, typename Context>
bool target_side_excluded(Holder const &limit_var, Context const &ctx) {
  int const fact =
      ctx.nonnegative_by_construction(limit_var) ? 1 : ctx.fact_sign(limit_var);
  return fact * ctx.limit_var_sign() < 0;
}

// Integer value of a constant: an integer, n/1 or an integral double.
template <typename Traits>
std::optional<std::int64_t>
int_exponent(typename Traits::expr_holder_t const &e) {
  auto const value = Traits::try_numeric(e);
  if (!value)
    return std::nullopt;
  return std::visit(
      [](auto const &x) -> std::optional<std::int64_t> {
        using V = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<V, std::int64_t>) {
          return x;
        } else if constexpr (std::is_same_v<V, rational_t>) {
          if (x.den == 1)
            return x.num;
          return std::nullopt;
        } else if constexpr (std::is_same_v<V, double>) {
          if (std::isfinite(x) && x >= -0x1p63 && x < 0x1p63 &&
              x == std::trunc(x))
            return static_cast<std::int64_t>(x);
          return std::nullopt;
        } else {
          return std::nullopt;
        }
      },
      value->raw());
}

// Value of a real constant as a double.
template <typename Traits>
std::optional<double> real_value(typename Traits::expr_holder_t const &e) {
  auto const value = Traits::try_numeric(e);
  if (!value)
    return std::nullopt;
  return std::visit(
      [](auto const &x) -> std::optional<double> {
        using V = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<V, rational_t>) {
          return static_cast<double>(x.num) / static_cast<double>(x.den);
        } else if constexpr (std::is_same_v<V, std::int64_t> ||
                             std::is_same_v<V, double>) {
          return static_cast<double>(x);
        } else {
          return std::nullopt;
        }
      },
      value->raw());
}

template <typename Mul, typename F> void for_each_factor(Mul const &m, F f) {
  if (m.coeff().is_valid())
    f(m.coeff());
  for (auto const &child : m.symbol_map() | std::views::values)
    f(child);
}

// Sign on the approach to the target: +2 where the expression stays > 0, +1
// where it stays >= 0, -2 and -1 mirrored, 0 if unknown. A fact is trusted
// only where the limit variable is absent: the target may contradict it.
inline constexpr int strictly = 2;

// The sign of a value that stays nonnegative, strict when its source is.
inline int nonnegative_sign(int source) {
  return source == strictly || source == -strictly ? strictly : 1;
}

template <typename Traits, typename Context>
int near_target(typename Traits::expr_holder_t const &e, Context const &ctx) {
  using T = Traits;
  if (ctx.is_limit_var(e))
    return strictly * ctx.limit_var_sign();
  if (!ctx.depends(e)) {
    if (int const s = ctx.fact_sign(e))
      return s;
  }
  if (is_same<typename T::exp_type>(e))
    return strictly;
  if constexpr (requires { typename T::abs_type; }) {
    if (is_same<typename T::abs_type>(e))
      return nonnegative_sign(
          near_target<T>(e.template get<typename T::abs_type>().expr(), ctx));
  }
  if (ctx.nonnegative_by_construction(e))
    return 1;
  // sqrt is nonnegative only where it is defined
  if (is_same<typename T::sqrt_type>(e)) {
    int const s =
        near_target<T>(e.template get<typename T::sqrt_type>().expr(), ctx);
    return s > 0 ? s : 0;
  }
  if (is_same<typename T::negative_type>(e))
    return -near_target<T>(e.template get<typename T::negative_type>().expr(),
                           ctx);
  if (is_same<typename T::mul_type>(e)) {
    // the sign multiplies; strict only if every factor is
    int sign = 1, strict = 1;
    for_each_factor(e.template get<typename T::mul_type>(), [&](auto const &f) {
      int const s = near_target<T>(f, ctx);
      sign *= s > 0 ? 1 : (s < 0 ? -1 : 0);
      strict &= s == strictly || s == -strictly;
    });
    return strict ? strictly * sign : sign;
  }
  if (is_same<typename T::add_type>(e)) {
    // terms of one sign keep it; strict if any term is
    std::optional<int> sign;
    bool strict = false;
    for_each_factor(e.template get<typename T::add_type>(),
                    [&](auto const &term) {
                      int const t = near_target<T>(term, ctx);
                      int const s = t > 0 ? 1 : (t < 0 ? -1 : 0);
                      sign = (!sign || *sign == s) ? s : 0;
                      strict |= t == strictly || t == -strictly;
                    });
    int const s = sign.value_or(0);
    return strict ? strictly * s : s;
  }
  if (is_same<typename T::pow_type>(e)) {
    auto const &pow = e.template get<typename T::pow_type>();
    auto const n = int_exponent<T>(pow.expr_rhs());
    int const base = near_target<T>(pow.expr_lhs(), ctx);
    if (n && *n % 2 == 0)
      return nonnegative_sign(base);
    // an odd power keeps the base's sign, a real power needs base >= 0
    return n ? base : (base > 0 ? base : 0);
  }
  return 0;
}

// The limit of a number: NaN has none, inf and -inf are that infinity (at a
// constant rate), any other number its sign.
inline limit_result number_limit(scalar_number const &v) {
  using dir = limit_result::direction;
  if (detail::is_nan(v))
    return {dir::unknown};
  bool const negative = numeric_less(v, scalar_number{0});
  if (!detail::is_finite(v))
    return {negative ? dir::neg_infinity : dir::pos_infinity};
  if (negative)
    return {dir::finite_negative};
  return {numeric_less(scalar_number{0}, v) ? dir::finite_positive : dir::zero};
}

// A product with an inf or -inf number is that infinity, signed by the other
// factors, wherever they are nonzero on the approach: inf*x is inf at 0+,
// whatever limit x has.
template <typename Traits, typename Context>
std::optional<limit_result>
infinite_number_product(typename Traits::mul_type const &mul,
                        Context const &ctx) {
  using dir = limit_result::direction;
  if (!mul.coeff().is_valid())
    return std::nullopt;
  auto const c = Traits::try_numeric(mul.coeff());
  if (!c || detail::is_nan(*c) || detail::is_finite(*c))
    return std::nullopt;
  int sign = numeric_less(*c, scalar_number{0}) ? -1 : 1;
  for (auto const &f : mul.symbol_map() | std::views::values) {
    int const s = near_target<Traits>(f, ctx);
    if (s != strictly && s != -strictly)
      return std::nullopt;
    sign *= s > 0 ? 1 : -1;
  }
  return limit_result{sign > 0 ? dir::pos_infinity : dir::neg_infinity};
}

// Tends to zero like a power of the limit variable, so its log grows
// logarithmically.
template <typename Traits, typename Context>
bool vanishes_like_power(typename Traits::expr_holder_t const &e,
                         Context &ctx) {
  using T = Traits;
  if (ctx.is_limit_var(e))
    return ctx.target_is_zero();
  if (is_same<typename T::negative_type>(e))
    return vanishes_like_power<T>(
        e.template get<typename T::negative_type>().expr(), ctx);
  if (is_same<typename T::sqrt_type>(e))
    return vanishes_like_power<T>(
        e.template get<typename T::sqrt_type>().expr(), ctx);
  if (is_same<typename T::pow_type>(e)) {
    auto const &pow = e.template get<typename T::pow_type>();
    auto const r = T::try_numeric(pow.expr_rhs());
    return r && detail::is_finite(*r) && numeric_less(scalar_number{0}, *r) &&
           vanishes_like_power<T>(pow.expr_lhs(), ctx);
  }
  if (is_same<typename T::mul_type>(e)) {
    // vanishing factors times factors with finite nonzero limits
    bool vanishing = false, bounded = true;
    for_each_factor(e.template get<typename T::mul_type>(), [&](auto const &f) {
      if (!bounded)
        return;
      if (vanishes_like_power<T>(f, ctx))
        vanishing = true;
      else
        bounded = ctx.finite_nonzero(f);
    });
    return vanishing && bounded;
  }
  return false;
}

} // namespace numsim::tenscas::limit_sign

#endif // LIMIT_SIGN_H
