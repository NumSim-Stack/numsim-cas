#ifndef LIMIT_SIGN_H
#define LIMIT_SIGN_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/limit_result.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>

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
namespace numsim::cas::limit_sign {

// The limit variable's sign on its way to the target.
inline int target_side(limit_target t) {
  using pt = limit_target::point;
  return t.target == pt::zero_plus || t.target == pt::pos_infinity ? 1 : -1;
}

inline bool target_is_zero(limit_target t) {
  using pt = limit_target::point;
  return t.target == pt::zero_plus || t.target == pt::zero_minus;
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

template <typename Mul, typename F> void for_each_factor(Mul const &m, F f) {
  if (m.coeff().is_valid())
    f(m.coeff());
  for (auto const &child : m.symbol_map() | std::views::values)
    f(child);
}

// Sign on the approach to the target: +1 where the expression stays >= 0,
// -1 where it stays <= 0, 0 if unknown. A fact is trusted only where the
// limit variable is absent: the target may contradict its assumptions.
template <typename Traits, typename Context>
int near_target(typename Traits::expr_holder_t const &e, Context const &ctx) {
  using T = Traits;
  if (ctx.is_limit_var(e))
    return ctx.limit_var_sign();
  if (!ctx.depends(e)) {
    if (int const s = ctx.fact_sign(e))
      return s;
  }
  if (is_same<typename T::exp_type>(e) || ctx.nonnegative_by_construction(e))
    return 1;
  // sqrt is nonnegative only where it is defined
  if (is_same<typename T::sqrt_type>(e))
    return near_target<T>(e.template get<typename T::sqrt_type>().expr(), ctx) >
                   0
               ? 1
               : 0;
  if (is_same<typename T::negative_type>(e))
    return -near_target<T>(e.template get<typename T::negative_type>().expr(),
                           ctx);
  if (is_same<typename T::mul_type>(e)) {
    int sign = 1;
    for_each_factor(e.template get<typename T::mul_type>(),
                    [&](auto const &f) { sign *= near_target<T>(f, ctx); });
    return sign;
  }
  if (is_same<typename T::add_type>(e)) {
    std::optional<int> sign;
    for_each_factor(e.template get<typename T::add_type>(),
                    [&](auto const &term) {
                      int const s = near_target<T>(term, ctx);
                      sign = (!sign || *sign == s) ? s : 0;
                    });
    return sign.value_or(0);
  }
  if (is_same<typename T::pow_type>(e)) {
    auto const &pow = e.template get<typename T::pow_type>();
    auto const n = int_exponent<T>(pow.expr_rhs());
    if (n && *n % 2 == 0)
      return 1;
    int const base = near_target<T>(pow.expr_lhs(), ctx);
    // an odd power keeps the base's sign, a real power needs base >= 0
    return n ? base : (base > 0 ? 1 : 0);
  }
  return 0;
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

} // namespace numsim::cas::limit_sign

#endif // LIMIT_SIGN_H
