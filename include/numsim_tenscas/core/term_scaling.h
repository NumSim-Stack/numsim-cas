#ifndef TERM_SCALING_H
#define TERM_SCALING_H

#include <algorithm>
#include <cstdint>
#include <optional>
#include <ranges>
#include <type_traits>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/domain_traits.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/core/scalar_number.h>

namespace numsim::tenscas {
namespace detail {

// Structural matching works on exact numbers only.
inline std::optional<scalar_number>
exact_number(std::optional<scalar_number> const &value) {
  if (value && is_exact(*value))
    return value;
  return std::nullopt;
}

template <class Base>
std::optional<scalar_number> exact_value(expression_holder<Base> const &expr) {
  return exact_number(domain_traits<Base>::try_numeric(expr));
}

} // namespace detail

// Numeric coefficient of a term (2 of 2*x) and the scaling of a term by a
// number. A domain whose scaled terms are not its n-ary product specializes
// this.
template <class Traits> struct term_scaling {
  using holder_t = typename Traits::expr_holder_t;

  static std::optional<scalar_number> coefficient(holder_t const &term) {
    using mul_type = typename Traits::mul_type;
    if constexpr (!std::is_void_v<mul_type>) {
      if (is_same<mul_type>(term)) {
        auto const &coeff = term.template get<mul_type>().coeff();
        if (coeff.is_valid())
          return detail::exact_number(Traits::try_numeric(coeff));
      }
    }
    return scalar_number{std::int64_t{1}};
  }

  static holder_t scale(scalar_number const &factor, holder_t const &term) {
    return Traits::make_constant(factor) * term;
  }

  // Equal up to the numeric coefficient: 2*x*y and x*y, 2*x and x.
  static bool same_base(holder_t const &a, holder_t const &b) {
    using mul_type = typename Traits::mul_type;
    if constexpr (!std::is_void_v<mul_type>) {
      bool const ma = is_same<mul_type>(a), mb = is_same<mul_type>(b);
      if (ma && mb)
        return std::ranges::equal(
            a.template get<mul_type>().symbol_map() | std::views::values,
            b.template get<mul_type>().symbol_map() | std::views::values);
      if (ma || mb)
        return lone_factor_is(ma ? a : b, ma ? b : a);
      return a == b;
    } else {
      return a == b;
    }
  }

private:
  // a product with one factor, `factor`
  static bool lone_factor_is(holder_t const &product, holder_t const &factor) {
    auto const &map =
        product.template get<typename Traits::mul_type>().symbol_map();
    return map.size() == 1 && map.begin()->second == factor;
  }
};

} // namespace numsim::tenscas

#endif // TERM_SCALING_H
