#ifndef SCALAR_MAKE_CONSTANT_H
#define SCALAR_MAKE_CONSTANT_H

#include <cstdint>
#include <limits>
#include <numsim_cas/core/make_constant.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <numsim_cas/scalar/scalar_globals.h>

namespace numsim::cas::detail {

// scalar_number → canonical scalar_expression holder. Shared by the
// simplifier coefficient-collapse paths (via `scalar_traits::make_constant`)
// AND by the arithmetic-literal overload below, so both routes produce
// structurally identical nodes for the same value (#184). Without this
// the simplifier would build raw `scalar_constant{1}` for sums collapsing
// to one while the public API returned the `scalar_one` singleton.
inline expression_holder<scalar_expression>
tag_invoke(make_constant_fn, std::type_identity<scalar_expression>,
           scalar_number const &v) {
  if (v == scalar_number{0})
    return get_scalar_zero();
  if (v == scalar_number{1})
    return get_scalar_one();
  if (v == scalar_number{-1})
    return -get_scalar_one();
  if (numeric_less(v, scalar_number{0})) {
    return -make_expression<scalar_constant>(-v);
  }
  return make_expression<scalar_constant>(v);
}

// arithmetic -> scalar_constant. Integers are held as int64; an unsigned value
// above that range, like any floating value, becomes the nearest double.
// Negation happens on scalar_number, so the most negative int64 turns into
// the exactly representable double -2^63 instead of overflowing.
template <class T>
requires std::is_arithmetic_v<std::remove_cvref_t<T>>
expression_holder<scalar_expression>
tag_invoke(make_constant_fn, std::type_identity<scalar_expression>, T &&v) {
  using V = std::remove_cvref_t<T>;
  if constexpr (std::is_integral_v<V>) {
    if constexpr (std::is_unsigned_v<V>) {
      if (static_cast<std::uintmax_t>(v) >
          static_cast<std::uintmax_t>(std::numeric_limits<std::int64_t>::max()))
        return tag_invoke(make_constant_fn{},
                          std::type_identity<scalar_expression>{},
                          scalar_number{static_cast<double>(v)});
    }
    return tag_invoke(make_constant_fn{},
                      std::type_identity<scalar_expression>{},
                      scalar_number{static_cast<std::int64_t>(v)});
  } else {
    return tag_invoke(make_constant_fn{},
                      std::type_identity<scalar_expression>{},
                      scalar_number{static_cast<double>(v)});
  }
}

} // namespace numsim::cas::detail

#endif // SCALAR_MAKE_CONSTANT_H
