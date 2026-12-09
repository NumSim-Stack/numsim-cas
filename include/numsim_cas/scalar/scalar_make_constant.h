#ifndef SCALAR_MAKE_CONSTANT_H
#define SCALAR_MAKE_CONSTANT_H

#include <cstdint>
#include <limits>
#include <numsim_cas/core/make_constant.h>
#include <numsim_cas/core/scalar_number.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <numsim_cas/scalar/scalar_globals.h>
#include <numsim_cas/scalar/scalar_negative.h>

namespace numsim::cas::detail {

// scalar_number → canonical scalar_expression holder, the one factory every
// constant goes through. Only exact 0, 1 and -1 become the singletons (a
// double stays a double); a negative number is the negation of its magnitude.
inline expression_holder<scalar_expression>
tag_invoke(make_constant_fn, std::type_identity<scalar_expression>,
           scalar_number const &v) {
  if (is_exact(v) && v == scalar_number{0})
    return get_scalar_zero();
  if (is_exact(v) && v == scalar_number{1})
    return get_scalar_one();
  if (is_exact(v) && v == scalar_number{-1})
    return make_expression<scalar_negative>(get_scalar_one());
  if (std::holds_alternative<double>(v.raw()) && v == scalar_number{0})
    return make_expression<scalar_constant>(0.0); // -0.0 too
  if (numeric_less(v, scalar_number{0}))
    return make_expression<scalar_negative>(
        make_expression<scalar_constant>(-v));
  return make_expression<scalar_constant>(v);
}

// Integers are held as int64; unsigned values above that range become the
// nearest double. Negating a scalar_number turns int64 min into the exact
// double -2^63 instead of overflowing.
template <class T>
requires cas_number<T>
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
