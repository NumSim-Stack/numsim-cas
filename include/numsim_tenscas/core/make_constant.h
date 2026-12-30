#ifndef MAKE_CONSTANT_H
#define MAKE_CONSTANT_H

#include <type_traits>
#include <utility>

namespace numsim::tenscas {

template <class Base> class expression_holder;

namespace detail {

// ADL anchor (usually you already have this somewhere)
void tag_invoke();

struct make_constant_fn {
  template <class Base, class T>
  constexpr auto operator()(std::type_identity<Base>, T &&v) const
      noexcept(noexcept(tag_invoke(*this, std::type_identity<Base>{},
                                   std::forward<T>(v)))) {
    return tag_invoke(*this, std::type_identity<Base>{}, std::forward<T>(v));
  }
};

inline constexpr make_constant_fn make_constant{};

template <class T> using decay_t = std::remove_cvref_t<T>;

// A number usable as an operand or exponent: arithmetic, but neither bool nor
// an integer wider than 64 bits (scalar_number cannot hold it).
template <class T>
concept cas_number =
    std::is_arithmetic_v<decay_t<T>> && !std::is_same_v<decay_t<T>, bool> &&
    !(std::is_integral_v<decay_t<T>> && sizeof(decay_t<T>) > sizeof(long long));

} // namespace detail
} // namespace numsim::tenscas

#endif // MAKE_CONSTANT_H
