#ifndef TYPE_LIST_H
#define TYPE_LIST_H

#include <cstddef>
#include <cstdint>
#include <numsim_cas/numsim_cas_forward.h>
#include <type_traits>

namespace numsim::cas {

template <class... Ts> struct type_list {};

template <class T, class List> struct index_of;

template <class T, class... Ts>
struct index_of<T, type_list<T, Ts...>>
    : std::integral_constant<std::uint16_t, 0> {};

template <class T, class U, class... Ts>
struct index_of<T, type_list<U, Ts...>>
    : std::integral_constant<std::uint16_t,
                             1 + index_of<T, type_list<Ts...>>::value> {};

template <class T, class List>
inline constexpr std::uint16_t index_of_v = index_of<T, List>::value;

// Fixed id of a node kind. It enters the hash and the printed term order, so
// an id is never renumbered or reused; a new node kind takes a new value.
template <typename T> struct node_id; // one specialization per node type

#define NUMSIM_CAS_NODE_ID(T, ID)                                              \
  template <> struct node_id<T> : std::integral_constant<std::uint16_t, ID> {};

template <class List> struct node_ids_unique;

template <class... Ts> struct node_ids_unique<type_list<Ts...>> {
  static constexpr bool value = [] {
    constexpr std::uint16_t ids[] = {node_id<Ts>::value...};
    for (std::size_t i = 0; i < sizeof...(Ts); ++i)
      for (std::size_t j = i + 1; j < sizeof...(Ts); ++j)
        if (ids[i] == ids[j])
          return false;
    return true;
  }();
};

// Unique ID mapping
template <typename T, typename Base> struct get_index; // primary template

template <typename Type> struct get_derived {
  using derived_type = Type;
};

template <typename Derived, typename... Args>
struct get_derived<unary_op<Derived, Args...>> {
  using derived_type = Derived;
};

template <typename Derived, typename... Args>
struct get_derived<binary_op<Derived, Args...>> {
  using derived_type = Derived;
};

} // namespace numsim::cas

#endif // TYPE_LIST_H
