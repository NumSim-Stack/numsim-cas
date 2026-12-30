#ifndef TYPE_LIST_H
#define TYPE_LIST_H

#include <cstddef>
#include <cstdint>
#include <numsim_tenscas/numsim_tenscas_forward.h>
#include <type_traits>

namespace numsim::tenscas {

template <class... Ts> struct type_list {};

template <class T, class List> struct type_list_contains;

template <class T, class... Ts>
struct type_list_contains<T, type_list<Ts...>>
    : std::disjunction<std::is_same<T, Ts>...> {};

template <class T, class List>
inline constexpr bool type_list_contains_v = type_list_contains<T, List>::value;

// Fixed id of a node kind. It enters the hash and the printed term order, so
// an id is never renumbered or reused; a new node kind takes a new value.
template <typename T> struct node_id; // one specialization per node type

#define NUMSIM_TENSCAS_NODE_ID(T, ID)                                          \
  template <> struct node_id<T> : std::integral_constant<std::uint16_t, ID> {};

// Adapters for the NUMSIM_TENSCAS_*_NODES(APPLY, FIRST, NEXT) lists, whose
// entries carry type and id: M(T), or M(T, ID).
#define NUMSIM_TENSCAS_NODE_TYPE(M, T, ID) M(T)
#define NUMSIM_TENSCAS_NODE_TYPE_AND_ID(M, T, ID) M(T, ID)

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

} // namespace numsim::tenscas

#endif // TYPE_LIST_H
