#ifndef NUMSIM_TENSCAS_CORE_NODE_FIELDS_H
#define NUMSIM_TENSCAS_CORE_NODE_FIELDS_H

#include <numsim_tenscas/core/hash_functions.h>

#include <cstddef>
#include <tuple>
#include <utility>

namespace numsim::tenscas::detail {

// A node's payload: the state besides its operands that tells it apart from
// another node of its type (an index, a function kind, a name). A node
// declares it once, as `fields()` returning a tuple; its hash, == and < all
// read that tuple, so none of them can leave a field out.
template <typename Node>
concept has_node_fields = requires(Node const &n) { n.fields(); };

template <typename Node> void hash_fields(hash_t &seed, Node const &n) {
  if constexpr (has_node_fields<Node>)
    std::apply([&seed](auto const &...f) { (hash_combine(seed, f), ...); },
               n.fields());
}

template <typename Node> bool fields_equal(Node const &a, Node const &b) {
  if constexpr (has_node_fields<Node>)
    return a.fields() == b.fields();
  else
    return true;
}

template <typename Node> bool fields_less(Node const &a, Node const &b) {
  if constexpr (has_node_fields<Node>)
    return a.fields() < b.fields();
  else
    return false;
}

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_NODE_FIELDS_H
