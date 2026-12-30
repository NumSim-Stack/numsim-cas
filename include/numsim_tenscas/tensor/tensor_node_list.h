#ifndef TENSOR_NODE_LIST_H
#define TENSOR_NODE_LIST_H

#include <numsim_tenscas/type_list.h>

// tensor
// tensor_fundamentals := {symbol, 0, 1, constant}
// tensor_basic_operators := {+,-,*,/,negative}
// multiplication --> inner product of most right and most left index
// only devision by scalar
// tensor_product_functions := {inner, outer, simple_outer}

// Usage: NUMSIM_TENSCAS_TENSOR_NODE_LIST(FIRST_MACRO, NEXT_MACRO), as for
// scalars. Each entry carries the node's fixed id (see node_id in type_list.h).
// The id enters the hash: never renumber or reuse one; a new node takes the
// next free id.
#define NUMSIM_TENSCAS_TENSOR_NODES(APPLY, FIRST, NEXT)                        \
  APPLY(FIRST, tensor, 0)                                                      \
  APPLY(NEXT, tensor_add, 1)                                                   \
  APPLY(NEXT, tensor_mul, 2)                                                   \
  APPLY(NEXT, tensor_pow, 3)                                                   \
  APPLY(NEXT, tensor_negative, 4)                                              \
  APPLY(NEXT, inner_product_wrapper, 5)                                        \
  APPLY(NEXT, permute_indices_wrapper, 6)                                      \
  APPLY(NEXT, outer_product_wrapper, 7)                                        \
  APPLY(NEXT, simple_outer_product, 8)                                         \
  APPLY(NEXT, tensor_inv, 9)                                                   \
  APPLY(NEXT, tensor_eigenprojection, 10)                                      \
  APPLY(NEXT, tensor_eigenvector, 11)                                          \
  APPLY(NEXT, tensor_isotropic_function, 12)                                   \
  APPLY(NEXT, tensor_zero, 13)                                                 \
  APPLY(NEXT, tensor_projector, 14)                                            \
  APPLY(NEXT, identity_tensor, 15)                                             \
  APPLY(NEXT, levi_civita_tensor, 16)                                          \
  APPLY(NEXT, tensor_scalar_mul, 17)                                           \
  APPLY(NEXT, tensor_to_scalar_with_tensor_mul, 18)                            \
  APPLY(NEXT, tensor_if_then_else_scalar, 19)                                  \
  APPLY(NEXT, tensor_if_then_else_t2s, 20)                                     \
  APPLY(NEXT, tensor_spectral_guard, 21)                                       \
  APPLY(NEXT, tensor_cof, 22)

#define NUMSIM_TENSCAS_TENSOR_NODE_LIST(FIRST, NEXT)                           \
  NUMSIM_TENSCAS_TENSOR_NODES(NUMSIM_TENSCAS_NODE_TYPE, FIRST, NEXT)

#endif // TENSOR_NODE_LIST_H
