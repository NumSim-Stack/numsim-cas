#ifndef TENSOR_TO_SCALAR_NODE_LIST_H
#define TENSOR_TO_SCALAR_NODE_LIST_H

#include <numsim_tenscas/type_list.h>

// Usage: NUMSIM_TENSCAS_TENSOR_TO_SCALAR_NODE_LIST(FIRST_MACRO, NEXT_MACRO), as
// for scalars. Each entry carries the node's fixed id (see node_id in
// type_list.h). The id enters the hash: never renumber or reuse one; a new node
// takes the next free id.
#define NUMSIM_TENSCAS_TENSOR_TO_SCALAR_NODES(APPLY, FIRST, NEXT)              \
  APPLY(FIRST, tensor_trace, 0)                                                \
  APPLY(NEXT, tensor_dot, 1)                                                   \
  APPLY(NEXT, tensor_det, 2)                                                   \
  APPLY(NEXT, tensor_norm, 3)                                                  \
  APPLY(NEXT, tensor_to_scalar_negative, 4)                                    \
  APPLY(NEXT, tensor_to_scalar_add, 5)                                         \
  APPLY(NEXT, tensor_to_scalar_mul, 6)                                         \
  APPLY(NEXT, tensor_to_scalar_pow, 7)                                         \
  APPLY(NEXT, tensor_inner_product_to_scalar, 8)                               \
  APPLY(NEXT, tensor_to_scalar_zero, 9)                                        \
  APPLY(NEXT, tensor_to_scalar_one, 10)                                        \
  APPLY(NEXT, tensor_to_scalar_log, 11)                                        \
  APPLY(NEXT, tensor_to_scalar_exp, 12)                                        \
  APPLY(NEXT, tensor_to_scalar_sqrt, 13)                                       \
  APPLY(NEXT, tensor_to_scalar_eigenvalue, 14)                                 \
  APPLY(NEXT, tensor_to_scalar_divided_difference, 15)                         \
  APPLY(NEXT, tensor_to_scalar_scalar_wrapper, 16)                             \
  APPLY(NEXT, tensor_to_scalar_if_then_else, 17)                               \
  APPLY(NEXT, tensor_to_scalar_asinh, 18)                                      \
  APPLY(NEXT, tensor_to_scalar_acosh, 19)                                      \
  APPLY(NEXT, tensor_to_scalar_atanh, 20)                                      \
  APPLY(NEXT, tensor_to_scalar_sinh, 21)                                       \
  APPLY(NEXT, tensor_to_scalar_cosh, 22)                                       \
  APPLY(NEXT, tensor_to_scalar_tanh, 23)                                       \
  APPLY(NEXT, tensor_to_scalar_hypot1, 24)

#define NUMSIM_TENSCAS_TENSOR_TO_SCALAR_NODE_LIST(FIRST, NEXT)                 \
  NUMSIM_TENSCAS_TENSOR_TO_SCALAR_NODES(NUMSIM_TENSCAS_NODE_TYPE, FIRST, NEXT)

#endif // TENSOR_TO_SCALAR_NODE_LIST_H
