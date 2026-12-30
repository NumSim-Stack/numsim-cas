#ifndef SCALAR_NODE_LIST_H
#define SCALAR_NODE_LIST_H

#include <numsim_tenscas/type_list.h>

// Usage: NUMSIM_TENSCAS_SCALAR_NODE_LIST(FIRST_MACRO, NEXT_MACRO)
// FIRST_MACRO(T) expands the first element (no leading comma)
// NEXT_MACRO(T) expands subsequent elements (with leading comma)
//
// Each entry carries the node's fixed id (see node_id in type_list.h). The id
// enters the hash: never renumber or reuse one; a new node takes the next
// free id.

#define NUMSIM_TENSCAS_SCALAR_NODES(APPLY, FIRST, NEXT)                        \
  APPLY(FIRST, scalar, 0)                                                      \
  APPLY(NEXT, scalar_zero, 1)                                                  \
  APPLY(NEXT, scalar_one, 2)                                                   \
  APPLY(NEXT, scalar_constant, 3)                                              \
  APPLY(NEXT, scalar_add, 4)                                                   \
  APPLY(NEXT, scalar_mul, 5)                                                   \
  APPLY(NEXT, scalar_negative, 6)                                              \
  APPLY(NEXT, scalar_named_expression, 7)                                      \
  APPLY(NEXT, scalar_sin, 8)                                                   \
  APPLY(NEXT, scalar_cos, 9)                                                   \
  APPLY(NEXT, scalar_tan, 10)                                                  \
  APPLY(NEXT, scalar_asin, 11)                                                 \
  APPLY(NEXT, scalar_acos, 12)                                                 \
  APPLY(NEXT, scalar_atan, 13)                                                 \
  APPLY(NEXT, scalar_pow, 14)                                                  \
  APPLY(NEXT, scalar_sqrt, 15)                                                 \
  APPLY(NEXT, scalar_log, 16)                                                  \
  APPLY(NEXT, scalar_exp, 17)                                                  \
  APPLY(NEXT, scalar_sign, 18)                                                 \
  APPLY(NEXT, scalar_abs, 19)                                                  \
  APPLY(NEXT, scalar_lt, 20)                                                   \
  APPLY(NEXT, scalar_gt, 21)                                                   \
  APPLY(NEXT, scalar_le, 22)                                                   \
  APPLY(NEXT, scalar_ge, 23)                                                   \
  APPLY(NEXT, scalar_eq, 24)                                                   \
  APPLY(NEXT, scalar_ne, 25)                                                   \
  APPLY(NEXT, scalar_max, 26)                                                  \
  APPLY(NEXT, scalar_min, 27)                                                  \
  APPLY(NEXT, scalar_if_then_else, 28)                                         \
  APPLY(NEXT, scalar_sinh, 29)                                                 \
  APPLY(NEXT, scalar_cosh, 30)                                                 \
  APPLY(NEXT, scalar_tanh, 31)                                                 \
  APPLY(NEXT, scalar_asinh, 32)                                                \
  APPLY(NEXT, scalar_acosh, 33)                                                \
  APPLY(NEXT, scalar_atanh, 34)                                                \
  APPLY(NEXT, scalar_hypot1, 35)

#define NUMSIM_TENSCAS_SCALAR_NODE_LIST(FIRST, NEXT)                           \
  NUMSIM_TENSCAS_SCALAR_NODES(NUMSIM_TENSCAS_NODE_TYPE, FIRST, NEXT)

#endif // SCALAR_NODE_LIST_H
