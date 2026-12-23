#ifndef SCALAR_VISITOR_TYPEDEF_H
#define SCALAR_VISITOR_TYPEDEF_H

#include <numsim_cas/core/visitor_base.h>
#include <numsim_cas/scalar/scalar_node_list.h>
#include <numsim_cas/type_list.h>

#include <cstdint>

namespace numsim::cas {

// Base expression type
class scalar_expression;

// Forward declare nodes using the list
#define NUMSIM_CAS_FWD_FIRST(T) class T;
#define NUMSIM_CAS_FWD_NEXT(T) class T;
NUMSIM_CAS_SCALAR_NODE_LIST(NUMSIM_CAS_FWD_FIRST, NUMSIM_CAS_FWD_NEXT)
#undef NUMSIM_CAS_FWD_FIRST
#undef NUMSIM_CAS_FWD_NEXT

// Build typelist of nodes
#define NUMSIM_CAS_TYPELIST_FIRST(T) T
#define NUMSIM_CAS_TYPELIST_NEXT(T) , T
using scalar_node_types = type_list<NUMSIM_CAS_SCALAR_NODE_LIST(
    NUMSIM_CAS_TYPELIST_FIRST, NUMSIM_CAS_TYPELIST_NEXT)>;
#undef NUMSIM_CAS_TYPELIST_FIRST
#undef NUMSIM_CAS_TYPELIST_NEXT

// Fixed node ids (see node_id): never renumber; a new node takes the next.
NUMSIM_CAS_NODE_ID(scalar, 0)
NUMSIM_CAS_NODE_ID(scalar_zero, 1)
NUMSIM_CAS_NODE_ID(scalar_one, 2)
NUMSIM_CAS_NODE_ID(scalar_constant, 3)
NUMSIM_CAS_NODE_ID(scalar_add, 4)
NUMSIM_CAS_NODE_ID(scalar_mul, 5)
NUMSIM_CAS_NODE_ID(scalar_negative, 6)
NUMSIM_CAS_NODE_ID(scalar_named_expression, 7)
NUMSIM_CAS_NODE_ID(scalar_sin, 8)
NUMSIM_CAS_NODE_ID(scalar_cos, 9)
NUMSIM_CAS_NODE_ID(scalar_tan, 10)
NUMSIM_CAS_NODE_ID(scalar_asin, 11)
NUMSIM_CAS_NODE_ID(scalar_acos, 12)
NUMSIM_CAS_NODE_ID(scalar_atan, 13)
NUMSIM_CAS_NODE_ID(scalar_pow, 14)
NUMSIM_CAS_NODE_ID(scalar_sqrt, 15)
NUMSIM_CAS_NODE_ID(scalar_log, 16)
NUMSIM_CAS_NODE_ID(scalar_exp, 17)
NUMSIM_CAS_NODE_ID(scalar_sign, 18)
NUMSIM_CAS_NODE_ID(scalar_abs, 19)
NUMSIM_CAS_NODE_ID(scalar_lt, 20)
NUMSIM_CAS_NODE_ID(scalar_gt, 21)
NUMSIM_CAS_NODE_ID(scalar_le, 22)
NUMSIM_CAS_NODE_ID(scalar_ge, 23)
NUMSIM_CAS_NODE_ID(scalar_eq, 24)
NUMSIM_CAS_NODE_ID(scalar_ne, 25)
NUMSIM_CAS_NODE_ID(scalar_max, 26)
NUMSIM_CAS_NODE_ID(scalar_min, 27)
NUMSIM_CAS_NODE_ID(scalar_if_then_else, 28)
NUMSIM_CAS_NODE_ID(scalar_sinh, 29)
NUMSIM_CAS_NODE_ID(scalar_cosh, 30)
NUMSIM_CAS_NODE_ID(scalar_tanh, 31)
static_assert(node_ids_unique<scalar_node_types>::value,
              "scalar node ids must be unique");

template <typename T> struct get_index<T, scalar_expression> {
  static constexpr std::uint16_t index = node_id<T>::value;
};

// Visitor typedefs
#define NUMSIM_CAS_VIS_FIRST(T) T
#define NUMSIM_CAS_VIS_NEXT(T) , T
template <typename ReturnType>
using scalar_visitor_return_t =
    visitor_return<ReturnType, NUMSIM_CAS_SCALAR_NODE_LIST(
                                   NUMSIM_CAS_VIS_FIRST, NUMSIM_CAS_VIS_NEXT)>;
#undef NUMSIM_CAS_VIS_FIRST
#undef NUMSIM_CAS_VIS_NEXT

using scalar_visitor_return_expr_t =
    scalar_visitor_return_t<expression_holder<scalar_expression>>;

#define NUMSIM_CAS_VIS_FIRST(T) T
#define NUMSIM_CAS_VIS_NEXT(T) , T
using scalar_visitor_t = visitor<NUMSIM_CAS_SCALAR_NODE_LIST(
    NUMSIM_CAS_VIS_FIRST, NUMSIM_CAS_VIS_NEXT)>;
using scalar_visitor_const_t = visitor_const<NUMSIM_CAS_SCALAR_NODE_LIST(
    NUMSIM_CAS_VIS_FIRST, NUMSIM_CAS_VIS_NEXT)>;
#undef NUMSIM_CAS_VIS_FIRST
#undef NUMSIM_CAS_VIS_NEXT

// Visitable base typedef
#define NUMSIM_CAS_VT_FIRST(T) T
#define NUMSIM_CAS_VT_NEXT(T) , T
using scalar_visitable_t =
    visitable<scalar_expression, NUMSIM_CAS_SCALAR_NODE_LIST(
                                     NUMSIM_CAS_VT_FIRST, NUMSIM_CAS_VT_NEXT)>;
#undef NUMSIM_CAS_VT_FIRST
#undef NUMSIM_CAS_VT_NEXT

// Node base alias for each concrete node T
#define NUMSIM_CAS_NB_FIRST(T) T
#define NUMSIM_CAS_NB_NEXT(T) , T
template <typename T>
using scalar_node_base_t =
    visitable_impl<scalar_expression, T,
                   NUMSIM_CAS_SCALAR_NODE_LIST(NUMSIM_CAS_NB_FIRST,
                                               NUMSIM_CAS_NB_NEXT)>;
#undef NUMSIM_CAS_NB_FIRST
#undef NUMSIM_CAS_NB_NEXT

} // namespace numsim::cas

#endif // SCALAR_VISITOR_TYPEDEF_H
