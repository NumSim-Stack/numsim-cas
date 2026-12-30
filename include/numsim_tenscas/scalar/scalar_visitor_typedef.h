#ifndef SCALAR_VISITOR_TYPEDEF_H
#define SCALAR_VISITOR_TYPEDEF_H

#include <numsim_tenscas/core/visitor_base.h>
#include <numsim_tenscas/scalar/scalar_node_list.h>
#include <numsim_tenscas/type_list.h>

#include <cstdint>

namespace numsim::tenscas {

// Base expression type
class scalar_expression;

// Forward declare nodes using the list
#define NUMSIM_TENSCAS_FWD_FIRST(T) class T;
#define NUMSIM_TENSCAS_FWD_NEXT(T) class T;
NUMSIM_TENSCAS_SCALAR_NODE_LIST(NUMSIM_TENSCAS_FWD_FIRST,
                                NUMSIM_TENSCAS_FWD_NEXT)
#undef NUMSIM_TENSCAS_FWD_FIRST
#undef NUMSIM_TENSCAS_FWD_NEXT

// Build typelist of nodes
#define NUMSIM_TENSCAS_TYPELIST_FIRST(T) T
#define NUMSIM_TENSCAS_TYPELIST_NEXT(T) , T
using scalar_node_types = type_list<NUMSIM_TENSCAS_SCALAR_NODE_LIST(
    NUMSIM_TENSCAS_TYPELIST_FIRST, NUMSIM_TENSCAS_TYPELIST_NEXT)>;
#undef NUMSIM_TENSCAS_TYPELIST_FIRST
#undef NUMSIM_TENSCAS_TYPELIST_NEXT

// Fixed node ids, from the node list.
NUMSIM_TENSCAS_SCALAR_NODES(NUMSIM_TENSCAS_NODE_TYPE_AND_ID,
                            NUMSIM_TENSCAS_NODE_ID, NUMSIM_TENSCAS_NODE_ID)
static_assert(node_ids_unique<scalar_node_types>::value,
              "scalar node ids must be unique");

template <typename T> struct get_index<T, scalar_expression> {
  static_assert(type_list_contains_v<T, scalar_node_types>,
                "not a scalar node: declare it in the scalar node list");
  static constexpr std::uint16_t index = node_id<T>::value;
};

// Visitor typedefs
#define NUMSIM_TENSCAS_VIS_FIRST(T) T
#define NUMSIM_TENSCAS_VIS_NEXT(T) , T
template <typename ReturnType>
using scalar_visitor_return_t =
    visitor_return<ReturnType,
                   NUMSIM_TENSCAS_SCALAR_NODE_LIST(NUMSIM_TENSCAS_VIS_FIRST,
                                                   NUMSIM_TENSCAS_VIS_NEXT)>;
#undef NUMSIM_TENSCAS_VIS_FIRST
#undef NUMSIM_TENSCAS_VIS_NEXT

using scalar_visitor_return_expr_t =
    scalar_visitor_return_t<expression_holder<scalar_expression>>;

#define NUMSIM_TENSCAS_VIS_FIRST(T) T
#define NUMSIM_TENSCAS_VIS_NEXT(T) , T
using scalar_visitor_t = visitor<NUMSIM_TENSCAS_SCALAR_NODE_LIST(
    NUMSIM_TENSCAS_VIS_FIRST, NUMSIM_TENSCAS_VIS_NEXT)>;
using scalar_visitor_const_t = visitor_const<NUMSIM_TENSCAS_SCALAR_NODE_LIST(
    NUMSIM_TENSCAS_VIS_FIRST, NUMSIM_TENSCAS_VIS_NEXT)>;
#undef NUMSIM_TENSCAS_VIS_FIRST
#undef NUMSIM_TENSCAS_VIS_NEXT

// Visitable base typedef
#define NUMSIM_TENSCAS_VT_FIRST(T) T
#define NUMSIM_TENSCAS_VT_NEXT(T) , T
using scalar_visitable_t =
    visitable<scalar_expression,
              NUMSIM_TENSCAS_SCALAR_NODE_LIST(NUMSIM_TENSCAS_VT_FIRST,
                                              NUMSIM_TENSCAS_VT_NEXT)>;
#undef NUMSIM_TENSCAS_VT_FIRST
#undef NUMSIM_TENSCAS_VT_NEXT

// Node base alias for each concrete node T
#define NUMSIM_TENSCAS_NB_FIRST(T) T
#define NUMSIM_TENSCAS_NB_NEXT(T) , T
template <typename T>
using scalar_node_base_t =
    visitable_impl<scalar_expression, T,
                   NUMSIM_TENSCAS_SCALAR_NODE_LIST(NUMSIM_TENSCAS_NB_FIRST,
                                                   NUMSIM_TENSCAS_NB_NEXT)>;
#undef NUMSIM_TENSCAS_NB_FIRST
#undef NUMSIM_TENSCAS_NB_NEXT

} // namespace numsim::tenscas

#endif // SCALAR_VISITOR_TYPEDEF_H
