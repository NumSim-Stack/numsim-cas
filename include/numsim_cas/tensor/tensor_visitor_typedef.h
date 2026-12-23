#ifndef TENSOR_VISITOR_TYPEDEF_H
#define TENSOR_VISITOR_TYPEDEF_H

#include <cstdint>
#include <numsim_cas/core/visitor_base.h>
#include <numsim_cas/tensor/tensor_node_list.h>
#include <numsim_cas/type_list.h>

namespace numsim::cas {

// Base expression type
class tensor_expression;

// Forward declare nodes using the list
#define NUMSIM_CAS_FWD_FIRST(T) class T;
#define NUMSIM_CAS_FWD_NEXT(T) class T;
NUMSIM_CAS_TENSOR_NODE_LIST(NUMSIM_CAS_FWD_FIRST, NUMSIM_CAS_FWD_NEXT)
#undef NUMSIM_CAS_FWD_FIRST
#undef NUMSIM_CAS_FWD_NEXT

// Build typelist of nodes
#define NUMSIM_CAS_TYPELIST_FIRST(T) T
#define NUMSIM_CAS_TYPELIST_NEXT(T) , T
using tensor_node_types = type_list<NUMSIM_CAS_TENSOR_NODE_LIST(
    NUMSIM_CAS_TYPELIST_FIRST, NUMSIM_CAS_TYPELIST_NEXT)>;
#undef NUMSIM_CAS_TYPELIST_FIRST
#undef NUMSIM_CAS_TYPELIST_NEXT

// Fixed node ids (see node_id): never renumber; a new node takes the next.
NUMSIM_CAS_NODE_ID(tensor, 0)
NUMSIM_CAS_NODE_ID(tensor_add, 1)
NUMSIM_CAS_NODE_ID(tensor_mul, 2)
NUMSIM_CAS_NODE_ID(tensor_pow, 3)
NUMSIM_CAS_NODE_ID(tensor_negative, 4)
NUMSIM_CAS_NODE_ID(inner_product_wrapper, 5)
NUMSIM_CAS_NODE_ID(permute_indices_wrapper, 6)
NUMSIM_CAS_NODE_ID(outer_product_wrapper, 7)
NUMSIM_CAS_NODE_ID(simple_outer_product, 8)
NUMSIM_CAS_NODE_ID(tensor_inv, 9)
NUMSIM_CAS_NODE_ID(tensor_eigenprojection, 10)
NUMSIM_CAS_NODE_ID(tensor_eigenvector, 11)
NUMSIM_CAS_NODE_ID(tensor_isotropic_function, 12)
NUMSIM_CAS_NODE_ID(tensor_zero, 13)
NUMSIM_CAS_NODE_ID(tensor_projector, 14)
NUMSIM_CAS_NODE_ID(identity_tensor, 15)
NUMSIM_CAS_NODE_ID(levi_civita_tensor, 16)
NUMSIM_CAS_NODE_ID(tensor_scalar_mul, 17)
NUMSIM_CAS_NODE_ID(tensor_to_scalar_with_tensor_mul, 18)
NUMSIM_CAS_NODE_ID(tensor_if_then_else_scalar, 19)
NUMSIM_CAS_NODE_ID(tensor_if_then_else_t2s, 20)
static_assert(node_ids_unique<tensor_node_types>::value,
              "tensor node ids must be unique");

template <typename T> struct get_index<T, tensor_expression> {
  static constexpr std::uint16_t index = node_id<T>::value;
};

// Visitor typedefs
#define NUMSIM_CAS_VIS_FIRST(T) T
#define NUMSIM_CAS_VIS_NEXT(T) , T
template <typename ReturnType>
using tensor_visitor_return_t =
    visitor_return<ReturnType, NUMSIM_CAS_TENSOR_NODE_LIST(
                                   NUMSIM_CAS_VIS_FIRST, NUMSIM_CAS_VIS_NEXT)>;
#undef NUMSIM_CAS_VIS_FIRST
#undef NUMSIM_CAS_VIS_NEXT

using tensor_visitor_return_expr_t =
    tensor_visitor_return_t<expression_holder<tensor_expression>>;

#define NUMSIM_CAS_VIS_FIRST(T) T
#define NUMSIM_CAS_VIS_NEXT(T) , T
using tensor_visitor_t = visitor<NUMSIM_CAS_TENSOR_NODE_LIST(
    NUMSIM_CAS_VIS_FIRST, NUMSIM_CAS_VIS_NEXT)>;
using tensor_visitor_const_t = visitor_const<NUMSIM_CAS_TENSOR_NODE_LIST(
    NUMSIM_CAS_VIS_FIRST, NUMSIM_CAS_VIS_NEXT)>;
#undef NUMSIM_CAS_VIS_FIRST
#undef NUMSIM_CAS_VIS_NEXT

// Visitable base typedef
#define NUMSIM_CAS_VT_FIRST(T) T
#define NUMSIM_CAS_VT_NEXT(T) , T
using tensor_visitable_t =
    visitable<tensor_expression, NUMSIM_CAS_TENSOR_NODE_LIST(
                                     NUMSIM_CAS_VT_FIRST, NUMSIM_CAS_VT_NEXT)>;
#undef NUMSIM_CAS_VT_FIRST
#undef NUMSIM_CAS_VT_NEXT

// Node base alias for each concrete node T
#define NUMSIM_CAS_NB_FIRST(T) T
#define NUMSIM_CAS_NB_NEXT(T) , T
template <typename T>
using tensor_node_base_t =
    visitable_impl<tensor_expression, T,
                   NUMSIM_CAS_TENSOR_NODE_LIST(NUMSIM_CAS_NB_FIRST,
                                               NUMSIM_CAS_NB_NEXT)>;
#undef NUMSIM_CAS_NB_FIRST
#undef NUMSIM_CAS_NB_NEXT

} // namespace numsim::cas

#endif // TENSOR_VISITOR_TYPEDEF_H
