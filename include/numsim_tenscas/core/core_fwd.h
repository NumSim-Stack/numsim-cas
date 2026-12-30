#ifndef CORE_FWD_H
#define CORE_FWD_H

#include <string_view>

namespace numsim::tenscas {
template <typename ThisBase, typename BaseLHS, typename BaseRHS>
class binary_op;
template <typename ExprBase> class expression_holder;
class expression;
template <typename Base> class n_ary_tree;
template <typename Base> class n_ary_vector;
class scalar_number;
template <typename BaseExpr> class symbol_base;
template <typename ThisBase, typename ExprBase> class unary_op;

namespace detail {
// The name of a fact or space tag, as `value`. Each tag specializes it beside
// its definition; a tag without one fails to compile where it is named.
template <typename Tag> struct tag_name;
} // namespace detail
} // namespace numsim::tenscas

// Names a tag by its own spelling; expanded in namespace detail.
#define NUMSIM_TENSCAS_TAG_NAME(TAG)                                           \
  template <> struct tag_name<TAG> {                                           \
    static constexpr std::string_view value = #TAG;                            \
  };
#endif // CORE_FWD_H
