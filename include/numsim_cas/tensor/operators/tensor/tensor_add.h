#ifndef TENSOR_ADD_H
#define TENSOR_ADD_H

#include <numsim_cas/core/n_ary_tree.h>
#include <numsim_cas/tensor/tensor_expression.h>

namespace numsim::cas {

template <> inline constexpr bool is_sum_node_v<tensor_add> = true;

class tensor_add final : public n_ary_tree<tensor_node_base_t<tensor_add>> {
public:
  using base = n_ary_tree<tensor_node_base_t<tensor_add>>;
  using expr_holder_t = expression_holder<tensor_expression>;

  tensor_add(std::size_t dim, std::size_t rank) : base(dim, rank) {}
  tensor_add(tensor_add const &add)
      : base(static_cast<const base &>(add), add.dim(), add.rank()) {}
  // NOLINTNEXTLINE(performance-noexcept-move-constructor)
  tensor_add(tensor_add &&add) noexcept(base::nothrow_move)
      : base(static_cast<base &&>(add), add.dim(), add.rank()) {}
  ~tensor_add() override = default;
  const tensor_add &operator=(tensor_add &&) = delete;
};

} // NAMESPACE numsim::cas

#endif // TENSOR_ADD_H
