#ifndef TENSOR_MUL_H
#define TENSOR_MUL_H

#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/n_ary_vector.h>
#include <numsim_cas/tensor/tensor_expression.h>

namespace numsim::cas {

class tensor_mul final : public n_ary_vector<tensor_node_base_t<tensor_mul>> {
public:
  using base = n_ary_vector<tensor_node_base_t<tensor_mul>>;
  tensor_mul(std::size_t dim, std::size_t rank) : base(dim, rank) {}
  tensor_mul(tensor_mul const &add)
      : base(static_cast<const base &>(add), add.dim(), add.rank()) {}
  // The factors of mul as a product of another rank, for one that gains
  // factors.
  tensor_mul(tensor_mul const &mul, std::size_t rank)
      : base(static_cast<const base &>(mul), mul.dim(), rank) {}
  // NOLINTNEXTLINE(performance-noexcept-move-constructor)
  tensor_mul(tensor_mul &&add) noexcept(base::nothrow_move)
      : base(static_cast<base &&>(add), add.dim(), add.rank()) {}
  ~tensor_mul() override = default;
  const tensor_mul &operator=(tensor_mul &&) = delete;

  // A tensor product has no coefficient: no consumer reads one. A factor of
  // the whole product is a tensor_scalar_mul around it.
  void set_coeff([[maybe_unused]] expr_holder_t const &coeff) {
    throw invalid_expression_error(
        "tensor_mul: a tensor product has no coefficient");
  }
};

} // NAMESPACE numsim::cas

#endif // TENSOR_MUL_H
