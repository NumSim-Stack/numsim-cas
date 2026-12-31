#ifndef MAKE_TENSOR_DATA_IMP_H
#define MAKE_TENSOR_DATA_IMP_H

#include "../../numsim_tenscas_type_traits.h"
#include "tensor_data.h"
#include <numsim_tenscas/core/tenscas_error.h>

namespace numsim::tenscas {

template <typename ValueType>
class make_tensor_data_imp final
    : public tensor_data_eval_up_unary<make_tensor_data_imp<ValueType>,
                                       ValueType> {
public:
  make_tensor_data_imp() = default;
  make_tensor_data_imp(make_tensor_data_imp const &) = delete;
  make_tensor_data_imp(make_tensor_data_imp &&) = delete;
  ~make_tensor_data_imp() = default;
  const make_tensor_data_imp &operator=(make_tensor_data_imp const &) = delete;

  template <std::size_t Dim, std::size_t Rank>
  [[nodiscard]] std::unique_ptr<tensor_data_base<ValueType>> evaluate_imp() {
    return std::make_unique<tensor_data<ValueType, Dim, Rank>>();
  }

  [[nodiscard]] std::unique_ptr<tensor_data_base<ValueType>>
  mismatch(std::size_t dim, std::size_t rank) {
    if (dim > this->MaxDim_ || dim == 0) {
      throw evaluation_error(
          "make_tensor_data_imp::evaluate(dim, rank) dim > MaxDim || dim == 0");
    }
    if (rank > this->MaxRank_ || rank == 0) {
      throw evaluation_error("make_tensor_data_imp::evaluate(dim, rank) rank "
                             "> MaxRank || rank == 0");
    }
    return nullptr;
  }
};

} // namespace numsim::tenscas
#endif // MAKE_TENSOR_DATA_IMP_H
