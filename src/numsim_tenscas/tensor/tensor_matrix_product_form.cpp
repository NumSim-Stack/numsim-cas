#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>

#include <optional>

namespace numsim::tenscas::detail_ip {

namespace {

using tensor_holder_t = expression_holder<tensor_expression>;

// The orientation of both operands in the matrix product A*B, which
// contracts the second slot of A with the first slot of B: an operand
// contracted on its other slot enters transposed.
class matrix_product_form {
public:
  static std::optional<matrix_product_form> of(tensor_holder_t const &lhs,
                                               sequence const &lhs_indices,
                                               tensor_holder_t const &rhs,
                                               sequence const &rhs_indices) {
    if (lhs.get().rank() != 2 || rhs.get().rank() != 2 ||
        lhs_indices.size() != 1 || rhs_indices.size() != 1)
      return std::nullopt;
    return matrix_product_form(lhs_indices[0] == 0, rhs_indices[0] == 1);
  }

  [[nodiscard]] tensor_holder_t build(tensor_holder_t const &lhs,
                                      tensor_holder_t const &rhs) const {
    return oriented(lhs, m_trans_lhs) * oriented(rhs, m_trans_rhs);
  }

private:
  matrix_product_form(bool trans_lhs, bool trans_rhs)
      : m_trans_lhs(trans_lhs), m_trans_rhs(trans_rhs) {}

  // trans() folds trans(trans(A)) and symmetric or skew operands.
  static tensor_holder_t oriented(tensor_holder_t const &t, bool transposed) {
    return transposed ? trans(t) : t;
  }

  bool m_trans_lhs;
  bool m_trans_rhs;
};

} // namespace

std::optional<tensor_holder_t> try_matrix_product(tensor_holder_t const &lhs,
                                                  sequence const &lhs_indices,
                                                  tensor_holder_t const &rhs,
                                                  sequence const &rhs_indices) {
  if (auto form = matrix_product_form::of(lhs, lhs_indices, rhs, rhs_indices))
    return form->build(lhs, rhs);
  return std::nullopt;
}

} // namespace numsim::tenscas::detail_ip
