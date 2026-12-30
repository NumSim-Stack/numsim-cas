#ifndef SCALAR_POWER_H
#define SCALAR_POWER_H

#include <numsim_tenscas/core/binary_op.h>
#include <numsim_tenscas/scalar/scalar_expression.h>

namespace numsim::tenscas {

class scalar_pow final : public binary_op<scalar_node_base_t<scalar_pow>> {
public:
  using base = binary_op<scalar_node_base_t<scalar_pow>>;

  using base::base;
  scalar_pow(scalar_pow const &expr) : base(static_cast<base const &>(expr)) {}
  scalar_pow(scalar_pow &&expr) noexcept(false)
      : base(std::move(static_cast<base &&>(expr))) {}
  scalar_pow() = delete;
  ~scalar_pow() override = default;
  const scalar_pow &operator=(scalar_pow &&) = delete;
};

// clang-format off
// template <typename T, typename... Args>
// struct update_hash<
//     numsim::tenscas::binary_op<numsim::tenscas::scalar_pow<T>, Args...>> {
//   using type_t = numsim::tenscas::binary_op<numsim::tenscas::scalar_pow<T>, Args...>;
//   std::size_t operator()(const type_t &expr) const noexcept {
//     std::size_t seed{0};
//     numsim::tenscas::hash_combine(seed, type_t::get_id());
////    if (!numsim::tenscas::is_same<numsim::tenscas::scalar_constant<T>>(
////            expr.expr_rhs())) {
//      numsim::tenscas::hash_combine(seed, expr.expr_lhs().get().hash_value());
//      numsim::tenscas::hash_combine(seed, expr.expr_rhs().get().hash_value());
////    } else {
////      numsim::tenscas::hash_combine(seed, expr.expr_lhs().get().hash_value());
////    }
//    return seed;
//  }
//};
// clang-format on
} // namespace numsim::tenscas

#endif // SCALAR_POWER_H
