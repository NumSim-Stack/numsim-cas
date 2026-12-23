#include <numsim_cas/term_order.h>

#include <algorithm>
#include <ranges>

#include <numsim_cas/scalar/visitors/scalar_printer.h>
#include <numsim_cas/tensor/visitors/tensor_printer.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_printer.h>

namespace numsim::cas {
namespace {

using scalar_h = expression_holder<scalar_expression>;
using t2s_h = expression_holder<tensor_to_scalar_expression>;
using tensor_h = expression_holder<tensor_expression>;

// Hash order of scalars: a power, or a sum or product of one operand, sorts
// by its base, so x comes before pow(x,2); the full order breaks ties.
scalar_h pretty_base(scalar_h const &e) {
  if (auto const add = is_same_r<scalar_add>(e);
      add && add->get().symbol_map().size() == 1)
    return add->get().symbol_map().begin()->second;
  if (auto const mul = is_same_r<scalar_mul>(e);
      mul && mul->get().symbol_map().size() == 1)
    return mul->get().symbol_map().begin()->second;
  if (auto const pow = is_same_r<scalar_pow>(e))
    return pow->get().expr_lhs();
  return e;
}

// Hash order of tensor-to-scalar terms: parts without a tensor first.
bool is_scalar_like(t2s_h const &e) {
  if (!e.is_valid())
    return false;
  if (is_same<tensor_to_scalar_scalar_wrapper>(e) ||
      is_same<tensor_to_scalar_one>(e) || is_same<tensor_to_scalar_zero>(e))
    return true;
  if (auto const mul = is_same_r<tensor_to_scalar_mul>(e))
    return std::ranges::all_of(mul->get().symbol_map() | std::views::values,
                               [](auto const &f) { return is_scalar_like(f); });
  if (auto const pow = is_same_r<tensor_to_scalar_pow>(e))
    return is_scalar_like(pow->get().expr_lhs());
  if (auto const neg = is_same_r<tensor_to_scalar_negative>(e))
    return is_scalar_like(neg->get().expr());
  return false;
}

} // namespace

bool hash_term_order::less(scalar_h const &lhs, scalar_h const &rhs) const {
  auto const l = pretty_base(lhs);
  auto const r = pretty_base(rhs);
  if (l < r)
    return true;
  if (r < l)
    return false;
  return lhs < rhs;
}
bool hash_term_order::less(t2s_h const &lhs, t2s_h const &rhs) const {
  bool const l = is_scalar_like(lhs);
  if (l != is_scalar_like(rhs))
    return l;
  return lhs < rhs;
}
bool hash_term_order::less(tensor_h const &lhs, tensor_h const &rhs) const {
  return lhs < rhs;
}

print_order const &default_print_order() noexcept {
  static hash_term_order const order;
  return order;
}

} // namespace numsim::cas
