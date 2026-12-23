#include <numsim_cas/term_order.h>

#include <algorithm>
#include <ranges>
#include <utility>
#include <vector>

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

// Stable sort by (key, holder), each key computed once.
template <typename Holder, typename KeyOf>
void sort_by_hash_key(std::vector<Holder> &operands, KeyOf key_of) {
  using key_t = decltype(key_of(operands.front()));
  std::vector<std::pair<key_t, Holder>> keyed;
  keyed.reserve(operands.size());
  for (auto &h : operands)
    keyed.emplace_back(key_of(h), std::move(h));
  std::stable_sort(keyed.begin(), keyed.end());
  for (std::size_t i = 0; i < keyed.size(); ++i)
    operands[i] = std::move(keyed[i].second);
}

void sort_scalars(std::vector<scalar_h> &operands) {
  sort_by_hash_key(operands, pretty_base);
}

void sort_t2s(std::vector<t2s_h> &operands) {
  sort_by_hash_key(operands, [](t2s_h const &e) { return !is_scalar_like(e); });
}

} // namespace

template <typename ExprBase>
void term_order<ExprBase>::sort_terms(std::vector<expr_holder_t> &terms) const {
  std::ranges::stable_sort(
      terms, [this](auto const &l, auto const &r) { return less(l, r); });
}

template <typename ExprBase>
void term_order<ExprBase>::sort_factors(
    std::vector<expr_holder_t> &factors) const {
  std::ranges::stable_sort(factors, [this](auto const &l, auto const &r) {
    return less_factor(l, r);
  });
}

template class term_order<scalar_expression>;
template class term_order<tensor_to_scalar_expression>;
template class term_order<tensor_expression>;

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

void hash_term_order::sort_terms(std::vector<scalar_h> &terms) const {
  sort_scalars(terms);
}
void hash_term_order::sort_terms(std::vector<t2s_h> &terms) const {
  sort_t2s(terms);
}
void hash_term_order::sort_factors(std::vector<scalar_h> &factors) const {
  sort_scalars(factors);
}
void hash_term_order::sort_factors(std::vector<t2s_h> &factors) const {
  sort_t2s(factors);
}

print_order const &default_print_order() noexcept {
  static hash_term_order const order;
  return order;
}

} // namespace numsim::cas
