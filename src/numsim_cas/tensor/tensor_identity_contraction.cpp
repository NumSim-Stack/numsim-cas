#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>

#include <algorithm>
#include <optional>
#include <vector>

namespace numsim::cas::detail_ip {

namespace {

using tensor_holder_t = expression_holder<tensor_expression>;

// partner[s] is the slot tied to slot s by a Kronecker delta, for the
// identity tensor and for any index permutation of it. Odd ranks have no
// pairing.
std::optional<std::vector<std::size_t>>
delta_partners(tensor_holder_t const &e) {
  if (e.get().rank() == 0 || e.get().rank() % 2 != 0)
    return std::nullopt;
  auto pairing = [](std::size_t rank) {
    std::vector<std::size_t> p(rank);
    const auto half = rank / 2;
    for (std::size_t s = 0; s < rank; ++s)
      p[s] = s < half ? s + half : s - half;
    return p;
  };
  if (is_same<identity_tensor>(e))
    return pairing(e.get().rank());
  if (!is_same<permute_indices_wrapper>(e))
    return std::nullopt;
  auto const &pw = e.get<permute_indices_wrapper>();
  if (!is_same<identity_tensor>(pw.expr()))
    return std::nullopt;
  // slot j of the identity lands on output slot q[j]
  auto const &q = pw.indices();
  auto const base = pairing(q.size());
  std::vector<std::size_t> p(q.size());
  for (std::size_t j = 0; j < q.size(); ++j)
    p[q[j]] = q[base[j]];
  return p;
}

// a contracted with the delta product d; d_first tells which operand
// supplies the leading output slots.
std::optional<tensor_holder_t> contract(tensor_holder_t const &a,
                                        sequence const &a_idx,
                                        tensor_holder_t const &d,
                                        sequence const &d_idx, bool d_first) {
  auto partner = delta_partners(d);
  if (!partner)
    return std::nullopt;
  const auto d_rank = d.get().rank();
  const auto a_rank = a.get().rank();
  std::vector<bool> d_contracted(d_rank, false), a_contracted(a_rank, false);
  for (auto s : d_idx)
    d_contracted[s] = true;
  for (auto s : a_idx)
    a_contracted[s] = true;
  // both slots of one pair contracted is a trace over a's slots
  for (auto s : d_idx)
    if (d_contracted[(*partner)[s]])
      return std::nullopt;

  const auto a_free = a_rank - a_idx.size();
  const auto d_free = d_rank - d_idx.size();
  const auto a_offset = d_first ? d_free : 0;
  std::size_t d_pos = d_first ? 0 : a_free;
  std::vector<std::size_t> out_of_d(d_rank);
  for (std::size_t s = 0; s < d_rank; ++s)
    if (!d_contracted[s])
      out_of_d[s] = d_pos++;

  sequence a_out(a_rank);
  std::size_t a_pos = a_offset;
  for (std::size_t s = 0; s < a_rank; ++s)
    if (!a_contracted[s])
      a_out[s] = a_pos++;
  std::vector<bool> d_used(d_rank, false);
  for (std::size_t k = 0; k < a_idx.size(); ++k) {
    const auto p = (*partner)[d_idx[k]];
    a_out[a_idx[k]] = out_of_d[p];
    d_used[p] = true;
  }

  // pairs of d untouched by the contraction stay as an identity factor
  sequence lo, hi;
  for (std::size_t s = 0; s < d_rank; ++s) {
    const auto p = (*partner)[s];
    if (!d_contracted[s] && !d_used[s] && s < p) {
      lo.push_back(out_of_d[s]);
      hi.push_back(out_of_d[p]);
    }
  }
  if (!lo.empty()) {
    auto id = make_expression<identity_tensor>(a.get().dim(), 2 * lo.size());
    return otimes(a, std::move(a_out), std::move(id), concat(lo, hi));
  }
  if (detail::is_identity_permutation(a_out))
    return a;
  if (a_rank == 2 && a_out == sequence{2, 1})
    return trans(a);
  return permute_indices(a, std::move(a_out));
}

} // namespace

std::optional<tensor_holder_t>
try_contract_identity(tensor_holder_t const &lhs, sequence const &lhs_indices,
                      tensor_holder_t const &rhs, sequence const &rhs_indices) {
  if (auto r = contract(lhs, lhs_indices, rhs, rhs_indices, false))
    return r;
  return contract(rhs, rhs_indices, lhs, lhs_indices, true);
}

} // namespace numsim::cas::detail_ip
