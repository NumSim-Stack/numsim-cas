#include <numsim_tenscas/tensor/projector_algebra.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_functions.h>

#include <algorithm>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace numsim::tenscas::detail_ip {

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

// Slot x after the slots s and t are removed.
std::size_t without(std::size_t x, std::size_t s, std::size_t t) {
  return x - (x > s ? 1 : 0) - (x > t ? 1 : 0);
}

// e with the output slot of its slot j given by q[j]
tensor_holder_t reorder(tensor_holder_t e, sequence q) {
  if (detail::is_identity_permutation(q))
    return e;
  return permute_indices(std::move(e), std::move(q));
}

std::optional<std::size_t> position_in(sequence const &seq, std::size_t x) {
  auto const it = std::ranges::find(seq, x);
  if (it == seq.end())
    return std::nullopt;
  return static_cast<std::size_t>(it - seq.begin());
}

// The slots of a rank-r operand that stay after the contracted ones.
std::vector<std::size_t> free_slots(std::size_t rank,
                                    sequence const &contracted) {
  std::vector<std::size_t> out;
  for (std::size_t k = 0; k < rank; ++k)
    if (!position_in(contracted, k))
      out.push_back(k);
  return out;
}

// seq without the entries of the slots i and j, renumbered
sequence drop(sequence const &seq, std::size_t i, std::size_t j, std::size_t s,
              std::size_t t) {
  sequence out;
  for (std::size_t k = 0; k < seq.size(); ++k)
    if (k != i && k != j)
      out.push_back(without(seq[k], s, t));
  return out;
}

sequence slot_pair(std::size_t s, std::size_t t) {
  sequence out;
  out.push_back(s);
  out.push_back(t);
  return out;
}

tensor_holder_t partial_trace(tensor_holder_t const &a, std::size_t s,
                              std::size_t t);

// The contraction of the slots s < t of a (rank >= 3) as an expression in the
// parts of a, or nullopt where a does not split.
std::optional<tensor_holder_t>
fold_partial_trace(tensor_holder_t const &a, std::size_t s, std::size_t t) {
  const auto dim = a.get().dim();
  const auto rank = a.get().rank();

  if (auto const partner = delta_partners(a)) {
    auto p = *partner;
    const bool closed = p[s] == t;
    if (!closed) {
      p[p[s]] = p[t];
      p[p[t]] = p[s];
    }
    sequence lo, hi;
    for (std::size_t k = 0; k < rank; ++k)
      if (k != s && k != t && k < p[k]) {
        lo.push_back(without(k, s, t));
        hi.push_back(without(p[k], s, t));
      }
    auto delta = reorder(make_expression<identity_tensor>(dim, rank - 2),
                         concat(lo, hi));
    if (!closed)
      return delta;
    return make_scalar_constant(static_cast<int>(dim)) * std::move(delta);
  }

  if (is_same<tensor_add>(a)) {
    auto const &add = a.get<tensor_add>();
    auto const trace_of = [&](tensor_holder_t const &term) {
      return inner_product(make_expression<identity_tensor>(dim, 2),
                           sequence{1, 2}, term, slot_pair(s, t));
    };
    tensor_holder_t sum;
    if (add.coeff().is_valid())
      sum = trace_of(add.coeff());
    for (auto const &term : add.symbol_map() | std::views::values)
      sum = sum.is_valid() ? sum + trace_of(term) : trace_of(term);
    return sum;
  }

  if (is_same<outer_product_wrapper>(a)) {
    auto const &op = a.get<outer_product_wrapper>();
    auto const &b = op.expr_lhs();
    auto const &c = op.expr_rhs();
    auto const &pb = op.indices_lhs();
    auto const &pc = op.indices_rhs();
    auto const sb = position_in(pb, s), tb = position_in(pb, t);
    auto const sc = position_in(pc, s), tc = position_in(pc, t);
    // both slots in one factor: the partial trace of that factor
    auto const inside = [&](tensor_holder_t const &f, sequence const &pf,
                            std::size_t i, std::size_t j,
                            tensor_holder_t const &g, sequence const &pg) {
      auto rest = drop(pg, pg.size(), pg.size(), s, t);
      if (f.get().rank() == 2)
        return trace(f) * reorder(g, std::move(rest));
      return otimes(partial_trace(f, std::min(i, j), std::max(i, j)),
                    drop(pf, i, j, s, t), g, std::move(rest));
    };
    if (sb && tb)
      return inside(b, pb, *sb, *tb, c, pc);
    if (sc && tc)
      return inside(c, pc, *sc, *tc, b, pb);
    // one slot in each factor: the factors contract over them
    const auto i = sb ? *sb : *tb;
    const auto j = sc ? *sc : *tc;
    auto q = drop(pb, i, i, s, t);
    for (auto x : drop(pc, j, j, s, t))
      q.push_back(x);
    sequence bi, cj;
    bi.push_back(i);
    cj.push_back(j);
    return reorder(inner_product(b, std::move(bi), c, std::move(cj)),
                   std::move(q));
  }

  if (is_same<permute_indices_wrapper>(a)) {
    auto const &pw = a.get<permute_indices_wrapper>();
    auto const &q = pw.indices();
    const auto i = *position_in(q, s), j = *position_in(q, t);
    return reorder(partial_trace(pw.expr(), std::min(i, j), std::max(i, j)),
                   drop(q, i, j, s, t));
  }

  if (is_same<tensor_projector>(a)) {
    auto const &proj = a.get<tensor_projector>();
    // over one side of a rank-2 projector: the projection of I
    if (proj.acts_on_rank() != 2 || !(t == s + 1 && s % 2 == 0))
      return std::nullopt;
    tensor_holder_t id = make_expression<identity_tensor>(dim, 2);
    switch (classify(proj)) {
    case ProjKind::Sym:
      return sym(id);
    case ProjKind::Skew:
      return skew(id);
    case ProjKind::Vol:
      return vol(id);
    case ProjKind::Dev:
      return dev(id);
    default:
      return std::nullopt;
    }
  }

  if (!is_same<inner_product_wrapper>(a))
    return std::nullopt;
  auto const &ip = a.get<inner_product_wrapper>();
  auto const &b = ip.expr_lhs();
  auto const &c = ip.expr_rhs();
  auto const &bi = ip.indices_lhs();
  auto const &ci = ip.indices_rhs();
  auto const free_b = free_slots(b.get().rank(), bi);
  auto const free_c = free_slots(c.get().rank(), ci);

  // a partial trace of a partial trace: the pairs of the operand commute
  if (free_b.empty() && is_same<identity_tensor>(b) && b.get().rank() == 2) {
    const auto u = ci[0], v = ci[1];
    const auto i = free_c[s], j = free_c[t];
    const auto i2 = without(u, i, j), j2 = without(v, i, j);
    if (auto inner = fold_partial_trace(c, i, j))
      return inner_product(b, sequence{1, 2}, std::move(*inner),
                           slot_pair(i2, j2));
    // the pair with the lower slots contracts first
    if (std::pair{i, j} < std::pair{u, v})
      return partial_trace(partial_trace(c, i, j), i2, j2);
    return std::nullopt;
  }

  // both slots in one factor: trace that factor, then contract
  auto const renumbered = [](sequence const &seq, std::size_t i,
                             std::size_t j) {
    return drop(seq, seq.size(), seq.size(), i, j);
  };
  if (t < free_b.size()) {
    const auto i = free_b[s], j = free_b[t];
    return inner_product(partial_trace(b, i, j), renumbered(bi, i, j), c,
                         sequence{ci});
  }
  if (s >= free_b.size()) {
    const auto i = free_c[s - free_b.size()], j = free_c[t - free_b.size()];
    return inner_product(b, sequence{bi}, partial_trace(c, i, j),
                         renumbered(ci, i, j));
  }
  return std::nullopt;
}

// I:a over the slots s < t of a, with I on the left
tensor_holder_t partial_trace(tensor_holder_t const &a, std::size_t s,
                              std::size_t t) {
  if (auto r = fold_partial_trace(a, s, t))
    return std::move(*r);
  return make_expression<inner_product_wrapper>(
      make_expression<identity_tensor>(a.get().dim(), 2), sequence{1, 2}, a,
      slot_pair(s, t));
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
  // both slots of one pair contracted is a trace over a's slots; I of rank 2
  // does nothing else
  if (d_rank == 2 && d_idx.size() == 2 && a_rank > 2)
    return partial_trace(a, std::min(a_idx[0], a_idx[1]),
                         std::max(a_idx[0], a_idx[1]));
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

} // namespace numsim::tenscas::detail_ip
