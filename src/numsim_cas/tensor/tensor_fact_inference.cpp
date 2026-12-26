#include <numsim_cas/tensor/tensor_fact_inference.h>

#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/tensor/projector_algebra.h>
#include <numsim_cas/tensor/tensor_assume.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>

#include <algorithm>
#include <atomic>
#include <ranges>

namespace numsim::cas {
namespace {

using holder = expression_holder<tensor_expression>;
using space_t = std::optional<tensor_space>;

// The inferred facts without a copy, valid until the node is edited.
tensor_fact_view inferred_view(holder const &expr) {
  auto const &node = expr.get();
  if (node.is_symbol())
    return {node.space(), node.tensor_algebra_assumptions()};
  infer_tensor_facts(expr);
  auto const &facts = *node.inferred_facts().find();
  return {facts.space, facts.algebra};
}

// The rules read the inferred facts of the operands.
space_t const &space_of(holder const &e) { return inferred_view(e).space; }

bool holds(holder const &e, tensor_algebra_assumption const &fact) {
  return inferred_view(e).algebra.contains(fact);
}

bool orthogonal_family(holder const &e) {
  return holds(e, orthogonal{}) || holds(e, proper_rotation{}) ||
         holds(e, improper_rotation{});
}

// is_symmetric on the inferred facts.
bool symmetric(holder const &e) {
  if (is_same<tensor_zero>(e) || holds(e, positive_definite{}) ||
      holds(e, positive_semidefinite{}))
    return true;
  auto const &sp = space_of(e);
  if (!sp)
    return false;
  if (std::holds_alternative<MinorMajor>(sp->perm) &&
      std::holds_alternative<AnyTraceTag>(sp->trace))
    return true;
  auto const kind = classify_space(*sp);
  return kind == ProjKind::Sym || kind == ProjKind::Vol ||
         kind == ProjKind::Dev;
}

bool definite(holder const &e) { return holds(e, positive_definite{}); }

bool semidefinite(holder const &e) {
  return definite(e) || holds(e, positive_semidefinite{});
}

// pow(W, k) of a skew W is negative semidefinite for k = 2 mod 4, as
// W^2 = -trans(W)*W; so is -X for a semidefinite X.
bool neg_semidefinite(holder const &e) {
  if (auto const *n = detail::as<tensor_negative>(e))
    return semidefinite(n->expr());
  auto const *p = detail::as<tensor_pow>(e);
  if (!p)
    return false;
  auto const &sp = space_of(p->expr_lhs());
  auto const k = try_int_constant(p->expr_rhs());
  return sp && std::holds_alternative<Skew>(sp->perm) && k && *k % 4 == 2;
}

bool perm_is_symmetric_or_skew(space_t const &sp) {
  return sp && (std::holds_alternative<Symmetric>(sp->perm) ||
                std::holds_alternative<Skew>(sp->perm));
}

// a is ±trans(b) by structure, as the operators read it before they mark a
// sum or a product: a symmetric or skew b is no transpose pair.
std::optional<bool> transpose_pair(holder const &a, holder const &b) {
  auto const *core = &b;
  while (auto const *n = detail::as<tensor_negative>(*core))
    core = &n->expr();
  if (perm_is_symmetric_or_skew(space_of(*core)))
    return std::nullopt;
  return detail::transpose_parity(a, b);
}

// PD/PSD imply a symmetric space unless a finer one is known; as
// detail::set_symmetric_unless_more_specific.
space_t symmetric_unless_more_specific(space_t sp, std::size_t rank) {
  if (sp) {
    auto const kind = classify_space(*sp);
    if (kind == ProjKind::Sym || kind == ProjKind::Vol || kind == ProjKind::Dev)
      return sp;
    if (std::holds_alternative<Minor>(sp->perm) ||
        std::holds_alternative<MinorMajor>(sp->perm))
      return sp;
  }
  if (rank != 2)
    return sp;
  return tensor_space{Symmetric{}, AnyTraceTag{}};
}

// c*T keeps PD for a positive c and PSD for a nonnegative one.
void scaled_definiteness(bool positive, bool nonnegative, holder const &t,
                         tensor_algebra_assumption_manager &out) {
  if (!(positive || nonnegative) || !semidefinite(t))
    return;
  if (positive && definite(t))
    out.insert(positive_definite{});
  out.insert(positive_semidefinite{});
}

tensor_space const symmetric_space{Symmetric{}, AnyTraceTag{}};
tensor_space const skew_space{Skew{}, AnyTraceTag{}};

// A term and its transpose add to a symmetric part (t + trans(t)) or a skew
// one (t - trans(t)); the sum joins these parts and the other terms' spaces.
space_t sum_space(tensor_add const &sum) {
  std::vector<holder> terms;
  for (auto const &t : sum.symbol_map() | std::views::values)
    terms.push_back(t);
  std::vector<bool> paired(terms.size(), false);
  space_t joined;
  for (std::size_t i = 0; i < terms.size(); ++i) {
    if (paired[i])
      continue;
    space_t part = space_of(terms[i]);
    for (std::size_t j = i + 1; sum.rank() == 2 && j < terms.size(); ++j) {
      if (paired[j])
        continue;
      auto p = transpose_pair(terms[i], terms[j]);
      if (!p)
        p = transpose_pair(terms[j], terms[i]);
      if (!p)
        continue;
      paired[j] = true;
      part = *p ? skew_space : symmetric_space;
      break;
    }
    if (!part)
      return std::nullopt;
    joined = i == 0 ? part : join_tensor_space(*joined, *part);
    if (!joined)
      return std::nullopt;
  }
  return joined;
}

// Whether the first and last k factors of a product are transposes, factor
// i pairing with factor n-1-i as trans() reverses a product: false for
// trans(Y), true for -trans(Y).
std::optional<bool> transposed_halves(expr_vector<holder> const &f,
                                      std::size_t k) {
  auto const n = f.size();
  bool odd{false};
  for (std::size_t i = 0; i < k; ++i) {
    auto const p = detail::transpose_parity(f[i], f[n - 1 - i]);
    if (!p)
      return std::nullopt;
    odd = odd != *p;
  }
  return odd;
}

// trans(Y)*Y is symmetric PSD and -trans(Y)*Y symmetric, for a product Y
// too. trans(Y)*M*Y keeps M's space and definiteness for an orthogonal Y; it
// is symmetric for a symmetric M (PSD for a PSD M) and skew for a skew M.
void product_facts(holder const &e, detail::inferred_tensor_facts &out) {
  auto const &factors = e.get<tensor_mul>().data();
  auto const n = factors.size();
  if (n < 2 || !std::ranges::all_of(factors, [](holder const &f) {
        return f.get().rank() == 2;
      }))
    return;
  auto const sign = transposed_halves(factors, n / 2);
  if (!sign)
    return;
  if (n % 2 == 0) {
    out.space = symmetric_space;
    if (!*sign)
      out.algebra.insert(positive_semidefinite{});
    return;
  }
  auto const &mid = factors[n / 2];
  if (n == 3 && !*sign &&
      (orthogonal_family(factors[0]) || orthogonal_family(factors[2]))) {
    out.space = space_of(mid);
    if (definite(mid))
      out.algebra.insert(positive_definite{});
    if (semidefinite(mid))
      out.algebra.insert(positive_semidefinite{});
    return;
  }
  if (symmetric(mid)) {
    out.space = symmetric_space;
    if (*sign ? neg_semidefinite(mid) : semidefinite(mid))
      out.algebra.insert(positive_semidefinite{});
  } else if (auto const &sp = space_of(mid);
             sp && std::holds_alternative<Skew>(sp->perm)) {
    out.space = skew_space;
  }
}

void inverse_facts(tensor_inv const &inv, detail::inferred_tensor_facts &out) {
  if (auto const &sp = space_of(inv.expr())) {
    if (inv.rank() == 2) {
      // tr(inv(D)) != 0: a trace-free tag becomes the symmetric one.
      if (std::holds_alternative<DeviatoricTag>(sp->trace) ||
          std::holds_alternative<HarmonicTag>(sp->trace))
        out.space = tensor_space{Symmetric{}, AnyTraceTag{}};
      else
        out.space = sp;
    } else if (std::holds_alternative<Minor>(sp->perm) ||
               std::holds_alternative<MinorMajor>(sp->perm)) {
      out.space = sp;
    }
  }
  if (!semidefinite(inv.expr()))
    return;
  if (definite(inv.expr()))
    out.algebra.insert(positive_definite{});
  out.algebra.insert(positive_semidefinite{});
  out.space = symmetric_unless_more_specific(out.space, inv.rank());
}

// Symmetric and volumetric tensors keep their space under powers, a
// trace-free one becomes symmetric. An even power of a symmetric tensor is
// PSD. A power of a skew tensor is skew for an odd exponent, else symmetric,
// and PSD for a multiple of 4.
void power_facts(tensor_pow const &p, detail::inferred_tensor_facts &out) {
  auto const &sp = space_of(p.expr_lhs());
  if (!sp)
    return;
  auto const k = try_int_constant(p.expr_rhs());
  if (std::holds_alternative<Symmetric>(sp->perm)) {
    if (std::holds_alternative<AnyTraceTag>(sp->trace) ||
        std::holds_alternative<VolumetricTag>(sp->trace))
      out.space = sp;
    else
      out.space = symmetric_space;
    if (k && *k % 2 == 0)
      out.algebra.insert(positive_semidefinite{});
  } else if (std::holds_alternative<Skew>(sp->perm) && k) {
    out.space = *k % 2 == 0 ? symmetric_space : skew_space;
    if (*k % 4 == 0)
      out.algebra.insert(positive_semidefinite{});
  }
}

template <typename Branch> space_t branch_join(Branch const &b) {
  auto const &then_sp = space_of(b.expr_then());
  auto const &else_sp = space_of(b.expr_else());
  if (then_sp && else_sp)
    return join_tensor_space(*then_sp, *else_sp);
  return std::nullopt;
}

// -(c*T) for a negative c is (-c)*T with a positive coefficient.
void negation_facts(tensor_negative const &n,
                    detail::inferred_tensor_facts &out) {
  auto const &x = n.expr();
  out.space = space_of(x);
  if (out.space && std::holds_alternative<Skew>(out.space->perm) &&
      orthogonal_family(x))
    out.algebra.insert(orthogonal{});
  // -(-trans(Y)*Y) and -(-trans(Y)*M*Y) for a PSD M are PSD
  if (auto const *m = detail::as<tensor_mul>(x)) {
    auto const &f = m->data();
    if (f.size() >= 2 &&
        std::ranges::all_of(
            f, [](holder const &g) { return g.get().rank() == 2; }) &&
        transposed_halves(f, f.size() / 2) == std::optional<bool>{true} &&
        (f.size() % 2 == 0 || semidefinite(f[f.size() / 2])))
      out.algebra.insert(positive_semidefinite{});
  }
  if (auto const *m = detail::as<tensor_scalar_mul>(x))
    scaled_definiteness(is_negative(m->expr_lhs()),
                        is_nonpositive(m->expr_lhs()), m->expr_rhs(),
                        out.algebra);
}

} // namespace

namespace detail {

namespace {
inferred_tensor_facts derive(holder const &e) {
  inferred_tensor_facts out;
  auto const &node = e.get();
  // Leaves: a symbol's facts are asserted, a constant's intrinsic.
  if (node.is_symbol() || is_same<identity_tensor>(e) ||
      is_same<tensor_projector>(e) || is_same<tensor_zero>(e) ||
      is_same<levi_civita_tensor>(e)) {
    out.space = node.space();
    out.algebra = node.tensor_algebra_assumptions();
    return out;
  }
  if (auto const *n = detail::as<tensor_negative>(e)) {
    negation_facts(*n, out);
  } else if (auto const *m = detail::as<tensor_scalar_mul>(e)) {
    out.space = space_of(m->expr_rhs());
    scaled_definiteness(is_positive(m->expr_lhs()),
                        is_nonnegative(m->expr_lhs()), m->expr_rhs(),
                        out.algebra);
  } else if (auto const *g = detail::as<tensor_to_scalar_with_tensor_mul>(e)) {
    out.space = space_of(g->expr_lhs());
  } else if (auto const *s = detail::as<tensor_add>(e)) {
    out.space = sum_space(*s);
  } else if (is_same<tensor_mul>(e)) {
    product_facts(e, out);
  } else if (auto const *p = detail::as<tensor_pow>(e)) {
    power_facts(*p, out);
  } else if (auto const *i = detail::as<tensor_inv>(e)) {
    inverse_facts(*i, out);
  } else if (is_same<tensor_eigenprojection>(e) ||
             is_same<tensor_isotropic_function>(e)) {
    out.space = tensor_space{Symmetric{}, AnyTraceTag{}};
  } else if (auto const *b = detail::as<tensor_if_then_else_scalar>(e)) {
    out.space = branch_join(*b);
  } else if (auto const *b2 = detail::as<tensor_if_then_else_t2s>(e)) {
    out.space = branch_join(*b2);
  } else if (auto const *sg = detail::as<tensor_spectral_guard>(e)) {
    // the guarded value itself
    out.space = space_of(sg->expr_lhs());
  } else if (auto const *t = detail::as<permute_indices_wrapper>(e)) {
    // the transpose of an orthogonal tensor is orthogonal
    if (t->indices() == sequence{2, 1} && orthogonal_family(t->expr()))
      out.algebra.insert(orthogonal{});
  } else if (auto const pc = as_projector_contraction(e);
             pc && pc->argument.get().rank() == 2) {
    // P:X, the sym, skew, vol and dev projections
    if (auto const kind = classify(*pc->proj); kind != ProjKind::Other)
      out.space = space_for_kind(kind);
  }
  return out;
}

} // namespace

inferred_tensor_facts inferred_tensor_facts_of(holder const &expr) {
  auto const view = inferred_view(expr);
  return {view.space, view.algebra};
}

} // namespace detail

void infer_tensor_facts(holder const &expr) {
  if (!expr.is_valid() || expr.get().is_symbol() ||
      expr.get().inferred_facts().find())
    return;
  expr.get().inferred_facts().publish(detail::derive(expr));
}

tensor_fact_view tensor_facts(holder const &expr) {
  return {expr.get().space(), expr.get().tensor_algebra_assumptions()};
}

} // namespace numsim::cas
