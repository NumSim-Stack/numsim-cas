#include <numsim_tenscas/tensor/tensor_fact_inference.h>

#include <numsim_tenscas/core/holds_nonfinite.h>
#include <numsim_tenscas/functions.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <numsim_tenscas/tensor/projector_algebra.h>
#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor/tensor_definitions.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_domain_traits.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>

#include <algorithm>
#include <atomic>
#include <ranges>
#include <unordered_set>
#include <utility>
#include <vector>

namespace numsim::tenscas {
namespace {

using holder = expression_holder<tensor_expression>;
using space_t = std::optional<tensor_space>;

detail::inferred_tensor_facts const &derived_facts(tensor_expression const &);

// The inferred facts without a copy, valid until the node is edited.
tensor_fact_view inferred_view(tensor_expression const &node) {
  if (node.carries_own_facts())
    return {node.space(), node.tensor_algebra_assumptions()};
  auto const &facts = derived_facts(node);
  return {facts.space, facts.algebra};
}

tensor_fact_view inferred_view(holder const &expr) {
  return inferred_view(expr.get());
}

template <typename T> T const *node_as(tensor_expression const &n) {
  return n.id() == T::get_id() ? static_cast<T const *>(&n) : nullptr;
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

bool neg_semidefinite(holder const &e);

bool perm_is_symmetric_or_skew(space_t const &sp) {
  return sp && (std::holds_alternative<Symmetric>(sp->perm) ||
                std::holds_alternative<Skew>(sp->perm));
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

// The known sign of a scalar or tensor-to-scalar coefficient, closed (a
// positive one is also nonnegative). An inf or NaN number gives none.
struct coefficient_sign {
  bool positive{false}, negative{false}, nonnegative{false}, nonpositive{false};
};

coefficient_sign sign_of(expression_holder<scalar_expression> const &c) {
  if (detail::holds_nonfinite_number(c))
    return {};
  bool const pos = is_positive(c), neg = is_negative(c);
  return {pos, neg, pos || is_nonnegative(c), neg || is_nonpositive(c)};
}

coefficient_sign
sign_of(expression_holder<tensor_to_scalar_expression> const &g) {
  using t2s = domain_traits<tensor_to_scalar_expression>;
  if (detail::holds_nonfinite_number(g))
    return {};
  auto const facts = positivity::read(g);
  bool const pos = facts.contains(positive{}), neg = facts.contains(negative{});
  // t2s signs do not read exponent parity yet, so u^even is checked here
  auto const *p = detail::as<tensor_to_scalar_pow>(g);
  bool const even_power =
      p && sign_rules::exponent_number_of<t2s>(p->expr_rhs()).even;
  return {pos, neg, pos || even_power || facts.contains(nonnegative{}),
          neg || facts.contains(nonpositive{})};
}

// Which of PD, PSD, negative definite (ND) and NSD a tensor is known to be,
// closed (PD is also PSD).
struct definiteness {
  bool pd{false}, psd{false}, nd{false}, nsd{false};
};

definiteness definiteness_of(holder const &e);

// c*T: a positive c keeps the class of T, a negative one flips it; a
// nonnegative or nonpositive c may be zero, so it keeps or flips only the
// semidefinite part.
definiteness scaled(coefficient_sign const &c, definiteness const &t) {
  return {(c.positive && t.pd) || (c.negative && t.nd),
          (c.nonnegative && t.psd) || (c.nonpositive && t.nsd),
          (c.positive && t.nd) || (c.negative && t.pd),
          (c.nonnegative && t.nsd) || (c.nonpositive && t.psd)};
}

// c*T; a factor of unknown sign keeps nothing, so T is not read: a chain of
// such factors costs one step per node.
definiteness scaled_by(coefficient_sign const &c, holder const &t) {
  if (!c.nonnegative && !c.nonpositive)
    return {};
  return scaled(c, definiteness_of(t));
}

// The same rule for a scalar and a tensor-to-scalar factor.
definiteness scaled_definiteness(tensor_scalar_mul const &m) {
  return scaled_by(sign_of(m.expr_lhs()), m.expr_rhs());
}

definiteness scaled_definiteness(tensor_to_scalar_with_tensor_mul const &g) {
  return scaled_by(sign_of(g.expr_rhs()), g.expr_lhs());
}

// The class of a scaled tensor, or nothing for another node.
std::optional<definiteness> scaled_definiteness(holder const &e) {
  if (auto const *m = detail::as<tensor_scalar_mul>(e))
    return scaled_definiteness(*m);
  if (auto const *g = detail::as<tensor_to_scalar_with_tensor_mul>(e))
    return scaled_definiteness(*g);
  return std::nullopt;
}

void insert_definiteness(definiteness const &d,
                         tensor_algebra_assumption_manager &out) {
  if (d.pd)
    out.insert(positive_definite{});
  if (d.psd)
    out.insert(positive_semidefinite{});
}

tensor_space const symmetric_space{Symmetric{}, AnyTraceTag{}};
tensor_space const skew_space{Skew{}, AnyTraceTag{}};

// A term and its transpose add to a symmetric part (t + trans(t)) or a skew
// one (t - trans(t)); the sum joins these parts and the other terms' spaces.
space_t sum_space(tensor_add const &sum) {
  auto const &terms = sum.symbol_map();
  // a symmetric or skew term is its own transpose up to the sign
  auto const pairable = [](holder const &t) {
    auto const *core = &t;
    while (auto const *n = detail::as<tensor_negative>(*core))
      core = &n->expr();
    return !perm_is_symmetric_or_skew(space_of(*core));
  };
  // the partner of t is read off the structure (transpose_parity) among the
  // terms with its transpose key: a query builds no node
  detail::transpose_keys keys;
  detail::transpose_buckets candidates;
  if (sum.rank() == 2) {
    candidates.reserve(terms.size());
    for (auto const &t : terms | std::views::values)
      if (pairable(t))
        candidates.emplace(keys(t), &t);
  }
  std::unordered_set<tensor_expression const *> paired;
  auto const partner = [&](holder const &t) -> std::optional<bool> {
    auto const found = detail::transpose_partner(
        candidates, keys, t, [&](holder const &u, bool) {
          return &u.get() != &t.get() && !paired.contains(&u.get());
        });
    if (!found)
      return std::nullopt;
    paired.insert(&found->first->get());
    return found->second;
  };
  space_t joined;
  bool first{true};
  for (auto const &t : terms | std::views::values) {
    if (paired.contains(&t.get()))
      continue;
    space_t part = space_of(t);
    if (sum.rank() == 2 && pairable(t))
      if (auto const p = partner(t)) {
        paired.insert(&t.get());
        part = *p ? skew_space : symmetric_space;
      }
    if (!part)
      return std::nullopt;
    joined = first ? part : join_tensor_space(*joined, *part);
    first = false;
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

// Definiteness of a product shaped ±trans(Y)*Y or ±trans(Y)*M*Y: true for
// PSD, false for NSD.
std::optional<bool> gram_definiteness(expr_vector<holder> const &f) {
  auto const n = f.size();
  if (n < 2 || !std::ranges::all_of(
                   f, [](holder const &g) { return g.get().rank() == 2; }))
    return std::nullopt;
  auto const sign = transposed_halves(f, n / 2);
  if (!sign)
    return std::nullopt;
  if (n % 2 == 0 || semidefinite(f[n / 2]))
    return !*sign;
  if (neg_semidefinite(f[n / 2]))
    return sign;
  return std::nullopt;
}

// Negative semidefinite: -X for a PSD X, a scaled tensor by the sign rule,
// -trans(Y)*Y, and pow(W, k) of a skew W with k = 2 mod 4, as
// W^2 = -trans(W)*W.
bool neg_semidefinite(holder const &e) {
  if (auto const *n = detail::as<tensor_negative>(e))
    return semidefinite(n->expr());
  if (auto const d = scaled_definiteness(e))
    return d->nsd;
  if (auto const *f = detail::as<tensor_mul>(e))
    return gram_definiteness(f->data()) == std::optional<bool>{false};
  auto const *p = detail::as<tensor_pow>(e);
  if (!p)
    return false;
  auto const &sp = space_of(p->expr_lhs());
  auto const k = try_int_constant(p->expr_rhs());
  return sp && std::holds_alternative<Skew>(sp->perm) && k && *k % 4 == 2;
}

// ND and NSD are read off -X and the scaled tensors, each operand once.
definiteness definiteness_of(holder const &e) {
  definiteness d{definite(e), semidefinite(e), false, false};
  if (auto const *n = detail::as<tensor_negative>(e)) {
    d.nd = definite(n->expr());
    d.nsd = semidefinite(n->expr());
  } else if (auto const s = scaled_definiteness(e)) {
    d.nd = s->nd;
    d.nsd = s->nsd;
  } else {
    d.nsd = neg_semidefinite(e);
  }
  return d;
}

// trans(Y)*Y is symmetric PSD and -trans(Y)*Y symmetric, for a product Y
// too. trans(Y)*M*Y keeps M's space and definiteness for an orthogonal Y; it
// is symmetric for a symmetric M (PSD for a PSD M) and skew for a skew M.
void product_facts(tensor_mul const &e, detail::inferred_tensor_facts &out) {
  auto const &factors = e.data();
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

// -X is PD for a negative definite X and PSD for an NSD one.
void negation_facts(tensor_negative const &n,
                    detail::inferred_tensor_facts &out) {
  auto const &x = n.expr();
  out.space = space_of(x);
  if (out.space && std::holds_alternative<Skew>(out.space->perm) &&
      orthogonal_family(x))
    out.algebra.insert(orthogonal{});
  auto const d = definiteness_of(x);
  insert_definiteness({d.nd, d.nsd, d.pd, d.psd}, out.algebra);
}

} // namespace

namespace detail {

namespace {
// P:X for a rank-2 X: the projector of the sym, skew, vol or dev projection.
tensor_projector const *projection_of(inner_product_wrapper const &ip) {
  if (ip.indices_lhs() != sequence{3, 4} ||
      ip.indices_rhs() != sequence{1, 2} ||
      !is_same<tensor_projector>(ip.expr_lhs()) ||
      ip.expr_rhs().get().rank() != 2)
    return nullptr;
  auto const &proj = ip.expr_lhs().get<tensor_projector>();
  return proj.acts_on_rank() == 2 ? &proj : nullptr;
}

inferred_tensor_facts derive(tensor_expression const &e) {
  inferred_tensor_facts out;
  if (auto const *n = node_as<tensor_negative>(e)) {
    negation_facts(*n, out);
  } else if (auto const *m = node_as<tensor_scalar_mul>(e)) {
    out.space = space_of(m->expr_rhs());
    insert_definiteness(scaled_definiteness(*m), out.algebra);
  } else if (auto const *g = node_as<tensor_to_scalar_with_tensor_mul>(e)) {
    out.space = space_of(g->expr_lhs());
    insert_definiteness(scaled_definiteness(*g), out.algebra);
  } else if (auto const *s = node_as<tensor_add>(e)) {
    out.space = sum_space(*s);
  } else if (auto const *f = node_as<tensor_mul>(e)) {
    product_facts(*f, out);
  } else if (auto const *p = node_as<tensor_pow>(e)) {
    power_facts(*p, out);
  } else if (auto const *i = node_as<tensor_inv>(e)) {
    inverse_facts(*i, out);
  } else if (node_as<tensor_eigenprojection>(e) ||
             node_as<tensor_isotropic_function>(e)) {
    out.space = tensor_space{Symmetric{}, AnyTraceTag{}};
  } else if (auto const *b = node_as<tensor_if_then_else_scalar>(e)) {
    out.space = branch_join(*b);
  } else if (auto const *b2 = node_as<tensor_if_then_else_t2s>(e)) {
    out.space = branch_join(*b2);
  } else if (auto const *sg = node_as<tensor_spectral_guard>(e)) {
    // the guarded value itself
    out.space = space_of(sg->expr_lhs());
  } else if (auto const *t = node_as<permute_indices_wrapper>(e)) {
    // the transpose of an orthogonal tensor is orthogonal
    if (t->indices() == sequence{2, 1} && orthogonal_family(t->expr()))
      out.algebra.insert(orthogonal{});
  } else if (auto const *ip = node_as<inner_product_wrapper>(e)) {
    if (auto const *proj = projection_of(*ip))
      if (auto const kind = classify(*proj); kind != ProjKind::Other)
        out.space = space_for_kind(kind);
  }
  return out;
}

} // namespace

inferred_tensor_facts inferred_tensor_facts_of(holder const &expr) {
  auto const view = inferred_view(expr);
  return {view.space, view.algebra};
}

std::optional<tensor_space> const &
derived_space(tensor_expression const &node) {
  return derived_facts(node).space;
}

} // namespace detail

namespace {
// Calls f on each tensor operand whose facts derive() reads, directly or
// through the product and definiteness rules.
template <typename F>
void for_each_fact_operand(tensor_expression const &e, F &&f) {
  if (auto const *n = node_as<tensor_negative>(e)) {
    f(n->expr());
  } else if (auto const *m = node_as<tensor_scalar_mul>(e)) {
    f(m->expr_rhs());
  } else if (auto const *g = node_as<tensor_to_scalar_with_tensor_mul>(e)) {
    f(g->expr_lhs());
  } else if (auto const *s = node_as<tensor_add>(e)) {
    for (auto const &t : s->symbol_map() | std::views::values)
      f(t);
  } else if (auto const *p = node_as<tensor_mul>(e)) {
    for (auto const &t : p->data())
      f(t);
  } else if (auto const *w = node_as<tensor_pow>(e)) {
    f(w->expr_lhs());
  } else if (auto const *i = node_as<tensor_inv>(e)) {
    f(i->expr());
  } else if (auto const *b = node_as<tensor_if_then_else_scalar>(e)) {
    f(b->expr_then());
    f(b->expr_else());
  } else if (auto const *b2 = node_as<tensor_if_then_else_t2s>(e)) {
    f(b2->expr_then());
    f(b2->expr_else());
  } else if (auto const *sg = node_as<tensor_spectral_guard>(e)) {
    f(sg->expr_lhs());
  } else if (auto const *t = node_as<permute_indices_wrapper>(e)) {
    f(t->expr());
  }
}

bool facts_known(tensor_expression const &e) {
  return e.carries_own_facts() || e.inferred_facts().find() != nullptr;
}

// Computed once per node: its operands are sealed, so the facts are final.
// Operands without facts yet are derived first, deepest first, from an
// explicit stack, so that a deep tree costs no stack per level.
detail::inferred_tensor_facts const &
derived_facts(tensor_expression const &node) {
  auto const &cache = node.inferred_facts();
  if (auto const *facts = cache.find())
    return *facts;
  bool operands_known = true;
  for_each_fact_operand(node, [&](holder const &o) {
    operands_known = operands_known && facts_known(o.get());
  });
  if (operands_known)
    return cache.publish(detail::derive(node));

  // (node, operands pushed)
  std::vector<std::pair<tensor_expression const *, bool>> pending{
      {&node, false}};
  while (!pending.empty()) {
    auto const [n, expanded] = pending.back();
    if (facts_known(*n)) {
      pending.pop_back();
    } else if (expanded) {
      pending.pop_back();
      n->inferred_facts().publish(detail::derive(*n));
    } else {
      pending.back().second = true;
      for_each_fact_operand(*n, [&](holder const &o) {
        if (!facts_known(o.get()))
          pending.emplace_back(&o.get(), false);
      });
    }
  }
  return *cache.find();
}
} // namespace

void infer_tensor_facts(holder const &expr) {
  if (expr.is_valid() && !expr.get().carries_own_facts())
    derived_facts(expr.get());
}

tensor_fact_view tensor_facts(holder const &expr) {
  return inferred_view(expr);
}

} // namespace numsim::tenscas
