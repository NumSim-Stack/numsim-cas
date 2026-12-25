#ifndef NUMSIM_CAS_CORE_POSITIVITY_PROPAGATION_H
#define NUMSIM_CAS_CORE_POSITIVITY_PROPAGATION_H

#include <numsim_cas/core/assumptions.h>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/sign_rules.h>

// Eager sign facts written onto tensor-to-scalar results of mul/neg/pow; the
// domain supplies `read(expr)`. These rules differ from the pure ones in
// sign_rules.h: they lack neg·neg and pow(neg, even), and pow(pos, ·) needs
// a real exponent here.
//
// read() returns a value COPY of the operand's manager, taken BEFORE the
// simplifier moves the operand (it reuses refcount-1 temporaries, so the
// holder may be moved-from by the time `result` exists). It also inserts
// real_tag whenever the operand is real-by-implication (integer/rational/
// irrational or a numeric constant), so rules only check real_tag. Cost:
// one small set copy per op — see #310 for removing the eager path.
//
// Aliasing: `result` may alias an operand (folds like `x*1 → x` return
// the operand's holder). Rules must therefore only assert tags already
// implied by the operand's precondition — a consequence of the operand
// snapshots, never strictly stronger.

namespace numsim::cas::positivity {

using sign_rules::at_least_nonneg;
using sign_rules::at_least_nonpos;

// A rule must not set a tag contradicting the operand's state: the result
// may alias the operand, so the node would carry both signs. Checked in
// every build type.
template <typename Tag>
inline void require_no_contradiction(numeric_assumption_manager const &m,
                                     Tag banned) {
  if (m.contains(banned))
    throw internal_error("positivity_propagation: rule would set a tag "
                         "contradicting the operand's existing state");
}

// Joint-insertion helpers, mirror scalar_assume.h. Templated so they
// work across any domain whose expression base has `assumptions()`.
template <typename Expr>
inline void mark_positive(expression_holder<Expr> const &e) {
  auto &a = e.data()->assumptions();
  require_no_contradiction(a, numsim::cas::negative{});
  require_no_contradiction(a, numsim::cas::nonpositive{});
  a.insert_derived(numsim::cas::positive{});
  a.insert_derived(numsim::cas::nonnegative{});
  a.insert_derived(numsim::cas::nonzero{});
  a.insert_derived(numsim::cas::real_tag{});
  a.set_inferred_at(detail::current_assumption_epoch());
}

template <typename Expr>
inline void mark_negative(expression_holder<Expr> const &e) {
  auto &a = e.data()->assumptions();
  require_no_contradiction(a, numsim::cas::positive{});
  require_no_contradiction(a, numsim::cas::nonnegative{});
  a.insert_derived(numsim::cas::negative{});
  a.insert_derived(numsim::cas::nonpositive{});
  a.insert_derived(numsim::cas::nonzero{});
  a.insert_derived(numsim::cas::real_tag{});
  a.set_inferred_at(detail::current_assumption_epoch());
}

template <typename Expr>
inline void mark_nonnegative(expression_holder<Expr> const &e) {
  auto &a = e.data()->assumptions();
  require_no_contradiction(a, numsim::cas::negative{});
  a.insert_derived(numsim::cas::nonnegative{});
  a.insert_derived(numsim::cas::real_tag{});
  a.set_inferred_at(detail::current_assumption_epoch());
}

template <typename Expr>
inline void mark_nonpositive(expression_holder<Expr> const &e) {
  auto &a = e.data()->assumptions();
  require_no_contradiction(a, numsim::cas::positive{});
  a.insert_derived(numsim::cas::nonpositive{});
  a.insert_derived(numsim::cas::real_tag{});
  a.set_inferred_at(detail::current_assumption_epoch());
}

// pos·pos → pos; (≥nonneg)·(≥nonneg) → nonneg. Stronger rule first, else
// pos·pos collapses to nonneg and loses nonzero{}.
template <typename Expr>
inline void propagate_mul(numeric_assumption_manager const &lhs,
                          numeric_assumption_manager const &rhs,
                          expression_holder<Expr> const &result) {
  if (lhs.contains(numsim::cas::positive{}) &&
      rhs.contains(numsim::cas::positive{})) {
    mark_positive(result);
  } else if (at_least_nonneg(lhs) && at_least_nonneg(rhs)) {
    mark_nonnegative(result);
  }
}

// Sign flip, magnitude class preserved. Only the first two branches are
// reachable today (the `-(-x) → x` fold strips negative/nonpositive
// operands before this runs); the latter two are kept for the sign-aware
// ops in #306.
template <typename Expr>
inline void propagate_neg(numeric_assumption_manager const &operand,
                          expression_holder<Expr> const &result) {
  if (operand.contains(numsim::cas::positive{})) {
    mark_negative(result);
  } else if (at_least_nonneg(operand)) {
    mark_nonpositive(result);
  } else if (operand.contains(numsim::cas::negative{})) {
    mark_positive(result);
  } else if (at_least_nonpos(operand)) {
    mark_nonnegative(result);
  }
}

// pow(pos, real) → pos; pow(≥nonneg, ≥nonneg) → nonneg. The real-exponent
// guard blocks a complex exponent inheriting positivity. pow(neg, even)
// deferred (#306).
template <typename Expr>
inline void propagate_pow(numeric_assumption_manager const &base,
                          numeric_assumption_manager const &exponent,
                          expression_holder<Expr> const &result) {
  if (base.contains(numsim::cas::positive{}) &&
      exponent.contains(numsim::cas::real_tag{})) {
    mark_positive(result);
    return;
  }
  if (at_least_nonneg(base) && at_least_nonneg(exponent))
    mark_nonnegative(result);
}

} // namespace numsim::cas::positivity

#endif // NUMSIM_CAS_CORE_POSITIVITY_PROPAGATION_H
