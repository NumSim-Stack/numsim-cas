#ifndef SUBSTITUTION_GUARD_H
#define SUBSTITUTION_GUARD_H

#include <string>
#include <type_traits>
#include <variant>

#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/contains_expression.h>
#include <numsim_cas/core/substitute.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/tensor/tensor_assume.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_assumption_inference.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>

namespace numsim::cas {

// A fold may have consumed the assumptions asserted on a symbol and erased
// the operation that used them (skew(S) -> 0 for symmetric S), so a
// replacement that does not provably carry the same assumptions would leave
// an unjustified result behind. Unprovable counts as not carried. A compound
// pattern holding such a symbol is held to the facts inferred for it, as a
// fold reads those too (sqrt(pow(p*q,2)) -> p*q for positive p, q); facts
// that follow from structure alone (pow(x,2) >= 0) are not checked.

namespace detail {

[[noreturn]] inline void reject_substitution(std::string const &fact) {
  throw invalid_expression_error(
      "substitute: replacement does not carry the assumption '" + fact +
      "' of the pattern it replaces");
}

// Every expression is real here, so `real` needs no proof.
template <class Facts, class Carried>
void require_numeric_facts(Facts const &facts, Carried const &carried) {
  for (auto const &a : facts) {
    if (!std::holds_alternative<real_tag>(a) && !carried.contains(a))
      reject_substitution(std::string(numeric_assumption_name(a)));
  }
}

// The facts this call inferred. Where infer_assumptions reports them, they
// are taken from its result; the node's manager may change under the caller.
template <class Expr> numeric_assumption_manager inferred_facts(Expr const &e) {
  if constexpr (std::is_void_v<decltype(infer_assumptions(e))>) {
    infer_assumptions(e);
    return e.get().assumptions();
  } else {
    return infer_assumptions(e);
  }
}

// Whether the pattern's facts can rest on an assertion.
template <class Expr> bool guarded_pattern(Expr const &e) {
  return e.get().is_symbol() || contains_assumed_symbol(e);
}

// The facts a fold may have used: a symbol's asserted ones, else the
// inferred ones.
template <class Expr> numeric_assumption_manager pattern_facts(Expr const &e) {
  if (e.get().is_symbol())
    return e.get().assumptions();
  return inferred_facts(e);
}

inline std::string
tensor_algebra_assumption_name(tensor_algebra_assumption const &a) {
  return std::visit(
      [](auto const &tag) {
        return std::string(tag_name<std::remove_cvref_t<decltype(tag)>>::value);
      },
      a);
}

} // namespace detail

inline void
validate_substitution(expression_holder<scalar_expression> const &old_val,
                      expression_holder<scalar_expression> const &new_val) {
  if (!old_val.is_valid() || !new_val.is_valid() ||
      !detail::guarded_pattern(old_val))
    return;
  auto const facts = detail::pattern_facts(old_val);
  if (facts.data().empty())
    return;
  detail::require_numeric_facts(facts.data(), detail::inferred_facts(new_val));
}

inline void
validate_substitution(expression_holder<tensor_expression> const &old_val,
                      expression_holder<tensor_expression> const &new_val) {
  if (!old_val.is_valid() || !new_val.is_valid() ||
      !detail::guarded_pattern(old_val))
    return;
  // a symbol's own facts, else the inferred ones
  auto const old_facts = tensor_facts(old_val);

  // Zero belongs to every tensor space, even when its node carries no space
  // tag (for example, it has both Minor and Major symmetry). Algebra facts
  // such as positive definiteness still need to be checked below.
  if (auto const &sp = old_facts.space; sp && !is_same<tensor_zero>(new_val)) {
    bool perm_ok = true;
    if (std::holds_alternative<Symmetric>(sp->perm))
      perm_ok = is_symmetric(new_val);
    else if (std::holds_alternative<Skew>(sp->perm))
      perm_ok = is_skew(new_val);
    else if (std::holds_alternative<Minor>(sp->perm))
      perm_ok = is_minor(new_val);
    else if (std::holds_alternative<Major>(sp->perm))
      perm_ok = is_major(new_val);
    else if (std::holds_alternative<MinorMajor>(sp->perm))
      perm_ok = is_minor_major(new_val);
    else if (!std::holds_alternative<General>(sp->perm)) {
      // payload-carrying tags (Young) have no predicate: require the same tag
      auto const &np = tensor_facts(new_val).space;
      perm_ok = np && np->perm == sp->perm;
    }
    if (!perm_ok)
      detail::reject_substitution("permutation symmetry");

    if (!std::holds_alternative<AnyTraceTag>(sp->trace)) {
      bool trace_ok = false;
      if (std::holds_alternative<VolumetricTag>(sp->trace))
        trace_ok = is_volumetric(new_val);
      else if (std::holds_alternative<DeviatoricTag>(sp->trace))
        trace_ok = is_deviatoric(new_val);
      else {
        auto const &np = tensor_facts(new_val).space;
        trace_ok = np && np->trace == sp->trace;
      }
      if (!trace_ok)
        detail::reject_substitution("trace constraint");
    }
  }

  for (auto const &a : old_facts.algebra.data()) {
    bool ok = false;
    if (std::holds_alternative<orthogonal>(a))
      ok = is_orthogonal(new_val);
    else if (std::holds_alternative<proper_rotation>(a))
      ok = is_proper_rotation(new_val);
    else if (std::holds_alternative<improper_rotation>(a))
      ok = is_improper_rotation(new_val);
    else if (std::holds_alternative<positive_definite>(a))
      ok = is_positive_definite(new_val);
    else if (std::holds_alternative<positive_semidefinite>(a))
      ok = is_positive_semidefinite(new_val);
    if (!ok)
      detail::reject_substitution(detail::tensor_algebra_assumption_name(a));
  }
}

inline void validate_substitution(
    expression_holder<tensor_to_scalar_expression> const &old_val,
    expression_holder<tensor_to_scalar_expression> const &new_val) {
  if (!old_val.is_valid() || !new_val.is_valid() ||
      !detail::guarded_pattern(old_val))
    return;
  // A t2s symbol is a wrapped scalar, and the facts sit on the wrapped
  // expression; a non-wrapper replacement must carry them itself.
  auto unwrap = [](expression_holder<tensor_to_scalar_expression> const &h) {
    expression_holder<scalar_expression> inner;
    if (is_same<tensor_to_scalar_scalar_wrapper>(h))
      inner = h.get<tensor_to_scalar_scalar_wrapper>().expr();
    return inner;
  };
  auto old_inner = unwrap(old_val);
  if (!old_inner.is_valid()) {
    detail::require_numeric_facts(detail::pattern_facts(old_val).data(),
                                  detail::inferred_facts(new_val));
    return;
  }
  if (auto new_inner = unwrap(new_val); new_inner.is_valid()) {
    validate_substitution(old_inner, new_inner);
    return;
  }
  detail::require_numeric_facts(detail::pattern_facts(old_inner).data(),
                                detail::inferred_facts(new_val));
}

} // namespace numsim::cas

#endif // SUBSTITUTION_GUARD_H
