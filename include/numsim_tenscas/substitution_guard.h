#ifndef SUBSTITUTION_GUARD_H
#define SUBSTITUTION_GUARD_H

#include <string>
#include <type_traits>
#include <variant>

#include <numsim_tenscas/core/substitute.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <numsim_tenscas/tensor/tensor_assume.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_assumption_inference.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>

namespace numsim::tenscas {

// A fold may have consumed the assumptions asserted on a symbol and erased
// the operation that used them (skew(S) -> 0 for symmetric S), so a
// replacement that does not provably carry the same assumptions would leave
// an unjustified result behind. Unprovable counts as not carried. A compound
// pattern is held to the inferred facts that rest on such assertions, as a
// fold reads those too (sqrt(pow(p*q,2)) -> p*q for positive p, q). Facts
// that follow from the structure of the pattern as stored, after its own folds
// (pow(x,2) >= 0), are never required. For symmetric S, trans(S*X)*(S*X) is
// stored as trans(X)*pow(S,2)*X, so its symmetry rests on S and is required.

namespace detail {

[[noreturn]] inline void reject_substitution(std::string const &fact) {
  throw invalid_expression_error(
      "substitute: replacement does not carry the assumption '" + fact +
      "' of the pattern it replaces; give the replacement that fact");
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

// The pattern with each symbol that carries asserted facts replaced by a
// fresh symbol without them; invalid when it holds none. Its facts are the
// ones that follow from the structure of the pattern as stored.
expression_holder<scalar_expression>
without_assertions(expression_holder<scalar_expression> const &e);
expression_holder<tensor_expression>
without_assertions(expression_holder<tensor_expression> const &e);
expression_holder<tensor_to_scalar_expression>
without_assertions(expression_holder<tensor_to_scalar_expression> const &e);

// The pattern's facts that rest on assertions: a symbol's asserted ones; for
// a compound, the inferred ones that its copy without assertions lacks.
template <class Expr> auto asserted_facts(Expr const &e) {
  if (e.get().is_symbol())
    return e.get().assumptions().data();
  auto facts = inferred_facts(e).data();
  // `real` needs no proof, so without another fact no copy is needed
  std::erase_if(
      facts, [](auto const &a) { return std::holds_alternative<real_tag>(a); });
  if (facts.empty())
    return facts;
  auto const free = without_assertions(e);
  if (!free.is_valid())
    return decltype(facts){};
  auto const structural = inferred_facts(free);
  std::erase_if(facts, [&](auto const &a) { return structural.contains(a); });
  return facts;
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
  if (!old_val.is_valid() || !new_val.is_valid())
    return;
  auto const facts = detail::asserted_facts(old_val);
  if (facts.empty())
    return;
  detail::require_numeric_facts(facts, detail::inferred_facts(new_val));
}

inline void
validate_substitution(expression_holder<tensor_expression> const &old_val,
                      expression_holder<tensor_expression> const &new_val) {
  if (!old_val.is_valid() || !new_val.is_valid())
    return;
  // Zero belongs to every tensor space, even when its node carries no space
  // tag (for example, it has both Minor and Major symmetry). Algebra facts
  // such as positive definiteness still need to be checked.
  auto const zero = is_same<tensor_zero>(new_val);
  {
    auto const facts = tensor_facts(old_val);
    auto const &sp = facts.space;
    bool const constrained = sp && !zero &&
                             (!std::holds_alternative<General>(sp->perm) ||
                              !std::holds_alternative<AnyTraceTag>(sp->trace));
    if (!constrained && facts.algebra.data().empty())
      return;
  }
  // A compound needs only the facts its copy without assertions lacks.
  expression_holder<tensor_expression> free;
  if (!old_val.get().is_symbol()) {
    free = detail::without_assertions(old_val);
    if (!free.is_valid())
      return;
  }
  auto structural_space = [&](auto const &pick) {
    if (!free.is_valid())
      return false;
    auto const &fs = tensor_facts(free).space;
    auto const &os = tensor_facts(old_val).space;
    return fs && pick(*fs) == pick(*os);
  };
  auto structural_algebra = [&](tensor_algebra_assumption const &a) {
    return free.is_valid() && tensor_facts(free).algebra.contains(a);
  };
  auto const old_facts = tensor_facts(old_val);

  if (auto const &sp = old_facts.space; sp && !zero) {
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
    if (!perm_ok &&
        !structural_space([](tensor_space const &s) { return s.perm; }))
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
      if (!trace_ok &&
          !structural_space([](tensor_space const &s) { return s.trace; }))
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
    if (!ok && !structural_algebra(a))
      detail::reject_substitution(detail::tensor_algebra_assumption_name(a));
  }
}

inline void validate_substitution(
    expression_holder<tensor_to_scalar_expression> const &old_val,
    expression_holder<tensor_to_scalar_expression> const &new_val) {
  if (!old_val.is_valid() || !new_val.is_valid())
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
    detail::require_numeric_facts(detail::asserted_facts(old_val),
                                  detail::inferred_facts(new_val));
    return;
  }
  if (auto new_inner = unwrap(new_val); new_inner.is_valid()) {
    validate_substitution(old_inner, new_inner);
    return;
  }
  detail::require_numeric_facts(detail::asserted_facts(old_inner),
                                detail::inferred_facts(new_val));
}

} // namespace numsim::tenscas

#endif // SUBSTITUTION_GUARD_H
