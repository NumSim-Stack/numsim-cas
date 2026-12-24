#ifndef NUMSIM_CAS_TENSOR_OPERATORS_H
#define NUMSIM_CAS_TENSOR_OPERATORS_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/make_constant.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/promote_expr.h>
#include <numsim_cas/core/simplifier/function_rules.h>

#include <numsim_cas/functions.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/scalar_globals.h>
#include <numsim_cas/tensor/identity_tensor.h>
#include <numsim_cas/tensor/operators/scalar/tensor_scalar_mul.h>
#include <numsim_cas/tensor/operators/tensor/tensor_add.h>
#include <numsim_cas/tensor/operators/tensor/tensor_mul.h>
#include <numsim_cas/tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h>
#include <numsim_cas/tensor/simplifier/tensor_simplifier_add.h>
#include <numsim_cas/tensor/simplifier/tensor_simplifier_mul.h>
#include <numsim_cas/tensor/simplifier/tensor_simplifier_sub.h>
#include <numsim_cas/tensor/simplifier/tensor_with_scalar_simplifier_mul.h>
#include <numsim_cas/tensor/simplifier/tensor_with_tensor_to_scalar_simplifier_mul.h>
#include <numsim_cas/tensor/tensor_assume.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_negative.h>
#include <numsim_cas/tensor/tensor_shape_validation.h>
#include <numsim_cas/tensor/tensor_zero.h>
#include <numsim_cas/tensor/wrappers/tensor_inv.h>
#include <numsim_cas/tensor/wrappers/tensor_pow.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_one.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_zero.h>
#include <optional>
#include <variant>

namespace numsim::cas::detail {

inline bool is_transpose_node(expression_holder<tensor_expression> const &e) {
  return is_same<permute_indices_wrapper>(e) &&
         e.template get<permute_indices_wrapper>().indices() == sequence{2, 1};
}

inline std::optional<bool>
transpose_parity(expression_holder<tensor_expression> const &a,
                 expression_holder<tensor_expression> const &x);

/// transpose_parity of two sums: each term of a the transpose of a term of x,
/// all with one sign. Stops at the first term that has no partner.
std::optional<bool> sum_transpose_parity(tensor_add const &a,
                                         tensor_add const &x);

// transpose_parity of two operands without an outer sign.
inline std::optional<bool>
unsigned_transpose_parity(expression_holder<tensor_expression> const &a,
                          expression_holder<tensor_expression> const &x) {
  if (is_transpose_node(a) &&
      a.template get<permute_indices_wrapper>().expr() == x)
    return false;
  if (a.get().rank() != 2 || x.get().rank() != 2)
    return std::nullopt;
  if (is_transpose_node(x) &&
      x.template get<permute_indices_wrapper>().expr() == a)
    return false;
  // trans() keeps a symmetric operand and negates a skew one
  if (auto const &sp = x.get().space()) {
    if (std::holds_alternative<Symmetric>(sp->perm))
      return a == x ? std::optional<bool>{false} : std::nullopt;
    if (std::holds_alternative<Skew>(sp->perm))
      return a == x ? std::optional<bool>{true} : std::nullopt;
  }
  if (auto const *n = as<tensor_scalar_mul>(x)) {
    auto const *m = as<tensor_scalar_mul>(a);
    if (!m || !(m->expr_lhs() == n->expr_lhs()))
      return std::nullopt;
    return transpose_parity(m->expr_rhs(), n->expr_rhs());
  }
  if (auto const *n = as<tensor_to_scalar_with_tensor_mul>(x)) {
    auto const *m = as<tensor_to_scalar_with_tensor_mul>(a);
    if (!m || !(m->expr_rhs() == n->expr_rhs()))
      return std::nullopt;
    return transpose_parity(m->expr_lhs(), n->expr_lhs());
  }
  if (auto const *n = as<tensor_pow>(x)) {
    // pow(-B, k) is pow(B, k) for an even k and -pow(B, k) for an odd one;
    // it has no sign of its own for a symbolic k
    auto const *m = as<tensor_pow>(a);
    if (!m || !(m->expr_rhs() == n->expr_rhs()))
      return std::nullopt;
    auto const p = transpose_parity(m->expr_lhs(), n->expr_lhs());
    if (p != std::optional<bool>{true})
      return p;
    auto const k = try_int_constant(n->expr_rhs());
    return k ? std::optional<bool>{*k % 2 != 0} : std::nullopt;
  }
  if (auto const *n = as<tensor_add>(x)) {
    auto const *m = as<tensor_add>(a);
    return m ? sum_transpose_parity(*m, *n) : std::nullopt;
  }
  if (auto const *n = as<tensor_inv>(x)) {
    // inv(-B) = -inv(B), so the sign of the operand carries over
    auto const *m = as<tensor_inv>(a);
    return m ? transpose_parity(m->expr(), n->expr()) : std::nullopt;
  }
  if (auto const *n = as<tensor_mul>(x)) {
    // trans() reverses the factors; each skew factor moves a sign out
    auto const *m = as<tensor_mul>(a);
    if (!m || m->data().size() != n->data().size())
      return std::nullopt;
    auto const &xs = n->data();
    auto const &as_ = m->data();
    bool odd{false};
    for (std::size_t i = 0; i < xs.size(); ++i) {
      if (xs[i].get().rank() != 2)
        return std::nullopt;
      auto const p = transpose_parity(as_[i], xs[xs.size() - 1 - i]);
      if (!p)
        return std::nullopt;
      odd = odd != *p;
    }
    return odd;
  }
  return std::nullopt;
}

// Whether a is trans(x) (false) or -trans(x) (true), read off the structure
// of trans()'s normal form without building it; nullopt when neither is seen.
// Linear in the size of x.
inline std::optional<bool>
transpose_parity(expression_holder<tensor_expression> const &a,
                 expression_holder<tensor_expression> const &x) {
  bool sign{false};
  auto const *pa = &a;
  auto const *px = &x;
  while (auto const *n = as<tensor_negative>(*pa)) {
    sign = !sign;
    pa = &n->expr();
  }
  while (auto const *n = as<tensor_negative>(*px)) {
    sign = !sign;
    px = &n->expr();
  }
  auto const p = unsigned_transpose_parity(*pa, *px);
  if (!p)
    return std::nullopt;
  return *p != sign;
}

// True iff `a` is trans(inner_target), read off the structure without
// building the transpose (see transpose_parity). Used by the add, sub and mul
// operators to annotate trans(A) ± A and trans(A)*A.
inline bool
is_trans_of(expression_holder<tensor_expression> const &a,
            expression_holder<tensor_expression> const &inner_target) {
  // a symmetric or skew operand is its own transpose up to the sign, and its
  // sums and products keep their finer tags (Dev, Vol) through the operators
  auto const *core = &inner_target;
  while (auto const *n = as<tensor_negative>(*core))
    core = &n->expr();
  if (auto const &sp = core->get().space())
    if (std::holds_alternative<Symmetric>(sp->perm) ||
        std::holds_alternative<Skew>(sp->perm))
      return false;
  return transpose_parity(a, inner_target) == std::optional<bool>{false};
}

// Annotates a sum of trans(A) and A with `space`. Symmetric and skew spaces
// are closed under negation, so a sum stored as -(S) gets the tag on S too:
// sym(-(S)) moves the sign out and then reads the tag of S.
inline void annotate_linear_space(expression_holder<tensor_expression> &result,
                                  tensor_space const &space) {
  if (!result.is_valid())
    return;
  result.data()->set_space(space);
  if (is_same<tensor_negative>(result))
    result.template get<tensor_negative>().expr().data()->set_space(space);
}

// trans(X)*X or X*trans(X) for a rank-2 X.
inline bool is_gram_pair(expression_holder<tensor_expression> const &lhs,
                         expression_holder<tensor_expression> const &rhs) {
  return lhs.get().rank() == 2 && rhs.get().rank() == 2 &&
         (is_trans_of(lhs, rhs) || is_trans_of(rhs, lhs));
}

// A Gram product is symmetric and positive semidefinite.
inline void annotate_gram(expression_holder<tensor_expression> const &result) {
  if (!result.is_valid())
    return;
  result.data()->set_space({Symmetric{}, AnyTraceTag{}});
  result.data()->tensor_algebra_assumptions().insert_derived(
      positive_semidefinite{});
}

// Congruence / quadratic-sandwich space inference for a 3-factor tensor_mul
// of the form trans(X)*M*X or X*M*trans(X):
//   - Orthogonal outer Q: Q^T M Q is an orthogonal similarity, so it preserves
//     M's *full* space (Sym / Dev / Vol — trace is preserved) and definiteness
//     (PD/PSD). Closes #392.
//   - General outer A: A^T S A is symmetric when S is symmetric, and PSD when S
//     is PSD; the trace tag is dropped (tr(A^T D A) != 0 in general), and PD is
//     not claimed (needs A invertible, which is unknown). Closes #391.
// Sound-only: annotates nothing unless the middle factor carries the property.
// Called on the generic tensor*tensor mul result (2-factor Gram forms are
// handled earlier by their own branch).
inline void
annotate_congruence_space(expression_holder<tensor_expression> const &result) {
  if (!is_same<tensor_mul>(result))
    return;
  auto const &factors = result.template get<tensor_mul>().data();
  if (factors.size() != 3)
    return;
  auto const &front = factors[0];
  auto const &mid = factors[1];
  auto const &back = factors[2];
  if (!(is_trans_of(front, back) || is_trans_of(back, front)))
    return;
  // is_trans_of only pins the outer factors to rank 2; a higher-rank kernel
  // is not a matrix congruence and its tags do not describe the product.
  if (mid.get().rank() != 2)
    return;

  auto &out_asm = result.data()->tensor_algebra_assumptions();
  auto const &mid_asm = mid.get().tensor_algebra_assumptions();
  bool const mid_pd = mid_asm.contains(positive_definite{});
  bool const mid_psd = mid_pd || mid_asm.contains(positive_semidefinite{});

  // Orthogonal congruence preserves the middle's space and definiteness.
  if (is_orthogonal(front) || is_orthogonal(back)) {
    if (auto const &sp = mid.get().space())
      result.data()->set_space(*sp);
    if (mid_pd)
      out_asm.insert_derived(positive_definite{});
    if (mid_psd)
      out_asm.insert_derived(positive_semidefinite{});
    return;
  }

  // General congruence: symmetric kernel -> symmetric (trace tag lost);
  // PD/PSD kernel -> PSD only.
  if (is_symmetric(mid)) {
    result.data()->set_space({Symmetric{}, AnyTraceTag{}});
    if (mid_psd)
      out_asm.insert_derived(positive_semidefinite{});
  }
}

// scalar binary ops
template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression> tag_invoke(add_fn, L &&lhs,
                                                       R &&rhs) {
  validate_same_shape("tensor operator+", lhs.get(), rhs.get());
  if (is_same<tensor_zero>(lhs))
    return std::forward<R>(rhs);
  if (is_same<tensor_zero>(rhs))
    return std::forward<L>(lhs);

  if (is_same<tensor_negative>(rhs) &&
      lhs == rhs.template get<tensor_negative>().expr() &&
      !detail::holds_nonfinite(lhs)) {
    return make_expression<tensor_zero>(lhs.get().dim(), lhs.get().rank());
  }

  if (is_same<tensor_negative>(lhs) &&
      rhs == lhs.template get<tensor_negative>().expr() &&
      !detail::holds_nonfinite(rhs)) {
    return make_expression<tensor_zero>(lhs.get().dim(), lhs.get().rank());
  }

  // trans(A) + (-A) and (-A) + trans(A) are skew-symmetric in any dimension
  // (same algebra as trans(A) - A). Mirrors the sub branch annotation so
  // structural pattern fast-paths (e.g. skew(skew_expr) -> skew_expr) fire
  // regardless of which spelling the user wrote.
  if (lhs.get().rank() == 2) {
    // also A + (-trans(A)), the form a sum -(A - trans(A)) is rebuilt in
    auto is_trans_of_neg = [](auto const &a, auto const &b) {
      if (!is_same<tensor_negative>(b))
        return false;
      auto const &inner{b.template get<tensor_negative>().expr()};
      return is_trans_of(a, inner) || is_trans_of(inner, a);
    };
    if (is_trans_of_neg(lhs, rhs) || is_trans_of_neg(rhs, lhs)) {
      auto &_lhs{lhs.template get<tensor_visitable_t>()};
      simplifier::tensor_detail::add_base visitor(std::forward<L>(lhs),
                                                  std::forward<R>(rhs));
      auto result = _lhs.accept(visitor);
      // See sub branch: set_space post-construction is safe today because the
      // n_ary_tree hash excludes the space annotation.
      annotate_linear_space(result, {Skew{}, AnyTraceTag{}});
      return result;
    }
    // trans(A) + A and A + trans(A) are symmetric in any dimension: the
    // symmetric part 2*sym(A). Mirror of the skew branch above (and of the
    // sub operator's skew rule). The skew branch matched trans(A) + (-A)
    // above, so a match here means a genuine plus. Closes #390.
    if (is_trans_of(lhs, rhs) || is_trans_of(rhs, lhs)) {
      auto &_lhs{lhs.template get<tensor_visitable_t>()};
      simplifier::tensor_detail::add_base visitor(std::forward<L>(lhs),
                                                  std::forward<R>(rhs));
      auto result = _lhs.accept(visitor);
      annotate_linear_space(result, {Symmetric{}, AnyTraceTag{}});
      return result;
    }
  }

  auto &_lhs{lhs.template get<tensor_visitable_t>()};
  simplifier::tensor_detail::add_base visitor(std::forward<L>(lhs),
                                              std::forward<R>(rhs));
  return _lhs.accept(visitor);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression> tag_invoke(sub_fn, L &&lhs,
                                                       R &&rhs) {
  validate_same_shape("tensor operator-", lhs.get(), rhs.get());
  if (is_same<tensor_zero>(rhs))
    return std::forward<L>(lhs);
  if (is_same<tensor_zero>(lhs))
    return -std::forward<R>(rhs);
  if (lhs == rhs && !detail::holds_nonfinite(lhs)) {
    return make_expression<tensor_zero>(lhs.get().dim(), lhs.get().rank());
  }
  // trans(A) - A and A - trans(A) are skew-symmetric in any dimension by
  // definition: ((trans(A)-A))^T = A - trans(A) = -(trans(A)-A). Annotate
  // unconditionally; inv()'s rejection of singular skew is dim-gated where
  // it belongs.
  if (lhs.get().rank() == 2) {
    if (is_trans_of(lhs, rhs) || is_trans_of(rhs, lhs)) {
      auto &_lhs{lhs.template get<tensor_visitable_t>()};
      tensor_detail::simplifier::sub_base visitor(std::forward<L>(lhs),
                                                  std::forward<R>(rhs));
      auto result = _lhs.accept(visitor);
      // set_space mutates the expression node after construction. Safe today
      // because the n_ary_tree hash excludes the space annotation; if that
      // ever changes, this must move before any operation that may finalize
      // the hash.
      annotate_linear_space(result, {Skew{}, AnyTraceTag{}});
      return result;
    }
  }
  auto &_lhs{lhs.template get<tensor_visitable_t>()};
  tensor_detail::simplifier::sub_base visitor(std::forward<L>(lhs),
                                              std::forward<R>(rhs));
  return _lhs.accept(visitor);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression>
tag_invoke(mul_fn, L &&lhs, [[maybe_unused]] R &&rhs) {
  validate_same_dim("tensor operator*", lhs.get(), rhs.get());
  validate_single_contraction("tensor operator*", lhs.get(), rhs.get());
  if (is_same<tensor_zero>(lhs) || is_same<tensor_zero>(rhs)) {
    const auto rank{rhs.get().rank() + lhs.get().rank() - 2};
    return make_expression<tensor_zero>(lhs.get().dim(), rank);
  }
  // trans(X)*X and X*trans(X) are symmetric and PSD however they are built,
  // also when a sign or scalar factor moves out of them below.
  bool const gram = is_gram_pair(lhs, rhs);
  if (auto product = tensor_detail::simplifier::factor_out_scalars(lhs, rhs)) {
    if (gram)
      annotate_gram(*product);
    return std::move(*product);
  }
  // A*(B*C) = (A*B)*C: the factors of a product after its nested leading
  // part join one at a time, where they re-associate.
  if (is_same<tensor_mul>(rhs)) {
    auto const &mul{rhs.template get<tensor_mul>()};
    auto const lead{tensor_detail::simplifier::nested_prefix(mul)};
    if (lead < mul.data().size()) {
      auto product{std::forward<L>(lhs) *
                   tensor_detail::simplifier::leading_factors(mul, lead)};
      for (auto i = lead; i < mul.data().size(); ++i)
        product = std::move(product) * mul.data()[i];
      if (gram)
        annotate_gram(product);
      return product;
    }
  }
  // R · trans(R) = I and trans(R) · R = I for orthogonal R (#246 α-2c).
  // Orthogonality is a rank-2 concept (R^T R = I assumes square R) and
  // is_trans_of detects the {2,1} permutation pattern (rank-2 transpose
  // form). Gate on rank-2 so rank-4 paths fall through to the generic
  // mul simplifier.
  //
  // KNOWN MISSED SIMPLIFICATIONS:
  // - skew+orthogonal (even-dim only; e.g. 2D rotation by π/2): trans()
  //   has a Skew short-circuit that returns -R instead of a
  //   permute_indices_wrapper, so `trans(R) * R` becomes `(-R) * R`.
  //   is_trans_of fails to recognise the negated form and the fold
  //   doesn't fire, even though `(-R)·R = -R² = I` for these inputs.
  //   Structurally correct (the math evaluates fine); just not folded.
  // - symmetric+orthogonal (R = R⁻¹, i.e. an involution like R = I or a
  //   reflection): `R · R = I` directly, no transpose pattern. The
  //   current gate requires one operand to be trans(other), so this
  //   case isn't recognised. The negative test below
  //   (OrthogonalSelfMultiplyDoesNotFold) intentionally pins
  //   "no fold for generic orthogonal squared" — extending to cover
  //   sym+orth would need a separate gate, not a relaxation of this one.
  if (lhs.get().rank() == 2 && rhs.get().rank() == 2) {
    if (is_orthogonal(lhs) && is_trans_of(rhs, lhs))
      return make_expression<identity_tensor>(lhs.get().dim(), std::size_t{2});
    if (is_orthogonal(rhs) && is_trans_of(lhs, rhs))
      return make_expression<identity_tensor>(rhs.get().dim(), std::size_t{2});
    // Gram form: trans(X)*X and X*trans(X) are symmetric and positive
    // semidefinite for any X (x . (F^T F) . x = ||F x||^2 >= 0). Orthogonal X
    // already returned I above; X invertibility is unknown, so PSD only (not
    // PD). Closes #389.
    if (gram) {
      auto &_lhs{lhs.template get<tensor_visitable_t>()};
      tensor_detail::simplifier::mul_base visitor(std::forward<L>(lhs),
                                                  std::forward<R>(rhs));
      auto result = _lhs.accept(visitor);
      annotate_gram(result);
      return result;
    }
  }
  auto &_lhs{lhs.template get<tensor_visitable_t>()};
  tensor_detail::simplifier::mul_base visitor(std::forward<L>(lhs),
                                              std::forward<R>(rhs));
  auto result = _lhs.accept(visitor);
  // #391 / #392 — quadratic sandwich A^T*M*A and orthogonal congruence.
  annotate_congruence_space(result);
  return result;
}

// #256 — a positive scalar preserves PD/PSD: pos·PD → PD, pos·PSD → PSD;
// a nonnegative one keeps PSD only, as it may be zero. A negative scalar
// flips to negative-definite (not modelled) and unknown-sign destroys the
// annotation. Orthogonality needs |α| = 1, which isn't symbolically
// checkable, so it is NOT propagated.
inline void propagate_pd_psd_scalar_mul(
    bool scalar_positive, bool scalar_nonnegative, bool tensor_pd,
    bool tensor_psd, expression_holder<tensor_expression> const &result) {
  // only a new c*T or -(c*T) node: a folded coefficient can return a shared
  // operand, which must not be mutated
  const bool fresh =
      is_same<tensor_scalar_mul>(result) ||
      (is_same<tensor_negative>(result) &&
       is_same<tensor_scalar_mul>(result.get<tensor_negative>().expr()));
  if (!(scalar_positive || scalar_nonnegative) || !tensor_psd || !fresh)
    return;
  auto &out = result.data()->tensor_algebra_assumptions();
  if (scalar_positive && tensor_pd)
    out.insert_derived(positive_definite{});
  out.insert_derived(positive_semidefinite{}); // PD ⇒ PSD (#245 convention)
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<scalar_expression>>
inline expression_holder<tensor_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  // T*c is c*T: one canonical form for both operand orders.
  return std::forward<R>(rhs) * std::forward<L>(lhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<scalar_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  if (is_same<tensor_zero>(rhs) ||
      (is_same<scalar_zero>(lhs) ||
       (is_same<scalar_constant>(lhs) &&
        lhs.template get<scalar_constant>().value() == 0))) {
    if (detail::holds_nonfinite(lhs) || detail::holds_nonfinite(rhs))
      return make_expression<tensor_scalar_mul>(std::forward<L>(lhs),
                                                std::forward<R>(rhs));
    return make_expression<tensor_zero>(rhs.get().dim(), rhs.get().rank());
  }
  if (is_same<scalar_one>(lhs) ||
      (is_same<scalar_constant>(lhs) &&
       lhs.template get<scalar_constant>().value() == 1)) {
    return std::forward<R>(rhs);
  }
  // #256 — capture positivity/PD BEFORE forwarding consumes the operands.
  const bool sp = is_positive(lhs);
  const bool snn = is_nonnegative(lhs);
  const bool t_pd =
      rhs.get().tensor_algebra_assumptions().contains(positive_definite{});
  const bool t_psd = t_pd || rhs.get().tensor_algebra_assumptions().contains(
                                 positive_semidefinite{});
  // (-c)*T -> -(c*T): a negative coefficient moves out as in scalar products,
  // so c(-1)*A is -A and c(-3)*A is -(3*A); a sum on either side gives its
  // sign as a product's factor does.
  if (auto const c = unsigned_operand<domain_traits<scalar_expression>>(lhs)) {
    auto result = -(*c * std::forward<R>(rhs));
    propagate_pd_psd_scalar_mul(sp, snn, t_pd, t_psd, result);
    return result;
  }
  if (auto const t = flipped_sum<domain_traits<tensor_expression>>(rhs))
    return -(std::forward<L>(lhs) * *t);

  auto &_rhs{rhs.template get<tensor_visitable_t>()};
  tensor_with_scalar_detail::simplifier::mul_base visitor(std::forward<L>(lhs),
                                                          std::forward<R>(rhs));
  auto result = _rhs.accept(visitor);
  propagate_pd_psd_scalar_mul(sp, snn, t_pd, t_psd, result);
  return result;
}

// tensor × tensor_to_scalar — produces a tensor result via the
// `tensor_to_scalar_with_tensor_mul` node. Mirrors the depth of the
// tensor × scalar path: zero/one/wrapper short-circuits inline, with
// the no-fold case dispatching to the dedicated simplifier visitor
// for nested-mul collapse and scalar-coefficient bubbling.
//
// (See issue #145 for the user-facing gap this closes — diff already
// produces this node internally; user arithmetic now matches.)
template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_to_scalar_expression>>
inline expression_holder<tensor_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  if (is_same<tensor_zero>(lhs) || is_same<tensor_to_scalar_zero>(rhs)) {
    return make_expression<tensor_zero>(lhs.get().dim(), lhs.get().rank());
  }
  if (is_same<tensor_to_scalar_one>(rhs)) {
    return std::forward<L>(lhs);
  }
  // Wrapper unwrap: a t2s that's a thin shell around a scalar should
  // not double-wrap — route through the existing tensor × scalar path
  // so its full simplifier (tensor_with_scalar) is reused.
  //
  // We don't `std::forward<R>(rhs)` here: `.expr()` returns a
  // `const expression_holder<scalar_expression>&` and so cannot be
  // moved from anyway. Keeping the unwrap parameter as an lvalue ref
  // documents this — moving would gain nothing.
  if (is_same<tensor_to_scalar_scalar_wrapper>(rhs)) {
    return std::forward<L>(lhs) *
           rhs.template get<tensor_to_scalar_scalar_wrapper>().expr();
  }
  if (auto product =
          tensor_with_tensor_to_scalar_detail::simplifier::scalar_factor_out(
              lhs, rhs))
    return std::move(*product);
  // a sum gives its sign as a product's factor does: (B-A)*g is -((A-B)*g)
  if (auto const t = flipped_sum<domain_traits<tensor_expression>>(lhs))
    return -(*t * std::forward<R>(rhs));

  // `_lhs` references the object owned by `lhs`'s shared_ptr; we then
  // forward `lhs` into the visitor's constructor, which moves the
  // shared_ptr ownership. The referenced object remains alive at the
  // same address (the shared_ptr is moved, not the pointee), so
  // dereferencing `_lhs` after the forward is safe. This is the same
  // pattern used by the `(tensor, scalar)` overload above.
  auto &_lhs{lhs.template get<tensor_visitable_t>()};
  tensor_with_tensor_to_scalar_detail::simplifier::mul_base visitor(
      std::forward<L>(lhs), std::forward<R>(rhs));
  return _lhs.accept(visitor);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_to_scalar_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_expression>>
inline expression_holder<tensor_expression> tag_invoke(mul_fn, L &&lhs,
                                                       R &&rhs) {
  return std::forward<R>(rhs) * std::forward<L>(lhs);
}

template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<scalar_expression>>
inline expression_holder<tensor_expression> tag_invoke(div_fn, L &&lhs,
                                                       R &&rhs) {
  if (is_same<tensor_zero>(lhs)) {
    return lhs;
  }
  if (is_same<scalar_one>(rhs) ||
      (is_same<scalar_constant>(rhs) &&
       rhs.template get<scalar_constant>().value() == 1)) {
    return std::forward<L>(lhs);
  }
  return lhs * pow(rhs, -get_scalar_one());
}

// tensor ÷ tensor_to_scalar — routed through `lhs × pow(rhs, -1)`, the
// same pattern used by the t2s ÷ t2s, t2s ÷ scalar, and scalar ÷ t2s
// overloads in tensor_to_scalar_operators.h. The result reuses the
// tensor × t2s mul path (#145) plus the t2s pow simplifier.
//
// CONTRACT: this overload depends on `pow(t2s, -1)` producing a regular
// `tensor_to_scalar_pow` node (not a dedicated reciprocal). See the
// matching CONTRACT NOTE above the t2s `pow(t2s, t2s)` overload in
// `tensor_to_scalar_std.h` — if you change the inverse representation
// here, also update that note and the lock-in tests it references.
template <class L, class R>
requires std::same_as<std::remove_cvref_t<L>,
                      expression_holder<tensor_expression>> &&
         std::same_as<std::remove_cvref_t<R>,
                      expression_holder<tensor_to_scalar_expression>>
inline expression_holder<tensor_expression> tag_invoke(div_fn, L &&lhs,
                                                       R &&rhs) {
  if (is_same<tensor_zero>(lhs)) {
    return std::forward<L>(lhs);
  }
  if (is_same<tensor_to_scalar_one>(rhs)) {
    return std::forward<L>(lhs);
  }
  // Wrapper unwrap: a t2s that's just a scalar in disguise should
  // route through the existing tensor ÷ scalar path so its full
  // simplifier is reused (no duplication of scalar-division logic).
  if (is_same<tensor_to_scalar_scalar_wrapper>(rhs)) {
    return std::forward<L>(lhs) /
           rhs.template get<tensor_to_scalar_scalar_wrapper>().expr();
  }
  // The t2s `pow(t2s, scalar)` overload (tensor_to_scalar_std.h:73)
  // already wraps a bare scalar in tensor_to_scalar_scalar_wrapper,
  // so we pass `-get_scalar_one()` directly rather than constructing
  // the wrapper here ourselves.
  return std::forward<L>(lhs) * pow(std::forward<R>(rhs), -get_scalar_one());
}

template <class T>
requires cas_number<T>
expression_holder<scalar_expression>
tag_invoke(make_constant_fn, std::type_identity<tensor_expression>, T &&v) {
  return tag_invoke(make_constant_fn{}, std::type_identity<scalar_expression>{},
                    std::forward<T>(v));
}

} // namespace numsim::cas::detail

#endif // NUMSIM_CAS_TENSOR_OPERATORS_H
