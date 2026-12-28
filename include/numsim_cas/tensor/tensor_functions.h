#ifndef NUMSIM_CAS_TENSOR_FUNCTIONS_H
#define NUMSIM_CAS_TENSOR_FUNCTIONS_H

#include <array>
#include <cstdlib>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/tensor/data/tensor_data_make_imp.h>
#include <numsim_cas/tensor/identity_tensor.h>
#include <numsim_cas/tensor/projection_tensor.h>
#include <numsim_cas/tensor/projector_algebra.h>
#include <numsim_cas/tensor/sequence.h>
#include <numsim_cas/tensor/simplifier/tensor_function_rules.h>
#include <numsim_cas/tensor/skew_classification.h>
#include <numsim_cas/tensor/tensor_assume.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_shape_validation.h>
#include <numsim_cas/tensor/tensor_zero.h>
#include <numsim_cas/tensor/visitors/tensor_printer.h>
#include <optional>
#include <string>
#include <vector>

namespace numsim::cas {

template <typename T>
constexpr inline auto make_tensor_data(std::size_t dim, std::size_t rank) {
  return make_tensor_data_imp<T>().evaluate(dim, rank);
}

// The four projections of a rank-2 tensor differ only in their kind, their
// projector and what they make of the identity.
struct dev_projection {
  static constexpr char const *name = "dev";
  static constexpr ProjKind kind = ProjKind::Dev;
  static constexpr bool keeps_identity = false;
  static auto projector(std::size_t d) { return P_devi(d); }
};
struct sym_projection {
  static constexpr char const *name = "sym";
  static constexpr ProjKind kind = ProjKind::Sym;
  static constexpr bool keeps_identity = true;
  static auto projector(std::size_t d) { return P_sym(d); }
};
struct vol_projection {
  static constexpr char const *name = "vol";
  static constexpr ProjKind kind = ProjKind::Vol;
  static constexpr bool keeps_identity = true;
  static auto projector(std::size_t d) { return P_vol(d); }
};
struct skew_projection {
  static constexpr char const *name = "skew";
  static constexpr ProjKind kind = ProjKind::Skew;
  static constexpr bool keeps_identity = false;
  static auto projector(std::size_t d) { return P_skew(d); }
};

template <typename Projection, tensor_expr_holder Expr>
[[nodiscard]] expression_holder<tensor_expression>
projector_function(Expr &&expr) {
  auto const zero = [&expr](std::size_t dim) {
    return make_expression<tensor_zero>(dim, expr.get().rank());
  };
  // Defined for rank-2 tensors only; rejected here so that an invalid
  // expression cannot reach the evaluator.
  if (expr.get().rank() != 2)
    throw invalid_expression_error(
        std::string(Projection::name) +
        ": only rank-2 tensors are supported (got rank " +
        std::to_string(expr.get().rank()) + ")");
  if (is_same<identity_tensor>(expr))
    return Projection::keeps_identity ? expr : zero(expr.get().dim());
  if (auto const &sp = tensor_facts(expr).space) {
    if (auto rule = contraction_rule(Projection::kind, classify_space(*sp))) {
      if (*rule == ContractionRule::Idempotent ||
          *rule == ContractionRule::RhsSubspace)
        return expr;
      if (*rule == ContractionRule::Zero &&
          (Projection::kind == ProjKind::Skew
               ? tensor_rules::skew_may_drop(expr)
               : detail::may_drop<domain_traits<tensor_expression>>(expr)))
        return zero(expr.get().dim());
      // LhsSubspace: the projector is stricter, so it is applied below.
    }
  }
  if (auto simp = try_simplify_projector_contraction(Projection::kind, expr)) {
    if (simp->rule != ContractionRule::Zero)
      return apply_projection(simp->result_kind, simp->argument);
    if (detail::may_drop<domain_traits<tensor_expression>>(expr))
      return zero(simp->dim);
  }
  if (is_same<tensor_scalar_mul>(expr)) {
    auto const &sm = expr.template get<tensor_scalar_mul>();
    return sm.expr_lhs() * projector_function<Projection>(sm.expr_rhs());
  }
  if (is_same<tensor_negative>(expr))
    return -projector_function<Projection>(
        expr.template get<tensor_negative>().expr());
  // a sum gives its sign and its numeric content, as a scaled argument does
  if (auto const sum = tensor_detail::simplifier::sum_factor(expr))
    return tensor_detail::simplifier::with_factor(
        sum->first, projector_function<Projection>(sum->second));
  if (is_same<tensor_zero>(expr))
    return zero(expr.get().dim());
  auto d = expr.get().dim();
  return inner_product(Projection::projector(d), sequence{3, 4},
                       std::forward<Expr>(expr), sequence{1, 2});
}

template <tensor_expr_holder Expr>
[[nodiscard]] inline expression_holder<tensor_expression> dev(Expr &&expr) {
  return projector_function<dev_projection>(std::forward<Expr>(expr));
}

template <tensor_expr_holder Expr>
[[nodiscard]] inline expression_holder<tensor_expression> sym(Expr &&expr) {
  return projector_function<sym_projection>(std::forward<Expr>(expr));
}

template <tensor_expr_holder Expr>
[[nodiscard]] inline expression_holder<tensor_expression> vol(Expr &&expr) {
  return projector_function<vol_projection>(std::forward<Expr>(expr));
}

template <tensor_expr_holder Expr>
[[nodiscard]] inline expression_holder<tensor_expression> skew(Expr &&expr) {
  return projector_function<skew_projection>(std::forward<Expr>(expr));
}

namespace detail_ip {
/// Contraction with the identity (or a permutation of it) over at most one
/// slot of each Kronecker pair: the other operand with its contracted slots
/// renamed, times an outer identity for the untouched pairs.
std::optional<expression_holder<tensor_expression>>
try_contract_identity(expression_holder<tensor_expression> const &lhs,
                      sequence const &lhs_indices,
                      expression_holder<tensor_expression> const &rhs,
                      sequence const &rhs_indices);

/// If RHS is a rank-2 projector and both index sets are {1,2},
/// normalize X:{1,2} P:{1,2} → sym/dev/vol/skew(X).
std::optional<expression_holder<tensor_expression>>
try_normalize_reversed_projector(
    expression_holder<tensor_expression> const &lhs,
    sequence const &lhs_indices,
    expression_holder<tensor_expression> const &rhs,
    sequence const &rhs_indices);

/// A single-index contraction of two rank-2 tensors as the matrix product
/// A*B, with an operand transposed where its other slot is contracted:
/// inner(A,{1},B,{2}) → trans(A)*trans(B).
std::optional<expression_holder<tensor_expression>>
try_matrix_product(expression_holder<tensor_expression> const &lhs,
                   sequence const &lhs_indices,
                   expression_holder<tensor_expression> const &rhs,
                   sequence const &rhs_indices);

using contraction_form = std::optional<expression_holder<tensor_expression>> (
        *)(expression_holder<tensor_expression> const &, sequence const &,
           expression_holder<tensor_expression> const &, sequence const &);

/// The construction-time forms of a contraction, tried in order; the first
/// that applies is the result. A new form is one more entry.
inline constexpr auto contraction_forms = std::to_array<contraction_form>(
    {&try_contract_identity, &try_normalize_reversed_projector,
     &try_matrix_product});

inline std::optional<expression_holder<tensor_expression>>
apply_contraction_forms(expression_holder<tensor_expression> const &lhs,
                        sequence const &lhs_indices,
                        expression_holder<tensor_expression> const &rhs,
                        sequence const &rhs_indices) {
  for (auto const form : contraction_forms)
    if (auto r = form(lhs, lhs_indices, rhs, rhs_indices))
      return r;
  return std::nullopt;
}
} // namespace detail_ip

namespace detail {
// Whether a product with a zero tensor operand is the zero tensor: the other
// operand must be one that may be dropped. Else the product keeps both.
inline bool
zero_operand_drops(expression_holder<tensor_expression> const &lhs,
                   expression_holder<tensor_expression> const &rhs) {
  using traits = domain_traits<tensor_expression>;
  return (is_same<tensor_zero>(lhs) && may_drop<traits>(rhs)) ||
         (is_same<tensor_zero>(rhs) && may_drop<traits>(lhs));
}

// A contraction with a zero operand of the last slot of lhs with the first of
// rhs, as A*B contracts: built as A*B, so the product has one form.
inline std::optional<expression_holder<tensor_expression>>
zero_as_product(expression_holder<tensor_expression> const &lhs,
                sequence const &lhs_indices,
                expression_holder<tensor_expression> const &rhs,
                sequence const &rhs_indices) {
  if (lhs_indices.size() != 1 || rhs_indices.size() != 1 ||
      lhs_indices[0] + 1 != lhs.get().rank() || rhs_indices[0] != 0 ||
      !(is_zero_like(lhs) || is_zero_like(rhs)))
    return std::nullopt;
  return lhs * rhs;
}

// A product with a zero operand built again without the rank-2 factors of the
// other operand that may be dropped, as A*B does; nullopt where none goes.
template <typename Make>
[[nodiscard]] std::optional<expression_holder<tensor_expression>>
drop_beside_zero(expression_holder<tensor_expression> const &lhs,
                 expression_holder<tensor_expression> const &rhs, Make &&make) {
  if (is_zero_like(lhs))
    if (auto rest = kept_beside_zero(rhs))
      return make(lhs, *rest);
  if (is_zero_like(rhs))
    if (auto rest = kept_beside_zero(lhs))
      return make(*rest, rhs);
  return std::nullopt;
}

// A matrix product with a kept zero operand, built before the zero moves out:
// the kept zero is its own transpose, as in trans(k)*B = k*B.
inline std::optional<expression_holder<tensor_expression>>
kept_zero_matrix_product(expression_holder<tensor_expression> const &lhs,
                         sequence const &lhs_indices,
                         expression_holder<tensor_expression> const &rhs,
                         sequence const &rhs_indices) {
  auto const kept = [](expression_holder<tensor_expression> const &t) {
    return !is_same<tensor_zero>(t) && is_kept_zero_tensor(t);
  };
  if (!kept(lhs) && !kept(rhs))
    return std::nullopt;
  return detail_ip::try_matrix_product(lhs, lhs_indices, rhs, rhs_indices);
}
} // namespace detail

template <tensor_expr_holder ExprLHS, tensor_expr_holder ExprRHS>
[[nodiscard]] inline expression_holder<tensor_expression>
inner_product(ExprLHS &&lhs, sequence &&lhs_indices, ExprRHS &&rhs,
              sequence &&rhs_indices) {
  detail::validate_contraction("inner_product", lhs.get(), lhs_indices,
                               rhs.get(), rhs_indices);
  if (auto r =
          detail::kept_zero_matrix_product(lhs, lhs_indices, rhs, rhs_indices))
    return std::move(*r);
  // the factors of the operands move out first, as they do out of A*B
  if (auto r = tensor_detail::simplifier::factor_out_scalars(
          lhs, rhs, [&](auto const &a, auto const &b) {
            return inner_product(a, sequence{lhs_indices}, b,
                                 sequence{rhs_indices});
          }))
    return std::move(*r);
  if (detail::zero_operand_drops(lhs, rhs)) {
    const auto rank{lhs.get().rank() + rhs.get().rank() - lhs_indices.size() -
                    rhs_indices.size()};
    return make_expression<tensor_zero>(lhs.get().dim(), rank);
  }
  if (auto r = detail::zero_as_product(lhs, lhs_indices, rhs, rhs_indices))
    return std::move(*r);
  if (auto r =
          detail::drop_beside_zero(lhs, rhs, [&](auto const &a, auto const &b) {
            return inner_product(a, sequence{lhs_indices}, b,
                                 sequence{rhs_indices});
          }))
    return std::move(*r);

  if (auto r = detail_ip::apply_contraction_forms(lhs, lhs_indices, rhs,
                                                  rhs_indices))
    return std::move(*r);
  return make_expression<inner_product_wrapper>(
      std::forward<ExprLHS>(lhs), std::move(lhs_indices),
      std::forward<ExprRHS>(rhs), std::move(rhs_indices));
}

template <tensor_expr_holder ExprLHS, tensor_expr_holder ExprRHS>
[[nodiscard]] inline expression_holder<tensor_expression>
inner_product(ExprLHS &&lhs, sequence const &lhs_indices, ExprRHS &&rhs,
              sequence const &rhs_indices) {

  detail::validate_contraction("inner_product", lhs.get(), lhs_indices,
                               rhs.get(), rhs_indices);
  if (auto r =
          detail::kept_zero_matrix_product(lhs, lhs_indices, rhs, rhs_indices))
    return std::move(*r);
  if (auto r = tensor_detail::simplifier::factor_out_scalars(
          lhs, rhs, [&](auto const &a, auto const &b) {
            return inner_product(a, lhs_indices, b, rhs_indices);
          }))
    return std::move(*r);
  if (detail::zero_operand_drops(lhs, rhs)) {
    const auto rank{lhs.get().rank() + rhs.get().rank() - lhs_indices.size() -
                    rhs_indices.size()};
    return make_expression<tensor_zero>(lhs.get().dim(), rank);
  }
  if (auto r = detail::zero_as_product(lhs, lhs_indices, rhs, rhs_indices))
    return std::move(*r);
  if (auto r =
          detail::drop_beside_zero(lhs, rhs, [&](auto const &a, auto const &b) {
            return inner_product(a, lhs_indices, b, rhs_indices);
          }))
    return std::move(*r);

  if (auto r = detail_ip::apply_contraction_forms(lhs, lhs_indices, rhs,
                                                  rhs_indices))
    return std::move(*r);
  return make_expression<inner_product_wrapper>(
      std::forward<ExprLHS>(lhs), lhs_indices, std::forward<ExprRHS>(rhs),
      rhs_indices);
}

namespace detail {
// An outer product takes the sign of either operand out, as a product does:
// otimes(-A, B) and otimes(S, B) for a sum S read as -(S') give -otimes(A, B)
// and -otimes(S', B), so each sign has one form.
template <typename Make>
[[nodiscard]] expression_holder<tensor_expression>
outer_with_sign_out(expression_holder<tensor_expression> lhs,
                    expression_holder<tensor_expression> rhs, Make &&make) {
  using traits = domain_traits<tensor_expression>;
  bool negative{false};
  if (auto u = unsigned_operand<traits>(lhs)) {
    lhs = std::move(*u);
    negative = !negative;
  }
  if (auto u = unsigned_operand<traits>(rhs)) {
    rhs = std::move(*u);
    negative = !negative;
  }
  auto result = make(std::move(lhs), std::move(rhs));
  return negative ? -std::move(result) : result;
}
} // namespace detail

template <tensor_expr_holder ExprLHS, tensor_expr_holder ExprRHS>
[[nodiscard]] inline expression_holder<tensor_expression>
otimes(ExprLHS &&lhs, ExprRHS &&rhs) {
  detail::validate_same_dim("otimes", lhs.get(), rhs.get());
  // the factors of the operands move out first, as they do out of A*B
  if (auto r = tensor_detail::simplifier::factor_out_scalars(
          lhs, rhs, [](auto const &a, auto const &b) { return otimes(a, b); }))
    return std::move(*r);
  if (detail::zero_operand_drops(lhs, rhs))
    return make_expression<tensor_zero>(lhs.get().dim(),
                                        lhs.get().rank() + rhs.get().rank());
  if (auto r = detail::drop_beside_zero(
          lhs, rhs, [](auto const &a, auto const &b) { return otimes(a, b); }))
    return std::move(*r);
  sequence lhs_indices(lhs.get().rank()), rhs_indices(rhs.get().rank());
  std::iota(std::begin(lhs_indices), std::end(lhs_indices), std::size_t{0});
  std::iota(std::begin(rhs_indices), std::end(rhs_indices), lhs_indices.size());
  return detail::outer_with_sign_out(
      std::forward<ExprLHS>(lhs), std::forward<ExprRHS>(rhs),
      [&](auto l, auto r) {
        return make_expression<outer_product_wrapper>(
            std::move(l), std::move(lhs_indices), std::move(r),
            std::move(rhs_indices));
      });
}

template <tensor_expr_holder ExprLHS, tensor_expr_holder ExprRHS>
[[nodiscard]] inline expression_holder<tensor_expression>
otimes(ExprLHS &&lhs, sequence &&lhs_indices, ExprRHS &&rhs,
       sequence &&rhs_indices) {
  detail::validate_outer_product("otimes", lhs.get(), lhs_indices, rhs.get(),
                                 rhs_indices);
  if (auto r = tensor_detail::simplifier::factor_out_scalars(
          lhs, rhs, [&](auto const &a, auto const &b) {
            return otimes(a, sequence{lhs_indices}, b, sequence{rhs_indices});
          }))
    return std::move(*r);
  if (detail::zero_operand_drops(lhs, rhs))
    return make_expression<tensor_zero>(lhs.get().dim(),
                                        lhs.get().rank() + rhs.get().rank());
  if (auto r =
          detail::drop_beside_zero(lhs, rhs, [&](auto const &a, auto const &b) {
            return otimes(a, sequence{lhs_indices}, b, sequence{rhs_indices});
          }))
    return std::move(*r);
  return detail::outer_with_sign_out(
      std::forward<ExprLHS>(lhs), std::forward<ExprRHS>(rhs),
      [&](auto l, auto r) {
        return make_expression<outer_product_wrapper>(
            std::move(l), std::move(lhs_indices), std::move(r),
            std::move(rhs_indices));
      });
}

template <tensor_expr_holder ExprLHS, tensor_expr_holder ExprRHS>
[[nodiscard]] inline expression_holder<tensor_expression>
otimesu(ExprLHS &&lhs, ExprRHS &&rhs) {
  detail::validate_outer_product("otimesu", lhs.get(), sequence{1, 3},
                                 rhs.get(), sequence{2, 4});
  if (auto r = tensor_detail::simplifier::factor_out_scalars(
          lhs, rhs, [](auto const &a, auto const &b) { return otimesu(a, b); }))
    return std::move(*r);
  if (detail::zero_operand_drops(lhs, rhs))
    return make_expression<tensor_zero>(lhs.get().dim(),
                                        lhs.get().rank() + rhs.get().rank());
  if (auto r = detail::drop_beside_zero(
          lhs, rhs, [](auto const &a, auto const &b) { return otimesu(a, b); }))
    return std::move(*r);
  return detail::outer_with_sign_out(
      std::forward<ExprLHS>(lhs), std::forward<ExprRHS>(rhs),
      [](auto l, auto r) {
        return make_expression<outer_product_wrapper>(
            std::move(l), sequence{1, 3}, std::move(r), sequence{2, 4});
      });
}

template <tensor_expr_holder ExprLHS, tensor_expr_holder ExprRHS>
[[nodiscard]] inline expression_holder<tensor_expression>
otimesl(ExprLHS &&lhs, ExprRHS &&rhs) {
  detail::validate_outer_product("otimesl", lhs.get(), sequence{1, 4},
                                 rhs.get(), sequence{2, 3});
  if (auto r = tensor_detail::simplifier::factor_out_scalars(
          lhs, rhs, [](auto const &a, auto const &b) { return otimesl(a, b); }))
    return std::move(*r);
  if (detail::zero_operand_drops(lhs, rhs))
    return make_expression<tensor_zero>(lhs.get().dim(),
                                        lhs.get().rank() + rhs.get().rank());
  if (auto r = detail::drop_beside_zero(
          lhs, rhs, [](auto const &a, auto const &b) { return otimesl(a, b); }))
    return std::move(*r);
  return detail::outer_with_sign_out(
      std::forward<ExprLHS>(lhs), std::forward<ExprRHS>(rhs),
      [](auto l, auto r) {
        return make_expression<outer_product_wrapper>(
            std::move(l), sequence{1, 4}, std::move(r), sequence{2, 3});
      });
}

namespace detail {
inline bool is_identity_permutation(sequence const &p) noexcept {
  for (std::size_t i = 0; i < p.size(); ++i)
    if (p[i] != i)
      return false;
  return true;
}

/// trans(X) in normal form when X carries a sign, a scalar or t2s factor, or
/// is a product, power, inverse or sum of matrices: the transpose moves onto
/// the operands, trans(A*B) = trans(B)*trans(A), trans(pow(A,n)) =
/// pow(trans(A),n), trans(inv(A)) = inv(trans(A)), trans(A+B) =
/// trans(A)+trans(B). nullopt otherwise.
std::optional<expression_holder<tensor_expression>>
try_transpose_form(expression_holder<tensor_expression> const &expr);
} // namespace detail

template <tensor_expr_holder Expr>
[[nodiscard]] constexpr inline auto permute_indices(Expr &&expr,
                                                    sequence &&indices) {
  // The permutation must cover exactly the tensor's index positions, with no
  // duplicates: a mismatch drops or invents indices, and the evaluator would
  // dereference positions that do not exist. The node constructor repeats the
  // check, so the folds below cannot slip a malformed sequence past it.
  detail::validate_permutation("permute_indices", expr.get(), indices);
  // For symmetric rank-2 tensors, any permutation of two indices is identity
  if (expr.get().rank() == 2) {
    if (auto const &sp = tensor_facts(expr).space) {
      if (std::holds_alternative<Symmetric>(sp->perm))
        return std::forward<Expr>(expr);
    }
  }
  // a zero is its own permutation; a kept zero keeps its operands as they
  // are, which carry only its domain
  if (detail::is_kept_zero_tensor(expr))
    return std::forward<Expr>(expr);
  if (is_same<permute_indices_wrapper>(expr)) {
    auto &tensor{expr.template get<permute_indices_wrapper>()};
    const auto &t_indices{tensor.indices()};
    sequence new_order(t_indices.size());
    for (std::size_t i{0}; i < t_indices.size(); ++i) {
      new_order[i] = indices[t_indices[i]];
    }
    if (detail::is_identity_permutation(new_order))
      return tensor.expr();
    return make_expression<permute_indices_wrapper>(tensor.expr(),
                                                    std::move(new_order));
  }

  if (is_same<outer_product_wrapper>(expr)) {
    auto &tensor{expr.template get<outer_product_wrapper>()};
    const auto &indices_lhs{tensor.indices_lhs()};
    const auto &indices_rhs{tensor.indices_rhs()};
    sequence indices_old;
    indices_old.reserve(indices_lhs.size() + indices_rhs.size());
    indices_old.insert(indices_old.end(), indices_lhs.begin(),
                       indices_lhs.end());
    indices_old.insert(indices_old.end(), indices_rhs.begin(),
                       indices_rhs.end());
    sequence indices_new(indices_lhs.size() + indices_rhs.size());
    sequence indices_new_lhs, indices_new_rhs;
    indices_new_lhs.reserve(indices_lhs.size());
    indices_new_rhs.reserve(indices_rhs.size());

    // Permute: new[k] = perm[old[k]]  (all 0-based)
    // Same composition as permute_indices_wrapper folding above.
    for (std::size_t k{0}; k < indices_old.size(); ++k) {
      indices_new[k] = indices[indices_old[k]];
    }

    indices_new_lhs.insert(indices_new_lhs.begin(), indices_new.begin(),
                           indices_new.begin() + indices_lhs.size());
    indices_new_rhs.insert(indices_new_rhs.begin(),
                           indices_new.begin() + indices_lhs.size(),
                           indices_new.end());
    return otimes(tensor.expr_lhs(), std::move(indices_new_lhs),
                  tensor.expr_rhs(), std::move(indices_new_rhs));
  }

  if (expr.get().rank() == 2 && indices == sequence{2, 1})
    return trans(std::forward<Expr>(expr));
  return make_expression<permute_indices_wrapper>(std::forward<Expr>(expr),
                                                  std::move(indices));
}

template <tensor_expr_holder Expr>
[[nodiscard]] constexpr inline auto trans(Expr &&expr) {
  // trans is rank-2 only (it's the {2,1} permutation). The internal
  // permute_indices_wrapper this builds also assumes rank 2.
  if (expr.get().rank() != 2)
    throw invalid_expression_error(
        "trans: only rank-2 tensors are supported (got rank " +
        std::to_string(expr.get().rank()) + ")");
  // trans(X) = X when X is symmetric (or any symmetric subspace)
  // trans(X) = -X when X is skew-symmetric
  if (auto const &sp = tensor_facts(expr).space) {
    if (std::holds_alternative<Symmetric>(sp->perm))
      return std::forward<Expr>(expr);
    if (std::holds_alternative<Skew>(sp->perm))
      return -std::forward<Expr>(expr);
  }
  // as in permute_indices: a zero or kept zero is its own transpose
  if (detail::is_kept_zero_tensor(expr))
    return std::forward<Expr>(expr);
  if (is_same<permute_indices_wrapper>(expr)) {
    auto const &bc = expr.template get<permute_indices_wrapper>();
    if (bc.indices() == sequence{2, 1})
      return bc.expr();
  }
  if (auto r = detail::try_transpose_form(expr))
    return std::move(*r);
  return make_expression<permute_indices_wrapper>(std::forward<Expr>(expr),
                                                  sequence{2, 1});
}

template <tensor_expr_holder Expr>
[[nodiscard]] constexpr inline auto inv(Expr &&expr) {
  // inv(inv(A)) → A at any rank, for an A known to be invertible: inv(A) is
  // undefined for a singular A, A is not.
  if (auto r =
          detail::apply_rule<tensor_rules::inv_of_inv, tensor_rules::traits>(
              expr))
    return std::move(*r);
  // identity_tensor is self-inverse at any even rank (the minor identity
  // is its own inverse under the appropriate contraction). Short-circuit
  // *before* the rank check below so the rank-4 minor identity stays
  // valid. (The former kronecker_delta short-circuit is gone — that node
  // was unified into identity_tensor in #188.)
  if (is_same<identity_tensor>(expr))
    return std::forward<Expr>(expr);
  // Singular: inv(0) is undefined. Closes #187.
  if (is_same<tensor_zero>(expr))
    throw invalid_expression_error("inv: operand is the zero tensor "
                                   "(singular)");
  // Rank gate (#248): rank-2 is unconditionally supported; rank-4 is
  // supported with two evaluator routes selected by the operand's space
  // annotation:
  //
  //   * Minor / MinorMajor → tmech::inv<sequence<1,2>, sequence<3,4>>
  //       The minor-symmetric inverse — the dominant case in continuum
  //       mechanics (algorithmic-tangent rule C_ijkl = ∂a_ij/∂b_kl):
  //         (A^{-1})_ijmn · A_mnkl = 1/2 (I_ik I_jl + I_il I_jk)
  //
  //   * Any other annotation (Skew, Sym_r, Anti_r, ...) OR no annotation
  //     → tmech::invf (fully anisotropic):
  //         (A^{-1})_ijmn · A_mnkl = I_ij · I_kl
  //
  // The dispatch lives in the evaluator (operator()(tensor_inv) inspects
  // the operand's space). The factory just gates rank; the AST node
  // remains a single tensor_inv either way.
  //
  // Other ranks (3, 5, ...) keep the rejection — they have no canonical
  // inverse routine. Supersedes #192's rank-2-only gate.
  if (expr.get().rank() != 2 && expr.get().rank() != 4)
    throw invalid_expression_error(
        "inv: only rank-2 and rank-4 tensors are supported (got rank " +
        std::to_string(expr.get().rank()) + ")");
  // A skew-symmetric matrix in odd dimensions is singular (det = 0) by
  // the determinant theorem det(-A^T) = (-1)^n det(A). The theorem is
  // RANK-2 SPECIFIC — for rank-4 a "skew" annotation doesn't carry the
  // same algebraic consequence (rank-4 skew has different geometry and
  // the 9x9 unfolding's determinant isn't related to (-1)^n det(A)).
  // Restrict the guard to rank-2 so rank-4 skew passes through to the
  // invf evaluator branch. contains_skew_factor catches both direct
  // skew tensors and products like B * skew(A).
  //
  // NOTE on ordering: this singularity check runs BEFORE the orthogonal
  // fold below. A user who asserts both assumption(Skew) AND
  // assumption(orthogonal) for an odd-dim R has a logical contradiction
  // (skew odd-dim ⇒ det = 0; orthogonal ⇒ det = ±1). Honoring the
  // skew claim and throwing is safer than silently folding to trans(R)
  // via the orthogonal claim and hiding the contradiction.
  // the NaN of a shape is its own inverse, as pow(nan*A,-1) is
  if (domain_traits<tensor_expression>::is_nan_form(expr))
    return std::forward<Expr>(expr);
  if (is_provably_singular(expr)) {
    throw invalid_expression_error(
        "inv: operand contains a skew-symmetric factor in odd dimensions "
        "(singular)");
  }
  // inv(orthogonal R) = trans(R). Closes one half of #246. Orthogonality
  // is rank-2 algebra (R^T R = I for square R); trans() is rank-2 only
  // and itself propagates the orthogonal annotation through, so the fold
  // is just structural — no separate insert needed here.
  if (expr.get().rank() == 2 && is_orthogonal(expr))
    return trans(std::forward<Expr>(expr));
  // inv(α·A) = inv(A) / α. The scalar pulls out of the inverse as its
  // reciprocal. Recurse so e.g. inv(α·inv(A)) folds via tensor_inv → A,
  // not just one layer. (Placed after the rank gate so rank > 2 inputs
  // produce the dedicated "rank not supported" error rather than
  // recursing into a deeper inv call.) Closes #71.
  // inv(-T) = -inv(T). A negative coefficient sits outside the scalar mul,
  // so inv(-(α·A)) = inv(A) / (-α): the sign stays with the coefficient, where
  // the PD/PSD propagation (#256) can see it.
  if (is_same<tensor_negative>(expr)) {
    auto const &inner = expr.template get<tensor_negative>().expr();
    if (is_same<tensor_scalar_mul>(inner)) {
      auto const &sm = inner.template get<tensor_scalar_mul>();
      return inv(sm.expr_rhs()) / (-sm.expr_lhs());
    }
    return -inv(inner);
  }
  // a sum gives its sign and its numeric content c: inv(c*S) = inv(S)/c
  if (auto const sum = tensor_detail::simplifier::sum_factor(expr)) {
    if (is_one(-sum->first))
      return -inv(sum->second);
    return inv(sum->second) /
           domain_traits<scalar_expression>::make_constant(sum->first);
  }
  if (is_same<tensor_scalar_mul>(expr)) {
    auto const &sm = expr.template get<tensor_scalar_mul>();
    return inv(sm.expr_rhs()) / sm.expr_lhs();
  }
  return make_expression<tensor_inv>(std::forward<Expr>(expr));
}

// The cofactor matrix cof(A) = det(A) A^{-T}, defined at every rank-2 A. It
// is not rewritten to det(A)*inv(trans(A)), which is undefined at a singular A.
template <tensor_expr_holder Expr> [[nodiscard]] inline auto cof(Expr &&expr) {
  if (expr.get().rank() != 2)
    throw invalid_expression_error(
        "cof: only rank-2 tensors are supported (got rank " +
        std::to_string(expr.get().rank()) + ")");
  // cof(0) = 0 from dimension 2 on (in 1D, cof(a) = 1)
  if (is_same<tensor_zero>(expr) && expr.get().dim() >= 2)
    return std::forward<Expr>(expr);
  return make_expression<tensor_cof>(std::forward<Expr>(expr));
}

// Eigenprojections E_i = n_i ⊗ n_i and eigenvectors n_i live behind the
// eigen_decomposition facade (numsim_cas/eigen_decomposition.h):
// eigen_decomposition(A).basis(i) and eigen_decomposition(A).normal(i).

} // namespace numsim::cas

#endif // NUMSIM_CAS_TENSOR_FUNCTIONS_H
