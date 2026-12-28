#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_differentiation.h>

#include "tensor_to_scalar_hyperbolic_slope.h"
#include <numeric>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/diff.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/product_rule.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/core/zero_base_power_rule.h>
#include <numsim_cas/eigen_decomposition.h>
#include <numsim_cas/tensor/skew_classification.h>
#include <numsim_cas/tensor/tensor_diff.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_functions.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_operators.h>
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_std.h>
#include <ranges>

namespace numsim::cas {

// Zero and One: derivative is zero (handled by apply returning zero)
void tensor_to_scalar_differentiation::operator()(
    [[maybe_unused]] tensor_to_scalar_zero const &visitable) {
  // m_result stays invalid -> apply returns zero
}

void tensor_to_scalar_differentiation::operator()(
    [[maybe_unused]] tensor_to_scalar_one const &visitable) {
  // constant -> zero
}

// A scalar has no tensor dependency: zero, but NaN of the shape for NaN,
// which took the operands of its product or sum with it.
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_scalar_wrapper const &visitable) {
  auto const v =
      domain_traits<scalar_expression>::try_numeric(visitable.expr());
  if (v && detail::is_nan(*v))
    m_result = domain_traits<tensor_expression>::nan_form(
        make_expression<tensor_zero>(m_dim, m_rank_arg));
}

// Negation: d(-f)/dX = -df/dX
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_negative const &visitable) {
  auto df = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!is_same<tensor_zero>(df)) {
    m_result = -df;
  }
}

// Addition: d(sum ai)/dX = sum d(ai)/dX
// coeff is constant offset -> derivative is zero
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_add const &visitable) {
  // Explicit is_valid() accumulation — the tensor-domain convention
  // (no global zero, since rank/dim vary with m_arg; scalar diff
  // identity-inits instead). Keep new tensor accumulators consistent.
  tensor_holder_t sum;
  for (auto &child : visitable.symbol_map() | std::views::values) {
    auto d = detail::diff_operand(child, m_variable, *m_memo);
    if (is_same<tensor_zero>(d))
      continue;
    if (sum.is_valid())
      sum += std::move(d);
    else
      sum = std::move(d);
  }
  m_result = std::move(sum);
}

// Multiplication: product rule
// d(c * prod ai)/dX = c * sum_j (d(aj)/dX * prod_{i!=j} ai)
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_mul const &visitable) {
  // d_aj is a tensor; the operator folds the other t2s factors into one t2s
  // product beside it.
  auto sum = detail::product_rule<domain_traits<tensor_to_scalar_expression>>(
      visitable,
      [this](expression_holder<tensor_to_scalar_expression> const &factor)
          -> std::optional<tensor_holder_t> {
        auto d_aj = detail::diff_operand(factor, m_variable, *m_memo);
        if (is_same<tensor_zero>(d_aj))
          return std::nullopt;
        return d_aj;
      },
      [](expression_holder<tensor_to_scalar_expression> rest,
         tensor_holder_t d_aj) { return std::move(d_aj) * std::move(rest); });

  // Apply coefficient (constant t2s factor)
  if (visitable.coeff().is_valid() && sum.is_valid()) {
    m_result = std::move(sum) * visitable.coeff();
  } else {
    m_result = std::move(sum);
  }
}

// Power: d(g^h)/dX
// If h is constant w.r.t. X: d(g^h)/dX = h * g^{h-1} * dg/dX
// General: d(g^h)/dX = g^{h-1} * (h * dg/dX + dh/dX * log(g) * g)
// A numeric zero base: dh/dX * 0^h / h, undefined at h <= 0 (no log(0)).
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_pow const &visitable) {
  auto const &g = visitable.expr_lhs();
  auto const &h = visitable.expr_rhs();

  auto one = make_expression<tensor_to_scalar_one>();

  auto dg = detail::diff_operand(g, m_variable, *m_memo);
  auto dh = detail::diff_operand(h, m_variable, *m_memo);

  bool dh_is_zero = is_same<tensor_zero>(dh);
  bool dg_is_zero = is_same<tensor_zero>(dg);

  if (dg_is_zero && dh_is_zero) {
    return; // zero
  }

  if (dh_is_zero) {
    // h is constant: d(g^h)/dX = h * g^{h-1} * dg/dX
    auto g_pow = pow(g, h - one);
    // h * g^{h-1} is t2s, dg is tensor -> need t2s * tensor
    m_result = std::move(dg) * (h * g_pow);
  } else if (dg_is_zero &&
             (detail::is_zero_number<
                  domain_traits<tensor_to_scalar_expression>>(g) ||
              detail::is_kept_zero<domain_traits<tensor_to_scalar_expression>>(
                  g))) {
    m_result = detail::zero_base_power_derivative(g, h, std::move(dh));
  } else {
    // General case: g^{h-1} * (h * dg + dh * log(g) * g)
    auto g_pow = pow(g, h - one);

    tensor_holder_t bracket;
    if (!dg_is_zero) {
      // h * dg (t2s * tensor)
      bracket = dg * h;
    }
    // dh * log(g) * g (tensor * t2s * t2s)
    auto log_g_times_g = log(g) * g;
    auto dh_term = dh * log_g_times_g;
    if (bracket.is_valid()) {
      bracket += dh_term;
    } else {
      bracket = std::move(dh_term);
    }

    // Multiply by g^{h-1}
    m_result = std::move(bracket) * g_pow;
  }
}

// Log: d(log(g))/dX = dg/dX / g = (1/g) * dg/dX
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_log const &visitable) {
  auto dg = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dg)) {
    return;
  }
  // (1/g) * dg -> t2s * tensor
  auto one_over_g = pow(visitable.expr(), -get_scalar_one());
  m_result = std::move(dg) * one_over_g;
}

// Exp: d(exp(g))/dX = exp(g) * dg/dX
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_exp const &visitable) {
  auto dg = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dg)) {
    return;
  }
  // exp(g) * dg -> t2s * tensor
  m_result = std::move(dg) * m_expr;
}

// Sqrt: d(sqrt(g))/dX = 1/(2*sqrt(g)) * dg/dX
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_sqrt const &visitable) {
  auto dg = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dg)) {
    return;
  }
  // 1/(2*sqrt(g)) * dg -> t2s * tensor
  auto two = domain_traits<tensor_to_scalar_expression>::from_scalar(
      make_expression<scalar_constant>(2));
  auto inv_2sqrt = pow(two * m_expr, -get_scalar_one());
  m_result = std::move(dg) * inv_2sqrt;
}

template <typename Node>
void tensor_to_scalar_differentiation::chain_rule(Node const &visitable) {
  auto dg = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dg)) {
    return;
  }
  m_result = std::move(dg) * detail::slope(visitable);
}

void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_asinh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_hypot1 const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_acosh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_atanh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_sinh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_cosh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_tanh const &visitable) {
  chain_rule(visitable);
}

// Trace: d(tr(A))/dX = I : dA/dX = inner(I, {1,2}, dA, {1,2})
void tensor_to_scalar_differentiation::operator()(
    tensor_trace const &visitable) {
  auto dA = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dA)) {
    return; // zero
  }
  m_result = inner_product(m_I, sequence{1, 2}, std::move(dA), sequence{1, 2});
}

// Dot: d(A:A)/dX = 2 * A : dA/dX = 2 * inner(A, idx, dA, idx)
void tensor_to_scalar_differentiation::operator()(tensor_dot const &visitable) {
  auto dA = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dA)) {
    return;
  }

  auto rank = visitable.expr().get().rank();
  sequence idx(rank);
  std::iota(idx.begin(), idx.end(), std::size_t{0});

  m_result = 2 * inner_product(visitable.expr(), idx, std::move(dA), idx);
}

// Norm: d(||A||)/dX = (A : dA/dX) / ||A||
void tensor_to_scalar_differentiation::operator()(
    tensor_norm const &visitable) {
  auto dA = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dA)) {
    return;
  }

  auto rank = visitable.expr().get().rank();
  sequence idx(rank);
  std::iota(idx.begin(), idx.end(), std::size_t{0});

  auto contracted = inner_product(visitable.expr(), idx, std::move(dA), idx);
  // contracted is a tensor (rank = rank_arg), divide by norm (t2s)
  // tensor / t2s: use t2s * tensor with pow(norm, -1)
  auto inv_norm = pow(m_expr, -get_scalar_one());
  m_result = std::move(contracted) * inv_norm;
}

// Det: d(det(A))/dX = cof(A) : dA/dX, defined at a singular A as well.
void tensor_to_scalar_differentiation::operator()(tensor_det const &visitable) {
  auto dA = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dA)) {
    return;
  }
  // det(A) is 0 for every admissible A when A is provably singular
  if (is_provably_singular(visitable.expr()))
    return;
  m_result = inner_product(cof(visitable.expr()), sequence{1, 2}, std::move(dA),
                           sequence{1, 2});
}

// Eigenvalue: d(λ_i(B))/dX = E_i(B) : dB/dX, where E_i = n_i ⊗ n_i is the
// eigenprojection (∂λ_i/∂B). Chain rule over the inner tensor B.
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_eigenvalue const &visitable) {
  auto dB = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (is_same<tensor_zero>(dB)) {
    return;
  }
  auto Ei = eigen_decomposition(visitable.expr()).basis(visitable.index());
  m_result = inner_product(std::move(Ei), sequence{1, 2}, std::move(dB),
                           sequence{1, 2});
}

// Divided difference [f; λ_M] of eigenvalues of B: the classical identity
//   d/dX [f; λ_M] = Σ_{distinct k in M} mult_k [f; λ_{M∪{k}}] dλ_k/dX
// (the derivative of a k-th divided difference is a (k+1)-th one with the
// point repeated). dλ_k/dX = d(value(k))/dX composes the chain rule, so this
// is arbitrary-order differentiable — differentiating again just grows the
// point multiset.
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_divided_difference const &v) {
  auto const &B = v.expr();
  auto const &M = v.indices(); // sorted
  eigen_decomposition eig(B);
  tensor_holder_t sum;
  for (std::size_t p = 0; p < M.size();) {
    const std::size_t k = M[p];
    std::size_t mult = 0;
    while (p < M.size() && M[p] == k) {
      ++mult;
      ++p;
    }
    auto dlam =
        detail::diff_operand(eig.value(k), m_variable, *m_memo); // tensor
    if (!dlam.is_valid() || is_same<tensor_zero>(dlam))
      continue;
    std::vector<std::size_t> m_plus = M;
    m_plus.push_back(k);
    t2s_holder_t coeff = make_expression<tensor_to_scalar_divided_difference>(
        B, v.kind(), std::move(m_plus));
    if (mult != 1)
      coeff = coeff * make_expression<scalar_constant>(static_cast<int>(mult));
    auto term = std::move(dlam) * std::move(coeff); // tensor * t2s → tensor
    sum = sum.is_valid() ? sum + term : term;
  }
  m_result = std::move(sum);
}

// Inner product to scalar: product rule
// d(inner(A, idx_a, B, idx_b))/dX
// = inner(dA, idx_a, B, idx_b) + inner(A, idx_a, dB, idx_b)
void tensor_to_scalar_differentiation::operator()(
    tensor_inner_product_to_scalar const &visitable) {
  auto dA = detail::diff_operand(visitable.expr_lhs(), m_variable, *m_memo);
  auto dB = detail::diff_operand(visitable.expr_rhs(), m_variable, *m_memo);

  // Stored indices are already 0-based; inner_product passes them through
  sequence const &seq_lhs = visitable.indices_lhs();
  sequence const &seq_rhs = visitable.indices_rhs();

  tensor_holder_t result;

  if (!is_same<tensor_zero>(dA)) {
    result =
        inner_product(std::move(dA), seq_lhs, visitable.expr_rhs(), seq_rhs);
  }
  if (!is_same<tensor_zero>(dB)) {
    auto term =
        inner_product(visitable.expr_lhs(), seq_lhs, std::move(dB), seq_rhs);
    if (result.is_valid()) {
      result += term;
    } else {
      result = std::move(term);
    }
  }

  m_result = std::move(result);
}

// ─── if_then_else (#135 / #210 / #241) ─────────────────────────────
// d/dA t2s_if_then_else(cond, a(A), b(A)) is the piecewise rule on
// tensor outputs: `if_then_else(cond, da/dA, db/dA)`. The cond is t2s,
// so the result uses the t2s-conditioned `tensor_if_then_else_t2s`
// sibling (#241) — added precisely for this dispatch. Before #241,
// the visitor either threw `not_implemented_error` (the immediate
// mitigation) or — pre-mitigation — silently returned only the
// `then` branch's derivative, producing a numerically-believable but
// mathematically incorrect gradient in the falsy region.
//
// Same measure-zero convention as the other if_then_else diff rules:
// the cond's own dependence on A produces Dirac contributions at the
// switching boundary that are ignored — acceptable for piecewise
// constitutive responses (yield-function / contact-gap) on a
// measure-zero set.
void tensor_to_scalar_differentiation::operator()(
    tensor_to_scalar_if_then_else const &v) {
  auto da = detail::diff_operand(v.expr_then(), m_variable, *m_memo);
  auto db = detail::diff_operand(v.expr_else(), m_variable, *m_memo);
  if (!da.is_valid() || !db.is_valid())
    return;
  m_result = if_then_else(v.expr_cond(), std::move(da), std::move(db));
}

} // namespace numsim::cas
