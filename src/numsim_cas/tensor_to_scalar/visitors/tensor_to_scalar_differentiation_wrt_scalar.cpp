#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_differentiation_wrt_scalar.h>

#include "tensor_to_scalar_hyperbolic_slope.h"
#include <numeric>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/diff.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/product_rule.h>
#include <numsim_cas/core/simplifier/simplifier_numbers.h>
#include <numsim_cas/core/zero_base_power_rule.h>
#include <numsim_cas/eigen_decomposition.h>
#include <numsim_cas/scalar/scalar_diff.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>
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

namespace {

// Wrap a plain scalar derivative as a t2s expression via the
// scalar_wrapper. Used by all the rules that compute a scalar-valued
// derivative.
inline expression_holder<tensor_to_scalar_expression>
wrap_scalar(expression_holder<scalar_expression> s) {
  return domain_traits<tensor_to_scalar_expression>::from_scalar(std::move(s));
}

} // namespace

expression_holder<tensor_to_scalar_expression>
tensor_to_scalar_differentiation_wrt_scalar::apply(t2s_holder_t const &expr) {
  return m_memo->result<tensor_to_scalar_expression>(
      expr, [&] { return derive(expr); });
}

expression_holder<tensor_to_scalar_expression>
tensor_to_scalar_differentiation_wrt_scalar::derive(t2s_holder_t const &expr) {
  m_result = t2s_holder_t{};
  if (expr.is_valid()) {
    m_expr = expr;
    expr.get<tensor_to_scalar_visitable_t>().accept(*this);
  }
  if (!m_result.is_valid()) {
    // Pass-3 review: return the canonical tensor_to_scalar_zero
    // singleton (not a wrap_scalar(scalar_zero)) so that downstream
    // rules' `is_same<tensor_to_scalar_zero>` zero-detection works.
    // The wrapped form would silently bypass those checks and inflate
    // sums with redundant zero terms.
    return make_expression<tensor_to_scalar_zero>();
  }
  return m_result;
}

// Leaf constants: derivative is zero.
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    [[maybe_unused]] tensor_to_scalar_zero const &) {
  // m_result stays invalid -> apply returns scalar zero
}
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    [[maybe_unused]] tensor_to_scalar_one const &) {}

// Scalar wrapper: the inner scalar's derivative.
// d/ds(scalar_wrapper(s_inner)) = scalar_wrapper(diff(s_inner, s)).
// This is the bridge to the scalar-scalar diff machinery.
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_scalar_wrapper const &visitable) {
  auto ds_inner = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (ds_inner.is_valid() && !is_same<scalar_zero>(ds_inner)) {
    m_result = wrap_scalar(std::move(ds_inner));
  }
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_negative const &visitable) {
  auto df = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (df.is_valid() && !is_same<tensor_to_scalar_zero>(df)) {
    m_result = -df;
  }
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_add const &visitable) {
  t2s_holder_t sum;
  for (auto &child : visitable.symbol_map() | std::views::values) {
    auto d = detail::diff_operand(child, m_variable, *m_memo);
    if (d.is_valid() && !is_same<tensor_to_scalar_zero>(d)) {
      if (sum.is_valid()) {
        sum += d;
      } else {
        sum = std::move(d);
      }
    }
  }
  m_result = std::move(sum);
}

// Product rule: d(c * prod ai)/ds = c * sum_j (daj/ds * prod_{i!=j} ai)
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_mul const &visitable) {
  auto sum = detail::product_rule<domain_traits<tensor_to_scalar_expression>>(
      visitable,
      [this](t2s_holder_t const &factor) -> std::optional<t2s_holder_t> {
        auto d_aj = detail::diff_operand(factor, m_variable, *m_memo);
        if (!d_aj.is_valid() || is_same<tensor_to_scalar_zero>(d_aj))
          return std::nullopt;
        return d_aj;
      },
      [](t2s_holder_t rest, t2s_holder_t d_aj) {
        return std::move(d_aj) * std::move(rest);
      });

  // Apply outer coefficient if present.
  if (visitable.coeff().is_valid() && sum.is_valid()) {
    m_result = visitable.coeff() * std::move(sum);
  } else {
    m_result = std::move(sum);
  }
}

// pow(g, h): general case d(g^h) = g^(h-1) * (h*dg + dh*log(g)*g).
// When h is constant w.r.t. s (most common case), collapses to
//   d(g^h) = h * g^(h-1) * dg.
// A numeric zero base gives dh * 0^h / h, undefined at h <= 0 (no log(0)).
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_pow const &visitable) {
  auto const &g = visitable.expr_lhs();
  auto const &h = visitable.expr_rhs();

  auto dg = detail::diff_operand(g, m_variable, *m_memo);
  auto dh = detail::diff_operand(h, m_variable, *m_memo);

  // a zero number of any kind: the derivative of 0.0*tan(x) is 0.0
  auto const zero = [](t2s_holder_t const &d) {
    return !d.is_valid() ||
           detail::acts_as(
               domain_traits<tensor_to_scalar_expression>::try_numeric(d), 0);
  };
  const bool dg_is_zero = zero(dg);
  const bool dh_is_zero = zero(dh);
  if (dg_is_zero && dh_is_zero) {
    return;
  }

  auto one = wrap_scalar(get_scalar_one());
  // a zero inner derivative gives the zero, also where the outer one has
  // no value
  auto const times = [](t2s_holder_t const &a, t2s_holder_t const &b) {
    return detail::derivative_times<domain_traits<tensor_to_scalar_expression>>(
        a, b);
  };

  if (dh_is_zero) {
    // Constant exponent: h * g^(h-1) * dg
    m_result = times(h * pow(g, h - one), dg);
  } else if (dg_is_zero &&
             (detail::is_zero_number<
                  domain_traits<tensor_to_scalar_expression>>(g) ||
              detail::is_kept_zero<domain_traits<tensor_to_scalar_expression>>(
                  g))) {
    m_result = detail::zero_base_power_derivative(g, h, std::move(dh));
  } else {
    // General: g^(h-1) * (h*dg + dh*log(g)*g)
    auto g_pow = pow(g, h - one);
    t2s_holder_t bracket;
    if (!dg_is_zero) {
      bracket = times(h, dg);
    }
    auto dh_term = times(log(g) * g, dh);
    if (bracket.is_valid()) {
      bracket += dh_term;
    } else {
      bracket = std::move(dh_term);
    }
    m_result = times(g_pow, bracket);
  }
}

// log(g): d(log(g))/ds = dg/ds / g
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_log const &visitable) {
  auto dg = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dg.is_valid() || is_same<tensor_to_scalar_zero>(dg)) {
    return;
  }
  auto inv_g = pow(visitable.expr(), -wrap_scalar(get_scalar_one()));
  m_result = std::move(dg) * inv_g;
}

// exp(g): d(exp(g))/ds = exp(g) * dg/ds
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_exp const &visitable) {
  auto dg = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dg.is_valid() || is_same<tensor_to_scalar_zero>(dg)) {
    return;
  }
  m_result = m_expr * std::move(dg);
}

// sqrt(g): d(sqrt(g))/ds = dg/ds / (2*sqrt(g))
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_sqrt const &visitable) {
  auto dg = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dg.is_valid() || is_same<tensor_to_scalar_zero>(dg)) {
    return;
  }
  auto two = wrap_scalar(make_expression<scalar_constant>(2));
  auto inv_2sqrt = pow(two * m_expr, -wrap_scalar(get_scalar_one()));
  m_result = std::move(dg) * inv_2sqrt;
}

template <typename Node>
void tensor_to_scalar_differentiation_wrt_scalar::chain_rule(
    Node const &visitable) {
  auto dg = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dg.is_valid() || is_same<tensor_to_scalar_zero>(dg)) {
    return;
  }
  m_result = std::move(dg) * detail::slope(visitable);
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_asinh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_hypot1 const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_acosh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_atanh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_sinh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_cosh const &visitable) {
  chain_rule(visitable);
}

void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_tanh const &visitable) {
  chain_rule(visitable);
}

// trace(A): d(trace(A))/ds = trace(dA/ds)
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_trace const &visitable) {
  auto dA = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dA.is_valid() || is_same<tensor_zero>(dA)) {
    return;
  }
  m_result = trace(dA);
}

// dot(A) = A:A. d/ds = 2 * (A : dA/ds).
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_dot const &visitable) {
  auto dA = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dA.is_valid() || is_same<tensor_zero>(dA)) {
    return;
  }
  auto rank = visitable.expr().get().rank();
  // 0-based iota: sequence::begin() exposes the 0-based internal
  // storage directly (the 1-based subtraction is only applied by
  // the initializer-list ctor, not the size_t one). Matches the
  // existing tensor-arg t2s sibling at
  // tensor_to_scalar_differentiation.cpp:217-218.
  sequence idx_a(rank), idx_b(rank);
  std::iota(idx_a.begin(), idx_a.end(), std::size_t{0});
  std::iota(idx_b.begin(), idx_b.end(), std::size_t{0});
  auto contraction =
      dot_product(visitable.expr(), std::move(idx_a), dA, std::move(idx_b));
  m_result =
      wrap_scalar(make_expression<scalar_constant>(2)) * std::move(contraction);
}

// norm(A) = sqrt(A:A). d/ds = (A : dA/ds) / norm(A).
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_norm const &visitable) {
  auto dA = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dA.is_valid() || is_same<tensor_zero>(dA)) {
    return;
  }
  auto rank = visitable.expr().get().rank();
  sequence idx_a(rank), idx_b(rank);
  std::iota(idx_a.begin(), idx_a.end(), std::size_t{0});
  std::iota(idx_b.begin(), idx_b.end(), std::size_t{0});
  auto contraction =
      dot_product(visitable.expr(), std::move(idx_a), dA, std::move(idx_b));
  auto inv_norm = pow(m_expr, -wrap_scalar(get_scalar_one()));
  m_result = std::move(contraction) * inv_norm;
}

// det(A): d/ds = cof(A) : dA/ds (Jacobi's formula), defined at a singular A.
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_det const &visitable) {
  auto dA = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dA.is_valid() || is_same<tensor_zero>(dA)) {
    return;
  }
  // det(A) is 0 for every admissible A when A is provably singular
  if (is_provably_singular(visitable.expr()))
    return;
  m_result =
      dot_product(cof(visitable.expr()), sequence{1, 2}, dA, sequence{1, 2});
}

// λ_i(B): d/ds = E_i(B) : dB/ds, where E_i = n_i ⊗ n_i is the
// eigenprojection (∂λ_i/∂B).
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_eigenvalue const &visitable) {
  auto dB = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
  if (!dB.is_valid() || is_same<tensor_zero>(dB)) {
    return;
  }
  auto Ei = eigen_decomposition(visitable.expr()).basis(visitable.index());
  m_result = dot_product(Ei, sequence{1, 2}, dB, sequence{1, 2});
}

// [f; λ_M]: d/ds = Σ_{distinct k in M} mult_k [f; λ_{M∪{k}}] dλ_k/ds
// (same divided-difference identity as the tensor-arg case, scalar-valued).
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_divided_difference const &v) {
  auto const &B = v.expr();
  auto const &M = v.indices();
  eigen_decomposition eig(B);
  t2s_holder_t sum;
  for (std::size_t p = 0; p < M.size();) {
    const std::size_t k = M[p];
    std::size_t mult = 0;
    while (p < M.size() && M[p] == k) {
      ++mult;
      ++p;
    }
    auto dlam = detail::diff_operand(eig.value(k), m_variable, *m_memo); // t2s
    if (!dlam.is_valid() || is_same<tensor_to_scalar_zero>(dlam))
      continue;
    std::vector<std::size_t> m_plus = M;
    m_plus.push_back(k);
    t2s_holder_t coeff = make_expression<tensor_to_scalar_divided_difference>(
        B, v.kind(), std::move(m_plus));
    if (mult != 1)
      coeff = coeff * make_expression<scalar_constant>(static_cast<int>(mult));
    auto term = std::move(coeff) * std::move(dlam);
    sum = sum.is_valid() ? sum + term : term;
  }
  m_result = std::move(sum);
}

// inner_product_to_scalar(A, idxA, B, idxB): product rule, t2s-valued.
// d/ds = inner(dA, idxA, B, idxB) + inner(A, idxA, dB, idxB)
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_inner_product_to_scalar const &visitable) {
  auto dA = detail::diff_operand(visitable.expr_lhs(), m_variable, *m_memo);
  auto dB = detail::diff_operand(visitable.expr_rhs(), m_variable, *m_memo);

  sequence const &seq_lhs = visitable.indices_lhs();
  sequence const &seq_rhs = visitable.indices_rhs();

  t2s_holder_t sum;
  if (dA.is_valid() && !is_same<tensor_zero>(dA)) {
    auto s_l = seq_lhs;
    auto s_r = seq_rhs;
    sum = dot_product(dA, std::move(s_l), visitable.expr_rhs(), std::move(s_r));
  }
  if (dB.is_valid() && !is_same<tensor_zero>(dB)) {
    auto s_l = seq_lhs;
    auto s_r = seq_rhs;
    auto term =
        dot_product(visitable.expr_lhs(), std::move(s_l), dB, std::move(s_r));
    if (sum.is_valid()) {
      sum += term;
    } else {
      sum = std::move(term);
    }
  }
  m_result = std::move(sum);
}

// if_then_else: piecewise. d/ds t2s_if_then_else(cond(s), a(s), b(s))
// = t2s_if_then_else(cond, da/ds, db/ds). Unlike the tensor-arg
// sibling, the result type is also t2s — both branches and result are
// t2s, no cross-domain wiring needed. This was throwing pre-#241
// only because the tensor-arg sibling was; that's no longer relevant
// here. Same measure-zero convention as the other if_then_else diff
// rules — the cond's dependence on s is ignored at the switching
// boundary.
void tensor_to_scalar_differentiation_wrt_scalar::operator()(
    tensor_to_scalar_if_then_else const &v) {
  auto da = detail::diff_operand(v.expr_then(), m_variable, *m_memo);
  auto db = detail::diff_operand(v.expr_else(), m_variable, *m_memo);
  if (!da.is_valid() || !db.is_valid())
    return;
  m_result = if_then_else(v.expr_cond(), std::move(da), std::move(db));
}

// Top-level CPO definition (declared in the header).
expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_to_scalar_expression> const &expr,
           differentiation_variable<scalar_expression> const &arg) {
  tensor_to_scalar_differentiation_wrt_scalar d(arg);
  return d.apply(expr);
}

expression_holder<tensor_to_scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<tensor_to_scalar_expression> const &expr,
           differentiation_variable<scalar_expression> const &arg,
           detail::derivative_memo &memo) {
  tensor_to_scalar_differentiation_wrt_scalar d(arg, memo);
  return d.apply(expr);
}

} // namespace numsim::cas
