#ifndef TENSOR_DIFFERENTIATION_H
#define TENSOR_DIFFERENTIATION_H

#include <numeric>
#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/core/operators.h>
#include <numsim_tenscas/core/tenscas_error.h>
#include <numsim_tenscas/tensor/identity_tensor.h>
#include <numsim_tenscas/tensor/projection_tensor.h>
#include <numsim_tenscas/tensor/projector_algebra.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor/tensor_functions.h>
#include <numsim_tenscas/tensor/tensor_operators.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor/visitors/tensor_negative_power.h>
#include <ranges>

namespace numsim::tenscas {

// Forward declare the diff CPOs used recursively
expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &,
           differentiation_variable<tensor_expression> const &);

expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_to_scalar_expression> const &,
           differentiation_variable<tensor_expression> const &);

// The same for an operand inside a running call.
expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &,
           differentiation_variable<tensor_expression> const &,
           detail::derivative_memo &);

expression_holder<tensor_expression>
tag_invoke(detail::diff_fn, std::type_identity<tensor_to_scalar_expression>,
           std::type_identity<tensor_expression>,
           expression_holder<tensor_to_scalar_expression> const &,
           differentiation_variable<tensor_expression> const &,
           detail::derivative_memo &);

namespace detail {
// A tensor derivative that is zero: none, or the zero tensor. A zero inner
// derivative gives the zero, also where the outer factor has no value
// (docs/definedness.md, Derivatives).
inline bool zero_derivative(expression_holder<tensor_expression> const &d) {
  return !d.is_valid() || is_same<tensor_zero>(d);
}
} // namespace detail

} // namespace numsim::tenscas

namespace numsim::tenscas {

class tensor_differentiation final : public tensor_visitor_const_t {
public:
  using tensor_holder_t = expression_holder<tensor_expression>;
  using t2s_holder_t = expression_holder<tensor_to_scalar_expression>;
  using scalar_holder_t = expression_holder<scalar_expression>;

  // Takes the checked variable, so a direct construction cannot skip the
  // symbol check of diff().
  explicit tensor_differentiation(
      differentiation_variable<tensor_expression> const &variable)
      : m_variable(variable), m_arg(variable.holder()) {
    init();
  }

  /// For an operand inside a running call, whose table it shares.
  tensor_differentiation(
      differentiation_variable<tensor_expression> const &variable,
      detail::derivative_memo &memo)
      : m_variable(variable), m_arg(variable.holder()), m_memo(memo) {
    init();
  }

  tensor_differentiation(tensor_differentiation const &) = delete;
  tensor_differentiation(tensor_differentiation &&) = delete;
  const tensor_differentiation &
  operator=(tensor_differentiation const &) = delete;

  [[nodiscard]] tensor_holder_t apply(tensor_holder_t const &expr) {
    return m_memo->result<tensor_expression>(expr, [&]() -> tensor_holder_t {
      m_result = tensor_holder_t{};
      if (expr.is_valid()) {
        m_expr = expr;
        m_rank_result = expr.get().rank() + m_rank_arg;
        // a zero tensor, also the NaN one, has the derivative 0
        if (!detail::is_scaled_zero(expr))
          expr.get<tensor_visitable_t>().accept(*this);
      }
      if (!m_result.is_valid()) {
        return make_expression<tensor_zero>(m_dim, m_rank_result);
      }
      return m_result;
    });
  }

  // --- Simple nodes defined in header ---

  void operator()(tensor const &visitable) override {
    if (visitable == m_arg.get()) {
      if (m_rank_arg == 2) {
        if (auto const &sp = tensor_facts(m_arg).space) {
          auto kind = classify_space(*sp);
          if (kind != ProjKind::Other) {
            auto d = m_arg.get().dim();
            switch (kind) {
            case ProjKind::Sym:
              m_result = P_sym(d);
              return;
            case ProjKind::Skew:
              m_result = P_skew(d);
              return;
            case ProjKind::Vol:
              m_result = P_vol(d);
              return;
            case ProjKind::Dev:
              m_result = P_devi(d);
              return;
            default:
              break;
            }
          }
        }
      } else if (m_rank_arg == 4) {
        // #299: for an annotated rank-4 variable C, diff(C, C) is the
        // projected rank-8 identity on the (minor)-symmetric
        // sub-manifold, NOT the unconstrained free identity. Without
        // this branch, the rank-4 Minor/MinorMajor inv-diff kernels in
        // tensor_differentiation.cpp would overcount by an orbit-
        // stabilizer factor (errors at 3/4 / 7/8 in fuzz numerical FD
        // comparison). tensor_space::perm is a variant holding exactly
        // one alternative — check the stronger MinorMajor before the
        // weaker Minor (order of these two doesn't matter for
        // correctness given the variant invariant).
        if (auto const &sp = tensor_facts(m_arg).space) {
          if (std::holds_alternative<MinorMajor>(sp->perm)) {
            m_result = P_minor_major4(m_arg.get().dim());
            return;
          }
          if (std::holds_alternative<Minor>(sp->perm)) {
            m_result = P_minor4(m_arg.get().dim());
            return;
          }
          // Major-only rank-4 (#299 follow-up): Z_2 group with just the
          // major-pair swap (i,j) ↔ (k,l). MinorMajor is checked first
          // above (it's the strictly larger group); a Major-only input
          // gets the P_major4 projected identity and the kernel below
          // applies the matching Major-only symmetrizer.
          if (std::holds_alternative<Major>(sp->perm)) {
            m_result = P_major4(m_arg.get().dim());
            return;
          }
        }
      }
      m_result = make_expression<identity_tensor>(m_dim, m_rank_result);
    }
    // else m_result stays invalid -> zero
  }

  void operator()(tensor_zero const &) override {
    // derivative of zero is zero (handled by apply returning zero)
  }

  void operator()(identity_tensor const &) override {
    // constant -> zero
  }

  void operator()(levi_civita_tensor const &) override {
    // constant -> zero
  }

  void operator()(tensor_projector const &) override {
    // constant -> zero
  }

  void operator()(tensor_add const &visitable) override {
    tensor_holder_t sum;
    for (auto &child : visitable.symbol_map() | std::views::values) {
      auto d = detail::diff_operand(child, m_variable, *m_memo);
      if (!detail::zero_derivative(d)) {
        sum += d;
      }
    }
    m_result = std::move(sum);
  }

  void operator()(tensor_negative const &visitable) override {
    auto d = detail::diff_operand(visitable.expr(), m_variable, *m_memo);
    if (!detail::zero_derivative(d)) {
      m_result = -d;
    }
  }

  // ─── if_then_else (#135 / #210) ─────────────────────────────────
  // d/dA if_then_else(cond, X(A), Y(A)) = if_then_else(cond, dX/dA, dY/dA)
  // when cond doesn't depend on A. Same lazy-eval-vs-eager-diff
  // asymmetry as the scalar/t2s variants: the diff visitor MUST build
  // both arms' derivatives because the cond value isn't fixed at
  // differentiation time.
  void operator()(tensor_if_then_else_scalar const &visitable) override {
    auto dt = detail::diff_operand(visitable.expr_then(), m_variable, *m_memo);
    auto de = detail::diff_operand(visitable.expr_else(), m_variable, *m_memo);
    if (dt.is_valid() && de.is_valid()) {
      m_result =
          if_then_else(visitable.expr_cond(), std::move(dt), std::move(de));
    }
  }

  // ─── if_then_else_t2s (#241) ────────────────────────────────────
  // Sibling of the scalar-cond rule. Same chain-rule shape: branches
  // contribute their derivatives, cond is passed through (we ignore
  // its dependence on m_arg under the same measure-zero convention).
  void operator()(tensor_if_then_else_t2s const &visitable) override {
    auto dt = detail::diff_operand(visitable.expr_then(), m_variable, *m_memo);
    auto de = detail::diff_operand(visitable.expr_else(), m_variable, *m_memo);
    if (dt.is_valid() && de.is_valid()) {
      m_result =
          if_then_else(visitable.expr_cond(), std::move(dt), std::move(de));
    }
  }

  void operator()(tensor_scalar_mul const &visitable) override {
    // (scalar * tensor)' = scalar * tensor' (scalar is constant w.r.t. tensor
    // arg)
    auto dt = detail::diff_operand(visitable.expr_rhs(), m_variable, *m_memo);
    if (!detail::zero_derivative(dt)) {
      m_result = visitable.expr_lhs() * dt;
    }
  }

  // --- Cross-domain / complex nodes: declared here, defined in .cpp ---

  void operator()(tensor_pow const &visitable) override;
  void operator()(tensor_mul const &visitable) override;
  void operator()(simple_outer_product const &visitable) override;
  void operator()(tensor_inv const &visitable) override;
  void operator()(tensor_cof const &visitable) override;
  void operator()(tensor_eigenprojection const &visitable) override;
  void operator()(tensor_eigenvector const &visitable) override;
  void operator()(tensor_isotropic_function const &visitable) override;
  void operator()(tensor_spectral_guard const &visitable) override;
  void operator()(inner_product_wrapper const &visitable) override;
  void operator()(permute_indices_wrapper const &visitable) override;
  void operator()(outer_product_wrapper const &visitable) override;
  void operator()(tensor_to_scalar_with_tensor_mul const &visitable) override;

private:
  void init() {
    m_dim = m_arg.get().dim();
    m_rank_arg = m_arg.get().rank();
    m_I = make_expression<identity_tensor>(m_dim, std::size_t{2});
  }

  differentiation_variable<tensor_expression> const &m_variable;
  tensor_holder_t const &m_arg;
  // Finished derivatives of the running call.
  detail::memo_handle<detail::derivative_memo> m_memo;
  std::size_t m_dim{0};
  std::size_t m_rank_result{0};
  std::size_t m_rank_arg{0};
  tensor_holder_t m_result;
  tensor_holder_t m_expr;
  tensor_holder_t m_I;
};

} // namespace numsim::tenscas
#endif // TENSOR_DIFFERENTIATION_H
