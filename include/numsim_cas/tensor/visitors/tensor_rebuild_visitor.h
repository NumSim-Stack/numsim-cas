#ifndef TENSOR_REBUILD_VISITOR_H
#define TENSOR_REBUILD_VISITOR_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/node_memo.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/core/recursion_depth.h>
#include <numsim_cas/eigen_decomposition.h>
#include <numsim_cas/tensor/projector_algebra.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>
#include <numsim_cas/tensor/tensor_isotropic_functions.h>
#include <numsim_cas/tensor/tensor_operators.h>
#include <numsim_cas/tensor/tensor_std.h>
#include <ranges>

namespace numsim::cas {

class tensor_rebuild_visitor : public tensor_visitor_const_t {
public:
  using tensor_holder_t = expression_holder<tensor_expression>;
  using scalar_holder_t = expression_holder<scalar_expression>;
  using t2s_holder_t = expression_holder<tensor_to_scalar_expression>;

  ~tensor_rebuild_visitor() override = default;

  virtual tensor_holder_t apply(tensor_holder_t const &expr) {
    // Only the outermost call is an entry point; a nested one may be handed
    // an unset optional child, which passes through.
    if (m_depth.outermost())
      require_valid("tensor_rebuild_visitor::apply", expr);
    if (!expr.is_valid())
      return expr;
    // A rebuilt node may depend only on the node, not on its parent.
    auto const call = m_memo.enter();
    if (auto const *known = m_memo.find(expr))
      return *known;
    auto result = rebuild(expr);
    if (call.descended())
      m_memo.store(expr, result);
    return result;
  }

  virtual scalar_holder_t apply_scalar(scalar_holder_t const &expr) {
    return expr;
  }

  virtual t2s_holder_t apply_t2s(t2s_holder_t const &expr) { return expr; }

  // make(lhs, rhs) with the factors of the operands outside, as
  // inner_product and otimes build it.
  static tensor_holder_t
  factors_outside(tensor_holder_t const &lhs, tensor_holder_t const &rhs,
                  tensor_detail::simplifier::bilinear_product const &make) {
    if (auto r = tensor_detail::simplifier::factor_out_scalars(lhs, rhs, make))
      return std::move(*r);
    return make(lhs, rhs);
  }

  // Leaf nodes: return as-is
  void operator()(tensor const &) override { m_result = m_current; }
  void operator()(tensor_zero const &) override { m_result = m_current; }
  void operator()(identity_tensor const &) override { m_result = m_current; }
  void operator()(levi_civita_tensor const &) override { m_result = m_current; }
  void operator()(tensor_projector const &) override { m_result = m_current; }

  // ─── if_then_else (#135 / #210) ─────────────────────────────────
  // Cond is a scalar; routes through apply_scalar for substitution
  // visitor compatibility. Branches are tensors via apply.
  void operator()(tensor_if_then_else_scalar const &v) override {
    m_result = if_then_else(apply_scalar(v.expr_cond()), apply(v.expr_then()),
                            apply(v.expr_else()));
  }

  // ─── if_then_else_t2s (#241) ────────────────────────────────────
  // Sibling of the scalar-cond version. Cond is t2s; routes through
  // apply_t2s.
  void operator()(tensor_if_then_else_t2s const &v) override {
    m_result = if_then_else(apply_t2s(v.expr_cond()), apply(v.expr_then()),
                            apply(v.expr_else()));
  }

  // Unary tensor -> tensor
  void operator()(tensor_negative const &v) override {
    m_result = -apply(v.expr());
  }

  void operator()(tensor_inv const &v) override {
    m_result = inv(apply(v.expr()));
  }

  void operator()(tensor_cof const &v) override {
    m_result = cof(apply(v.expr()));
  }

  void operator()(tensor_eigenprojection const &v) override {
    m_result = eigen_decomposition(apply(v.expr())).basis(v.index());
  }

  void operator()(tensor_eigenvector const &v) override {
    m_result = eigen_decomposition(apply(v.expr())).normal(v.index());
  }

  void operator()(tensor_isotropic_function const &v) override {
    m_result =
        make_expression<tensor_isotropic_function>(apply(v.expr()), v.kind());
  }

  void operator()(tensor_spectral_guard const &v) override {
    m_result =
        spectral_guard(apply(v.expr_lhs()), apply(v.expr_rhs()), v.kind());
  }

  void operator()(permute_indices_wrapper const &v) override {
    // a transpose is rebuilt through trans(), which keeps its normal form
    if (v.rank() == 2 && v.indices() == sequence{2, 1}) {
      m_result = trans(apply(v.expr()));
      return;
    }
    m_result =
        make_expression<permute_indices_wrapper>(apply(v.expr()), v.indices());
  }

  // Binary tensor x tensor -> tensor: the factors of the rebuilt operands
  // move out, as inner_product and otimes take them out
  void operator()(inner_product_wrapper const &v) override {
    m_result = factors_outside(
        apply(v.expr_lhs()), apply(v.expr_rhs()),
        [&](tensor_holder_t const &a, tensor_holder_t const &b) {
          // a zero or kept zero operand goes through the product, which
          // gives it its one form
          if (detail::is_kept_zero_tensor(a) || detail::is_kept_zero_tensor(b))
            return inner_product(a, v.indices_lhs(), b, v.indices_rhs());
          return make_expression<inner_product_wrapper>(a, v.indices_lhs(), b,
                                                        v.indices_rhs());
        });
  }

  void operator()(outer_product_wrapper const &v) override {
    m_result = factors_outside(
        apply(v.expr_lhs()), apply(v.expr_rhs()),
        [&](tensor_holder_t const &a, tensor_holder_t const &b) {
          if (detail::is_kept_zero_tensor(a) || detail::is_kept_zero_tensor(b))
            return otimes(a, sequence(v.indices_lhs()), b,
                          sequence(v.indices_rhs()));
          return make_expression<outer_product_wrapper>(
              a, sequence(v.indices_lhs()), b, sequence(v.indices_rhs()));
        });
  }

  // Binary tensor x scalar -> tensor (cross-domain!). A base that became a
  // sum or a zero of rank 2 goes through pow(), so it multiplies out as in
  // direct construction; another base keeps the node, which the evaluator
  // checks.
  void operator()(tensor_pow const &v) override {
    auto base = apply(v.expr_lhs());
    auto exponent = apply_scalar(v.expr_rhs());
    if (base.get().rank() == 2 &&
        (is_same<tensor_add>(base) || detail::is_kept_zero_tensor(base)))
      m_result = pow(std::move(base), std::move(exponent));
    else
      m_result =
          make_expression<tensor_pow>(std::move(base), std::move(exponent));
  }

  // Binary scalar x tensor -> tensor (cross-domain!)
  void operator()(tensor_scalar_mul const &v) override {
    m_result = apply_scalar(v.expr_lhs()) * apply(v.expr_rhs());
  }

  // Binary tensor x t2s -> tensor (cross-domain!). A factor that became a
  // number, a sum or a zero, or the NaN of a shape, goes through the product,
  // so it folds or multiplies out as in direct construction.
  void operator()(tensor_to_scalar_with_tensor_mul const &v) override {
    using t2s_traits = domain_traits<tensor_to_scalar_expression>;
    auto lhs = apply(v.expr_lhs());
    auto rhs = apply_t2s(v.expr_rhs());
    if (t2s_traits::try_numeric(rhs) ||
        domain_traits<tensor_expression>::is_nan_form(lhs) ||
        is_same<tensor_add>(lhs) || is_same<tensor_to_scalar_add>(rhs) ||
        detail::is_kept_zero_tensor(lhs) ||
        detail::is_kept_zero<t2s_traits>(rhs))
      m_result = std::move(lhs) * std::move(rhs);
    else
      m_result = make_expression<tensor_to_scalar_with_tensor_mul>(
          std::move(lhs), std::move(rhs));
  }

  // N-ary tensor ops
  void operator()(tensor_add const &v) override {
    tensor_holder_t result;
    if (v.coeff().is_valid())
      result += apply(v.coeff());
    for (auto &child : v.symbol_map() | std::views::values)
      result += apply(child);
    m_result = std::move(result);
  }

  void operator()(tensor_mul const &v) override {
    tensor_holder_t result;
    for (auto &child : v.data())
      result *= apply(child);
    m_result = std::move(result);
  }

  void operator()(simple_outer_product const &v) override {
    auto rebuilt = make_expression<simple_outer_product>(v.dim(), v.rank());
    for (auto &child : v.data())
      rebuilt.template get<simple_outer_product>().push_back(apply(child));
    m_result = std::move(rebuilt);
  }

protected:
  // apply() of a valid node without the table of finished nodes.
  tensor_holder_t rebuild(tensor_holder_t const &expr) {
    auto const nested = m_depth.enter();
    m_current = expr;
    expr.get<tensor_visitable_t>().accept(*this);
    return std::move(m_result);
  }

  tensor_holder_t m_current;
  tensor_holder_t m_result;

private:
  detail::recursion_depth m_depth;
  // Rebuilt nodes of the running call.
  detail::node_memo<tensor_holder_t> m_memo;
};

} // namespace numsim::cas

#endif // TENSOR_REBUILD_VISITOR_H
