#ifndef TENSOR_EVALUATOR_H
#define TENSOR_EVALUATOR_H

#include <cmath>

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <ranges>

#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/expression.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/scalar/visitors/scalar_evaluator.h>
#include <numsim_cas/tensor/data/tensor_data.h>
#include <numsim_cas/tensor/data/tensor_data_add.h>
#include <numsim_cas/tensor/data/tensor_data_inner_product.h>
#include <numsim_cas/tensor/data/tensor_data_isotropic.h>
#include <numsim_cas/tensor/data/tensor_data_outer_product.h>
#include <numsim_cas/tensor/data/tensor_data_permute_indices.h>
#include <numsim_cas/tensor/data/tensor_data_projector.h>
#include <numsim_cas/tensor/data/tensor_data_scalar_mul.h>
#include <numsim_cas/tensor/data/tensor_data_sub.h>
#include <numsim_cas/tensor/data/tensor_data_unary_wrapper.h>
#include <numsim_cas/tensor/tensor_definitions.h>
#include <numsim_cas/tensor/tensor_functions.h>

namespace numsim::cas {

template <typename ValueType> class tensor_to_scalar_evaluator;

template <typename ValueType>
class tensor_evaluator final : public tensor_visitor_const_t {
public:
  using expr_holder_t = expression_holder<tensor_expression>;
  using data_ptr = std::unique_ptr<tensor_data_base<ValueType>>;

  tensor_evaluator() { m_scalar_eval.share_memo(*m_memo); }
  /// Evaluates piecewise nodes under `policy`, which must outlive the
  /// evaluator (a temporary is rejected). Without one, an undefined (NaN)
  /// operand propagates.
  explicit tensor_evaluator(undefined_policy<ValueType> const &policy)
      : m_kernel(policy), m_scalar_eval(policy) {
    m_scalar_eval.share_memo(*m_memo);
  }
  explicit tensor_evaluator(undefined_policy<ValueType> const &&) = delete;
  tensor_evaluator(tensor_evaluator const &) = delete;
  tensor_evaluator(tensor_evaluator &&) = delete;
  tensor_evaluator &operator=(tensor_evaluator const &) = delete;

  template <typename ExprBase>
  void set(expression_holder<ExprBase> const &symbol,
           std::shared_ptr<tensor_data_base<ValueType>> val) {
    m_tensor_values[to_base_holder(symbol)] = std::move(val);
  }

  template <typename ExprBase>
  void set_scalar(expression_holder<ExprBase> const &symbol, ValueType val) {
    m_scalar_eval.set(symbol, val);
  }

  data_ptr apply(expr_holder_t const &expr) {
    require_valid("tensor_evaluator::apply", expr);
    auto const call = m_memo->enter();
    if (auto const *known = m_memo->tensors.find(expr))
      return copy_of(**known);
    m_current_expr = to_base_holder(expr);
    expr.template get<tensor_visitable_t>().accept(*this);
    // The caller may write into its result, so the table keeps a copy, from
    // the second visit on as in the scalar evaluator.
    if (m_result && call.values.descended() && m_memo->tensors.shared(expr) &&
        m_memo->tensors.revisited(expr))
      m_memo->tensors.store(expr, copy_of(*m_result));
    return std::move(m_result);
  }

  // ─── Symbol ──────────────────────────────────────────────────

  void operator()(tensor const &) override { dispatch_tensor(); }

  // ─── Constants ───────────────────────────────────────────────

  void operator()([[maybe_unused]] tensor_zero const &v) override {
    m_result = make_tensor_data<ValueType>(v.dim(), v.rank());
  }

  void operator()(identity_tensor const &v) override { eval_identity(v); }

  void operator()(levi_civita_tensor const &v) override {
    m_result = make_tensor_data<ValueType>(v.dim(), v.rank());
    tensor_data_levi_civita<ValueType> lc(*m_result);
    lc.evaluate(v.dim(), v.rank());
  }

  // ─── Arithmetic ──────────────────────────────────────────────

  void operator()(tensor_add const &visitable) override {
    auto result =
        make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
    if (visitable.coeff().is_valid()) {
      auto temp = apply(visitable.coeff());
      tensor_data_add<ValueType> add(*result, *temp);
      add.evaluate(visitable.dim(), visitable.rank());
    }
    for (auto const &child : visitable.symbol_map() | std::views::values) {
      auto temp = apply(child);
      tensor_data_add<ValueType> add(*result, *temp);
      add.evaluate(visitable.dim(), visitable.rank());
    }
    m_result = std::move(result);
  }

  void operator()(tensor_negative const &v) override {
    eval_unary_tmech<tmech_ops::neg>(v);
  }

  // ─── if_then_else (#135 / #210) ──────────────────────────────────
  // Lazy on the unselected branch: evaluate cond (scalar), then
  // dispatch to only the selected tensor arm. Same load-bearing
  // lazy-eval contract as the scalar / t2s variants — the unselected
  // arm may contain expressions that would error at evaluation
  // (e.g. inv of a singular tensor).
  // An undefined condition is decided by the kernel's policy.
  void operator()(tensor_if_then_else_scalar const &v) override {
    select(m_scalar_eval.apply(v.expr_cond()), v);
  }

  // ─── if_then_else_t2s (#241) ─────────────────────────────────────
  // Sibling of the scalar-cond evaluator above; the cond is a t2s
  // expression instead. Uses the same lazy-eval contract — only the
  // selected arm is applied. Defined out-of-line at the bottom of this
  // file (after tensor_to_scalar_evaluator is available, same pattern
  // as tensor_to_scalar_with_tensor_mul).
  void operator()(tensor_if_then_else_t2s const &v) override;

  void operator()(tensor_scalar_mul const &visitable) override {
    const auto scalar_val = m_scalar_eval.apply(visitable.expr_lhs());
    auto src = apply(visitable.expr_rhs());
    m_result = make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
    tensor_data_scalar_mul<ValueType> op(*m_result, *src, scalar_val);
    op.evaluate(visitable.dim(), visitable.rank());
  }

  // ─── Products ────────────────────────────────────────────────

  void operator()(inner_product_wrapper const &visitable) override {
    // Short-circuit: detect P:A where P is a known rank-2 projector and A is
    // rank-2
    if (visitable.indices_lhs() == sequence{3, 4} &&
        visitable.indices_rhs() == sequence{1, 2} &&
        visitable.expr_rhs().get().rank() == 2 &&
        is_same<tensor_projector>(visitable.expr_lhs())) {
      auto const &proj = visitable.expr_lhs().template get<tensor_projector>();
      if (proj.acts_on_rank() == 2) {
        auto const &sp = proj.space();
        // Dispatch on known projector types
        if (std::holds_alternative<Symmetric>(sp.perm) &&
            std::holds_alternative<AnyTraceTag>(sp.trace)) {
          eval_projector_unary<tmech_ops::sym>(visitable);
          return;
        }
        if (std::holds_alternative<Skew>(sp.perm) &&
            std::holds_alternative<AnyTraceTag>(sp.trace)) {
          eval_projector_unary<tmech_ops::skew>(visitable);
          return;
        }
        if (std::holds_alternative<Symmetric>(sp.perm) &&
            std::holds_alternative<VolumetricTag>(sp.trace)) {
          eval_projector_unary<tmech_ops::vol>(visitable);
          return;
        }
        if (std::holds_alternative<Symmetric>(sp.perm) &&
            std::holds_alternative<DeviatoricTag>(sp.trace)) {
          eval_projector_unary<tmech_ops::dev>(visitable);
          return;
        }
      }
    }
    // Generic inner product
    auto lhs_data = apply(visitable.expr_lhs());
    auto rhs_data = apply(visitable.expr_rhs());
    m_result = make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
    tensor_data_inner_product<ValueType> ip(*m_result, *lhs_data, *rhs_data,
                                            visitable.indices_lhs().indices(),
                                            visitable.indices_rhs().indices());
    ip.evaluate(visitable.dim(), rhs_data->rank(), lhs_data->rank());
  }

  void operator()(outer_product_wrapper const &visitable) override {
    auto lhs_data = apply(visitable.expr_lhs());
    auto rhs_data = apply(visitable.expr_rhs());
    m_result = make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
    tensor_data_outer_product<ValueType> op(*m_result, *lhs_data, *rhs_data,
                                            visitable.indices_lhs().indices(),
                                            visitable.indices_rhs().indices());
    op.evaluate(visitable.dim(), rhs_data->rank(), lhs_data->rank());
  }

  void operator()(permute_indices_wrapper const &visitable) override {
    auto temp = apply(visitable.expr());
    m_result = make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
    tensor_data_permute_indices<ValueType> bc(*m_result, *temp,
                                              visitable.indices().indices());
    bc.evaluate(visitable.dim(), visitable.rank());
  }

  void operator()(simple_outer_product const &visitable) override {
    const auto &children = visitable.data();
    if (children.empty()) {
      m_result = make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
      return;
    }
    auto accumulated = apply(children.front());
    for (std::size_t i = 1; i < children.size(); ++i) {
      auto rhs_data = apply(children[i]);
      const auto lhs_rank = accumulated->rank();
      const auto rhs_rank = rhs_data->rank();
      const auto result_rank = lhs_rank + rhs_rank;
      auto result = make_tensor_data<ValueType>(visitable.dim(), result_rank);
      sequence lhs_seq(lhs_rank), rhs_seq(rhs_rank);
      std::iota(lhs_seq.begin(), lhs_seq.end(), 0);
      std::iota(rhs_seq.begin(), rhs_seq.end(), lhs_rank);
      tensor_data_outer_product<ValueType> op(*result, *accumulated, *rhs_data,
                                              lhs_seq.indices(),
                                              rhs_seq.indices());
      op.evaluate(visitable.dim(), rhs_rank, lhs_rank);
      accumulated = std::move(result);
    }
    m_result = std::move(accumulated);
  }

  void operator()(tensor_mul const &visitable) override {
    const auto &children = visitable.data();
    if (children.empty()) {
      m_result = make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
      return;
    }
    auto accumulated = apply(children.front());
    for (std::size_t i = 1; i < children.size(); ++i) {
      auto rhs_data = apply(children[i]);
      const auto lhs_rank = accumulated->rank();
      const auto rhs_rank = rhs_data->rank();
      const auto result_rank = lhs_rank + rhs_rank - 2; // single contraction
      auto result = make_tensor_data<ValueType>(visitable.dim(), result_rank);
      // contract last index of LHS with first index of RHS
      std::vector<std::size_t> lhs_idx{lhs_rank - 1};
      std::vector<std::size_t> rhs_idx{0};
      tensor_data_inner_product<ValueType> ip(*result, *accumulated, *rhs_data,
                                              lhs_idx, rhs_idx);
      ip.evaluate(visitable.dim(), rhs_rank, lhs_rank);
      accumulated = std::move(result);
    }
    if (visitable.coeff().is_valid()) {
      auto coeff_data = apply(visitable.coeff());
      auto temp =
          make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
      const auto size = compute_size(visitable.dim(), visitable.rank());
      auto *dst = temp->raw_data();
      const auto *lhs = accumulated->raw_data();
      const auto *rhs = coeff_data->raw_data();
      for (std::size_t i = 0; i < size; ++i) {
        dst[i] = lhs[i] * rhs[i];
      }
      accumulated = std::move(temp);
    }
    m_result = std::move(accumulated);
  }

  // ─── Tensor functions (tmech wrappers) ─────────────────────

  void operator()(tensor_pow const &visitable) override {
    if (visitable.rank() != 2) {
      // the repeated single-index contraction is rank-2-only; a rebuilt
      // tree can bypass the factory gate (review on #350: substitution
      // recreated a rank-4 pow and corrupted the heap)
      throw evaluation_error("tensor_pow: rank-2 operand required");
    }
    auto base_data = apply(visitable.expr_lhs());
    const auto exp_val = m_scalar_eval.apply(visitable.expr_rhs());
    if (exp_val != std::round(exp_val) || exp_val < -1e6 || exp_val > 1e6) {
      // silently truncating pow(A, 0.5) to the identity was #350; the
      // range check keeps the int cast below defined for huge values
      throw evaluation_error(
          "tensor_pow: exponent must evaluate to a moderate integer");
    }
    const auto n = static_cast<int>(exp_val);
    const auto d = visitable.dim();
    const auto r = visitable.rank();

    if (n == 0) {
      m_result = make_tensor_data<ValueType>(d, r);
      // a NaN entry makes every entry NaN, as pow(NaN, 0) is NaN
      auto const *base = base_data->raw_data();
      if (std::any_of(base,
                      base + compute_size(base_data->dim(), base_data->rank()),
                      [](ValueType entry) { return std::isnan(entry); })) {
        std::fill_n(m_result->raw_data(), compute_size(d, r),
                    std::numeric_limits<ValueType>::quiet_NaN());
        return;
      }
      tensor_data_identity<ValueType> id(*m_result);
      id.evaluate(d, r);
      return;
    }
    if (n == 1) {
      m_result = std::move(base_data);
      return;
    }
    // Repeated contraction for positive integer exponents
    auto accumulated = make_tensor_data<ValueType>(d, r);
    std::memcpy(accumulated->raw_data(), base_data->raw_data(),
                compute_size(d, r) * sizeof(ValueType));
    for (int k = 1; k < std::abs(n); ++k) {
      auto temp = make_tensor_data<ValueType>(d, r);
      std::vector<std::size_t> lhs_idx{r - 1};
      std::vector<std::size_t> rhs_idx{0};
      tensor_data_inner_product<ValueType> ip(*temp, *accumulated, *base_data,
                                              lhs_idx, rhs_idx);
      ip.evaluate(d, r, r);
      accumulated = std::move(temp);
    }
    if (n < 0) {
      // A^-n = inv(A^n); without this, pow(X,-1) returned X itself (#350)
      accumulated = apply_tmech<tmech_ops::inv>(*accumulated, d, r);
    }
    m_result = std::move(accumulated);
  }

  void operator()(tensor_inv const &v) override {
    // Rank-2: tmech::inv. Rank-4 dispatch depends on whether the
    // input collapses to the 6×6 Voigt symmetric form:
    //   - MinorMajor (Minor + Major together) → tmech::inv. Only
    //     this case is truly 6×6 symmetric Voigt (21 independent
    //     components in 3D); a plain 9×9 inversion via tmech::invf
    //     would be numerically unstable here. Verified by a
    //     Windows-only fuzz blow-up (max_err = 3e+43) when this
    //     branch was routed through invf.
    //   - Everything else → tmech::invf so the evaluator aligns
    //     with the visitor's 9D Magnus kernel
    //     (tensor_differentiation.cpp:304+), which builds
    //     `-invM · dM · invM` via plain otimes / inner_product:
    //       * Minor only:  6×6 Voigt anisotropic (36 components);
    //         as a 9×9 it has rank 6 (kernel = 3-dim skew
    //         subspace), so an exactly minor-symmetric value is
    //         singular and gets the undefined_policy's value. An
    //         inverse on the symmetric image is #727.
    //       * Major only: 9×9 symmetric (45 components), full
    //         rank — no Voigt collapse since the (i,j) pair lacks
    //         minor symmetry. invf inverts directly.
    //       * Unannotated / Skew: 9×9 general, full rank.
    if (v.rank() == 4) {
      auto const &sp = v.expr().get().space();
      // Only MinorMajor (Minor + Major together) collapses to a
      // 6×6 symmetric Voigt form → tmech::inv. All other rank-4
      // inputs go through tmech::invf so the evaluator aligns with
      // the visitor's 9D Magnus kernel:
      //   - Minor only: 6×6 Voigt anisotropic. As a 9×9 it has
      //     rank 6 (kernel = skew subspace): an exactly
      //     minor-symmetric value is singular (policy value, #727).
      //   - Major only: 9×9 SYMMETRIC, full rank (45 independent
      //     components). invf inverts directly.
      //   - Unannotated / Skew: 9×9 general, full rank. invf
      //     inverts directly.
      bool minor_major_voigt =
          sp && std::holds_alternative<MinorMajor>(sp->perm);
      if (!minor_major_voigt) {
        eval_unary_tmech<tmech_ops::invf>(v);
        return;
      }
    }
    eval_unary_tmech<tmech_ops::inv>(v);
  }

  // tmech's cofactor: a polynomial in the entries, defined at every A.
  void operator()(tensor_cof const &v) override {
    eval_unary_tmech<tmech_ops::cof>(v);
  }

  void operator()(tensor_projector const &visitable) override {
    const auto d = visitable.dim();
    const auto r = visitable.rank(); // 2 * acts_on_rank
    m_result = make_tensor_data<ValueType>(d, r);
    tensor_data_projector<ValueType> proj(*m_result, visitable.space());
    proj.evaluate(d, r);
  }

  void operator()(tensor_eigenprojection const &v) override {
    auto temp = apply(v.expr());
    const auto dim = v.dim();
    m_result = make_tensor_data<ValueType>(dim, 2);
    tensor_data_eigenprojection_wrapper<ValueType> op(*m_result, *temp,
                                                      v.index());
    op.evaluate(dim, 2);
  }

  void operator()(tensor_eigenvector const &v) override {
    auto temp = apply(v.expr());
    const auto dim = v.dim();
    m_result = make_tensor_data<ValueType>(dim, 1);
    tensor_data_eigenvector_wrapper<ValueType> op(*m_result, *temp, v.index());
    op.evaluate(dim, 1);
  }

  void operator()(tensor_isotropic_function const &v) override {
    auto temp = apply(v.expr());
    const auto dim = v.dim();
    m_result = make_tensor_data<ValueType>(dim, 2);
    tensor_data_isotropic_value_wrapper<ValueType> op(*m_result, *temp,
                                                      v.kind(), m_kernel);
    // An eigenvalue outside the domain of f: every entry is the policy's.
    if (!op.evaluate(dim, 2))
      std::fill_n(m_result->raw_data(), compute_size(dim, 2),
                  m_kernel.outside_domain(name(v.kind())));
  }

  // The guarded derivative is evaluated only where the policy leaves it a
  // value; elsewhere every entry is the policy's.
  void operator()(tensor_spectral_guard const &v) override {
    auto arg = apply(v.expr_rhs());
    tensor_data_spectral_guard_wrapper<ValueType> guard(*arg, v.kind(),
                                                        m_kernel);
    if (auto const value = guard.evaluate(arg->dim(), arg->rank())) {
      m_result = make_tensor_data<ValueType>(v.dim(), v.rank());
      std::fill_n(m_result->raw_data(), compute_size(v.dim(), v.rank()),
                  *value);
      return;
    }
    m_result = apply(v.expr_lhs());
  }

  // ─── Cross-domain ────────────────────────────────────────────

  // f * A where f is tensor_to_scalar (scalar-valued), A is tensor
  // Defined out-of-line after tensor_to_scalar_evaluator is available.
  void operator()(tensor_to_scalar_with_tensor_mul const &visitable) override;

  template <class T> void operator()([[maybe_unused]] T const &) noexcept {
    static_assert(sizeof(T) == 0,
                  "tensor_evaluator: missing overload for this node type");
  }

private:
  // ─── Projector short-circuit: apply tmech op to RHS of inner_product ───

  template <typename Op>
  void eval_projector_unary(inner_product_wrapper const &visitable) {
    auto rhs_data = apply(visitable.expr_rhs());
    // round-3 review: the wrapper's dim() is the projector's; a
    // dim-changing substitution produced an operand whose buffer this
    // shortcut then over-read (ASan heap-buffer-overflow)
    if (rhs_data->dim() != visitable.dim() ||
        rhs_data->rank() != visitable.rank()) {
      throw evaluation_error(
          "projector contraction: operand dim/rank mismatch");
    }
    m_result = make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
    tensor_data_unary_wrapper<Op, ValueType> op(*m_result, *rhs_data);
    op.evaluate(visitable.dim(), visitable.rank());
  }

  // ─── Generic unary tmech dispatch ───────────────────────────

  template <typename Op, typename Visitable>
  void eval_unary_tmech(Visitable const &visitable) {
    auto temp = apply(visitable.expr());
    m_result = apply_tmech<Op>(*temp, visitable.dim(), visitable.rank());
  }

  // Op of `input`. Outside the domain an Op declares (a singular inverse),
  // every entry is the policy's value.
  template <typename Op>
  data_ptr apply_tmech(tensor_data_base<ValueType> const &input,
                       std::size_t dim, std::size_t rank) {
    // a dim-changing rebuild can leave the operand in another shape than the
    // node; reading it in the node's shape would over-read
    if (input.dim() != dim || input.rank() != rank)
      throw evaluation_error("tensor function: operand dim/rank mismatch");
    auto result = make_tensor_data<ValueType>(dim, rank);
    if constexpr (tmech_op_with_domain<Op>) {
      tensor_data_unary_checked_wrapper<Op, ValueType> op(*result, input);
      if (!op.evaluate(dim, rank))
        std::fill_n(result->raw_data(), compute_size(dim, rank),
                    Op::undefined(m_kernel));
    } else {
      tensor_data_unary_wrapper<Op, ValueType> op(*result, input);
      op.evaluate(dim, rank);
    }
    return result;
  }

  // ─── Identity dispatch via tmech::eye ───────────────────────

  template <typename Visitable> void eval_identity(Visitable const &visitable) {
    m_result = make_tensor_data<ValueType>(visitable.dim(), visitable.rank());
    tensor_data_identity<ValueType> id(*m_result);
    id.evaluate(visitable.dim(), visitable.rank());
  }

  // ─── Symbol dispatch ─────────────────────────────────────────

  void dispatch_tensor() {
    auto it = m_tensor_values.find(m_current_expr);
    if (it == m_tensor_values.end()) {
      throw evaluation_error("tensor_evaluator: symbol not found");
    }
    auto &src = it->second;
    m_result = make_tensor_data<ValueType>(src->dim(), src->rank());
    tensor_data_add<ValueType> add(*m_result, *src);
    add.evaluate(src->dim(), src->rank());
  }

  template <typename ExprBase>
  static expression_holder<expression>
  to_base_holder(expression_holder<ExprBase> const &h) {
    return expression_holder<expression>(
        std::static_pointer_cast<expression>(h.data()));
  }

  // Tensor if_then_else on an evaluated condition: only the selected arm is
  // applied; an undefined condition gives the policy's value in every entry.
  template <typename Node> void select(ValueType const &cond, Node const &v) {
    m_result = m_kernel.select(
        cond, [&] { return apply(v.expr_then()); },
        [&] { return apply(v.expr_else()); },
        [&](ValueType const &value) {
          auto data = make_tensor_data<ValueType>(v.dim(), v.rank());
          std::fill_n(data->raw_data(), compute_size(v.dim(), v.rank()), value);
          return data;
        });
  }

  static data_ptr copy_of(tensor_data_base<ValueType> const &src) {
    auto copy = make_tensor_data<ValueType>(src.dim(), src.rank());
    std::copy_n(src.raw_data(), compute_size(src.dim(), src.rank()),
                copy->raw_data());
    return copy;
  }

  using memo_t = detail::evaluation_memo<ValueType>;
  friend class tensor_to_scalar_evaluator<ValueType>;

  // Work in the tables of the evaluator this one is a part of.
  void share_memo(memo_t &memo) noexcept {
    m_memo.share(memo);
    m_scalar_eval.share_memo(memo);
  }

  static constexpr std::size_t compute_size(std::size_t d,
                                            std::size_t r) noexcept {
    std::size_t size{1};
    for (std::size_t i{0}; i < r; ++i)
      size *= d;
    return size;
  }

  // ─── State ───────────────────────────────────────────────────

  std::map<expression_holder<expression>,
           std::shared_ptr<tensor_data_base<ValueType>>>
      m_tensor_values;
  piecewise_kernel<ValueType> m_kernel;
  scalar_evaluator<ValueType> m_scalar_eval;
  data_ptr m_result;
  expression_holder<expression> m_current_expr;
  // Finished values of the running call.
  detail::memo_handle<memo_t> m_memo;
};

} // namespace numsim::cas

namespace numsim::cas {

template <typename ValueType>
void tensor_evaluator<ValueType>::operator()(
    tensor_to_scalar_with_tensor_mul const &visitable) {
  tensor_to_scalar_evaluator<ValueType> t2s_eval(m_kernel.policy());
  t2s_eval.share_memo(*m_memo);
  for (auto const &[key, val] : m_tensor_values) {
    t2s_eval.set(key, val);
  }
  m_scalar_eval.forward_values_to(t2s_eval);
  const auto scalar_val = t2s_eval.apply(visitable.expr_rhs());
  auto src = apply(visitable.expr_lhs());
  const auto dim = src->dim();
  const auto rank = src->rank();
  m_result = make_tensor_data<ValueType>(dim, rank);
  tensor_data_scalar_mul<ValueType> op(*m_result, *src, scalar_val);
  op.evaluate(dim, rank);
}

// #241: t2s-conditioned tensor_if_then_else evaluator. Same lazy-eval
// contract as the scalar-cond sibling (line 106): evaluate cond first,
// then dispatch to only the selected arm. The cond is t2s, so we
// instantiate a t2s evaluator and forward our tensor/scalar values to
// it — same pattern as tensor_to_scalar_with_tensor_mul above.
template <typename ValueType>
void tensor_evaluator<ValueType>::operator()(tensor_if_then_else_t2s const &v) {
  tensor_to_scalar_evaluator<ValueType> t2s_eval(m_kernel.policy());
  t2s_eval.share_memo(*m_memo);
  for (auto const &[key, val] : m_tensor_values) {
    t2s_eval.set(key, val);
  }
  m_scalar_eval.forward_values_to(t2s_eval);
  select(t2s_eval.apply(v.expr_cond()), v);
}

} // namespace numsim::cas

#endif // TENSOR_EVALUATOR_H
