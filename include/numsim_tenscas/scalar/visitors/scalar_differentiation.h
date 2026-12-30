#ifndef SCALAR_DIFFERENTIATION_H
#define SCALAR_DIFFERENTIATION_H

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/core/diff.h>
#include <numsim_tenscas/core/operators.h>
#include <numsim_tenscas/core/simplifier/simplifier_numbers.h>
#include <numsim_tenscas/scalar/scalar_all.h>

namespace numsim::tenscas {
// Forward declare the customization used by numsim::tenscas::diff for
// scalar/scalar.
expression_holder<scalar_expression>
tag_invoke(detail::diff_fn, std::type_identity<scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<scalar_expression> const &,
           differentiation_variable<scalar_expression> const &);

} // namespace numsim::tenscas

namespace numsim::tenscas {

/**
 * @brief Symbolic differentiation visitor for scalar expressions.
 *
 * Computes \f$\frac{d}{d a} f\f$ where \f$a\f$ is the variable passed to the
 * constructor.
 */
class scalar_differentiation final : public scalar_visitor_const_t {
public:
  using expr_holder_t = expression_holder<scalar_expression>;

  /**
   * @brief Construct a differentiator w.r.t. a specific scalar variable.
   *
   * @param variable The checked variable with respect to which
   * differentiation is performed; a direct construction cannot skip the
   * symbol check of diff().
   */
  explicit scalar_differentiation(
      differentiation_variable<scalar_expression> const &variable)
      : m_variable(variable), m_arg(variable.holder()) {}

  /// For an operand inside a running call, whose table it shares.
  scalar_differentiation(
      differentiation_variable<scalar_expression> const &variable,
      detail::derivative_memo &memo)
      : m_variable(variable), m_arg(variable.holder()), m_memo(memo) {}

  scalar_differentiation(scalar_differentiation const &) = delete;
  scalar_differentiation(scalar_differentiation &&) = delete;
  const scalar_differentiation &
  operator=(scalar_differentiation const &) = delete;

  /**
   * @brief Differentiate an expression (const lvalue).
   *
   * Always returns a VALID holder — apply_imp substitutes scalar_zero if
   * a visitor leaves m_result unset. Instrumentation that reads
   * result.data() directly (e.g. positivity propagation) relies on this.
   * To keep intermediate accumulators valid, init to an identity
   * (get_scalar_zero/one) or explicit-check (`if (acc.is_valid())`); the
   * tensor domains use the latter since they have no global identity.
   *
   * @return d(expr)/d(m_arg). Always valid.
   */
  auto apply(expr_holder_t const &expr) { return apply_imp(expr); }

  // --- Simple nodes (constant → zero) defined inline ---

  /**
   * @brief Derivative of a scalar variable.
   *
   * d(arg)/d(arg) = 1, and d(other)/d(arg) = 0.
   *
   * @param visitable Scalar variable node.
   */
  void operator()(scalar const &visitable) override {
    if (visitable == m_arg.get()) {
      m_result = get_scalar_one();
    } else {
      m_result = get_scalar_zero();
    }
  }

  /**
   * @brief Derivative of a constant: zero, but NaN for NaN, which took the
   * operands of its product or sum with it (d(nan*x) is nan).
   * @param visitable Constant node.
   */
  void operator()(scalar_constant const &visitable) override {
    m_result = detail::is_nan(visitable.value()) ? m_expr : get_scalar_zero();
  }

  /**
   * @brief Derivative of one is zero.
   * @param visitable One node.
   */
  void operator()([[maybe_unused]] scalar_one const &visitable) override {
    m_result = get_scalar_zero();
  }

  /**
   * @brief Derivative of zero is zero.
   * @param visitable Zero node.
   */
  void operator()([[maybe_unused]] scalar_zero const &visitable) override {
    m_result = get_scalar_zero();
  }

  /**
   * @brief sign(u)' is treated as zero (non-differentiable at 0).
   * @param visitable Sign node.
   */
  void operator()([[maybe_unused]] scalar_sign const &visitable) override {
    m_result = get_scalar_zero();
  }

  // --- Complex nodes: declared here, defined in .cpp ---

  /**
   * @brief Derivative of a named scalar function.
   *
   * Computes the derivative of the function body and wraps it as a new
   * scalar_named_expression with name "d<name>".
   *
   * @param visitable Function node.
   */
  void operator()(scalar_named_expression const &visitable) override;

  /**
   * @brief Product rule for multiplication nodes.
   * For \f$f(a)=c\prod_{i=1}^{n} a_i(a)\f$:
   * \f[
   *   f'(a)=c\sum_{j=1}^{n}\left(a'_j(a)\prod_{\substack{i=1\\ i\neq j}}^{n}
   * a_i(a)\right). \f]
   * @param visitable Multiplication node.
   */
  void operator()(scalar_mul const &visitable) override;

  /**
   * @brief Summation rule for addition nodes.
   *
   * For \f$f(a)=c+\sum_{i=1}^{n} a_i(a)\f$:
   * \f[
   *   f'(a)=\sum_{i=1}^{n} a'_i(a).
   * \f]
   *
   * @param visitable Addition node.
   */
  void operator()(scalar_add const &visitable) override;

  /**
   * @brief Negation rule.
   *
   * For \f$f(a)=-g(a)\f$:
   * \f[
   *   f'(a)=-g'(a).
   * \f]
   *
   * @param visitable Negation node.
   */
  void operator()(scalar_negative const &visitable) override;

  /**
   * @brief Derivative of \f$g(a)^{h(a)}\f$.
   *
   * Constant exponent case (when \f$h'(a)=0\f$):
   * \f[
   *   \frac{d}{da} g(a)^{h} = h\,g(a)^{h-1}\,g'(a).
   * \f]
   *
   * General case:
   * \f[
   *   \frac{d}{da} g(a)^{h(a)} =
   *   g(a)^{h(a)-1}\left(h'(a)\log(g(a))\,g(a)+h(a)g'(a)\right).
   * \f]
   *
   * A numeric zero base gives \f$0^{h}\,h'/h\f$: zero where \f$h>0\f$,
   * undefined where \f$0^{h}\f$ has no derivative (\f$h\le 0\f$).
   *
   * @param visitable Power node.
   */
  void operator()(scalar_pow const &visitable) override;

  /**
   * @brief Derivative of \f$\tan(u)\f$.
   *
   * \f[
   *   \frac{d}{da}\tan(u(a)) =
   * \sec^2(u(a))\,u'(a)=\frac{1}{\cos^2(u(a))}\,u'(a). \f]
   *
   * @param visitable Tangent node.
   */
  void operator()(scalar_tan const &visitable) override;

  /**
   * @brief Derivative of \f$\sin(u)\f$.
   *
   * \f[
   *   \frac{d}{da}\sin(u(a)) = \cos(u(a))\,u'(a).
   * \f]
   *
   * @param visitable Sine node.
   */
  void operator()(scalar_sin const &visitable) override;

  /**
   * @brief Derivative of \f$\cos(u)\f$.
   *
   * \f[
   *   \frac{d}{da}\cos(u(a)) = -\sin(u(a))\,u'(a).
   * \f]
   *
   * @param visitable Cosine node.
   */
  void operator()(scalar_cos const &visitable) override;

  /**
   * @brief Derivative of \f$\arctan(u)\f$.
   *
   * \f[
   *   \frac{d}{da}\arctan(u(a)) = \frac{1}{1+u(a)^2}\,u'(a).
   * \f]
   *
   * @param visitable Arctangent node.
   */
  void operator()(scalar_atan const &visitable) override;

  /**
   * @brief Derivative of \f$\arcsin(u)\f$.
   *
   * \f[
   *   \frac{d}{da}\arcsin(u(a)) = \frac{1}{\sqrt{1-u(a)^2}}\,u'(a).
   * \f]
   *
   * @param visitable Arcsine node.
   */
  void operator()(scalar_asin const &visitable) override;

  /**
   * @brief Derivative of \f$\arccos(u)\f$.
   *
   * \f[
   *   \frac{d}{da}\arccos(u(a)) = -\frac{1}{\sqrt{1-u(a)^2}}\,u'(a).
   * \f]
   *
   * @param visitable Arccosine node.
   */
  void operator()(scalar_acos const &visitable) override;

  /**
   * @brief Derivative of \f$\sqrt{u}\f$.
   *
   * \f[
   *   \frac{d}{da}\sqrt{u(a)}=\frac{1}{2\sqrt{u(a)}}\,u'(a).
   * \f]
   *
   * @param visitable Square-root node.
   */
  void operator()(scalar_sqrt const &visitable) override;

  /**
   * @brief Derivative of \f$e^{u}\f$.
   *
   * \f[
   *   \frac{d}{da}\exp(u(a))=\exp(u(a))\,u'(a).
   * \f]
   *
   * @param visitable Exponential node.
   */
  void operator()(scalar_exp const &visitable) override;
  void operator()(scalar_sinh const &visitable) override;
  void operator()(scalar_cosh const &visitable) override;
  void operator()(scalar_tanh const &visitable) override;
  void operator()(scalar_asinh const &visitable) override;
  void operator()(scalar_acosh const &visitable) override;
  void operator()(scalar_atanh const &visitable) override;
  void operator()(scalar_hypot1 const &visitable) override;

  /**
   * @brief Derivative of \f$|u|\f$ (symbolic form).
   *
   * \f[
   *   \frac{d}{da}|u(a)| = \frac{u(a)}{|u(a)|}\,u'(a),
   * \f]
   * undefined at \f$u(a)=0\f$ (the CAS keeps the symbolic form).
   *
   * @param visitable Absolute-value node.
   */
  void operator()(scalar_abs const &visitable) override;

  /**
   * @brief Derivative of \f$\log(u)\f$.
   *
   * \f[
   *   \frac{d}{da}\log(u(a))=\frac{1}{u(a)}\,u'(a).
   * \f]
   *
   * @param visitable Logarithm node.
   */
  void operator()(scalar_log const &visitable) override;

  // Comparison nodes (#136) — derivative is the sub-gradient zero almost
  // everywhere (Dirac contributions at the boundary are measure-zero in
  // the constitutive-modelling use cases that motivated comparisons).
  void operator()([[maybe_unused]] scalar_lt const &) override {
    m_result = get_scalar_zero();
  }
  void operator()([[maybe_unused]] scalar_gt const &) override {
    m_result = get_scalar_zero();
  }
  void operator()([[maybe_unused]] scalar_le const &) override {
    m_result = get_scalar_zero();
  }
  void operator()([[maybe_unused]] scalar_ge const &) override {
    m_result = get_scalar_zero();
  }
  void operator()([[maybe_unused]] scalar_eq const &) override {
    m_result = get_scalar_zero();
  }
  void operator()([[maybe_unused]] scalar_ne const &) override {
    m_result = get_scalar_zero();
  }

  // Min / max (#137) — sub-gradient differentiation expressed
  // piecewise via if_then_else (now available, #135). At the
  // boundary a == b the derivative is technically discontinuous;
  // the constitutive-modelling use cases hit that on a measure-zero
  // set in time evolution, so picking either side is acceptable.
  void operator()(scalar_max const &v) override;
  void operator()(scalar_min const &v) override;

  // if_then_else (#135). Assumes the condition does not depend on x.
  //   d/dx if_then_else(cond, a(x), b(x)) = if_then_else(cond, da/dx, db/dx)
  // For x-dependent conditions strictly there are Dirac contributions
  // at the boundary; these are zero in practice for the usual
  // yield-function / contact-gap use cases.
  void operator()(scalar_if_then_else const &v) override;

  /**
   * @brief Default overload for safety reasons.
   */
  template <class T> void operator()([[maybe_unused]] T const &visitable) {
    static_assert(
        sizeof(T) == 0,
        "scalar_differentiation: missing overload for this node type");
  }

private:
  /**
   * @brief Chain rule for unary nodes: m_result = F'(u) *= u'(a).
   *
   * Precondition: m_result valid (the caller set F'(u); the assert
   * catches a handler that forgot — else the *= safety net would yield
   * u'(x) instead of F'(u)*u'(x)). inner is always valid now (zero for
   * constant u), and `F'(u) * 0` is 0 (detail::derivative_times).
   */
  template <typename T> void apply_inner_unary(T const &unary) {
    assert(m_result.is_valid() &&
           "apply_inner_unary: caller must set m_result = F'(u) before "
           "invoking the chain rule");
    scalar_differentiation inner_diff(m_variable, *m_memo);
    auto inner{inner_diff.apply(unary.expr())};
    m_result = detail::derivative_times<domain_traits<scalar_expression>>(
        m_result, inner);
  }

  /**
   * @brief Implementation of apply() overloads.
   * @param expr Expression to differentiate.
   * @return Derivative expression.
   */
  expr_holder_t apply_imp(expr_holder_t const &expr) {
    return m_memo->result<scalar_expression>(expr, [&]() -> expr_holder_t {
      m_result = expr_holder_t{};
      if (expr.is_valid()) {
        m_expr = expr;
        expr.get<scalar_visitable_t>().accept(*this);
      }
      if (!m_result.is_valid()) {
        return get_scalar_zero();
      }
      return m_result;
    });
  }

  ///< Differentiation variable, and its holder.
  differentiation_variable<scalar_expression> const &m_variable;
  expr_holder_t const &m_arg;
  ///< Currently visited expression node.
  expr_holder_t m_expr;
  ///< Accumulated result for current visit.
  expr_holder_t m_result;
  ///< Finished derivatives of the running call.
  detail::memo_handle<detail::derivative_memo> m_memo;
};

} // namespace numsim::tenscas
#endif // SCALAR_DIFFERENTIATION_H
