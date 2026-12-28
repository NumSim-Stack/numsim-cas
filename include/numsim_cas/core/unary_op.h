#ifndef UNARY_OP_H
#define UNARY_OP_H

#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/hash_functions.h>

#include <type_traits>
#include <utility>

namespace numsim::cas {

/**
 * @tparam Derived   The concrete node type (e.g. scalar_negative)
 * @tparam ThisBase  The node base you inherit from (typically
 * visitable_impl<ExprBase, Derived, ...>)
 * @tparam ExprBase  The expression base stored in the child holder (defaults to
 * Base::expr_type if available)
 */
template <typename ThisBase, typename ExprBase = typename ThisBase::expr_t>
class unary_op : public ThisBase {
public:
  using base_t = ThisBase;
  using expr_base_t = ExprBase;
  using expr_holder_t = expression_holder<expr_base_t>;

  // Construct from anything that can construct expr_holder_t, plus any extra
  // args for Base
  template <typename Expr, typename... Args,
            std::enable_if_t<std::is_constructible_v<expr_holder_t, Expr &&>,
                             int> = 0>
  explicit unary_op(Expr &&expr, Args &&...args)
      : base_t(std::forward<Args>(args)...), m_expr(std::forward<Expr>(expr)) {
    this->attach_operand(m_expr);
  }

  unary_op() = default;
  unary_op(unary_op const &) = default;
  static constexpr bool nothrow_move =
      base_t::nothrow_move && detail::nothrow_take_v<expr_holder_t>;
  unary_op(unary_op &&data) noexcept(nothrow_move)
      : base_t(static_cast<base_t &&>(data)),
        m_expr(detail::take_unless_operand(data, data.m_expr)) {}

  unary_op &operator=(unary_op const &) = delete;
  unary_op &operator=(unary_op &&) noexcept = default;

  /**
   * @brief Virtual destructor.
   */
  ~unary_op() override = default;

  [[nodiscard]] constexpr expr_holder_t const &expr() noexcept {
    return m_expr;
  }
  [[nodiscard]] constexpr expr_holder_t const &expr() const noexcept {
    return m_expr;
  }

  template <typename Operand> void set_expr(Operand &&operand) {
    this->begin_edit();
    expr_holder_t replacement(std::forward<Operand>(operand));
    if constexpr (requires {
                    replacement.get().dim();
                    replacement.get().rank();
                  }) {
      if (m_expr.is_valid() && replacement.is_valid() &&
          (m_expr.get().dim() != replacement.get().dim() ||
           m_expr.get().rank() != replacement.get().rank()))
        throw invalid_expression_error(
            "replacement tensor operand must keep its dimension and rank");
    }
    this->check_operand_depth(replacement);
    m_expr = std::move(replacement);
    this->refresh_depth(m_expr);
    detail::mark_operand(m_expr);
    this->end_edit();
  }

protected:
  void update_hash_value() const override {
    this->m_hash_value = 0;
    hash_combine(this->m_hash_value, this->get_id());
    if (m_expr.is_valid()) {
      hash_combine(this->m_hash_value, m_expr.get().hash_value());
    }
    this->hash_fields(this->m_hash_value);
  }

  [[nodiscard]] hash_t compute_value_hash() const override {
    hash_t seed = this->hash_value();
    if (m_expr.is_valid()) {
      hash_combine(seed, m_expr.get().value_hash());
    }
    return seed;
  }

  expr_holder_t m_expr;
};

template <typename BaseLHS, typename ExprBaseLHS, typename BaseRHS,
          typename ExprBaseRHS>
bool operator<(unary_op<BaseLHS, ExprBaseLHS> const &lhs,
               unary_op<BaseRHS, ExprBaseRHS> const &rhs) {
  if (lhs.hash_value() != rhs.hash_value())
    return lhs.hash_value() < rhs.hash_value();
  if (lhs.id() != rhs.id())
    return lhs.id() < rhs.id();
  if (lhs.expr().get().hash_value() != rhs.expr().get().hash_value())
    return lhs.expr().get().hash_value() < rhs.expr().get().hash_value();
  return lhs.expr() < rhs.expr();
}

template <typename BaseLHS, typename ExprBaseLHS, typename BaseRHS,
          typename ExprBaseRHS>
bool operator>(unary_op<BaseLHS, ExprBaseLHS> const &lhs,
               unary_op<BaseRHS, ExprBaseRHS> const &rhs) {
  return rhs < lhs;
}

template <typename BaseLHS, typename ExprBaseLHS, typename BaseRHS,
          typename ExprBaseRHS>
bool operator==(unary_op<BaseLHS, ExprBaseLHS> const &lhs,
                unary_op<BaseRHS, ExprBaseRHS> const &rhs) {
  if (lhs.id() != rhs.id())
    return false;
  return lhs.expr() == rhs.expr();
}

template <typename BaseLHS, typename ExprBaseLHS, typename BaseRHS,
          typename ExprBaseRHS>
bool operator!=(unary_op<BaseLHS, ExprBaseLHS> const &lhs,
                unary_op<BaseRHS, ExprBaseRHS> const &rhs) {
  return !(lhs == rhs);
}

// A negation -(u). -(u) is a like term of -(v) when u is one of v, so
// -(2*x) and -(3*x) meet in a sum, and a sum's like-term index sees u.
template <typename ThisBase> class negation_op : public unary_op<ThisBase> {
public:
  using base = unary_op<ThisBase>;
  using base::base;
  using typename base::expr_holder_t;
  negation_op(negation_op const &) = default;
  negation_op(negation_op &&) noexcept(base::nothrow_move) = default;
  ~negation_op() override = default;

  [[nodiscard]] bool like_term_of(expression const &rhs) const override {
    if (this->hash_value() != rhs.hash_value())
      return false;
    auto const *other = dynamic_cast<negation_op const *>(&rhs);
    return other != nullptr &&
           this->expr().get().like_term_of(other->expr().get());
  }

  [[nodiscard]] expr_holder_t const *negated_term() const noexcept override {
    return &this->expr();
  }
};

} // namespace numsim::cas

#endif // UNARY_OP_H
