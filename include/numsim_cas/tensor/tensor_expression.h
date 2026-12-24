#ifndef TENSOR_EXPRESSION_H
#define TENSOR_EXPRESSION_H

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/expression.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/tensor/tensor_space.h>
#include <numsim_cas/tensor/tensor_visitor_typedef.h>
#include <optional>

namespace numsim::cas {

class tensor_expression : public expression {
public:
  using expr_t = tensor_expression;

  tensor_expression() = default;
  tensor_expression(std::size_t dim, std::size_t rank) noexcept
      : m_dim(dim), m_rank(rank) {}
  // NOTE: 2-arg constructors intentionally do NOT copy m_tensor_space.
  // Used by n_ary_tree which constructs a fresh base and manages space
  // separately.
  tensor_expression(tensor_expression &&data, std::size_t dim,
                    std::size_t rank) noexcept
      : expression(std::move(static_cast<expression &&>(data))), m_dim(dim),
        m_rank(rank) {}
  tensor_expression(tensor_expression const &data, std::size_t dim,
                    std::size_t rank)
      : expression(static_cast<expression const &>(data)), m_dim(dim),
        m_rank(rank) {}
  tensor_expression(tensor_expression const &data)
      : expression(static_cast<expression const &>(data)), m_dim(data.m_dim),
        m_rank(data.m_rank), m_tensor_space(data.m_tensor_space),
        m_tensor_algebra_assumptions(data.m_tensor_algebra_assumptions) {}
  tensor_expression(tensor_expression &&data) noexcept
      : expression(std::move(static_cast<expression &&>(data))),
        m_dim(data.m_dim), m_rank(data.m_rank),
        m_tensor_space(detail::take_unless_operand(data, data.m_tensor_space)),
        m_tensor_algebra_assumptions(
            std::move(data.m_tensor_algebra_assumptions)) {}
  ~tensor_expression() override = default;

protected:
  [[nodiscard]] std::size_t domain_tag() const noexcept final { return 1; }

public:
  const tensor_expression &operator=(tensor_expression const &) = delete;

  [[nodiscard]] constexpr inline const auto &dim() const noexcept {
    return m_dim;
  }

  [[nodiscard]] constexpr inline const auto &rank() const noexcept {
    return m_rank;
  }

  [[nodiscard]] std::optional<tensor_space> const &space() const noexcept {
    return m_tensor_space;
  }
  void set_space(tensor_space s) {
    // A closed-form constant's space is part of its value (== and the cached
    // hash read it), so only a set_space that keeps it is accepted.
    if (has_intrinsic_space()) {
      if (m_tensor_space != s)
        throw invalid_assumption_error(
            "set_space cannot change the space of a closed-form constant");
      return;
    }
    if (is_symbol()) {
      if (std::holds_alternative<DeviatoricTag>(s.trace) &&
          m_tensor_algebra_assumptions.contains(positive_definite{}))
        throw invalid_assumption_error(
            "positive definite symbols cannot be deviatoric");
      // No skew tensor has determinant -1, as in assume_skew.
      if (std::holds_alternative<Skew>(s.perm) &&
          m_tensor_algebra_assumptions.contains(improper_rotation{}))
        throw invalid_assumption_error(
            "improper rotation symbols cannot be skew");
      if (m_tensor_space) {
        auto refined = refine_tensor_space(*m_tensor_space, s);
        if (!refined)
          throw invalid_assumption_error(
              "set_space cannot discard or contradict a symbol's space; use "
              "a new symbol");
        if (refined->perm == m_tensor_space->perm &&
            refined->trace == m_tensor_space->trace)
          return;
        s = std::move(*refined);
      }
      seal().require_open(true);
      m_tensor_space = std::move(s);
      detail::advance_assumption_epoch();
      return;
    }
    m_tensor_space = std::move(s);
  }
  // A no-op on closed-form constants: clearing would make is_symmetric(I)
  // false and leave tensor_projector::space() without a value.
  void clear_space() {
    if (has_intrinsic_space())
      return;
    if (is_symbol())
      throw invalid_assumption_error(
          "symbol space cannot be withdrawn; use a new symbol");
    m_tensor_space.reset();
  }

  // Algebra-property assumptions on the tensor's values (orthogonal, PD,
  // PSD). Orthogonal to the projector-space classification carried by
  // space(). Implications (PD => PSD => symmetric) live in the
  // assume_*() helpers in tensor_assume.h, not here. Mirrors the
  // numeric_assumption_manager pattern used by scalar.
  [[nodiscard]] tensor_algebra_assumption_manager const &
  tensor_algebra_assumptions() const noexcept {
    return m_tensor_algebra_assumptions;
  }
  [[nodiscard]] tensor_algebra_assumption_manager &
  tensor_algebra_assumptions() noexcept {
    return m_tensor_algebra_assumptions;
  }

protected:
  // True on closed-form constants (identity_tensor, tensor_projector), whose
  // space is fixed by their type and constructor arguments.
  [[nodiscard]] virtual bool has_intrinsic_space() const noexcept {
    return false;
  }

  // The space and algebra facts of a compound follow from its operands.
  void drop_derived_facts() noexcept override {
    expression::drop_derived_facts();
    m_tensor_algebra_assumptions.reset_derived();
    clear_space();
  }

  std::size_t m_dim;
  std::size_t m_rank;
  std::optional<tensor_space> m_tensor_space{};
  tensor_algebra_assumption_manager m_tensor_algebra_assumptions{};
};

// std::ostream &operator<<(std::ostream &os,
//                          expression_holder<tensor_expression> const &expr) {
//   tensor_printer<std::ostream> printer(os);
//   printer.apply(expr);
//   return os;
// }

template <class T>
concept tensor_expr_holder =
    requires { typename std::remove_cvref_t<T>::expr_type; } &&
    std::is_base_of_v<tensor_expression,
                      typename std::remove_cvref_t<T>::expr_type>;

expression_holder<tensor_expression>
tag_invoke(detail::neg_fn, std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &e);
} // namespace numsim::cas

#endif // TENSOR_EXPRESSION_H
