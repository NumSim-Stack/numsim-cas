#ifndef EXPRESSION_HOLDER_H
#define EXPRESSION_HOLDER_H

#include <cassert>
#include <functional>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/make_negative.h>
#include <numsim_cas/core/require_symbol.h>
#include <numsim_cas/core/require_valid.h>
#include <numsim_cas/numsim_cas_forward.h>
#include <numsim_cas/numsim_cas_type_traits.h>
#include <string>
#include <type_traits>

namespace numsim::cas {

template <typename ExpressionBase> struct expression_details;
template <typename ExprBase> class expression_holder;

// Concept: T is a valid assumption fact for `expression_holder<ExprBase>` iff
// a free `apply_assumption(holder, T)` overload is reachable via ADL. The
// per-domain headers (scalar_assume.h, tensor_assume.h, the t2s wrapper-
// assume header) declare the per-fact overloads. Bogus tags
// (`A.assumption(42)`) fail this concept and yield a "constraints not
// satisfied" diagnostic instead of a deep template-instantiation error.
template <typename ExprBase, typename T>
concept assumption_fact_for =
    requires(expression_holder<ExprBase> &h, T t) { apply_assumption(h, t); };

template <typename ExprBase> class expression_holder {
public:
  using expr_type = ExprBase;
  using node_type = ExprBase;
  using node_pointer = typename std::shared_ptr<node_type>;
  using hash_type = typename expr_type::hash_type;

  expression_holder() = default;
  explicit expression_holder(std::shared_ptr<node_type> const &expr)
      : m_expr(expr) {}
  explicit expression_holder(std::shared_ptr<node_type> &&expr)
      : m_expr(std::move(expr)) {}
  expression_holder(expression_holder const &) = default;
  expression_holder(expression_holder &&) = default;
  ~expression_holder() = default;
  expression_holder &operator=(expression_holder const &) = default;
  expression_holder &operator=(expression_holder &&) = default;

  template <typename U>
  requires std::convertible_to<std::decay_t<U>, expression_holder>
  expression_holder &operator*=(U &&data) {
    if (is_valid()) {
      *this = std::move(*this) * std::forward<U>(data);
    } else {
      *this = std::forward<U>(data);
    }
    return *this;
  }

  template <typename U>
  requires std::convertible_to<std::decay_t<U>, expression_holder>
  expression_holder &operator+=(U &&data) {
    if (is_valid()) {
      *this = std::move(*this) + std::forward<U>(data);
    } else {
      *this = std::forward<U>(data);
    }
    return *this;
  }

  constexpr inline auto &data() { return m_expr; }
  constexpr inline const auto &data() const { return m_expr; }

  inline auto &operator*() {
    throw_if_invalid();
    return *m_expr;
  }
  inline const auto &operator*() const {
    throw_if_invalid();
    return *m_expr;
  }
  inline auto *operator->() {
    throw_if_invalid();
    return m_expr.get();
  }
  inline const auto *operator->() const {
    throw_if_invalid();
    return m_expr.get();
  }

  template <typename T = ExprBase> inline auto &get() {
    throw_if_invalid();
    if constexpr (std::is_same_v<T, ExprBase>) {
      return *m_expr.get();
    } else {
      throw_if_wrong_type<T>();
      return static_cast<T &>(*m_expr.get());
    }
  }

  template <typename T = ExprBase> inline const auto &get() const {
    throw_if_invalid();
    if constexpr (std::is_same_v<T, ExprBase>) {
      return *m_expr.get();
    } else {
      throw_if_wrong_type<T>();
      return static_cast<const T &>(*m_expr.get());
    }
  }

  constexpr inline bool is_valid() const { return static_cast<bool>(m_expr); }
  constexpr explicit inline operator bool() const { return is_valid(); }

  constexpr inline expression_holder operator-() const {
    return detail::neg(*this);
  }

  constexpr inline void swap(expression_holder &other) noexcept {
    m_expr.swap(other.m_expr);
  }

  constexpr inline auto free() { return m_expr.reset(); }

  // SymPy-style fluent assumption API. Asserts user facts on a Symbol;
  // chainable. Per-fact dispatch is via free `apply_assumption(holder,
  // fact)` overloads found via ADL — declared in the per-domain headers
  // (scalar_assume.h, tensor_assume.h, tensor_to_scalar_scalar_wrapper.h).
  // The `assumption_fact_for` concept constrains the pack so invalid
  // tags surface as a constraint-not-satisfied diagnostic rather than
  // a deep ADL-lookup error.
  //
  //   A.assumption(Symmetric{}, positive_definite{});
  //   x.assumption(positive{}).assumption(integer{});  // chainable
  //   A.assumption();  // 0-fact: no-op, returns *this
  //
  // Throws invalid_assumption_error if the underlying expression is not
  // a Symbol (compound, constant, or wrapper). The require_symbol guard
  // fires ONCE at the holder level; the per-fact dispatch helpers ALSO
  // re-check (cheap virtual call on is_symbol()).
  //
  // Exception guarantee: BASIC. The fold evaluates facts left-to-right.
  // If apply_assumption for fact K throws (a contradiction with the
  // symbol's existing facts), facts 0..K-1 are already committed and
  // not rolled back; facts are never withdrawn.
  template <typename... Facts>
  requires(assumption_fact_for<ExprBase, std::remove_cvref_t<Facts>> && ...)
  expression_holder &assumption(Facts &&...facts) {
    if constexpr (sizeof...(Facts) > 0) {
      detail::require_symbol(this->get(), "expression_holder::assumption");
      (apply_assumption(*this, std::forward<Facts>(facts)), ...);
    }
    return *this;
  }

  template <typename ExprBaseT>
  friend std::ostream &operator<<(std::ostream &os,
                                  expression_holder<ExprBaseT> const &expr);
  template <typename ExprBaseT>
  friend bool operator<(expression_holder<ExprBaseT> const &lhs,
                        expression_holder<ExprBaseT> const &rhs);
  template <typename ExprBaseT>
  friend bool operator>(expression_holder<ExprBaseT> const &lhs,
                        expression_holder<ExprBaseT> const &rhs);
  template <typename ExprBaseT>
  friend bool operator==(expression_holder<ExprBaseT> const &lhs,
                         expression_holder<ExprBaseT> const &rhs);
  template <typename ExprBaseT>
  friend bool operator!=(expression_holder<ExprBaseT> const &lhs,
                         expression_holder<ExprBaseT> const &rhs);

private:
  inline void throw_if_invalid() const {
    if (!m_expr) {
      throw invalid_expression_error(
          "expression_holder: access to invalid (null) expression");
    }
  }

  // Node types carry a static id, so the downcast is checked with one
  // integer compare in every build; interface types fall back to the assert.
  template <typename T> inline void throw_if_wrong_type() const {
    if constexpr (requires { T::get_id(); }) {
      if (m_expr->id() != T::get_id())
        throw internal_error(
            "expression_holder: get<T>() on a node of another type");
    } else {
      assert(dynamic_cast<const T *>(m_expr.get()) != nullptr);
    }
  }

  std::shared_ptr<node_type> m_expr;
};

namespace detail {
// Every node that stores `h` as an operand calls this: it seals a symbol.
template <typename ExprBase>
void mark_operand(expression_holder<ExprBase> const &h) noexcept {
  if (auto const &node = h.data())
    node->seal().close();
}

// Whether take_unless_operand can neither throw nor allocate for a T: it
// copies or moves, so both must be nothrow.
template <typename T>
inline constexpr bool nothrow_take_v =
    std::is_nothrow_copy_constructible_v<T> &&
    std::is_nothrow_move_constructible_v<T>;

// What a move constructor takes from a member of `source`: a copy once
// `source` has been used as an operand, since its parents still read it.
// A move constructor that takes a T is noexcept only if nothrow_take_v<T>.
template <typename Node, typename T>
T take_unless_operand(Node const &source,
                      T &member) noexcept(nothrow_take_v<T>) {
  if (source.seal().closed())
    return member;
  return std::move(member);
}
} // namespace detail

template <typename ExprBaseT>
bool operator<(expression_holder<ExprBaseT> const &lhs,
               expression_holder<ExprBaseT> const &rhs) {
  if (!lhs.is_valid() || !rhs.is_valid()) {
    throw invalid_expression_error(
        "expression_holder::operator<: comparing invalid (null) expression");
  }
  return lhs.get() < rhs.get();
}

template <typename ExprBaseT>
bool operator>(expression_holder<ExprBaseT> const &lhs,
               expression_holder<ExprBaseT> const &rhs) {
  return rhs < lhs;
}

template <typename ExprBaseT>
bool operator==(expression_holder<ExprBaseT> const &lhs,
                expression_holder<ExprBaseT> const &rhs) {
  if (!lhs.is_valid() || !rhs.is_valid()) {
    throw invalid_expression_error(
        "expression_holder::operator==: comparing invalid (null) expression");
  }
  return *lhs == *rhs;
}

template <typename ExprBaseT>
bool operator!=(expression_holder<ExprBaseT> const &lhs,
                expression_holder<ExprBaseT> const &rhs) {
  return !(lhs == rhs);
}

// Whether a and b are one key of the terms of a sum or the factors of a
// product, which order them by <: neither comes first. Unlike ==, this holds
// for two NaN.
template <typename ExprBaseT>
[[nodiscard]] bool same_term(expression_holder<ExprBaseT> const &a,
                             expression_holder<ExprBaseT> const &b) {
  return !(a < b) && !(b < a);
}

} // namespace numsim::cas

// Hashes the value (coefficients included), consistent with operator==.
template <typename ExprBaseT>
struct std::hash<numsim::cas::expression_holder<ExprBaseT>> {
  std::size_t
  operator()(numsim::cas::expression_holder<ExprBaseT> const &expr) const {
    if (!expr.is_valid()) {
      throw numsim::cas::invalid_expression_error(
          "std::hash<expression_holder>: hashing invalid (null) expression");
    }
    return expr.get().value_hash();
  }
};

#endif // EXPRESSION_HOLDER_H
