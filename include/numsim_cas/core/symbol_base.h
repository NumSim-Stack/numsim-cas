#ifndef SYMBOL_BASE_H
#define SYMBOL_BASE_H

#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/hash_functions.h>

namespace numsim::cas {

template <typename BaseExpr> class symbol_base : public BaseExpr {
public:
  using expr_t = typename BaseExpr::expr_t;
  using base_t = BaseExpr;
  // using epxr_type_traits = expression_type_traits<expr_type>;

  symbol_base() = delete;
  symbol_base(symbol_base const &) noexcept = delete;
  static constexpr bool nothrow_move =
      base_t::nothrow_move && detail::nothrow_take_v<std::string>;
  symbol_base(symbol_base &&data) noexcept(nothrow_move)
      : base_t(std::move(static_cast<base_t &&>(data))),
        m_name(detail::take_unless_operand(data, data.m_name)) {
    protect_symbol_facts();
  }

  template <typename... Args>
  explicit symbol_base(std::string const &name, Args &&...args)
      : base_t(std::forward<Args>(args)...), m_name(name) {
    protect_symbol_facts();
  }

  ~symbol_base() override {}

  [[nodiscard]] inline auto &name() const noexcept { return m_name; }

  [[nodiscard]] bool is_symbol() const noexcept override { return true; }

  template <typename BaseExprT>
  friend bool operator<(symbol_base<BaseExprT> const &lhs,
                        symbol_base<BaseExprT> const &rhs);
  template <typename BaseExprT>
  friend bool operator>(symbol_base<BaseExprT> const &lhs,
                        symbol_base<BaseExprT> const &rhs);
  template <typename BaseExprT>
  friend bool operator==(symbol_base<BaseExprT> const &lhs,
                         symbol_base<BaseExprT> const &rhs);
  template <typename BaseExprT>
  friend bool operator!=(symbol_base<BaseExprT> const &lhs,
                         symbol_base<BaseExprT> const &rhs);

public:
  // assumption_manager<expr_type> m_assumptions;
  // assumption<std::any> m_assumptions;

private:
  void protect_symbol_facts() noexcept {
    this->assumptions().attach_to_symbol(this->seal());
    if constexpr (requires { this->tensor_algebra_assumptions(); })
      this->tensor_algebra_assumptions().attach_to_symbol(this->seal());
  }

protected:
  void update_hash_value() const override {
    this->m_hash_value = 0;
    hash_combine(this->m_hash_value, m_name);
  }

  std::string m_name;
};

template <typename BaseExprT>
bool operator<(symbol_base<BaseExprT> const &lhs,
               symbol_base<BaseExprT> const &rhs) {
  if (lhs.hash_value() != rhs.hash_value())
    return lhs.hash_value() < rhs.hash_value();
  // The hash covers only the name, so colliding names need a real tiebreak.
  // A symbol with more identity state declares it as fields().
  return lhs.name() < rhs.name();
}

template <typename BaseExprT>
bool operator>(symbol_base<BaseExprT> const &lhs,
               symbol_base<BaseExprT> const &rhs) {
  return rhs < lhs;
}

template <typename BaseExprT>
bool operator==(symbol_base<BaseExprT> const &lhs,
                symbol_base<BaseExprT> const &rhs) {
  return lhs.hash_value() == rhs.hash_value() && lhs.name() == rhs.name();
}

template <typename BaseExprT>
bool operator!=(symbol_base<BaseExprT> const &lhs,
                symbol_base<BaseExprT> const &rhs) {
  return !(lhs == rhs);
}

} // namespace numsim::cas

#endif // SYMBOL_BASE_H
