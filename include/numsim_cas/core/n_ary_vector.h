#ifndef N_ARY_VECTOR_H
#define N_ARY_VECTOR_H

#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/hash_functions.h>
#include <numsim_cas/core/n_ary_tree.h>
#include <numsim_cas/numsim_cas_forward.h>
#include <numsim_cas/numsim_cas_type_traits.h>
#include <stdexcept>
#include <vector>

namespace numsim::cas {

template <typename Base> class n_ary_vector : public Base {
public:
  using base_t = Base;
  using expr_t = typename base_t::expr_t;
  using expr_holder_t = expression_holder<expr_t>;
  using iterator = typename expr_ordered_map<expr_holder_t>::iterator;
  using const_iterator =
      typename expr_ordered_map<expr_holder_t>::const_iterator;

  n_ary_vector() { this->reserve(2); }

  template <typename... Args>
  n_ary_vector(Args &&...args) : base_t(std::forward<Args>(args)...) {}

  // The factors are copied from a source that is an operand.
  static constexpr bool nothrow_move =
      base_t::nothrow_move && detail::nothrow_take_v<expr_holder_t> &&
      detail::nothrow_take_v<expr_vector<expr_holder_t>>;

  template <typename... Args>
  n_ary_vector(n_ary_vector &&data, Args &&...args) noexcept(
      nothrow_move && std::is_nothrow_constructible_v<base_t, Args...>)
      : base_t(std::forward<Args>(args)...),
        m_coeff(detail::take_unless_operand(data, data.m_coeff)),
        m_data(detail::take_unless_operand(data, data.m_data)) {
    this->m_hash_value = data.m_hash_value;
    this->m_depth = data.m_depth;
    carry_derived_facts(data);
  }

  template <typename... Args>
  n_ary_vector(n_ary_vector const &data, Args &&...args)
      : base_t(std::forward<Args>(args)...), m_coeff(data.m_coeff),
        m_data(data.m_data) {
    this->m_hash_value = data.m_hash_value;
    this->m_depth = data.m_depth;
    carry_derived_facts(data);
  }

  void reset_derived_facts() {
    this->begin_edit();
    this->drop_derived_facts();
  }

  ~n_ary_vector() override = default;

  inline void push_back(expression_holder<expr_t> const &expr) {
    insert_hash(expr);
  }

  inline void push_back(expression_holder<expr_t> &&expr) {
    insert_hash(std::move(expr));
  }

  inline void reserve([[maybe_unused]] std::size_t size) {
    m_data.reserve(size);
  }

  [[nodiscard]] inline auto size() const noexcept { return m_data.size(); }

  [[nodiscard]] inline auto const &data() const noexcept { return m_data; }

  [[nodiscard]] inline auto const &data() noexcept { return m_data; }
  void erase_factor(std::size_t index) {
    this->begin_edit();
    if (index >= m_data.size())
      throw invalid_expression_error(
          "n_ary_vector::erase_factor index out of range");
    bool const deepest = this->sets_depth(m_data[index]);
    m_data.erase(m_data.begin() + static_cast<std::ptrdiff_t>(index));
    if (deepest)
      recompute_depth();
    this->end_edit();
  }

  // The coefficient is part of the value hash, not of hash_value().
  inline void set_coeff(expr_holder_t expr) {
    this->begin_edit();
    this->check_operand_depth(expr);
    bool const deepest = this->sets_depth(m_coeff);
    m_coeff = std::move(expr);
    if (deepest)
      recompute_depth();
    this->raise_depth(m_coeff);
    detail::mark_operand(m_coeff);
    this->end_edit(true);
  }

  [[nodiscard]] inline auto const &coeff() const noexcept { return m_coeff; }
  [[nodiscard]] inline auto const &coeff() noexcept { return m_coeff; }

  //  template <typename _Base, typename _DerivedLHS, typename _DerivedRHS>
  //  friend bool operator<(n_ary_vector<_Base, _DerivedLHS> const &lhs,
  //                        n_ary_vector<_Base, _DerivedRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator<(n_ary_vector<BaseLHS> const &lhs,
                        symbol_base<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator<(symbol_base<BaseLHS> const &lhs,
                        n_ary_vector<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator<(n_ary_vector<BaseLHS> const &lhs,
                        n_ary_vector<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator>(n_ary_vector<BaseLHS> const &lhs,
                        n_ary_vector<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator==(n_ary_vector<BaseLHS> const &lhs,
                         n_ary_vector<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator!=(n_ary_vector<BaseLHS> const &lhs,
                         n_ary_vector<BaseRHS> const &rhs);

protected:
  [[nodiscard]] hash_t compute_value_hash() const override {
    hash_t seed = this->hash_value();
    if (m_coeff.is_valid()) {
      hash_combine(seed, m_coeff.get().value_hash());
    }
    for (const auto &child : m_data) {
      hash_combine(seed, child.get().value_hash());
    }
    return seed;
  }

  void update_hash_value() const override {
    this->m_hash_value = 0;

    // otherwise we can not provide the order of the symbols
    hash_combine(this->m_hash_value, base_t::get_id());

    for (const auto &child : m_data) {
      hash_combine(this->m_hash_value, child.get().hash_value());
    }
  }

  expr_holder_t m_coeff;

private:
  expr_vector<expr_holder_t> m_data;

private:
  // A copy has the same factors and coefficient, so its facts stay valid
  // until the first mutation resets them.
  void carry_derived_facts(n_ary_vector const &data) {
    this->assumptions() = data.assumptions();
    if constexpr (requires { this->tensor_algebra_assumptions(); }) {
      this->tensor_algebra_assumptions() = data.tensor_algebra_assumptions();
      this->clear_space();
    }
  }

  // Sets the depth from the coefficient and the remaining factors.
  void recompute_depth() noexcept {
    this->refresh_depth(m_coeff);
    for (auto const &factor : m_data)
      this->raise_depth(factor);
  }

  // The hash is recomputed on the next query, not on every append.
  template <typename T> void insert_hash(T &&expr) {
    this->begin_edit();
    this->attach_operand(expr);
    m_data.emplace_back(std::forward<T>(expr));
    this->end_edit();
  }
};

template <typename BaseVector, typename BaseSymbol>
bool operator<(symbol_base<BaseSymbol> const &lhs,
               n_ary_vector<BaseVector> const &rhs) {
  if (rhs.size() == 1) {
    return lhs.hash_value() < rhs.data().front().get().hash_value();
  }
  return lhs.hash_value() < rhs.hash_value();
}

template <typename BaseVector, typename BaseSymbol>
bool operator<(n_ary_vector<BaseVector> const &lhs,
               symbol_base<BaseSymbol> const &rhs) {
  if (lhs.size() == 1) {
    return lhs.data().front().get().hash_value() < rhs.hash_value();
  }
  return lhs.hash_value() < rhs.hash_value();
}

template <typename BaseLHS, typename BaseRHS>
bool operator<(n_ary_vector<BaseLHS> const &lhs,
               n_ary_vector<BaseRHS> const &rhs) {
  if (lhs.hash_value() != rhs.hash_value())
    return lhs.hash_value() < rhs.hash_value();
  if (lhs.size() != rhs.size())
    return lhs.size() < rhs.size();
  for (std::size_t i = 0; i < lhs.data().size(); ++i) {
    // == skips an equal child in linear time; two < on it would recurse twice.
    if (lhs.data()[i] == rhs.data()[i])
      continue;
    if (lhs.data()[i] < rhs.data()[i])
      return true;
    if (rhs.data()[i] < lhs.data()[i])
      return false;
  }
  return detail::nary_coeff_less(lhs.coeff(), rhs.coeff());
}

template <typename BaseLHS, typename BaseRHS>
bool operator>(n_ary_vector<BaseLHS> const &lhs,
               n_ary_vector<BaseRHS> const &rhs) {
  return rhs < lhs;
}

template <typename BaseLHS, typename BaseRHS>
bool operator==(n_ary_vector<BaseLHS> const &lhs,
                n_ary_vector<BaseRHS> const &rhs) {
  if (lhs.hash_value() != rhs.hash_value())
    return false;
  if (lhs.id() != rhs.id())
    return false;
  if (lhs.size() != rhs.size())
    return false;
  if (!detail::nary_coeff_equal(lhs.coeff(), rhs.coeff()))
    return false;
  for (std::size_t i = 0; i < lhs.data().size(); ++i) {
    if (lhs.data()[i] != rhs.data()[i])
      return false;
  }
  return true;
}

template <typename BaseLHS, typename BaseRHS>
bool operator!=(n_ary_vector<BaseLHS> const &lhs,
                n_ary_vector<BaseRHS> const &rhs) {
  return !(lhs == rhs);
}

} // namespace numsim::cas

#endif // N_ARY_VECTOR_H
