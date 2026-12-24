#ifndef SCALAR_ZERO_H
#define SCALAR_ZERO_H

#include <numsim_cas/core/hash_functions.h>
#include <numsim_cas/scalar/scalar_expression.h>

namespace numsim::cas {

class scalar_zero final : public scalar_node_base_t<scalar_zero> {
public:
  using base = scalar_node_base_t<scalar_zero>;

  scalar_zero() {
    update_hash_value();
    this->m_value_hash = this->m_hash_value;
    auto &a = this->assumptions();
    a.insert_derived(integer{});
    a.insert_derived(rational{});
    a.insert_derived(real_tag{});
    a.insert_derived(nonnegative{});
    a.insert_derived(nonpositive{});
    a.set_inferred();
  }
  scalar_zero(scalar_zero &&data) noexcept : base(static_cast<base &&>(data)) {}
  scalar_zero(scalar_zero const &data)
      : base(static_cast<base const &>(data)) {}
  ~scalar_zero() override = default;
  [[nodiscard]] bool is_number() const noexcept override { return true; }
  const scalar_zero &operator=(scalar_zero &&) = delete;

  friend inline bool operator<(scalar_zero const &lhs, scalar_zero const &rhs) {
    return lhs.hash_value() < rhs.hash_value();
  }
  friend inline bool operator>(scalar_zero const &lhs, scalar_zero const &rhs) {
    return rhs < lhs;
  }
  friend inline bool operator==(scalar_zero const &lhs,
                                scalar_zero const &rhs) {
    return lhs.hash_value() == rhs.hash_value();
  }
  friend inline bool operator!=(scalar_zero const &lhs,
                                scalar_zero const &rhs) {
    return !(lhs == rhs);
  }

private:
  void update_hash_value() const override {
    base::m_hash_value = 0;
    hash_combine(base::m_hash_value, base::get_id());
  }
};

} // namespace numsim::cas

#endif // SCALAR_ZERO_H
