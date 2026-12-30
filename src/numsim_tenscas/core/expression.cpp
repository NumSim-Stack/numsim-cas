#include <numsim_tenscas/core/expression.h>

#include <cassert>
#include <typeinfo>

namespace numsim::tenscas {

namespace {
thread_local std::size_t t_comparison_count = 0;
} // namespace

std::size_t detail::comparison_count() noexcept { return t_comparison_count; }

expression::hash_type expression::value_hash() const {
  if (!m_value_hash) {
    m_value_hash = compute_value_hash();
  }
  return m_value_hash;
}

expression::hash_type const &expression::hash_value() const {
  if (!m_hash_value) {
    update_hash_value();
  }
  return m_hash_value;
}

bool expression::operator==(expression const &rhs) const {
  ++t_comparison_count;
  if (this == &rhs)
    return true;

  // different dynamic node type => not equal
  if (id() != rhs.id())
    return false;

  // fast reject
  if (hash_value() != rhs.hash_value())
    return false;

  // id() indexes the node's own domain type list, so nodes from different
  // domains share ids; the downcast in equals_same_type needs the exact type.
  if (typeid(*this) != typeid(rhs))
    return false;

  // same type => do the real compare
  return equals_same_type(rhs);
}

bool expression::operator!=(expression const &rhs) const {
  return !(*this == rhs);
}

bool expression::operator<(expression const &rhs) const {
  ++t_comparison_count;
  if (this == &rhs)
    return false;
  if (hash_value() != rhs.hash_value())
    return hash_value() < rhs.hash_value();
  if (id() != rhs.id())
    return id() < rhs.id();
  // Cross-domain ties need an order before the same-type downcast; within
  // one domain the id fixes the type.
  if (domain_tag() != rhs.domain_tag())
    return domain_tag() < rhs.domain_tag();
  assert(typeid(*this) == typeid(rhs));
  return less_than_same_type(rhs);
}

} // namespace numsim::tenscas
