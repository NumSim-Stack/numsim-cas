#include <numsim_cas/core/expression.h>

#include <typeinfo>
#include <unordered_map>

namespace numsim::cas {

namespace {
// Value hashes of the uncached nodes met during one outermost value_hash()
// call, so a node shared by several parents is hashed once per call.
using value_hash_memo =
    std::unordered_map<expression const *, expression::hash_type>;
thread_local value_hash_memo *active_value_hash_memo = nullptr;
} // namespace

expression::hash_type expression::value_hash() const {
  if (caches_value_hash()) {
    if (!m_value_hash)
      m_value_hash = compute_value_hash();
    return m_value_hash;
  }
  if (active_value_hash_memo != nullptr) {
    if (auto it = active_value_hash_memo->find(this);
        it != active_value_hash_memo->end())
      return it->second;
    const auto hash = compute_value_hash();
    active_value_hash_memo->emplace(this, hash);
    return hash;
  }
  value_hash_memo memo;
  struct scope {
    explicit scope(value_hash_memo &m) { active_value_hash_memo = &m; }
    ~scope() { active_value_hash_memo = nullptr; }
    scope(scope const &) = delete;
    scope &operator=(scope const &) = delete;
  } guard(memo);
  return compute_value_hash();
}

expression::hash_type const &expression::hash_value() const {
  if (!m_hash_value) {
    update_hash_value();
  }
  return m_hash_value;
}

bool expression::operator==(expression const &rhs) const {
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
  if (hash_value() != rhs.hash_value())
    return hash_value() < rhs.hash_value();
  if (id() != rhs.id())
    return id() < rhs.id();
  // Cross-domain ties need an order before the same-type downcast. before()
  // is arbitrary but consistent within a run, which is all a key needs.
  if (typeid(*this) != typeid(rhs))
    return typeid(*this).before(typeid(rhs));
  return less_than_same_type(rhs);
}

} // namespace numsim::cas
