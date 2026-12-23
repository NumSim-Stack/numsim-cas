#ifndef LIKE_TERM_INDEX_H
#define LIKE_TERM_INDEX_H

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <numsim_cas/core/expression_holder.h>
#include <utility>
#include <vector>

namespace numsim::cas {

// The scaled and negated terms of a sum (2*x, -x, -(2*x), x*A) under their
// sign and core ((+, x), (-, x), (-, x), (+, A)). Such a term hashes apart
// from its like terms, so the sum's hash-ordered map cannot pair them; this
// index does, in O(log n). Node is the domain's node interface, which names
// the core of a scaled term and the operand of a negation.
//
// A copy of a sum shares the index of its source: appending to a sum copies
// it, and copying the index too would double the cost of the append. A copy
// records its own changes beside the shared index and takes a private one
// once the changes pass a few entries, or at once when nothing else shares it.
template <typename Node> class like_term_index {
public:
  using holder_t = typename Node::expr_holder_t;

  // Whether a term is a negation, and its core: T of c*T, -T, -(c*T). For a
  // stored term the core is a holder inside that term's node.
  struct key_t {
    bool negated;
    holder_t const *core;
  };

  [[nodiscard]] static key_t key_of(holder_t const &term) {
    auto const *negated = node(term).negated_term();
    auto const &unsigned_term = negated ? *negated : term;
    auto const *core = node(unsigned_term).scaled_term_core();
    return {negated != nullptr, core ? core : &unsigned_term};
  }

  // The core of a scaled term c*T, else null.
  [[nodiscard]] static holder_t const *scaled_core_of(holder_t const &term) {
    return node(term).scaled_term_core();
  }

  [[nodiscard]] bool empty() const noexcept {
    return m_added.empty() &&
           (!m_shared || m_shared->size() == m_removed.size());
  }

  // Bare terms are found by the sum's own map and stay out of the index.
  void insert(holder_t const &term) {
    if (!is_indexed(term))
      return;
    if (is_shared()) {
      m_added.emplace_back(key_of(term), term);
      if (m_added.size() > max_changes)
        own();
      return;
    }
    own().emplace(key_of(term), term);
  }

  // `term` is the stored holder, so the entry is matched by node identity.
  void erase(holder_t const &term) {
    if (!is_indexed(term))
      return;
    auto added = std::ranges::find_if(m_added, [&](auto const &entry) {
      return entry.second.data() == term.data();
    });
    if (added != m_added.end()) {
      m_added.erase(added);
      return;
    }
    if (is_shared()) {
      m_removed.emplace_back(key_of(term), term.data().get());
      if (m_removed.size() > max_changes)
        own();
      return;
    }
    erase_from(own(), key_of(term), term.data().get());
  }

  void clear() noexcept {
    m_shared.reset();
    m_added.clear();
    m_removed.clear();
  }

  // A stored term with the sign and core of `key`, or null.
  [[nodiscard]] holder_t const *find(key_t const &key) const {
    for (auto const &[k, term] : m_added) {
      if (k.negated == key.negated && *k.core == *key.core)
        return &term;
    }
    if (!m_shared)
      return nullptr;
    auto [first, last] = m_shared->equal_range(key);
    for (auto it = first; it != last; ++it) {
      if (*it->first.core == *key.core && !is_removed(it->second))
        return &it->second;
    }
    return nullptr;
  }

private:
  struct key_less {
    bool operator()(key_t const &a, key_t const &b) const {
      if (a.negated != b.negated)
        return b.negated;
      return *a.core < *b.core;
    }
  };
  using map_t = std::multimap<key_t, holder_t, key_less>;
  using node_ptr = typename holder_t::node_type const *;

  // Changes kept beside a shared index before taking a private copy.
  static constexpr std::size_t max_changes = 16;

  static Node const &node(holder_t const &term) {
    return term.template get<Node>();
  }

  static bool is_indexed(holder_t const &term) {
    return node(term).negated_term() != nullptr ||
           node(term).scaled_term_core() != nullptr;
  }

  bool is_shared() const noexcept {
    return m_shared && m_shared.use_count() > 1;
  }

  bool is_removed(holder_t const &term) const {
    return std::ranges::any_of(m_removed, [&](auto const &entry) {
      return entry.second == term.data().get();
    });
  }

  static void erase_from(map_t &map, key_t const &key, node_ptr term) {
    auto [first, last] = map.equal_range(key);
    for (auto it = first; it != last; ++it) {
      if (it->second.data().get() == term) {
        map.erase(it);
        return;
      }
    }
  }

  // The index as a map of this sum alone, with the recorded changes applied.
  map_t &own() {
    if (!m_shared)
      m_shared = std::make_shared<map_t>();
    else if (m_shared.use_count() > 1)
      m_shared = std::make_shared<map_t>(*m_shared);
    for (auto const &[key, term] : m_removed)
      erase_from(*m_shared, key, term);
    for (auto &[key, term] : m_added)
      m_shared->emplace(key, std::move(term));
    m_removed.clear();
    m_added.clear();
    return *m_shared;
  }

  std::shared_ptr<map_t> m_shared;
  // Changes of this sum while m_shared is shared with another sum.
  std::vector<std::pair<key_t, holder_t>> m_added;
  std::vector<std::pair<key_t, node_ptr>> m_removed;
};

} // namespace numsim::cas

#endif // LIKE_TERM_INDEX_H
