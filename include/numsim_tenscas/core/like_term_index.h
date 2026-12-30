#ifndef LIKE_TERM_INDEX_H
#define LIKE_TERM_INDEX_H

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <numsim_tenscas/core/expression_holder.h>
#include <utility>
#include <vector>

namespace numsim::tenscas {

// The scaled and negated terms of a sum under their sign and core (2*x as
// (+, x), -(2*x) as (-, x)), which the hash-ordered map cannot pair. `+` must
// fold any two terms with equal keys. A copy shares its source's index.
template <typename Node> class like_term_index {
public:
  using holder_t = typename Node::expr_holder_t;

  // Whether a term is a negation, and its core: T of c*T, -T, -(c*T), with
  // the core's hash. For a stored term the core is a holder inside its node.
  struct key_t {
    bool negated;
    typename Node::hash_type hash;
    holder_t const *core;
  };

  [[nodiscard]] static key_t key_of(holder_t const &term) {
    auto const *negated = node(term).negated_term();
    auto const &unsigned_term = negated ? *negated : term;
    auto const *core = node(unsigned_term).scaled_term_core();
    auto const &key_core = core ? *core : unsigned_term;
    return {negated != nullptr, key_core.get().hash_value(), &key_core};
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
      own_if_too_many(m_added);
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
      own_if_too_many(m_removed);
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
    return find(key, [](holder_t const &) { return true; });
  }

  // The same among the terms `accept` takes.
  template <typename Accept>
  [[nodiscard]] holder_t const *find(key_t const &key,
                                     Accept const &accept) const {
    for (auto const &[k, term] : m_added) {
      if (k.negated == key.negated && k.hash == key.hash &&
          *k.core == *key.core && accept(term))
        return &term;
    }
    if (!m_shared)
      return nullptr;
    auto [first, last] = m_shared->equal_range(key);
    for (auto it = first; it != last; ++it) {
      if (*it->first.core == *key.core && !is_removed(it->second) &&
          accept(it->second))
        return &it->second;
    }
    return nullptr;
  }

private:
  struct key_less {
    bool operator()(key_t const &a, key_t const &b) const {
      if (a.negated != b.negated)
        return b.negated;
      if (a.hash != b.hash)
        return a.hash < b.hash;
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

  // Takes a private copy once the changes pass max_changes; on a throw the
  // change just recorded is dropped again.
  template <typename Changes> void own_if_too_many(Changes &changes) {
    if (changes.size() <= max_changes)
      return;
    try {
      own();
    } catch (...) {
      changes.pop_back();
      throw;
    }
  }

  // The index as a map of this sum alone, with the recorded changes applied.
  // On a throw the index holds the same terms as before.
  map_t &own() {
    if (m_shared && m_shared.use_count() == 1) {
      for (auto const &[key, term] : m_removed)
        erase_from(*m_shared, key, term);
      m_removed.clear();
      for (; !m_added.empty(); m_added.pop_back())
        m_shared->emplace(m_added.back().first, m_added.back().second);
      return *m_shared;
    }
    auto map = m_shared ? std::make_shared<map_t>(*m_shared)
                        : std::make_shared<map_t>();
    for (auto const &[key, term] : m_removed)
      erase_from(*map, key, term);
    for (auto const &[key, term] : m_added)
      map->emplace(key, term);
    m_shared = std::move(map);
    m_removed.clear();
    m_added.clear();
    return *m_shared;
  }

  std::shared_ptr<map_t> m_shared;
  // Changes of this sum while m_shared is shared with another sum.
  std::vector<std::pair<key_t, holder_t>> m_added;
  std::vector<std::pair<key_t, node_ptr>> m_removed;
};

// The index of a tree that never pairs like terms, such as a product.
struct no_like_term_index {
  template <typename Term> void insert(Term const &) noexcept {}
  template <typename Term> void erase(Term const &) noexcept {}
  void clear() noexcept {}
  [[nodiscard]] bool empty() const noexcept { return true; }
};

} // namespace numsim::tenscas

#endif // LIKE_TERM_INDEX_H
