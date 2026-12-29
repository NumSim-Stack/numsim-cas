#ifndef N_ARY_TREE_H
#define N_ARY_TREE_H

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <numsim_cas/core/cas_error.h>
#include <numsim_cas/core/expression_holder.h>
#include <numsim_cas/core/hash_functions.h>
#include <numsim_cas/core/like_term_index.h>
#include <numsim_cas/numsim_cas_forward.h>
#include <numsim_cas/numsim_cas_type_traits.h>
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace numsim::cas {
namespace detail {

// Coefficient comparison treating an invalid holder as "no coefficient".
template <typename Holder>
bool nary_coeff_equal(Holder const &lhs, Holder const &rhs) {
  if (lhs.is_valid() != rhs.is_valid())
    return false;
  return !lhs.is_valid() || lhs == rhs;
}

// Invalid orders before valid; both valid compare as expressions, with
// equality first so that < and == agree on equivalence for map lookups.
template <typename Holder>
bool nary_coeff_less(Holder const &lhs, Holder const &rhs) {
  if (lhs.is_valid() != rhs.is_valid())
    return !lhs.is_valid();
  if (!lhs.is_valid() || lhs == rhs)
    return false;
  return lhs < rhs;
}

// The kind of node a child of a Node stands for besides its own, which
// may_hold answers for too; a domain names one by a member of(child).
template <typename Node> struct implied_child_kind {};

} // namespace detail

// An empty member, such as a product's no-op like-term index, takes no space.
#if defined(_MSC_VER)
#define NUMSIM_CAS_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
#else
#define NUMSIM_CAS_NO_UNIQUE_ADDRESS [[no_unique_address]]
#endif

// Whether an n-ary node is a sum. Only a sum pairs like terms, so only a sum
// keeps a like-term index; each sum type sets this to true.
template <typename Node> inline constexpr bool is_sum_node_v = false;

template <typename Base> class n_ary_tree : public Base {
public:
  using base_t = Base;
  using expr_t = typename Base::expr_t;
  using hash_t = typename expr_t::hash_type;
  using expr_holder_t = expression_holder<expr_t>;
  using iterator = typename expr_ordered_map<expr_t>::iterator;
  using const_iterator =
      typename expr_ordered_map<expr_holder_t>::const_iterator;
  static constexpr bool pairs_like_terms =
      is_sum_node_v<typename Base::concrete_node_t>;
  using like_index_t =
      std::conditional_t<pairs_like_terms,
                         like_term_index<typename Base::node_interface_t>,
                         no_like_term_index>;

  // MSVC's std::map allocates its head node here, so this may throw there.
  n_ary_tree() noexcept(std::is_nothrow_default_constructible_v<
                        expr_ordered_map<expr_holder_t>>) {
    this->reserve(2);
  }

  template <typename... Args>
  n_ary_tree(Args &&...args) : base_t(std::forward<Args>(args)...) {}

  template <typename... Args>
  n_ary_tree(n_ary_tree &&data, Args &&...args) noexcept(false)
      : base_t(std::forward<Args>(args)...),
        m_coeff(detail::take_unless_operand(data, data.m_coeff)),
        m_symbol_map(detail::take_unless_operand(data, data.m_symbol_map)),
        m_like_terms(detail::take_unless_operand(data, data.m_like_terms)),
        m_child_kinds(data.m_child_kinds) {
    this->m_hash_value = data.m_hash_value;
    this->m_depth = data.m_depth;
    carry_derived_facts(data);
  }

  template <typename... Args>
  n_ary_tree(n_ary_tree const &data, Args &&...args)
      : base_t(std::forward<Args>(args)...), m_coeff(data.m_coeff),
        m_symbol_map(data.m_symbol_map), m_like_terms(data.m_like_terms),
        m_child_kinds(data.m_child_kinds) {
    this->m_hash_value = data.m_hash_value;
    this->m_depth = data.m_depth;
    carry_derived_facts(data);
  }

  void reset_derived_facts() {
    this->begin_edit();
    this->drop_derived_facts();
  }

  ~n_ary_tree() override = default;

  inline void push_back(expression_holder<expr_t> const &expr) {
    insert_hash(expr);
  }

  inline void push_back(expression_holder<expr_t> &&expr) {
    insert_hash(std::move(expr));
  }

  // Copies carry the source's cached hash; any mutation must drop it or
  // == fast-rejects on the stale value and cancellation silently fails.
  inline void invalidate_hash() {
    this->begin_edit();
    this->end_edit();
  }

  // Insert `entry`, combining with any colliding map entry first.
  // After combination, `+` may algebraically simplify to an expression with a
  // different key (cos(x)^2 + sin(x)^2 -> 1, x + (-x) -> 0, projector
  // identities) which can collide with yet another entry in the map. Loop
  // until insertion produces no further collisions.
  //
  // Not atomic under exception: if `+` throws on iteration N>1, prior
  // erasures are already committed. Do not call this from a context that
  // catches the exception and continues using the tree.
  inline void merge_or_insert(expression_holder<expr_t> entry) {
    this->begin_edit();
    while (true) {
      auto it = find_like(entry);
      if (it == m_symbol_map.end())
        break;
      auto combined = it->second + entry;
      erase_term(it);
      entry = std::move(combined);
    }
    insert_hash(std::move(entry));
  }

  // Mul-side sibling of merge_or_insert: combine colliding factors with *
  // (x present twice -> pow via the exponent-addition rule). Exact keys only;
  // mul factor maps have no coefficient-bearing like terms.
  inline void merge_or_insert_mul(expression_holder<expr_t> entry) {
    this->begin_edit();
    while (true) {
      auto it = m_symbol_map.find(entry);
      if (it == m_symbol_map.end())
        break;
      auto combined = it->second * entry;
      erase_term(it);
      entry = std::move(combined);
    }
    insert_hash(std::move(entry));
  }

  // Find an entry that combines with `entry` under + (exact or like term).
  // Like terms of one node type share the coefficient-blind hash, so the
  // equal-hash run around lower_bound holds them; c*T, T, -T and -(c*T) hash
  // apart and meet through the like-term index, in either direction.
  [[nodiscard]] auto find_like(expression_holder<expr_t> const &entry) {
    return std::as_const(*this).find_like(entry);
  }

  [[nodiscard]] auto find_like(expression_holder<expr_t> const &entry) const {
    return find_like(entry,
                     [](expression_holder<expr_t> const &) { return true; });
  }

  // The same among the terms `accept` takes, such as the like terms that
  // join `entry`.
  template <typename Accept>
  [[nodiscard]] auto find_like(expression_holder<expr_t> const &entry,
                               Accept const &accept) const {
    if (auto it = find_like_by_hash(entry, accept, true);
        it != m_symbol_map.end())
      return it;
    if constexpr (pairs_like_terms) {
      if (!m_like_terms.empty()) {
        if (auto const *term =
                m_like_terms.find(like_index_t::key_of(entry), accept)) {
          auto const it = m_symbol_map.find(*term);
          assert(it != m_symbol_map.end() && "like-term index out of step");
          if (it != m_symbol_map.end())
            return it;
        }
      }
      // a bare T for an incoming c*T
      if (auto const *core = like_index_t::scaled_core_of(entry))
        return find_like_by_hash(*core, accept);
    }
    return m_symbol_map.end();
  }

  [[nodiscard]] static bool is_like(expression_holder<expr_t> const &a,
                                    expression_holder<expr_t> const &b) {
    return a.get().like_term_of(b.get()) || b.get().like_term_of(a.get());
  }

  // Same node type and children; the coefficient may differ. c*T and T hash
  // apart, so a sum pairs them through its like-term index instead.
  [[nodiscard]] bool like_term_of(expression const &rhs) const override {
    if (this->hash_value() != rhs.hash_value() || rhs.id() != this->id())
      return false;
    assert(dynamic_cast<n_ary_tree const *>(&rhs) != nullptr);
    auto const &r = static_cast<n_ary_tree const &>(rhs);
    if (r.size() != size())
      return false;
    auto it_l = m_symbol_map.begin();
    auto it_r = r.m_symbol_map.begin();
    for (; it_l != m_symbol_map.end(); ++it_l, ++it_r) {
      if (it_l->second != it_r->second)
        return false;
    }
    return true;
  }

  inline void reserve([[maybe_unused]] std::size_t size) noexcept {
    // m_symbol_map.reserve(size);
  }

  [[nodiscard]] inline auto size() const noexcept {
    return m_symbol_map.size();
  }

  // False only if no child is a Node, or stands for one by
  // implied_child_kind, so a search for one can be skipped. Erasing keeps the
  // bit of the child's kind: the answer errs to true.
  template <typename Node> [[nodiscard]] bool may_hold() const noexcept {
    return (m_child_kinds & kind_bit(Node::get_id())) != 0;
  }

  [[nodiscard]] inline auto const &symbol_map() const noexcept {
    return m_symbol_map;
  }

  [[nodiscard]] inline auto const &symbol_map() noexcept {
    return m_symbol_map;
  }
  [[nodiscard]] inline auto symbol_map_values() noexcept {
    return std::as_const(m_symbol_map) | std::views::values;
  }
  [[nodiscard]] inline auto symbol_map_values() const noexcept {
    return m_symbol_map | std::views::values;
  }
  template <typename Key> void erase_term(Key const &key) {
    this->begin_edit();
    bool deepest = false;
    if constexpr (std::is_convertible_v<Key, const_iterator>) {
      m_like_terms.erase(key->second);
      deepest = this->sets_depth(key->second);
    } else if (auto it = m_symbol_map.find(key); it != m_symbol_map.end()) {
      m_like_terms.erase(it->second);
      deepest = this->sets_depth(it->second);
    }
    m_symbol_map.erase(key);
    if (deepest)
      recompute_depth();
    invalidate_hash();
  }
  void clear_terms() {
    this->begin_edit();
    m_symbol_map.clear();
    m_like_terms.clear();
    m_child_kinds = 0;
    recompute_depth();
    invalidate_hash();
  }
  template <typename Map> void set_terms(Map &&terms) {
    this->begin_edit();
    // Copy even from rvalues: moving map nodes would transfer any retained
    // references to their values into this tree and bypass invalidation.
    // The copies are built first, so a throw leaves this tree unchanged.
    expr_ordered_map<expr_holder_t> map;
    map = terms;
    like_index_t like_terms;
    for (auto const &child : map | std::views::values) {
      this->check_operand_depth(child);
      like_terms.insert(child);
    }
    m_symbol_map = std::move(map);
    m_like_terms = std::move(like_terms);
    m_child_kinds = 0;
    this->refresh_depth(m_coeff);
    for (auto const &child : m_symbol_map | std::views::values) {
      this->raise_depth(child);
      detail::mark_operand(child);
      note_kind(child);
    }
    invalidate_hash();
  }
  template <typename Key, typename Value>
  void emplace_term(Key &&key, Value &&value) {
    this->begin_edit();
    this->check_operand_depth(value);
    detail::mark_operand(value);
    note_kind(value);
    auto [it, inserted] = m_symbol_map.emplace(std::forward<Key>(key),
                                               std::forward<Value>(value));
    if (inserted) {
      index_or_unwind(it);
      this->raise_depth(it->second);
    }
    invalidate_hash();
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
  //  friend bool operator<(n_ary_tree<_Base, _DerivedLHS> const &lhs,
  //                        n_ary_tree<_Base, _DerivedRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator<(n_ary_tree<BaseLHS> const &lhs,
                        symbol_base<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator<(symbol_base<BaseLHS> const &lhs,
                        n_ary_tree<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator<(n_ary_tree<BaseLHS> const &lhs,
                        n_ary_tree<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator>(n_ary_tree<BaseLHS> const &lhs,
                        n_ary_tree<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator==(n_ary_tree<BaseLHS> const &lhs,
                         n_ary_tree<BaseRHS> const &rhs);
  template <typename BaseLHS, typename BaseRHS>
  friend bool operator!=(n_ary_tree<BaseLHS> const &lhs,
                         n_ary_tree<BaseRHS> const &rhs);

protected:
  // The lone term T of a product c*T, else null: a product node's
  // scaled_term_core.
  [[nodiscard]] expr_holder_t const *lone_term() const noexcept {
    return size() == 1 ? &m_symbol_map.begin()->second : nullptr;
  }

  [[nodiscard]] hash_t compute_value_hash() const override {
    hash_t seed = this->hash_value();
    if (m_coeff.is_valid()) {
      hash_combine(seed, m_coeff.get().value_hash());
    }
    std::vector<hash_t> hashes;
    hashes.reserve(m_symbol_map.size());
    for (const auto &child : m_symbol_map | std::views::values) {
      hashes.push_back(child.get().value_hash());
    }
    std::ranges::sort(hashes);
    for (const auto h : hashes) {
      hash_combine(seed, h);
    }
    return seed;
  }

  void update_hash_value() const override {
    this->m_hash_value = 0;

    // otherwise we can not provide the order of the symbols
    hash_combine(this->m_hash_value, base_t::get_id());

    std::vector<hash_t> hashes(m_symbol_map.size());
    std::size_t i = 0;
    for (const auto &child : m_symbol_map | std::views::values) {
      hashes[i++] = child->hash_value();
    }

    // Sort for commutative operations like addition
    std::sort(hashes.begin(), hashes.end());

    // Combine all child hashes
    for (auto h : hashes) {
      hash_combine(this->m_hash_value, h);
    }
  }

  expr_holder_t m_coeff;
  // Derived const &m_derived;

private:
  // x+y+(4*z)+(4*x*y)
  //-> {hash_value(x), x}
  //-> {hash_value(y), y}
  //-> {hash_value(z), 4z}
  //-> {hash_value(x*y), 4*x*y}
  expr_ordered_map<expr_holder_t> m_symbol_map;
  NUMSIM_CAS_NO_UNIQUE_ADDRESS like_index_t m_like_terms;
  // One bit per child kind (type id modulo 64) ever inserted since the last
  // full replacement of the children; see may_hold.
  std::uint64_t m_child_kinds{0};

  static constexpr std::uint64_t kind_bit(type_id id) noexcept {
    return std::uint64_t{1} << (id % 64);
  }
  void note_kind(expression_holder<expr_t> const &child) noexcept {
    m_child_kinds |= kind_bit(child.get().id());
    using implied = detail::implied_child_kind<typename Base::concrete_node_t>;
    if constexpr (requires { implied::of(child); })
      if (auto const kind = implied::of(child))
        m_child_kinds |= kind_bit(*kind);
  }

private:
  // Exact or like term of the same node type: the equal-hash run around
  // lower_bound. With `own_key`, the term with entry's key counts even where
  // like_term_of misses it, as == does for NaN.
  template <typename Accept>
  [[nodiscard]] const_iterator
  find_like_by_hash(expression_holder<expr_t> const &entry,
                    Accept const &accept, bool own_key = false) const {
    const auto h = entry.get().hash_value();
    const auto pos = m_symbol_map.lower_bound(entry);
    if (own_key && pos != m_symbol_map.end() && same_term(pos->second, entry) &&
        accept(pos->second))
      return pos;
    for (auto it = pos;
         it != m_symbol_map.end() && it->second.get().hash_value() == h; ++it) {
      if (is_like(it->second, entry) && accept(it->second))
        return it;
    }
    for (auto it = pos; it != m_symbol_map.begin();) {
      --it;
      if (it->second.get().hash_value() != h)
        break;
      if (is_like(it->second, entry) && accept(it->second))
        return it;
    }
    return m_symbol_map.end();
  }

  // A copy has the same children and coefficient, so its facts stay valid
  // until the first mutation resets them.
  void carry_derived_facts(n_ary_tree const &data) {
    this->assumptions() = data.assumptions();
    if constexpr (requires { this->tensor_algebra_assumptions(); }) {
      this->tensor_algebra_assumptions() = data.tensor_algebra_assumptions();
      this->clear_space();
    }
  }

  void insert_hash(expression_holder<expr_t> const &expr) {
    this->begin_edit();
    this->check_operand_depth(expr);
    store_new_child(m_symbol_map.try_emplace(expr, expr));
  }

  // try_emplace copies the key and moves from expr only if it inserts.
  void insert_hash(expression_holder<expr_t> &&expr) {
    this->begin_edit();
    this->check_operand_depth(expr);
    store_new_child(m_symbol_map.try_emplace(expr, std::move(expr)));
  }

  template <typename Emplaced> void store_new_child(Emplaced const &emplaced) {
    auto const &[it, inserted] = emplaced;
    if (!inserted) {
      throw internal_error(
          "n_ary_tree::insert_hash: duplicate child insertion");
    }
    invalidate_hash();
    detail::mark_operand(it->second);
    note_kind(it->second);
    index_or_unwind(it);
    this->raise_depth(it->second);
  }

  // Sets the depth from the coefficient and the remaining children.
  void recompute_depth() noexcept {
    this->refresh_depth(m_coeff);
    for (auto const &child : m_symbol_map | std::views::values)
      this->raise_depth(child);
  }

  // Indexes a child just stored; if that throws, the child leaves the map
  // again, so the map and the index never disagree.
  void index_or_unwind(const_iterator it) {
    try {
      m_like_terms.insert(it->second);
    } catch (...) {
      m_symbol_map.erase(it);
      throw;
    }
  }
};

template <typename BaseSymbol, typename BaseTree>
bool operator<(symbol_base<BaseSymbol> const &lhs,
               n_ary_tree<BaseTree> const &rhs) {
  if (rhs.size() == 1) {
    return lhs.hash_value() <
           rhs.symbol_map().begin()->second.get().hash_value();
  }
  return lhs.hash_value() < rhs.hash_value();
}

template <typename BaseSymbol, typename BaseTree>
bool operator<(n_ary_tree<BaseTree> const &lhs,
               symbol_base<BaseSymbol> const &rhs) {
  if (lhs.size() == 1) {
    return lhs.symbol_map().begin()->second.get().hash_value() <
           rhs.hash_value();
  }
  return lhs.hash_value() < rhs.hash_value();
}

template <typename BaseLHS, typename BaseRHS>
bool operator<(n_ary_tree<BaseLHS> const &lhs, n_ary_tree<BaseRHS> const &rhs) {
  if (lhs.hash_value() != rhs.hash_value())
    return lhs.hash_value() < rhs.hash_value();
  if (lhs.size() != rhs.size())
    return lhs.size() < rhs.size();
  auto lit = lhs.symbol_map().begin();
  auto rit = rhs.symbol_map().begin();
  for (; lit != lhs.symbol_map().end(); ++lit, ++rit) {
    // == skips an equal child in linear time; two < on it would recurse twice.
    if (lit->second == rit->second)
      continue;
    if (lit->second < rit->second)
      return true;
    if (rit->second < lit->second)
      return false;
  }
  return detail::nary_coeff_less(lhs.coeff(), rhs.coeff());
}

template <typename BaseLHS, typename BaseRHS>
bool operator>(n_ary_tree<BaseLHS> const &lhs, n_ary_tree<BaseRHS> const &rhs) {
  return rhs < lhs;
}

template <typename BaseLHS, typename BaseRHS>
bool operator==(n_ary_tree<BaseLHS> const &lhs,
                n_ary_tree<BaseRHS> const &rhs) {
  if (lhs.hash_value() != rhs.hash_value())
    return false;
  if (lhs.id() != rhs.id())
    return false;
  if (lhs.size() != rhs.size())
    return false;
  if (!detail::nary_coeff_equal(lhs.coeff(), rhs.coeff()))
    return false;
  auto it_l = lhs.symbol_map().begin();
  auto it_r = rhs.symbol_map().begin();
  for (; it_l != lhs.symbol_map().end(); ++it_l, ++it_r) {
    if (it_l->second != it_r->second)
      return false;
  }
  return true;
}

template <typename BaseLHS, typename BaseRHS>
bool operator!=(n_ary_tree<BaseLHS> const &lhs,
                n_ary_tree<BaseRHS> const &rhs) {
  return !(lhs == rhs);
}

} // namespace numsim::cas

#undef NUMSIM_CAS_NO_UNIQUE_ADDRESS

#endif // N_ARY_TREE_H
