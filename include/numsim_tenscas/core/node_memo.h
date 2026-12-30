#ifndef NUMSIM_TENSCAS_CORE_NODE_MEMO_H
#define NUMSIM_TENSCAS_CORE_NODE_MEMO_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

#include <numsim_tenscas/core/expression.h>
#include <numsim_tenscas/core/expression_holder.h>

namespace numsim::tenscas::detail {

// The finished results of one top-level call of a recursive visitor, by node
// address: a node reached along several paths is computed once. One table
// serves one call, so two threads on the same tree share none.
template <typename Value> class node_memo {
public:
  // One call in progress; the table empties when the outermost one returns.
  class scope {
  public:
    explicit scope(node_memo &memo) noexcept
        : m_memo(memo), m_call(++memo.m_calls) {
      ++memo.m_depth;
    }
    scope(scope const &) = delete;
    scope &operator=(scope const &) = delete;
    ~scope() {
      if (--m_memo.m_depth == 0)
        m_memo.reset();
    }

    // Whether another call was entered since this one.
    [[nodiscard]] bool descended() const noexcept {
      return m_memo.m_calls != m_call;
    }

  private:
    node_memo &m_memo;
    std::size_t m_call;
  };

  node_memo() = default;
  node_memo(node_memo const &) = delete;
  node_memo &operator=(node_memo const &) = delete;

  [[nodiscard]] scope enter() noexcept { return scope{*this}; }

  template <typename Base>
  [[nodiscard]] Value const *
  find(expression_holder<Base> const &node) const noexcept {
    if (m_entries.empty() || !shared(node))
      return nullptr;
    auto const it = m_entries.find(key(node));
    return it == m_entries.end() ? nullptr : &it->second.value;
  }

  // Call inside a scope. Keeps a node with more than one owner (any other is
  // reached once) and owns it, so that no new node gets its address.
  template <typename Base>
  void store(expression_holder<Base> const &node, Value value) {
    if (shared(node))
      m_entries.try_emplace(key(node), entry{node.data(), std::move(value)});
  }

  // Marks `node`; true if this call marked it before (or, rarely, by chance).
  // An evaluator stores a node at its second visit, so that a tree without
  // shared operands fills no table; a node is then computed at most twice.
  template <typename Base>
  [[nodiscard]] bool revisited(expression_holder<Base> const &node) noexcept {
    auto const address = reinterpret_cast<std::uintptr_t>(key(node));
    auto const bit = static_cast<std::size_t>(
        ((static_cast<std::uint64_t>(address) >> 4) * 0x9E3779B97F4A7C15ULL) >>
        (64 - seen_bits));
    auto &word = m_seen[bit / 64];
    auto const mask = std::uint64_t{1} << (bit % 64);
    bool const seen = (word & mask) != 0;
    word |= mask;
    m_marked = true;
    return seen;
  }

  // Whether store() keeps a result for `node`.
  template <typename Base>
  [[nodiscard]] static bool
  shared(expression_holder<Base> const &node) noexcept {
    return node.data().use_count() > 1;
  }

private:
  struct entry {
    std::shared_ptr<expression const> owner;
    Value value;
  };

  template <typename Base>
  [[nodiscard]] static expression const *
  key(expression_holder<Base> const &node) noexcept {
    return node.data().get();
  }

  void reset() noexcept {
    if (!m_entries.empty())
      m_entries.clear();
    if (m_marked) {
      m_seen.fill(0);
      m_marked = false;
    }
  }

  static constexpr unsigned seen_bits{10};

  std::unordered_map<expression const *, entry> m_entries;
  std::array<std::uint64_t, (std::size_t{1} << seen_bits) / 64> m_seen{};
  bool m_marked{false};
  std::size_t m_depth{0};
  std::size_t m_calls{0};
};

// The table of a diff call. Its visitors of all domains share it: a node has
// one derivative with respect to the variable of the call, held here without
// its domain type.
class derivative_memo {
public:
  // The derivative of `node`, from the table or else from `compute`.
  template <typename ResultBase, typename Base, typename Compute>
  [[nodiscard]] expression_holder<ResultBase>
  result(expression_holder<Base> const &node, Compute &&compute) {
    auto const call = m_table.enter();
    if (auto const *known = m_table.find(node))
      return expression_holder<ResultBase>(
          std::static_pointer_cast<ResultBase>(*known));
    expression_holder<ResultBase> derivative{std::forward<Compute>(compute)()};
    if (call.descended())
      m_table.store(node,
                    std::static_pointer_cast<expression>(derivative.data()));
    return derivative;
  }

private:
  node_memo<std::shared_ptr<expression>> m_table;
};

// The table a visitor works with: its own when it serves the call, the
// caller's when it serves an operand of a running call.
template <typename Memo> class memo_handle {
public:
  memo_handle() : m_own(std::in_place), m_memo(&*m_own) {}
  explicit memo_handle(Memo &shared) noexcept : m_memo(&shared) {}
  memo_handle(memo_handle const &) = delete;
  memo_handle &operator=(memo_handle const &) = delete;

  void share(Memo &shared) noexcept {
    m_own.reset();
    m_memo = &shared;
  }

  [[nodiscard]] Memo &operator*() const noexcept { return *m_memo; }
  [[nodiscard]] Memo *operator->() const noexcept { return m_memo; }

private:
  std::optional<Memo> m_own;
  Memo *m_memo;
};

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_NODE_MEMO_H
