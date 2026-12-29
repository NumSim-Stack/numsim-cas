#ifndef EXPRESSION_H
#define EXPRESSION_H

#include "assumptions.h"
#include "expression_depth.h"
#include "hash_functions.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>

namespace numsim::cas {

namespace detail {
// Calls to expression's == and < on this thread so far; tests bound the
// work of one comparison with it.
[[nodiscard]] std::size_t comparison_count() noexcept;
} // namespace detail

/**
 * @class expression
 * @brief A base class representing an expression with a hash value.
 *
 * This class provides basic functionality to store and retrieve a hash value,
 * which can be useful for identifying expressions uniquely.
 */
class expression {
public:
  /**
   * @brief Type alias for the hash value.
   */
  using hash_type = hash_t;

  /**
   * @brief Default constructor.
   */
  expression() = default;

  /**
   * @brief Copy constructor.
   * @param data The expression object to copy from.
   *
   * Copies the numeric assumption manager along with the cached hash. The
   * assumption set is per-node state: when a user writes
   * `auto e2 = make_expression<scalar_constant>(*e1.data())`, the copied
   * node must carry the same assumptions as the source — otherwise the
   * copy loses `positive{}` / `real{}` etc. silently.
   *
   * INVARIANT: m_hash_value is content-addressed (depends only on node
   * type + child hashes + payload like `name` / `value`). m_assumption is
   * NOT folded into the hash, so copying the cached m_hash_value remains
   * valid even though m_assumption is now also copied. If a future change
   * makes the hash depend on m_assumption, this copy invariant must be
   * re-examined (the assumption set isn't part of the node's structural
   * identity in the current model — it's user-asserted metadata).
   */
  expression(expression const &data)
      : m_assumption(data.m_assumption), m_depth(data.m_depth),
        m_hash_value(data.m_hash_value) {}

  /**
   * @brief Move constructor.
   * @param data The expression object to move from.
   */
  expression(expression &&data) noexcept(false)
      : m_assumption(std::move(data.m_assumption)), m_depth(data.m_depth),
        m_hash_value(data.m_hash_value) {}

  /**
   * @brief Virtual destructor.
   */
  virtual ~expression() = default;

  /**
   * @brief Deleted copy assignment operator.
   *
   * Prevents assignment of expression objects.
   */
  const expression &operator=(expression const &) = delete;

  /**
   * @brief Retrieves the hash value of the expression.
   * @return The hash value.
   */
  hash_type const &hash_value() const;

  /**
   * @brief Hash of the value of the expression: unlike hash_value() it counts
   * the coefficients of sums and products, so 2*x and 3*x differ.
   *
   * Expressions that are == have equal value hashes. Cached like hash_value();
   * a node that changes in place drops its cache. A node that is already an
   * operand refuses edits, so no cached hash above it goes stale.
   */
  [[nodiscard]] hash_type value_hash() const;

  [[nodiscard]] virtual type_id id() const noexcept = 0;

  /**
   * @brief Whether this node is a Symbol (named leaf accepting user
   * assertions via `assumption()`).
   *
   * SymPy-style assumption model: only Symbols (named tensor / scalar
   * variables) carry user-asserted facts. Constants (zero, one, identity,
   * literals) and compound expressions return false; their facts are
   * intrinsic to the type or derived from structure + leaves.
   *
   * Default: false. Symbol-class nodes override to return true.
   */
  [[nodiscard]] virtual bool is_symbol() const noexcept { return false; }

  inline auto &assumptions() noexcept { return m_assumption; }

  inline auto const &assumptions() const noexcept { return m_assumption; }

  // Closed when this node is stored as an operand of another node.
  [[nodiscard]] symbol_seal const &seal() const noexcept { return m_seal; }

  // What defined_everywhere (core/definedness.h) found for this node, if it
  // ran. Facts of operands are frozen, so the answer never goes stale.
  [[nodiscard]] std::optional<bool> cached_definedness() const noexcept {
    auto const state = m_definedness.load(std::memory_order_relaxed);
    if (state == definedness_unknown)
      return std::nullopt;
    return state == definedness_everywhere;
  }
  void cache_definedness(bool defined) const noexcept {
    m_definedness.store(defined ? definedness_everywhere : definedness_partial,
                        std::memory_order_relaxed);
  }

  // Whether holds_nonfinite (core/holds_nonfinite.h) found this node free of
  // inf and NaN and not a value of numbers alone, so a walk skips it.
  [[nodiscard]] bool cached_finite() const noexcept {
    return m_finite.load(std::memory_order_relaxed) == finite_all;
  }
  void cache_finite() const noexcept {
    m_finite.store(finite_all, std::memory_order_relaxed);
  }
  // The same for holds_nonfinite_number: free of inf and NaN numbers.
  [[nodiscard]] bool cached_finite_numbers() const noexcept {
    return m_finite.load(std::memory_order_relaxed) != finite_unknown;
  }
  void cache_finite_numbers() const noexcept {
    auto unknown = finite_unknown;
    m_finite.compare_exchange_strong(unknown, finite_numbers,
                                     std::memory_order_relaxed);
  }

  bool operator==(expression const &rhs) const;

  bool operator!=(expression const &rhs) const;

  bool operator<(expression const &rhs) const;

  // Like-term relation for n-ary merging: equal up to the n-ary coefficient
  // (2*x is a like term of 3*x and of x). Default: plain equality.
  [[nodiscard]] virtual bool like_term_of(expression const &rhs) const {
    return *this == rhs;
  }

protected:
  // each concrete node compares against same dynamic type here
  virtual bool equals_same_type(expression const &rhs) const = 0;
  virtual bool less_than_same_type(expression const &rhs) const = 0;

  // A fixed number per domain (scalar 0, tensor 1, tensor-to-scalar 2): it
  // orders nodes of two domains that share a hash and a node id.
  [[nodiscard]] virtual std::size_t domain_tag() const noexcept = 0;

  virtual void update_hash_value() const = 0;

  /// value_hash() of this node; hash_value() holds all of a leaf's payload.
  [[nodiscard]] virtual hash_type compute_value_hash() const {
    return hash_value();
  }
  /// For a node that changes in place: its cached value hash is stale.
  void invalidate_value_hash() const noexcept { m_value_hash = 0; }

  // Every edit method calls this first. An operand cannot change: its
  // parents keep its hash, their facts about it and its place in their maps.
  void begin_edit() const {
    if (m_seal.closed())
      throw invalid_expression_error(
          "node already used as an operand; edit a copy of it instead");
  }
  // Every edit method calls this after the change. A coefficient edit keeps
  // hash_value(), which does not count coefficients.
  void end_edit(bool keeps_hash_value = false) noexcept {
    if (!keeps_hash_value)
      m_hash_value = 0;
    m_value_hash = 0;
    drop_derived_facts();
  }
  // Facts inferred from the previous form; a domain adds its own.
  virtual void drop_derived_facts() noexcept {
    m_assumption.reset_derived();
    m_definedness.store(definedness_unknown, std::memory_order_relaxed);
    m_finite.store(finite_unknown, std::memory_order_relaxed);
  }

  // Throws depth_limit_error if operand h would nest this node deeper than
  // max_expression_depth(). Edits call it before they change anything.
  template <typename Holder> void check_operand_depth(Holder const &h) const {
    if (auto const &n = h.data(); n && n->m_depth >= max_expression_depth())
      detail::throw_depth_limit_error();
  }
  // Raises this node's depth to cover operand h, which was checked.
  template <typename Holder> void raise_depth(Holder const &h) noexcept {
    if (auto const &n = h.data(); n && n->m_depth >= m_depth)
      m_depth = n->m_depth + 1;
  }
  // Sets this node's depth from all its operands, after an edit.
  template <typename... Holders>
  void refresh_depth(Holders const &...operands) noexcept {
    m_depth = 0;
    (raise_depth(operands), ...);
  }
  // True if operand h may be what sets this node's depth.
  template <typename Holder>
  [[nodiscard]] bool sets_depth(Holder const &h) const noexcept {
    auto const &n = h.data();
    return n && n->m_depth + 1 >= m_depth;
  }
  // Takes h as an operand: checks it once, raises this node's depth and
  // seals h.
  template <typename Holder> void attach_operand(Holder const &h) {
    check_operand_depth(h);
    raise_depth(h);
    detail::mark_operand(h);
  }

public:
  /// Nesting depth: 0 for a leaf, else one more than the deepest operand.
  [[nodiscard]] std::size_t depth() const noexcept { return m_depth; }

protected:
  numeric_assumption_manager m_assumption{};
  // Not copied: a copy is a new node that nothing uses yet.
  symbol_seal m_seal{};
  static constexpr std::uint8_t definedness_unknown = 0;
  static constexpr std::uint8_t definedness_partial = 1;
  static constexpr std::uint8_t definedness_everywhere = 2;
  // Atomic: threads that share a node may fill it at once, with one answer,
  // and publish nothing else through it. Not hashed, compared or copied.
  mutable std::atomic<std::uint8_t> m_definedness{definedness_unknown};
  // The same for cached_finite; finite_all implies finite_numbers.
  static constexpr std::uint8_t finite_unknown = 0;
  static constexpr std::uint8_t finite_numbers = 1;
  static constexpr std::uint8_t finite_all = 2;
  mutable std::atomic<std::uint8_t> m_finite{finite_unknown};
  // Copied: a copy has the same operands.
  std::uint32_t m_depth{0};
  // NOTE: lazy hash caching (both caches) is not thread-safe. If
  // multithreading is introduced, protect both with synchronization.
  mutable hash_type m_hash_value{0};
  // Not copied: copies are what simplifiers mutate.
  mutable hash_type m_value_hash{0};
};

} // namespace numsim::cas

#endif // EXPRESSION_H
