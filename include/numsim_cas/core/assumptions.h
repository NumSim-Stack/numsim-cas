#ifndef ASSUMPTIONS_H
#define ASSUMPTIONS_H

#include <atomic>
#include <cstdint>
#include <numsim_cas/core/core_fwd.h>
#include <numsim_cas/numsim_cas_type_traits.h>
#include <numsim_cas/tensor/sequence.h>
#include <optional>
#include <set>
#include <utility>
#include <variant>
#include <vector>

// split assumptions into scalar, tensor and tensor to scalar
// use object oriented approach to make it more flexible

namespace numsim::cas {

// ---------- Assumption tags (numeric) ----------
struct positive {};
struct negative {};
struct nonzero {};
struct nonnegative {};
struct nonpositive {};
struct integer {};
struct even {};
struct odd {};
struct rational {};
struct irrational {};
struct real_tag {}; // rename to avoid clash with std::real
struct complex_tag {};
struct prime {};

// ---------- Tensor-space assumptions & payloads ----------
struct symmetric {
  std::vector<sequence>
      permutations; // e.g., {{2,1}} for rank-2, {{3,4,1,2}} for 4th major, …
};
struct skewsymmetric {};
struct volumetric {};
struct deviatoric {};
struct unkown {};

// ---------- Tensor algebra assumptions (#228) ----------
// Properties of a tensor's VALUES (not projector-space classifications):
// rotations, definiteness. Stored separately from the projector-space
// tracking on tensor_expression — see tensor_algebra_assumption_manager.
struct orthogonal {};            // R^T R = I (chirality unspecified: det = ±1)
struct positive_definite {};     // x^T A x > 0 for all x != 0
struct positive_semidefinite {}; // x^T A x >= 0
struct proper_rotation {};       // orthogonal with det = +1 (a rotation)
struct improper_rotation {};     // orthogonal with det = -1 (a reflection)

// A unified “assumption” sum type for numbers
using numeric_assumption =
    std::variant<positive, negative, nonzero, nonnegative, nonpositive, integer,
                 even, odd, rational, irrational, real_tag, complex_tag, prime>;

// A unified “assumption” sum type for tensor algebra properties.
using tensor_algebra_assumption =
    std::variant<orthogonal, positive_definite, positive_semidefinite,
                 proper_rotation, improper_rotation>;

// // A unified “assumption” sum type for tensor space
// using tensor_space =
//     std::variant<symmetric, skewsymmetric, volumetric, deviatoric, unkown>;

// ---------- Lexicographic helpers ----------
inline int cmp_vec(const std::vector<std::size_t> &a,
                   const std::vector<std::size_t> &b) {
  if (a == b)
    return 0;
  return a < b ? -1 : 1;
}
inline int cmp_vecseq(const std::vector<sequence> &A,
                      const std::vector<sequence> &B) {
  const auto n = std::min(A.size(), B.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (A[i].indices() == B[i].indices())
      continue;
    return A[i].indices() < B[i].indices() ? -1 : 1;
  }
  if (A.size() == B.size())
    return 0;
  return A.size() < B.size() ? -1 : 1;
}

// ---------- Variant comparators that respect payloads ----------
struct numeric_assumption_less {
  bool operator()(numeric_assumption const &a,
                  numeric_assumption const &b) const noexcept {
    if (a.index() != b.index())
      return a.index() < b.index();
    // all alts are empty tags → equal here
    return false;
  }
};

struct tensor_algebra_assumption_less {
  bool operator()(tensor_algebra_assumption const &a,
                  tensor_algebra_assumption const &b) const noexcept {
    // All alternatives are empty tags → variant index ordering is total.
    return a.index() < b.index();
  }
};

// struct tensor_space_less {
//   bool operator()(tensor_space const& a,
//                   tensor_space const& b) const noexcept {
//     if (a.index() != b.index()) return a.index() < b.index();
//     // same alternative → compare payload (only symmetric has payload)
//     if (std::holds_alternative<symmetric>(a)) {
//       auto const& sa = std::get<symmetric>(a).permutations;
//       auto const& sb = std::get<symmetric>(b).permutations;
//       const int c = cmp_vecseq(sa, sb);
//       return c < 0;
//     }
//     // skewsymmetric/volumetric/deviatoric are empty tags
//     return false;
//   }
// };

// ---------- Managers ----------
namespace detail {
// Bumped whenever a fact is asserted on or withdrawn from a node; facts
// derived from other nodes re-derive on their next query.
inline std::atomic<std::uint64_t> assumption_epoch{1};
inline std::uint64_t current_assumption_epoch() noexcept {
  return assumption_epoch.load(std::memory_order_relaxed);
}
} // namespace detail

// Every numeric_assumption alternative is an empty tag, so a fact set is a
// bitmask held in atomic words:
//   facts_      asserted facts, and facts the library established for the
//               node itself
//   derived_    (epoch << 16) | mask: facts computed from the children,
//               published in one store
//   intrinsic_  the facts never go stale
// Readers load each word once and work from that copy, so a concurrent
// re-derivation gives them the earlier or the later state, never a mixture.
// Asserting or withdrawing facts is not safe against concurrent readers.
class numeric_assumption_manager {
public:
  using set_type = std::set<numeric_assumption, numeric_assumption_less>;

  numeric_assumption_manager() = default;
  // attached_ is a property of the manager's place, not of its contents:
  // copies are scratch until a node claims them.
  numeric_assumption_manager(numeric_assumption_manager const &o) {
    store(o.load());
  }
  numeric_assumption_manager(numeric_assumption_manager &&o) noexcept {
    store(o.load());
  }
  // Replacing a node's facts is an assertion like insert/erase; a scratch
  // manager is not attached and invalidates nothing.
  numeric_assumption_manager &operator=(numeric_assumption_manager const &o) {
    if (this != &o) {
      store(o.load());
      invalidate_dependents();
    }
    return *this;
  }
  numeric_assumption_manager &
  operator=(numeric_assumption_manager &&o) noexcept {
    if (this != &o) {
      store(o.load());
      invalidate_dependents();
    }
    return *this;
  }

  // Asserted facts: they pin the node and tell every dependent to re-derive.
  void insert(numeric_assumption a) {
    facts_.fetch_or(bit_of(a), std::memory_order_acq_rel);
    derived_.store(0, std::memory_order_release);
    invalidate_dependents();
  }
  void erase(numeric_assumption const &a) {
    facts_.fetch_and(~bit_of(a), std::memory_order_acq_rel);
    derived_.store(0, std::memory_order_release);
    invalidate_dependents();
  }
  void clear() {
    facts_.store(0, std::memory_order_release);
    derived_.store(0, std::memory_order_release);
    invalidate_dependents();
  }
  // The facts as currently believed: derived ones from an earlier epoch are
  // not. Queries that fold an expression use infer_assumptions' result
  // instead, which cannot change under them.
  bool contains(numeric_assumption const &a) const {
    return (believed(load(), detail::current_assumption_epoch()) & bit_of(a)) !=
           0;
  }
  set_type data() const {
    return set_from_mask(believed(load(), detail::current_assumption_epoch()));
  }

  // The facts as currently believed, detached from any node.
  numeric_assumption_manager effective() const {
    numeric_assumption_manager m;
    m.facts_.store(believed(load(), detail::current_assumption_epoch()),
                   std::memory_order_release);
    return m;
  }

  // The facts in effect at `epoch`, or none if they were never established or
  // were derived at another epoch.
  std::optional<numeric_assumption_manager>
  established_at(std::uint64_t epoch) const {
    auto const s = load();
    if (!s.intrinsic && s.derived == 0)
      return std::nullopt;
    if (!s.intrinsic && (s.derived >> mask_width) != epoch)
      return std::nullopt;
    numeric_assumption_manager m;
    m.facts_.store(believed(s, epoch), std::memory_order_release);
    return m;
  }

  // Facts the library establishes itself: intrinsic to a constant or
  // computed from children. They invalidate nothing.
  void insert_derived(numeric_assumption a) {
    facts_.fetch_or(bit_of(a), std::memory_order_acq_rel);
  }
  // Published as one word, so a concurrent reader sees either the previous
  // snapshot or the new one.
  void replace_derived(numeric_assumption_manager const &facts,
                       std::uint64_t epoch) {
    derived_.store((epoch << mask_width) | facts.mask(),
                   std::memory_order_release);
  }
  // Drops every fact: a compound whose children changed has none of its own
  // until they are derived again.
  void reset_derived() noexcept {
    facts_.store(0, std::memory_order_release);
    derived_.store(0, std::memory_order_release);
    intrinsic_.store(false, std::memory_order_release);
  }

  // inferred(): the facts are established. Intrinsic ones are never
  // re-derived; derived ones go stale when the epoch moves on.
  bool inferred() const noexcept {
    auto const s = load();
    return s.intrinsic || s.derived != 0;
  }
  // Pins the facts held right now (derived ones only if still current).
  void set_inferred() noexcept {
    auto const s = load();
    facts_.store(believed(s, detail::current_assumption_epoch()),
                 std::memory_order_release);
    derived_.store(0, std::memory_order_release);
    intrinsic_.store(true, std::memory_order_release);
  }

  // Facts computed from another node's annotation: stamped with the epoch
  // they were computed at.
  void set_inferred_at(std::uint64_t epoch) noexcept {
    auto const s = load();
    auto held = s.facts & mask_bits;
    if (s.derived != 0 && (s.derived >> mask_width) == epoch)
      held = s.derived & mask_bits;
    intrinsic_.store(false, std::memory_order_release);
    derived_.store((epoch << mask_width) | held, std::memory_order_release);
  }

  // Only managers that live on a node invalidate dependents; scratch
  // managers built while inferring must not.
  void attach_to_node() noexcept { attached_ = true; }

private:
  struct state {
    std::uint64_t facts;
    std::uint64_t derived;
    bool intrinsic;
  };
  static constexpr unsigned mask_width = 16;
  static constexpr std::uint64_t mask_bits =
      (std::uint64_t{1} << mask_width) - 1;
  static_assert(std::variant_size_v<numeric_assumption> <= mask_width,
                "a fact must fit in the published mask");

  state load() const noexcept {
    return {facts_.load(std::memory_order_acquire),
            derived_.load(std::memory_order_acquire),
            intrinsic_.load(std::memory_order_acquire)};
  }
  void store(state const &s) noexcept {
    facts_.store(s.facts, std::memory_order_release);
    derived_.store(s.derived, std::memory_order_release);
    intrinsic_.store(s.intrinsic, std::memory_order_release);
  }
  // The derived word, when present, is the whole story for a compound; the
  // facts word then holds only what the eager propagator left there.
  static std::uint64_t believed(state const &s, std::uint64_t epoch) noexcept {
    if (s.intrinsic || s.derived == 0)
      return s.facts;
    return (s.derived >> mask_width) == epoch ? (s.derived & mask_bits) : 0;
  }
  static std::uint64_t bit_of(numeric_assumption const &a) noexcept {
    return std::uint64_t{1} << a.index();
  }
  std::uint64_t mask() const noexcept {
    return believed(load(), detail::current_assumption_epoch());
  }
  template <std::size_t... I>
  static void collect(set_type &out, std::uint64_t m,
                      std::index_sequence<I...>) {
    ((m & (std::uint64_t{1} << I)
          ? (void)out.insert(
                std::variant_alternative_t<I, numeric_assumption>{})
          : void()),
     ...);
  }
  static set_type set_from_mask(std::uint64_t m) {
    set_type out;
    collect(
        out, m,
        std::make_index_sequence<std::variant_size_v<numeric_assumption>>{});
    return out;
  }
  void invalidate_dependents() noexcept {
    if (attached_)
      detail::assumption_epoch.fetch_add(1, std::memory_order_relaxed);
  }

  std::atomic<std::uint64_t> facts_{0};
  std::atomic<std::uint64_t> derived_{0};
  std::atomic<bool> intrinsic_{false};
  bool attached_{false};
};

// Manager for tensor algebra-property assumptions (orthogonal, PD, PSD).
// Mirrors numeric_assumption_manager's set-based shape: multiple tags can
// be active simultaneously, and implications (PD => PSD) are encoded as
// joint insertions in assume_positive_definite(). NOTE: direct manager
// access (manager.insert(positive_definite{}) without going through
// assume_positive_definite) bypasses the implication chain — same leaky
// abstraction as numeric_assumption_manager. Prefer the assume_* helpers
// in tensor_assume.h.
class tensor_algebra_assumption_manager {
public:
  tensor_algebra_assumption_manager() = default;
  // attached_ belongs to the manager's place, not its contents.
  tensor_algebra_assumption_manager(tensor_algebra_assumption_manager const &o)
      : set_(o.set_) {}
  tensor_algebra_assumption_manager(
      tensor_algebra_assumption_manager &&o) noexcept
      : set_(std::move(o.set_)) {}
  // Replacing a node's facts invalidates like insert/erase.
  tensor_algebra_assumption_manager &
  operator=(tensor_algebra_assumption_manager const &o) {
    set_ = o.set_;
    invalidate_dependents();
    return *this;
  }
  tensor_algebra_assumption_manager &
  operator=(tensor_algebra_assumption_manager &&o) noexcept {
    set_ = std::move(o.set_);
    invalidate_dependents();
    return *this;
  }

  // Asserted or withdrawn by the user: numeric facts derived from this
  // tensor (det's positivity, say) must not outlive it.
  void insert(tensor_algebra_assumption a) {
    set_.insert(a);
    invalidate_dependents();
  }
  void erase(tensor_algebra_assumption const &a) {
    set_.erase(a);
    invalidate_dependents();
  }
  void clear() {
    set_.clear();
    invalidate_dependents();
  }
  void attach_to_node() noexcept { attached_ = true; }

  // Derived at construction from the operands' own facts; invalidates
  // nothing, since the operands' assertions already did.
  void insert_derived(tensor_algebra_assumption a) { set_.insert(a); }

  bool contains(tensor_algebra_assumption const &a) const {
    return set_.find(a) != set_.end();
  }
  auto const &data() const { return set_; }

private:
  void invalidate_dependents() noexcept {
    if (attached_)
      detail::assumption_epoch.fetch_add(1, std::memory_order_relaxed);
  }

  std::set<tensor_algebra_assumption, tensor_algebra_assumption_less> set_;
  bool attached_{false};
};

// class tensor_space_manager {
// public:
//   void insert(tensor_space a)   { set_.insert(std::move(a)); }
//   void erase(tensor_space const& a) { set_.erase(a); }
//   bool contains(tensor_space const& a) const {
//     return set_.find(a) != set_.end();
//   }
//   auto const& data() const { return set_; }

// private:
//   std::set<tensor_space, tensor_space_less> set_;
// };

// ---------- Relations ----------
namespace relation {
struct equal {};
struct not_equal {};
struct greater {};
struct greater_equal {};
struct less {};
struct less_equal {};

using kind =
    std::variant<equal, not_equal, greater, greater_equal, less, less_equal>;

template <typename LHSExpr, typename RHSExpr> struct relation {
  using LHS = expression_holder<LHSExpr>;
  using RHS = expression_holder<RHSExpr>;
  LHS lhs;
  RHS rhs;
  kind k;

  friend bool operator<(relation const &a, relation const &b) {
    auto ai = a.k.index(), bi = b.k.index();
    if (ai != bi)
      return ai < bi;
    // Compare the operands themselves: hash-only ordering treats colliding
    // relations as duplicates, which drops them from relation::set.
    if (a.lhs.get() != b.lhs.get())
      return a.lhs.get() < b.lhs.get();
    if (a.rhs.get() != b.rhs.get())
      return a.rhs.get() < b.rhs.get();
    return false;
  }
};

template <typename L, typename R> using set = std::set<relation<L, R>>;

} // namespace relation
} // namespace numsim::cas

// namespace numsim::cas {

// struct add_tensor_space
// {
//   static constexpr inline tensor_space operator()(symmetric const&, symmetric
//   const&){
//     return symmetric{};
//   }

//   static constexpr inline tensor_space operator()(symmetric const&,
//   skewsymmetric const&){
//     return unkown{};
//   }

//   static constexpr inline tensor_space operator()(skewsymmetric const&,
//   symmetric const&){
//     return unkown{};
//   }

//   template<typename LHS, typename RHS>
//   static constexpr inline tensor_space operator()(LHS const&, RHS const&){
//     return unkown{};
//   }
// };
// }

// constexpr inline auto operator+(numsim::cas::tensor_space const& lhs,
// numsim::cas::tensor_space const& rhs){
//   return std::visit(numsim::cas::add_tensor_space{}, lhs, rhs);
// }

// namespace numsim::cas {

// template <typename Container> class assumption {
// public:
//   using value_type = Container;
//   assumption() = default;
//   assumption(assumption const &data) : m_data(data.m_data) {}
//   assumption(assumption &&data) : m_data(std::move(data.m_data)) {}
//   template <typename T> assumption(T &&data) : m_data(std::forward<T>(data))
//   {}

//   template <typename T> constexpr inline auto &operator=(T &&data) {
//     m_data = std::forward<T>(data);
//     return m_data;
//   }

//   template <typename T> constexpr inline auto &operator=(T const &data) {
//     m_data = data;
//     return m_data;
//   }

//   constexpr inline auto &operator=(assumption &&data) {
//     m_data = std::move(data.m_data);
//     return m_data;
//   }

//   constexpr const auto &get() const { return m_data; }

// private:
//   value_type m_data;
// };

// } // Namespace numsim::cas

// namespace std {
// template <> struct less<std::any> {
//   inline auto operator()(std::any const &lhs,
//                          std::any const &rhs) const noexcept {
//     return lhs.type().hash_code() < rhs.type().hash_code();
//   }
// };

// template <typename Container> struct less<numsim::cas::assumption<Container>>
// {
//   using assumption = numsim::cas::assumption<Container>;
//   constexpr inline auto operator()(assumption const &lhs,
//                                    assumption const &rhs) const noexcept {
//     return std::less<typename assumption::value_type>{}(lhs.get(),
//     rhs.get());
//   }
// };
// } // Namespace std

// namespace numsim::cas {

// template <typename Container = std::any> class assumption_manager {
// public:
//   // Add an assumption
//   template <typename Assumption> void insert(Assumption &&a) {
//     m_assumption_set.insert(a);
//   }

//   // Remove an assumption
//   template <typename Assumption> void erase(Assumption &&a) {
//     m_assumption_set.erase(a);
//   }

//   // Check if an assumption exists
//   template <typename Assumption> bool contains(Assumption &&a) const {
//     return m_assumption_set.contains(a);
//   }

// private:
//   std::set<assumption<Container>> m_assumption_set;
// };

// struct positive {};    // symbol > 0
// struct negative {};    // symbol < 0
// struct nonzero {};     // symbol /= 0
// struct nonnegative {}; // symbol >= 0
// struct nonpositive {}; // symbol <= 0
// struct integer {};     // symbol is integer
// struct even {};        // symbol is even integer
// struct odd {};         // symbol is odd integer
// struct rational {};    // symbol is rational
// struct irrational {};  // symbol is irrational
// struct real {};        // symbol is real
// struct complex {};     // symbol is complex
// struct prime {};       // symbol is prime

// namespace detail {

// struct assumption_comparator {
//   template <typename LHS, typename RHS>
//   bool operator()(const LHS &lhs, const RHS &rhs) const {
//     return std::visit(
//         [](const auto &left, const auto &right) {
//           return std::type_index(typeid(left)) <
//           std::type_index(typeid(right));
//         },
//         lhs, rhs);
//   }
// };

// // === Define the Assumption Type ===
// using assumption_variant =
//     std::variant<positive, negative, nonzero, nonnegative, nonpositive,
//     integer,
//                  even, odd, rational, irrational, real, complex, prime
//                  //,                  symmetric, skewsymmetric
//                  >;

// using assumption_set = std::set<assumption_variant, assumption_comparator>;

// } // namespace detail

// // tensor = 1/size(seq) sum_seq permute_indices<seq_i>(tensor)
// struct symmetric {
//   std::vector<sequence> m_sequences;
// };

// struct skewsymmetric {}; // tensor = tensor - (tensor)^T 2th order tensors
// struct volumetric {};    // tensor = vol(tensor) + dev(tensor) 2th order
// tensors struct deviatoric {};    // tensor = vol(tensor) + dev(tensor) 2th
// order tensors using tensor_space =
//     std::variant<symmetric, skewsymmetric, volumetric, deviatoric>;

// using tensor_space_set = std::set<tensor_space,
// detail::assumption_comparator>;

// namespace relation {
// struct equal {};         // a == b
// struct not_equal {};     // a != b
// struct greater {};       // a >  b
// struct greater_equal {}; // a >= b
// struct less {};          // a <  b
// struct less_equal {};    // a <= b

// using relation_variant =
//     std::variant<equal, not_equal, greater, greater_equal, less, less_equal>;

// template <typename LHS, typename RHS> class relation {
//   template <typename Relation>
//   relation(LHS lhs, RHS rhs, Relation type) : lhs(lhs), rhs(rhs), type(type)
//   {}

//   // Operator < to allow storage in ordered sets
//   bool operator<(const relation &other) const {
//     return std::tie(lhs, rhs, type) <
//            std::tie(other.lhs, other.rhs, other.type);
//   }

// private:
//   expression_holder<LHS> lhs;
//   expression_holder<RHS> rhs;
//   relation_variant type;
// };

// template <typename LHS, typename RHS>
// using relation_set = std::set<relation<LHS, RHS>>;
// } // namespace relation

// // template <typename SymbolType> class assumption_manager {
// // private:
// //   detail::assumption_set m_assumption_set;
// //   relation::relation_set<SymbolType, SymbolType>
// //       relation_set; // Store symbolic relations

// // public:
// //   // Add an assumption
// //   template <typename Assumption> void add_assumption(Assumption &&a) {
// //     m_assumption_set.insert(a);
// //   }

// //         // Remove an assumption
// //  template <typename Assumption> void remove_assumption(Assumption &&a) {
// //    m_assumption_set.erase(a);
// //  }

// //         // Check if an assumption exists
// //  template <typename Assumption> bool has_assumption(Assumption &&a) const
// {
// //    return m_assumption_set.contains(a);
// //  }

// //         // Add a relation
// //  template <typename Relation>
// //  void add_relation(SymbolType lhs, SymbolType rhs, Relation type) {
// //    relation_set.insert(
// //        relation::relation<SymbolType, SymbolType>(lhs, rhs, type));
// //  }

// //         // Check if a relation holds
// //  template <typename Relation>
// //  bool check_relation(SymbolType lhs, SymbolType rhs, Relation type) const
// {
// //    return relation_set.find(relation::relation<SymbolType, SymbolType>(
// //               lhs, rhs, type)) != relation_set.end();
// //  }
// //};
// //} // namespace numsim::cas

#endif // ASSUMPTIONS_H
