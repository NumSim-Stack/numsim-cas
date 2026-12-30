#ifndef TENSOR_SPACE_H
#define TENSOR_SPACE_H

#include <numsim_tenscas/core/core_fwd.h>
#include <numsim_tenscas/core/hash_functions.h>

#include <compare>
#include <cstddef>
#include <optional>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace numsim::tenscas {

// Each alternative below carries a fixed `tag`. Hashes and orders read it,
// never its position in the variant, so the values must not be changed.

// Algebraic spaces on rank-2 tensors
struct Symmetric { // sym
  static constexpr std::size_t tag = 1;
  bool operator==(Symmetric const &) const = default;
};
struct Skew { // skew
  static constexpr std::size_t tag = 2;
  bool operator==(Skew const &) const = default;
};
struct Full {}; // identity on the whole space

// Higher-rank symmetrizers
struct Sym_r {
  std::size_t r;
}; // totally symmetric of rank r
struct Anti_r {
  std::size_t r;
}; // totally antisymmetric of rank r
struct Harm_r {
  std::size_t r;
}; // symmetric, trace-free (SO(d) harmonic)

// Rank-4 elasticity-style
struct Minor { // minor symmetry in (ij) and (kl)
  static constexpr std::size_t tag = 4;
  bool operator==(Minor const &) const = default;
};
struct Major { // major symmetry (ij) <-> (kl)
  static constexpr std::size_t tag = 5;
  bool operator==(Major const &) const = default;
};
struct MinorMajor { // both
  static constexpr std::size_t tag = 6;
  bool operator==(MinorMajor const &) const = default;
};

// Directional projectors (onto || or ⟂ to a direction)
// NOTE: Parallel and Perp remain in projection_tensor.h because they reference
// expression_holder<tensor_expression>, which is not available here.

// --- Permutation spaces (rank-agnostic) ---
struct General { // no permutation constraint
  static constexpr std::size_t tag = 0;
  bool operator==(General const &) const = default;
};
struct Young { // generic Young symmetrizer
  static constexpr std::size_t tag = 3;
  // e.g. {{1,2},{3}} means sym over (1,2), hold 3 separate
  std::vector<std::vector<int>> blocks; // 1-based positions
  auto operator<=>(Young const &) const = default;
};

// --- Trace spaces (rank-agnostic) ---
struct AnyTraceTag { // no trace constraint
  static constexpr std::size_t tag = 0;
  bool operator==(AnyTraceTag const &) const = default;
};
struct VolumetricTag { // tr(.)/d * I
  static constexpr std::size_t tag = 1;
  bool operator==(VolumetricTag const &) const = default;
};
struct DeviatoricTag { // sym(.) - vol(.)
  static constexpr std::size_t tag = 2;
  bool operator==(DeviatoricTag const &) const = default;
};
struct HarmonicTag { // fully trace-free (all pairs)
  static constexpr std::size_t tag = 3;
  bool operator==(HarmonicTag const &) const = default;
};
struct PartialTraceTag { // remove/keep traces on selected pairs
  static constexpr std::size_t tag = 4;
  std::vector<std::pair<int, int>> pairs; // 1-based positions to contract
  auto operator<=>(PartialTraceTag const &) const = default;
};

// Bundle them (rank and dim are on the projector node)
struct tensor_space {
  std::variant<General, Symmetric, Skew, Young, Minor, Major, MinorMajor> perm;
  std::variant<AnyTraceTag, VolumetricTag, DeviatoricTag, HarmonicTag,
               PartialTraceTag>
      trace;
  bool operator==(tensor_space const &) const = default;
};

namespace detail {
// Each tag's name, for messages and the API manifest.
NUMSIM_TENSCAS_TAG_NAME(General)
NUMSIM_TENSCAS_TAG_NAME(Symmetric)
NUMSIM_TENSCAS_TAG_NAME(Skew)
NUMSIM_TENSCAS_TAG_NAME(Young)
NUMSIM_TENSCAS_TAG_NAME(Minor)
NUMSIM_TENSCAS_TAG_NAME(Major)
NUMSIM_TENSCAS_TAG_NAME(MinorMajor)
NUMSIM_TENSCAS_TAG_NAME(AnyTraceTag)
NUMSIM_TENSCAS_TAG_NAME(VolumetricTag)
NUMSIM_TENSCAS_TAG_NAME(DeviatoricTag)
NUMSIM_TENSCAS_TAG_NAME(HarmonicTag)
NUMSIM_TENSCAS_TAG_NAME(PartialTraceTag)
} // namespace detail

// Fixed tag of the alternative a space variant holds.
template <typename... Ts>
constexpr std::size_t space_tag(std::variant<Ts...> const &v) {
  return std::visit(
      [](auto const &a) { return std::decay_t<decltype(a)>::tag; }, v);
}

namespace detail {
template <typename Variant> struct space_tags_unique;
template <typename... Ts> struct space_tags_unique<std::variant<Ts...>> {
  static constexpr bool value = [] {
    constexpr std::size_t tags[] = {Ts::tag...};
    for (std::size_t i = 0; i < sizeof...(Ts); ++i)
      for (std::size_t j = i + 1; j < sizeof...(Ts); ++j)
        if (tags[i] == tags[j])
          return false;
    return true;
  }();
};
static_assert(space_tags_unique<decltype(tensor_space::perm)>::value,
              "permutation space tags must be unique");
static_assert(space_tags_unique<decltype(tensor_space::trace)>::value,
              "trace space tags must be unique");

// Payload of an alternative; the tag-only ones have none. A non-empty
// alternative without an overload here fails to compile.
template <typename T, typename Emit>
std::enable_if_t<std::is_empty_v<T>> walk_space_payload(T const &, Emit &) {}

// The block count and each block's size go before the entries, so
// {{1, 2}, {3}} and {{1}, {2, 3}} differ, and so does a Young payload from
// the trace payload after it.
template <typename Emit> void walk_space_payload(Young const &y, Emit &emit) {
  emit(y.blocks.size());
  for (auto const &block : y.blocks) {
    emit(block.size());
    for (auto const i : block)
      emit(static_cast<std::size_t>(i));
  }
}

// Last in the walk, so it needs no count.
template <typename Emit>
void walk_space_payload(PartialTraceTag const &t, Emit &emit) {
  for (auto const &[a, b] : t.pairs) {
    emit(static_cast<std::size_t>(a));
    emit(static_cast<std::size_t>(b));
  }
}

// Orders two alternatives of one variant by tag, then by payload.
template <typename Variant>
bool space_alternative_less(Variant const &a, Variant const &b) {
  if (space_tag(a) != space_tag(b))
    return space_tag(a) < space_tag(b);
  return std::visit(
      [&b](auto const &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_empty_v<T>)
          return false;
        else
          return x < std::get<T>(b);
      },
      a);
}
} // namespace detail

// Emits a space as the sequence that its hash and the term order read: both
// fixed tags, then the permutation payload, then the trace payload.
template <typename Emit> void walk_space(tensor_space const &sp, Emit &&emit) {
  emit(space_tag(sp.perm));
  emit(space_tag(sp.trace));
  std::visit([&emit](auto const &v) { detail::walk_space_payload(v, emit); },
             sp.perm);
  std::visit([&emit](auto const &v) { detail::walk_space_payload(v, emit); },
             sp.trace);
}

template <typename Seed> void hash_space(Seed &seed, tensor_space const &sp) {
  walk_space(sp, [&seed](std::size_t v) { hash_combine(seed, v); });
}

// Strict weak order that agrees with ==: permutation space, then trace space.
inline bool space_less(tensor_space const &a, tensor_space const &b) {
  if (a.perm != b.perm)
    return detail::space_alternative_less(a.perm, b.perm);
  return detail::space_alternative_less(a.trace, b.trace);
}

// Accumulate compatible constraints without forgetting an earlier assertion.
// A missing result means this representation cannot express their refinement.
inline std::optional<tensor_space>
refine_tensor_space(tensor_space const &old, tensor_space const &added) {
  auto result = old;
  if (old.perm != added.perm) {
    if (std::holds_alternative<General>(old.perm))
      result.perm = added.perm;
    else if ((std::holds_alternative<Minor>(old.perm) &&
              std::holds_alternative<Major>(added.perm)) ||
             (std::holds_alternative<Major>(old.perm) &&
              std::holds_alternative<Minor>(added.perm)) ||
             (std::holds_alternative<MinorMajor>(added.perm) &&
              (std::holds_alternative<Minor>(old.perm) ||
               std::holds_alternative<Major>(old.perm))))
      result.perm = MinorMajor{};
    else if (std::holds_alternative<General>(added.perm) ||
             (std::holds_alternative<MinorMajor>(old.perm) &&
              (std::holds_alternative<Minor>(added.perm) ||
               std::holds_alternative<Major>(added.perm)))) {
      // The old constraint is stronger.
    } else
      return std::nullopt;
  }
  if (old.trace != added.trace) {
    if (std::holds_alternative<AnyTraceTag>(old.trace))
      result.trace = added.trace;
    else if (!std::holds_alternative<AnyTraceTag>(added.trace))
      return std::nullopt;
  }
  return result;
}

/// Join two tensor_space values for addition.
/// Same space → same; both Symmetric perm → {Symmetric, AnyTrace}; else →
/// nullopt.
inline std::optional<tensor_space> join_tensor_space(tensor_space const &a,
                                                     tensor_space const &b) {
  // Identical spaces (payloads included) join to themselves
  if (a.perm == b.perm && a.trace == b.trace)
    return a;
  // Both in the Symmetric family (Sym/Vol/Dev/Harmonic) → widen to Sym
  if (std::holds_alternative<Symmetric>(a.perm) &&
      std::holds_alternative<Symmetric>(b.perm))
    return tensor_space{Symmetric{}, AnyTraceTag{}};
  // Incompatible (e.g. Symmetric + Skew) → no join
  return std::nullopt;
}

} // namespace numsim::tenscas

#endif // TENSOR_SPACE_H
