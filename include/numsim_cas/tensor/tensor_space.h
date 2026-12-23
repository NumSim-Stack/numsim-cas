#ifndef TENSOR_SPACE_H
#define TENSOR_SPACE_H

#include <iterator>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace numsim::cas {

// Algebraic spaces on rank-2 tensors
struct Symmetric { // sym
  bool operator==(Symmetric const &) const = default;
};
struct Skew { // skew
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
  bool operator==(Minor const &) const = default;
};
struct Major { // major symmetry (ij) <-> (kl)
  bool operator==(Major const &) const = default;
};
struct MinorMajor { // both
  bool operator==(MinorMajor const &) const = default;
};

// Directional projectors (onto || or ⟂ to a direction)
// NOTE: Parallel and Perp remain in projection_tensor.h because they reference
// expression_holder<tensor_expression>, which is not available here.

// --- Permutation spaces (rank-agnostic) ---
struct General { // no permutation constraint
  bool operator==(General const &) const = default;
};
struct Young { // generic Young symmetrizer
  // e.g. {{1,2},{3}} means sym over (1,2), hold 3 separate
  std::vector<std::vector<int>> blocks; // 1-based positions
  bool operator==(Young const &) const = default;
};

// --- Trace spaces (rank-agnostic) ---
struct AnyTraceTag { // no trace constraint
  bool operator==(AnyTraceTag const &) const = default;
};
struct VolumetricTag { // tr(.)/d * I
  bool operator==(VolumetricTag const &) const = default;
};
struct DeviatoricTag { // sym(.) - vol(.)
  bool operator==(DeviatoricTag const &) const = default;
};
struct HarmonicTag { // fully trace-free (all pairs)
  bool operator==(HarmonicTag const &) const = default;
};
struct PartialTraceTag { // remove/keep traces on selected pairs
  std::vector<std::pair<int, int>> pairs; // 1-based positions to contract
  bool operator==(PartialTraceTag const &) const = default;
};

// Bundle them (rank and dim are on the projector node)
struct tensor_space {
  std::variant<General, Symmetric, Skew, Young, Minor, Major, MinorMajor> perm;
  std::variant<AnyTraceTag, VolumetricTag, DeviatoricTag, HarmonicTag,
               PartialTraceTag>
      trace;
};

namespace detail {
// The name of each space tag, in the order of tensor_space's variants.
inline constexpr std::string_view tensor_space_perm_names[] = {
    "General", "Symmetric", "Skew", "Young", "Minor", "Major", "MinorMajor"};
inline constexpr std::string_view tensor_space_trace_names[] = {
    "AnyTraceTag", "VolumetricTag", "DeviatoricTag", "HarmonicTag",
    "PartialTraceTag"};
static_assert(std::size(tensor_space_perm_names) ==
              std::variant_size_v<decltype(tensor_space::perm)>);
static_assert(std::size(tensor_space_trace_names) ==
              std::variant_size_v<decltype(tensor_space::trace)>);
} // namespace detail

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

} // namespace numsim::cas

#endif // TENSOR_SPACE_H
