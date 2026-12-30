#ifndef NUMSIM_TENSCAS_ISOTROPIC_KIND_H
#define NUMSIM_TENSCAS_ISOTROPIC_KIND_H

#include <string_view>

namespace numsim::tenscas {

// Which scalar function an isotropic tensor function applies to the
// eigenvalues (#227): f(A) = Σ f(λ_i) E_i.
// The values are hash inputs: fixed, so reordering the enumerators keeps every
// hash.
enum class isotropic_kind { log = 0, exp = 1, sqrt = 2 };

[[nodiscard]] constexpr std::string_view name(isotropic_kind k) noexcept {
  switch (k) {
  case isotropic_kind::log:
    return "log";
  case isotropic_kind::exp:
    return "exp";
  case isotropic_kind::sqrt:
    return "sqrt";
  }
  return "?";
}

} // namespace numsim::tenscas

#endif // NUMSIM_TENSCAS_ISOTROPIC_KIND_H
