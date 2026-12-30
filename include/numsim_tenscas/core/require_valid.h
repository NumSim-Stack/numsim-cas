#ifndef REQUIRE_VALID_H
#define REQUIRE_VALID_H

#include <numsim_tenscas/core/tenscas_error.h>
#include <string>

namespace numsim::tenscas {

// Entry-point guard: a public operation must reject an invalid holder
// instead of producing a plausible result from nothing.
template <typename... Holders>
requires(sizeof...(Holders) > 0)
constexpr void require_valid(char const *where, Holders const &...hs) {
  if (!(hs.is_valid() && ...))
    throw invalid_expression_error(std::string(where) +
                                   ": invalid (null) expression");
}

} // namespace numsim::tenscas

#endif // REQUIRE_VALID_H
