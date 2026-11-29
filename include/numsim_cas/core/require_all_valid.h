#ifndef REQUIRE_ALL_VALID_H
#define REQUIRE_ALL_VALID_H

#include <numsim_cas/core/cas_error.h>
#include <string>

namespace numsim::cas::detail {

// Factories and nodes take holders by value or reference; a null holder is a
// caller error and must be reported in every build, not only where assert
// fires.
template <typename... Holders>
inline void require_all_valid(char const *op, Holders const &...args) {
  if (!(args.is_valid() && ...))
    throw invalid_expression_error(
        std::string(op) + ": argument is an invalid (null) expression");
}

} // namespace numsim::cas::detail

#endif // REQUIRE_ALL_VALID_H
