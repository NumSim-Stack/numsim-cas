#ifndef NUMSIM_TENSCAS_EXPRESSION_DEPTH_H
#define NUMSIM_TENSCAS_EXPRESSION_DEPTH_H

#include <cstddef>
#include <string>

namespace numsim::tenscas {

/// The nesting depth a new expression node may reach unless changed: safe
/// on a 512 KB thread stack for every library operation.
inline constexpr std::size_t default_max_expression_depth = 256;

/// The nesting depth a new node may reach. A symbol or number has depth 0,
/// a node one more than its deepest operand. Building a deeper node throws
/// depth_limit_error; the parser rejects deeper input with a parse_error.
[[nodiscard]] std::size_t max_expression_depth() noexcept;

/// Sets max_expression_depth() for nodes built from now on, in all threads.
/// Each level costs stack in every recursive operation: raise it only with
/// threads of a matching stack size. Throws invalid_expression_error for 0 or
/// a value above 2^32 - 2.
void set_max_expression_depth(std::size_t depth);

namespace detail {
// The text of depth_limit_error, shared by the parser.
[[nodiscard]] std::string depth_limit_message(std::size_t limit);
[[noreturn]] void throw_depth_limit_error();
} // namespace detail

} // namespace numsim::tenscas

#endif // NUMSIM_TENSCAS_EXPRESSION_DEPTH_H
