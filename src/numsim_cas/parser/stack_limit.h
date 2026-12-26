#ifndef NUMSIM_CAS_PARSER_STACK_LIMIT_H
#define NUMSIM_CAS_PARSER_STACK_LIMIT_H

// The parser's view of the thread stack. SRC-PRIVATE header.

#include <cstddef>
#include <cstdint>

namespace numsim::cas::parser::stack {

/// An address in the caller's stack frame; the stack grows downwards.
[[nodiscard]] std::uintptr_t position() noexcept;

/// The address `reserve` bytes above the end of the current thread's stack,
/// or 0 if the end is unknown: on a platform that does not report it, or
/// when the caller runs on another stack than the thread's own (a fiber).
[[nodiscard]] std::uintptr_t floor(std::size_t reserve) noexcept;

} // namespace numsim::cas::parser::stack

#endif // NUMSIM_CAS_PARSER_STACK_LIMIT_H
