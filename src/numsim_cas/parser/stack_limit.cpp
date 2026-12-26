#include "stack_limit.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#elif defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#endif

namespace numsim::cas::parser::stack {

namespace {

// [low, high) of the current thread's stack; empty if unknown.
struct stack_range {
  std::uintptr_t low = 0;
  std::uintptr_t high = 0;
};

stack_range query_stack_range() noexcept {
#if defined(_WIN32)
  ULONG_PTR low = 0;
  ULONG_PTR high = 0;
  GetCurrentThreadStackLimits(&low, &high);
  return {static_cast<std::uintptr_t>(low), static_cast<std::uintptr_t>(high)};
#elif defined(__APPLE__)
  pthread_t const self = pthread_self();
  auto const high =
      reinterpret_cast<std::uintptr_t>(pthread_get_stackaddr_np(self));
  return {high - pthread_get_stacksize_np(self), high};
#elif defined(__linux__)
  pthread_attr_t attr;
  if (pthread_getattr_np(pthread_self(), &attr) != 0)
    return {};
  void *addr = nullptr;
  std::size_t size = 0;
  int const rc = pthread_attr_getstack(&attr, &addr, &size);
  pthread_attr_destroy(&attr);
  if (rc != 0)
    return {};
  auto const low = reinterpret_cast<std::uintptr_t>(addr);
  return {low, low + size};
#else
  return {};
#endif
}

} // namespace

std::uintptr_t position() noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  return reinterpret_cast<std::uintptr_t>(_AddressOfReturnAddress());
#else
  return reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
#endif
}

std::uintptr_t floor(std::size_t reserve) noexcept {
  // Queried once per thread: on Linux the main thread's stack is read from
  // /proc, too slow for every parse.
  thread_local stack_range const range = query_stack_range();
  std::uintptr_t const here = position();
  if (here <= range.low || here >= range.high)
    return 0;
  return range.low + reserve;
}

} // namespace numsim::cas::parser::stack
