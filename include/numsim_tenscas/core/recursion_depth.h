#ifndef RECURSION_DEPTH_H
#define RECURSION_DEPTH_H

#include <cstddef>

namespace numsim::tenscas::detail {

// Lets a recursive visitor tell its outermost call, the public entry point,
// from the calls it makes on itself.
class recursion_depth {
public:
  class scope {
  public:
    explicit scope(std::size_t &depth) noexcept : m_depth(depth) { ++m_depth; }
    scope(scope const &) = delete;
    scope &operator=(scope const &) = delete;
    ~scope() { --m_depth; }

  private:
    std::size_t &m_depth;
  };

  [[nodiscard]] bool outermost() const noexcept { return m_depth == 0; }
  [[nodiscard]] scope enter() noexcept { return scope{m_depth}; }

private:
  std::size_t m_depth{0};
};

} // namespace numsim::tenscas::detail

#endif // RECURSION_DEPTH_H
