#ifndef FUZZYPORTABLERANDOM_H
#define FUZZYPORTABLERANDOM_H

// Draws for the fuzzers that depend only on std::mt19937's specified output.

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace numsim::tenscas {
namespace fuzzy_detail {

// ===========================================================================
// Portable draws. The standard distributions and std::shuffle are free to
// consume the engine differently per library, so a seed would name a
// different expression on libc++ and MSVC. mt19937's own output sequence is
// specified, and everything below is integer or IEEE arithmetic on it.
// ===========================================================================
template <typename T> class uniform_int {
public:
  uniform_int(T lo, T hi) : m_lo(lo), m_range(range_of(lo, hi)) {}

  template <typename Gen> T operator()(Gen &g) const {
    std::uint64_t r;
    if (m_range == 0) { // the full 64-bit range
      r = (std::uint64_t{g()} << 32) | g();
      return static_cast<T>(static_cast<std::uint64_t>(m_lo) + r);
    }
    if (m_range <= 0x100000000ull) {
      // Rejection on the 32-bit output keeps the draw unbiased.
      std::uint64_t const limit = 0x100000000ull - 0x100000000ull % m_range;
      do {
        r = g();
      } while (r >= limit);
    } else {
      std::uint64_t const limit =
          ~std::uint64_t{0} - (~std::uint64_t{0} % m_range + 1) % m_range;
      do {
        r = (std::uint64_t{g()} << 32) | g();
      } while (r > limit);
    }
    return static_cast<T>(static_cast<std::uint64_t>(m_lo) + r % m_range);
  }

private:
  // number of values; 0 encodes all 2^64
  static std::uint64_t range_of(T lo, T hi) {
    return static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo) + 1;
  }
  T m_lo;
  std::uint64_t m_range;
};

class uniform_real {
public:
  uniform_real(double lo, double hi) : m_lo(lo), m_hi(hi) {}
  template <typename Gen> double operator()(Gen &g) const {
    // 53 random bits, exactly representable
    std::uint64_t const a = g() >> 5;
    std::uint64_t const b = g() >> 6;
    double const u =
        (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) /
        9007199254740992.0;
    return m_lo + (m_hi - m_lo) * u;
  }

private:
  double m_lo, m_hi;
};

// Irwin-Hall approximation (sum of 12 uniforms) of a standard normal:
// only + and *, so it is identical on every platform.
class approx_normal {
public:
  template <typename Gen> double operator()(Gen &g) const {
    uniform_real u(0.0, 1.0);
    double sum = 0;
    for (int i = 0; i < 12; ++i)
      sum += u(g);
    return sum - 6.0;
  }
};

template <typename It, typename Gen>
void portable_shuffle(It first, It last, Gen &g) {
  auto const n = static_cast<std::size_t>(last - first);
  for (std::size_t i = n; i > 1; --i) {
    auto const j = uniform_int<std::size_t>(0, i - 1)(g);
    std::swap(first[i - 1], first[j]);
  }
}

// Index drawn with probability proportional to its weight.
template <typename Gen> int weighted_pick(std::vector<int> const &w, Gen &g) {
  std::size_t total = 0;
  for (int x : w)
    total += static_cast<std::size_t>(x);
  auto r = uniform_int<std::size_t>(0, total - 1)(g);
  for (std::size_t i = 0; i < w.size(); ++i) {
    if (r < static_cast<std::size_t>(w[i]))
      return static_cast<int>(i);
    r -= static_cast<std::size_t>(w[i]);
  }
  return static_cast<int>(w.size() - 1);
}

} // namespace fuzzy_detail
} // namespace numsim::tenscas

#endif // FUZZYPORTABLERANDOM_H
