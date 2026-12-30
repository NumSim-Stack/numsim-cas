#ifndef HASH_FUNCTIONS_H
#define HASH_FUNCTIONS_H

#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace numsim::tenscas {

// 64 bit on every platform, so hashes (and the container order they key)
// agree between targets; std::size_t is 32 bit on some of them.
using hash_t = std::uint64_t;

// Helper function for combining hashes
template <typename T> inline void hash_combine(hash_t &seed, const T &value) {
  seed ^= static_cast<hash_t>(value) + static_cast<hash_t>(0x9e3779b9) +
          (seed << 6) + (seed >> 2);
}

// Doubles hash by bit pattern: the generic static_cast is UB for negative
// values and collapses all fractions in (0,1) onto 0 (#361).
inline void hash_combine(hash_t &seed, double value) {
  if (value == 0.0)
    value = 0.0; // normalize -0.0
  // A NaN's sign and payload differ between targets (0/0 is negative on x86).
  if (std::isnan(value))
    value = std::numeric_limits<double>::quiet_NaN();
  hash_combine(seed, std::bit_cast<std::uint64_t>(value));
}

inline void hash_combine(hash_t &seed, float value) {
  hash_combine(seed, static_cast<double>(value));
}

inline void hash_combine(hash_t &seed, const std::string &value) {
  // Bytes as unsigned char: char is signed on some targets, unsigned on others.
  for (const auto &c : value) {
    hash_combine(seed, static_cast<unsigned char>(c));
  }
}
template <typename T>
inline void hash_combine(hash_t &seed, const std::complex<T> &value) {
  hash_combine(seed, value.real());
  hash_combine(seed, value.imag());
}

template <typename T>
inline void hash_combine(hash_t &seed, const std::vector<T> &value) {
  for (const auto &c : value) {
    hash_combine(seed, c);
  }
}

} // namespace numsim::tenscas

#endif // HASH_FUNCTIONS_H
