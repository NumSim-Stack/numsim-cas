#ifndef NUMSIM_TENSCAS_NUMBER_TEXT_H
#define NUMSIM_TENSCAS_NUMBER_TEXT_H

#include <array>
#include <charconv>
#include <concepts>
#include <string>

namespace numsim::tenscas::detail {

/// The decimal digits of an integer. A printer inserts this text instead of
/// the integer, so the stream's locale and format flags cannot change it.
template <std::integral T> [[nodiscard]] std::string integer_string(T value) {
  std::array<char, 24> buf{};
  auto const [end, ec] =
      std::to_chars(buf.data(), buf.data() + buf.size(), value);
  return std::string(buf.data(), end);
}

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_NUMBER_TEXT_H
