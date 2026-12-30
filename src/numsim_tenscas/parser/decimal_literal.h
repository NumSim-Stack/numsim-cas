#ifndef NUMSIM_TENSCAS_PARSER_DECIMAL_LITERAL_H
#define NUMSIM_TENSCAS_PARSER_DECIMAL_LITERAL_H

// SRC-PRIVATE header: reading a decimal literal as a double.

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <locale.h>
#include <string>
#include <string_view>
#include <system_error>

#if defined(__APPLE__)
#include <xlocale.h>
#endif

namespace numsim::tenscas::parser::decimal {

// Matches -?digits[.digits][(e|E)[+-]digits] with a digit in the mantissa,
// and reports whether the mantissa has a nonzero digit.
inline bool is_decimal_syntax(std::string_view text, bool &nonzero) {
  std::size_t i = 0;
  auto const digits = [&](bool mantissa) {
    std::size_t const begin = i;
    for (; i < text.size() && text[i] >= '0' && text[i] <= '9'; ++i) {
      nonzero = nonzero || (mantissa && text[i] != '0');
    }
    return i - begin;
  };
  auto const accept = [&](char a, char b) {
    bool const found = i < text.size() && (text[i] == a || text[i] == b);
    i += found ? 1 : 0;
    return found;
  };
  nonzero = false;
  accept('-', '-');
  std::size_t mantissa = digits(true);
  if (accept('.', '.')) {
    mantissa += digits(true);
  }
  if (mantissa == 0) {
    return false;
  }
  if (accept('e', 'E')) {
    accept('+', '-');
    if (digits(false) == 0) {
      return false;
    }
  }
  return i == text.size();
}

// For libraries without floating-point std::from_chars: strtod in the "C"
// locale, with the same errors. `value` is written only on success.
inline std::errc parse_decimal_fallback(std::string_view text, double &value) {
  bool nonzero = false;
  if (!is_decimal_syntax(text, nonzero)) {
    return std::errc::invalid_argument;
  }
  std::string const buffer(text);
#if defined(_WIN32)
  static _locale_t const c_locale = _create_locale(LC_ALL, "C");
  double const result = _strtod_l(buffer.c_str(), nullptr, c_locale);
#else
  static locale_t const c_locale = newlocale(LC_ALL_MASK, "C", locale_t{});
  double const result = strtod_l(buffer.c_str(), nullptr, c_locale);
#endif
  // Overflow, or a nonzero literal rounding to zero; subnormals are in range.
  if (std::isinf(result) || (result == 0.0 && nonzero)) {
    return std::errc::result_out_of_range;
  }
  value = result;
  return std::errc{};
}

// The whole of `text` as the nearest double. `value` is written only on
// success.
inline std::errc parse_decimal(std::string_view text, double &value) {
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  double result = 0.0;
  auto const *last = text.data() + text.size();
  auto const [ptr, ec] = std::from_chars(text.data(), last, result);
  if (ptr != last) {
    return std::errc::invalid_argument;
  }
  if (ec == std::errc{}) {
    value = result;
  }
  return ec;
#else
  return parse_decimal_fallback(text, value);
#endif
}

} // namespace numsim::tenscas::parser::decimal

#endif // NUMSIM_TENSCAS_PARSER_DECIMAL_LITERAL_H
