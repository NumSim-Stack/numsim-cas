#ifndef NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H
#define NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <regex>
#include <string>
#include <vector>

namespace numsim::cas::sweep {

// Whether a print keeps a double 0 of a sum or a double 1 of a product or
// power, which the policy of #772 drops whatever its neighbour: a
// difference in such a print is no difference of number kind alone.
inline bool keeps_a_double_identity(std::string const &print) {
  static const std::regex identity{
      R"((^|[(,+\-*/])0\.0[+\-]|[+\-]0\.0($|[^\d.e])|)"
      R"((^|[(,+*/])1\.0[*/]|[*/]1\.0($|[^\d.e])|,1\.0\))"};
  return std::regex_search(print, identity);
}

// A print cut into its numbers and the text between them, where each
// number stands as '#'. Signs stay in the text.
struct print_numbers {
  std::string text;
  std::vector<std::string> numbers;

  static print_numbers of(std::string const &print) {
    // p/q, a double, an integer; not the digits of a name.
    static const std::regex number{
        R"(\d+/\d+(?![\d.])|\d+(\.\d+)?(e[+-]?\d+)?)"};
    print_numbers out;
    std::size_t last = 0;
    auto const name = [&](std::size_t i) {
      auto const c = static_cast<unsigned char>(print[i]);
      return std::isalnum(c) != 0 || c == '_' || c == '.';
    };
    for (std::sregex_iterator it{print.begin(), print.end(), number}, end;
         it != end; ++it) {
      auto at = static_cast<std::size_t>(it->position());
      auto size = it->str().size();
      if (at > 0 && name(at - 1))
        continue;
      // (p/q) as a factor is one number; f(p/q) is a call.
      if (it->str().find('/') != std::string::npos && at > 0 &&
          print[at - 1] == '(' && at + size < print.size() &&
          print[at + size] == ')' && !(at > 1 && name(at - 2))) {
        --at;
        size += 2;
      }
      out.text += print.substr(last, at - last) + "#";
      out.numbers.push_back(print.substr(at, size));
      last = at + size;
    }
    out.text += print.substr(last);
    return out;
  }
};

// The exact value of a printed number, as "p" or "p/q" in lowest terms. A
// double counts by its binary value: 0.5 is 1/2, 0.1 is no tenth.
inline std::string exact_value(std::string number) {
  if (number.front() == '(')
    number = number.substr(1, number.size() - 2);
  if (number.find_first_of(".e") == std::string::npos)
    return number;
  double d = std::strtod(number.c_str(), nullptr);
  if (!std::isfinite(d))
    return number;
  // Doubling is exact: d * 2^k is the integer numerator over 2^k.
  int k = 0;
  for (; d != std::floor(d); ++k)
    d *= 2;
  char buffer[1100];
  std::snprintf(buffer, sizeof buffer, "%.0f", d);
  std::string out = buffer;
  if (k == 0)
    return out;
  if (k > 1000)
    return out + "/2^" + std::to_string(k);
  std::snprintf(buffer, sizeof buffer, "%.0f", std::ldexp(1.0, k));
  return out + "/" + buffer;
}

// How the numbers of two prints compare, where the prints are alike around
// them: whether a number has another value in the other print, and whether
// the numbers are written in other kinds (3.0 against 3, 0.5 against 1/2).
struct number_comparison {
  bool aligned = false;
  bool values_differ = false;
  bool kinds_differ = false;

  static number_comparison of(std::string const &first,
                              std::string const &second) {
    auto a = print_numbers::of(first), b = print_numbers::of(second);
    number_comparison out;
    out.aligned = a.text == b.text;
    if (!out.aligned)
      return out;
    for (std::size_t i = 0; i < a.numbers.size(); ++i)
      out.values_differ = out.values_differ || exact_value(a.numbers[i]) !=
                                                   exact_value(b.numbers[i]);
    // As written, in any order: factors that only swap places are no kind.
    auto const written = [](std::vector<std::string> numbers) {
      for (auto &n : numbers)
        if (n.front() == '(')
          n = n.substr(1, n.size() - 2);
      std::ranges::sort(numbers);
      return numbers;
    };
    out.kinds_differ = written(a.numbers) != written(b.numbers);
    return out;
  }
};

// Two prints that differ only in the kind of equal numbers.
inline bool differ_in_number_kind_only(std::string const &first,
                                       std::string const &second) {
  auto const c = number_comparison::of(first, second);
  return c.aligned && !c.values_differ && c.kinds_differ;
}

} // namespace numsim::cas::sweep

#endif // NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H
