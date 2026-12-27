#ifndef NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H
#define NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <optional>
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
    auto const size = print.size();
    auto const digit = [&](std::size_t i) {
      return i < size && std::isdigit(static_cast<unsigned char>(print[i]));
    };
    auto const name = [&](std::size_t i) {
      auto const c = static_cast<unsigned char>(print[i]);
      return std::isalnum(c) != 0 || c == '_' || c == '.';
    };
    auto const digits_end = [&](std::size_t i) {
      while (digit(i))
        ++i;
      return i;
    };
    print_numbers out;
    for (std::size_t i = 0; i < size;) {
      // The digits of a name stay in the text.
      if (!digit(i) || (i > 0 && name(i - 1))) {
        out.text += print[i++];
        continue;
      }
      auto end = digits_end(i);
      // p/q is one number; p/0 and p/0.5 are a quotient.
      if (end < size && print[end] == '/' && digit(end + 1)) {
        auto const q_end = digits_end(end + 1);
        bool const zero = print.find_first_not_of('0', end + 1) >= q_end;
        if (!zero &&
            !(q_end < size && (print[q_end] == '.' || print[q_end] == 'e'))) {
          // (p/q) as a factor is one number; f(p/q) is a call.
          bool const wrapped = i > 0 && print[i - 1] == '(' && q_end < size &&
                               print[q_end] == ')' && !(i > 1 && name(i - 2));
          auto const from = wrapped ? i - 1 : i;
          auto const to = wrapped ? q_end + 1 : q_end;
          if (wrapped)
            out.text.pop_back();
          out.text += '#';
          out.numbers.push_back(print.substr(from, to - from));
          i = to;
          continue;
        }
      }
      if (end < size && print[end] == '.' && digit(end + 1))
        end = digits_end(end + 1);
      if (end < size && print[end] == 'e') {
        auto k = end + 1;
        if (k < size && (print[k] == '+' || print[k] == '-'))
          ++k;
        if (digit(k))
          end = digits_end(k);
      }
      out.text += '#';
      out.numbers.push_back(print.substr(i, end - i));
      i = end;
    }
    return out;
  }
};

// p/q in lowest terms, where p and q fit an integer; as written otherwise.
inline std::string reduced_fraction(std::string const &number) {
  auto const slash = number.find('/');
  auto const read =
      [](std::string const &digits) -> std::optional<unsigned long long> {
    if (digits.size() > 18)
      return std::nullopt;
    return std::stoull(digits);
  };
  auto const p = read(number.substr(0, slash)),
             q = read(number.substr(slash + 1));
  if (!p || !q || *q == 0)
    return number;
  auto const g = std::gcd(*p, *q);
  auto const out = std::to_string(*p / g);
  return *q == g ? out : out + "/" + std::to_string(*q / g);
}

// The exact value of a printed number, as "p" or "p/q" in lowest terms. A
// double counts by its binary value: 0.5 is 1/2, 0.1 is no tenth.
inline std::string exact_value(std::string number) {
  if (number.front() == '(')
    number = number.substr(1, number.size() - 2);
  if (number.find('/') != std::string::npos)
    return reduced_fraction(number);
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

// The value of a printed number as a double.
inline double approximate_value(std::string number) {
  if (number.front() == '(')
    number = number.substr(1, number.size() - 2);
  auto const slash = number.find('/');
  if (slash == std::string::npos)
    return std::strtod(number.c_str(), nullptr);
  return std::strtod(number.substr(0, slash).c_str(), nullptr) /
         std::strtod(number.substr(slash + 1).c_str(), nullptr);
}

// How far a rounding may move a number, relative to it. A fold rounds by
// half an ulp (1.1e-16), and a recipe of depth 3 holds a few folds: 1e-9
// leaves six orders of magnitude for error growth, and is far below the
// gap between two distinct numbers of the pools.
inline constexpr double rounding_bound = 1e-9;

// How the numbers of two prints compare. Where the prints are alike around
// them (aligned): whether a number has another exact value in the other
// print, and whether each such pair is within rounding. In any case:
// whether the two hold the same exact values, and whether the numbers are
// written in other kinds (3.0 against 3, 0.5 against 1/2), in any order.
struct number_comparison {
  bool aligned = false;
  bool values_differ = false;
  bool within_rounding = true;
  bool same_values = false;
  bool kinds_differ = false;

  static number_comparison of(std::string const &first,
                              std::string const &second) {
    auto const a = print_numbers::of(first), b = print_numbers::of(second);
    number_comparison out;
    out.aligned = a.text == b.text;
    for (std::size_t i = 0; out.aligned && i < a.numbers.size(); ++i) {
      if (exact_value(a.numbers[i]) == exact_value(b.numbers[i]))
        continue;
      out.values_differ = true;
      auto const u = approximate_value(a.numbers[i]),
                 v = approximate_value(b.numbers[i]);
      out.within_rounding =
          out.within_rounding &&
          std::abs(u - v) <=
              rounding_bound * std::max(std::abs(u), std::abs(v));
    }
    auto const sorted = [](std::vector<std::string> numbers, auto read) {
      for (auto &n : numbers)
        n = read(n);
      std::ranges::sort(numbers);
      return numbers;
    };
    auto const exact = [](std::string const &n) { return exact_value(n); };
    auto const written = [](std::string const &n) {
      return n.front() == '(' ? n.substr(1, n.size() - 2) : n;
    };
    out.same_values = sorted(a.numbers, exact) == sorted(b.numbers, exact);
    out.kinds_differ = sorted(a.numbers, written) != sorted(b.numbers, written);
    return out;
  }
};

// Two prints alike around their numbers, which differ only in the kind of
// equal numbers.
inline bool differ_in_number_kind_only(std::string const &first,
                                       std::string const &second) {
  auto const c = number_comparison::of(first, second);
  return c.aligned && !c.values_differ && c.kinds_differ;
}

} // namespace numsim::cas::sweep

#endif // NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H
