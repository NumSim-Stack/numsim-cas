#ifndef SWEEP_ZERO_PRODUCT_H
#define SWEEP_ZERO_PRODUCT_H

#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>

namespace numsim::tenscas::sweep {

// Whether the print of a built expression shows a zero beside a factor or as
// an operand: a number 0 or 0.0 times or over something (0*log(x), 0/x), or
// a zero tensor that is not the whole expression. The NaN tensor
// nan*zero_tensor(d,r) and a function of the zero tensor alone, such as
// exp(zero_tensor(d,r)), are not zero products.
[[nodiscard]] inline bool shows_zero_product(std::string_view print) {
  auto const starts_token = [&](std::size_t at) {
    if (at == 0)
      return true;
    // after a slash it is a divisor, a pole and no zero factor: x/0/y
    auto const before = static_cast<unsigned char>(print[at - 1]);
    return !(std::isalnum(before) || before == '.' || before == '_' ||
             before == '/');
  };
  for (std::size_t i = 0; i < print.size(); ++i) {
    if (print[i] != '0' || !starts_token(i))
      continue;
    auto end = i + 1;
    if (print.substr(end, 2) == ".0")
      end += 2;
    if (end < print.size() && (print[end] == '*' || print[end] == '/'))
      return true;
  }
  constexpr std::string_view zero = "zero_tensor(";
  for (auto at = print.find(zero); at != std::string_view::npos;
       at = print.find(zero, at + 1)) {
    auto const close = print.find(')', at);
    bool const alone_inside =
        at > 0 && print[at - 1] == '(' && close + 1 < print.size() &&
        print[close + 1] == ')' && at >= 2 &&
        std::isalpha(static_cast<unsigned char>(print[at - 2]));
    bool const whole = at == 0 && close + 1 == print.size();
    bool const nan_tensor =
        at >= 4 && print.substr(at - 4, 4) == "nan*" && starts_token(at - 4) &&
        (close + 1 == print.size() ||
         (print[close + 1] != '*' && print[close + 1] != '/'));
    if (!whole && !alone_inside && !nan_tensor)
      return true;
  }
  return false;
}

} // namespace numsim::tenscas::sweep

#endif // SWEEP_ZERO_PRODUCT_H
