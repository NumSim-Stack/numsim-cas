#include <numsim_cas/scalar/scalar_rounding.h>

#include <numsim_cas/core/any_number.h>
#include <numsim_cas/core/operators.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_operators.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <unordered_map>
#include <utility>
#include <variant>

namespace numsim::cas {

namespace {

using limits = std::numeric_limits<double>;
using traits = domain_traits<scalar_expression>;

// Products below this can lose bits to underflow.
constexpr double safe_min = limits::min() / limits::epsilon();

bool is_inexact(scalar_number const &value) {
  return std::holds_alternative<double>(value.raw());
}

bool is_underflowed(scalar_number const &value) {
  auto const *d = std::get_if<double>(&value.raw());
  return d != nullptr && std::abs(*d) < limits::min();
}

double to_double(scalar_number const &value) {
  if (auto const *i = std::get_if<std::int64_t>(&value.raw()))
    return static_cast<double>(*i);
  if (auto const *r = std::get_if<rational_t>(&value.raw()))
    return static_cast<double>(r->num) / static_cast<double>(r->den);
  if (auto const *d = std::get_if<double>(&value.raw()))
    return *d;
  return limits::quiet_NaN();
}

// Whether arithmetic converts the value to double without rounding.
bool converts_exactly(scalar_number const &value) {
  if (auto const *i = std::get_if<std::int64_t>(&value.raw())) {
    constexpr std::int64_t limit = std::int64_t{1} << limits::digits;
    return *i >= -limit && *i <= limit;
  }
  return is_inexact(value);
}

double add_error(scalar_number const &a, scalar_number const &b) {
  auto const sum = a + b;
  if (!is_inexact(sum))
    return 0;
  double const x = to_double(a);
  double const y = to_double(b);
  double const s = to_double(sum);
  if (!converts_exactly(a) || !converts_exactly(b))
    return 2 * limits::epsilon() * (std::abs(x) + std::abs(y));
  // TwoSum: the exact rounding error of x + y
  double const t = s - x;
  return (x - (s - t)) + (y - t) == 0 ? 0 : limits::epsilon() * std::abs(s);
}

double multiply_error(scalar_number const &a, scalar_number const &b) {
  auto const product = a * b;
  if (!is_inexact(product))
    return 0;
  double const x = to_double(a);
  double const y = to_double(b);
  double const p = to_double(product);
  if (x == 0 || y == 0)
    return 0;
  if (converts_exactly(a) && converts_exactly(b) && std::abs(p) >= safe_min &&
      std::fma(x, y, -p) == 0)
    return 0;
  return 4 * limits::epsilon() * std::abs(p) +
         (std::abs(p) < safe_min ? safe_min : 0);
}

bool loses_literals(rounded_expr const &a, rounded_expr const &b,
                    expression_holder<scalar_expression> const &result) {
  bool const inexact =
      any_number(a.expr, is_inexact) || any_number(b.expr, is_inexact);
  bool const underflowed =
      any_number(a.expr, is_underflowed) || any_number(b.expr, is_underflowed);
  return (!inexact && any_number(result, is_inexact)) ||
         (!underflowed && any_number(result, is_underflowed));
}

bool either_unreliable(rounded_expr const &a, rounded_expr const &b) {
  return !is_sign_reliable(a) || !is_sign_reliable(b);
}

using monomial_map = std::unordered_map<std::size_t, scalar_number>;

// Numeric coefficients keyed by the rest of the term. Hashes leave the
// coefficient out; a collision only makes the caller more careful.
void collect(expression_holder<scalar_expression> const &e, bool negative,
             monomial_map &out) {
  auto const insert = [&](std::size_t key, scalar_number value) {
    value = negative ? -value : value;
    auto const [pos, fresh] = out.try_emplace(key, value);
    if (!fresh)
      pos->second = pos->second + value;
  };
  if (auto const number = traits::try_numeric(e)) {
    insert(0, *number);
  } else if (is_same<scalar_negative>(e)) {
    collect(e.get<scalar_negative>().expr(), !negative, out);
  } else if (is_same<scalar_add>(e)) {
    auto const &sum = e.get<scalar_add>();
    if (sum.coeff().is_valid())
      collect(sum.coeff(), negative, out);
    for (auto const &term : sum.symbol_map() | std::views::values)
      collect(term, negative, out);
  } else if (is_same<scalar_mul>(e)) {
    auto const &product = e.get<scalar_mul>();
    auto const number = product.coeff().is_valid()
                            ? traits::try_numeric(product.coeff())
                            : std::optional(scalar_number{1});
    auto const &factors = product.symbol_map();
    auto const key = factors.size() == 1
                         ? factors.begin()->second.get().hash_value()
                         : e.get().hash_value();
    insert(key, number.value_or(scalar_number{1}));
  } else {
    insert(e.get().hash_value(), scalar_number{1});
  }
}

struct like_terms {
  bool rounded{false};   // some sum of like terms rounds
  bool cancelled{false}; // some sum of like terms leaves next to nothing
};

like_terms compare_like_terms(expression_holder<scalar_expression> const &a,
                              expression_holder<scalar_expression> const &b) {
  monomial_map lhs;
  monomial_map rhs;
  collect(a, false, lhs);
  collect(b, false, rhs);
  like_terms result;
  for (auto const &[key, x] : lhs) {
    auto const pos = rhs.find(key);
    if (pos == rhs.end())
      continue;
    auto const &y = pos->second;
    result.rounded |= add_error(x, y) != 0;
    result.cancelled |=
        std::abs(to_double(x + y)) <=
        1e-12 * std::max(std::abs(to_double(x)), std::abs(to_double(y)));
  }
  return result;
}

bool product_rounds(expression_holder<scalar_expression> const &a,
                    expression_holder<scalar_expression> const &b) {
  monomial_map lhs;
  monomial_map rhs;
  collect(a, false, lhs);
  collect(b, false, rhs);
  return std::ranges::any_of(lhs | std::views::values, [&](auto const &x) {
    return std::ranges::any_of(rhs | std::views::values, [&](auto const &y) {
      return multiply_error(x, y) != 0;
    });
  });
}

// value is a.expr + b.expr, in the form the caller computed it.
rounded_expr sum(rounded_expr const &a, rounded_expr const &b,
                 expression_holder<scalar_expression> value) {
  rounded_expr result{std::move(value)};
  auto const x = traits::try_numeric(a.expr);
  auto const y = traits::try_numeric(b.expr);
  if (x && y) {
    result.error = a.error + b.error + add_error(*x, *y);
    return result;
  }
  auto const terms = compare_like_terms(a.expr, b.expr);
  result.rounded =
      a.rounded || b.rounded || a.error != 0 || b.error != 0 || terms.rounded;
  result.unreliable = either_unreliable(a, b) ||
                      loses_literals(a, b, result.expr) ||
                      (result.rounded && terms.cancelled);
  return result;
}

} // namespace

rounded_expr add(rounded_expr const &a, rounded_expr const &b) {
  return sum(a, b, a.expr + b.expr);
}

rounded_expr subtract(rounded_expr const &a, rounded_expr const &b) {
  return sum(a, negate(b), a.expr - b.expr);
}

rounded_expr multiply(rounded_expr const &a, rounded_expr const &b) {
  rounded_expr result{a.expr * b.expr};
  auto const x = traits::try_numeric(a.expr);
  auto const y = traits::try_numeric(b.expr);
  if (x && y) {
    result.error = std::abs(to_double(*x)) * b.error +
                   std::abs(to_double(*y)) * a.error + a.error * b.error +
                   multiply_error(*x, *y);
    return result;
  }
  bool const exact_zero = (x == scalar_number{0} && a.error == 0) ||
                          (y == scalar_number{0} && b.error == 0);
  result.rounded = a.rounded || b.rounded || a.error != 0 || b.error != 0 ||
                   product_rounds(a.expr, b.expr);
  result.unreliable = !exact_zero && (either_unreliable(a, b) ||
                                      loses_literals(a, b, result.expr));
  return result;
}

rounded_expr negate(rounded_expr const &a) {
  return {-a.expr, a.error, a.rounded, a.unreliable};
}

bool is_sign_reliable(rounded_expr const &a) {
  if (a.unreliable)
    return false;
  auto const value = traits::try_numeric(a.expr);
  // written so that a NaN bound is not reliable
  return !value || a.error == 0 || std::abs(to_double(*value)) > 8 * a.error;
}

} // namespace numsim::cas
