#include <numsim_cas/scalar/scalar_solve.h>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <ranges>
#include <utility>
#include <variant>

namespace numsim::cas {

polynomial_solver::polynomial_solver(expr_holder_t const &expr,
                                     expr_holder_t const &x)
    : m_expr(expr), m_x(x) {}

void polynomial_solver::merge_into(poly_map &pm, long long degree,
                                   expr_holder_t const &coeff) {
  auto it = pm.find(degree);
  if (it == pm.end()) {
    pm[degree] = coeff;
  } else {
    it->second = it->second + coeff;
  }
}

polynomial_solver::poly_map polynomial_solver::negate_poly(poly_map const &pm) {
  poly_map result;
  for (auto const &[deg, coeff] : pm) {
    result[deg] = -coeff;
  }
  return result;
}

std::optional<polynomial_solver::poly_map>
polynomial_solver::multiply_poly(poly_map const &a, poly_map const &b) {
  poly_map result;
  for (auto const &[da, ca] : a) {
    for (auto const &[db, cb] : b) {
      if (da > std::numeric_limits<long long>::max() - db)
        return std::nullopt;
      merge_into(result, da + db, ca * cb);
    }
  }
  return result;
}

polynomial_solver::poly_map polynomial_solver::add_poly(poly_map const &a,
                                                        poly_map const &b) {
  poly_map result = a;
  for (auto const &[deg, coeff] : b) {
    merge_into(result, deg, coeff);
  }
  return result;
}

bool polynomial_solver::is_numeric_zero(expr_holder_t const &expr) {
  auto val = domain_traits<scalar_expression>::try_numeric(expr);
  return val && *val == scalar_number{0};
}

std::optional<polynomial_solver::poly_map>
polynomial_solver::classify_term(expr_holder_t const &expr) const {
  // If expr doesn't contain x, it's a degree-0 constant.
  if (!contains_expression(expr, m_x)) {
    return poly_map{{0, expr}};
  }

  // If expr IS x, it's degree 1 with coefficient 1.
  if (expr == m_x) {
    return poly_map{{1, get_scalar_one()}};
  }

  // pow(base, exp)
  if (is_same<scalar_pow>(expr)) {
    auto const &p = expr.get<scalar_pow>();
    auto const &base = p.expr_lhs();
    auto const &exp = p.expr_rhs();

    // Only handle pow(x, integer_constant) where base is exactly x
    if (base == m_x) {
      auto n = try_int_constant(exp);
      if (n && *n >= 0) {
        return poly_map{{*n, get_scalar_one()}};
      }
    }
    // pow(f(x), n) where f(x) is not just x: not supported
    return std::nullopt;
  }

  // scalar_negative(inner)
  if (is_same<scalar_negative>(expr)) {
    auto const &neg = expr.get<scalar_negative>();
    auto inner = classify_term(neg.expr());
    if (!inner)
      return std::nullopt;
    return negate_poly(*inner);
  }

  // scalar_add: coeff + sum of children
  if (is_same<scalar_add>(expr)) {
    auto const &add = expr.get<scalar_add>();
    poly_map result;

    // Start with the numeric coefficient (if any)
    if (add.coeff().is_valid()) {
      result[0] = add.coeff();
    }

    // Add each child's polynomial map
    for (auto const &child : add.symbol_map() | std::views::values) {
      auto child_poly = classify_term(child);
      if (!child_poly)
        return std::nullopt;
      result = add_poly(result, *child_poly);
    }
    return result;
  }

  // scalar_mul: coeff * product of children
  if (is_same<scalar_mul>(expr)) {
    auto const &mul = expr.get<scalar_mul>();

    // Start with the numeric coefficient
    poly_map result;
    if (mul.coeff().is_valid()) {
      result[0] = mul.coeff();
    } else {
      result[0] = get_scalar_one();
    }

    // Multiply by each child's polynomial map
    for (auto const &child : mul.symbol_map() | std::views::values) {
      auto child_poly = classify_term(child);
      if (!child_poly)
        return std::nullopt;
      auto product = multiply_poly(result, *child_poly);
      if (!product)
        return std::nullopt;
      result = std::move(*product);
    }
    return result;
  }

  // scalar_named_expression: unwrap and recurse
  if (is_same<scalar_named_expression>(expr)) {
    auto const &named = expr.get<scalar_named_expression>();
    return classify_term(named.expr());
  }

  // Transcendental functions containing x: not polynomial
  // (sin, cos, tan, asin, acos, atan, sqrt, log, exp, sign, abs)
  return std::nullopt;
}

std::optional<polynomial_solver::poly_map>
polynomial_solver::polynomial_coefficients() const {
  return classify_term(m_expr);
}

namespace {

using scalar_holder_t = expression_holder<scalar_expression>;

bool is_inexact(scalar_number const &value) {
  return std::holds_alternative<double>(value.raw());
}

bool is_zero(scalar_holder_t const &e) {
  return domain_traits<scalar_expression>::try_numeric(e) == scalar_number{0};
}

// A product of literals that left the normal range, kept as a coefficient.
bool is_underflowed(scalar_number const &value) {
  auto const *d = std::get_if<double>(&value.raw());
  return d != nullptr && std::abs(*d) < std::numeric_limits<double>::min();
}

double magnitude(scalar_number const &value) {
  if (auto const *i = std::get_if<std::int64_t>(&value.raw()))
    return std::abs(static_cast<double>(*i));
  if (auto const *r = std::get_if<rational_t>(&value.raw()))
    return std::abs(static_cast<double>(r->num) / static_cast<double>(r->den));
  if (auto const *d = std::get_if<double>(&value.raw()))
    return std::abs(*d);
  return std::numeric_limits<double>::quiet_NaN();
}

// Whether rounding or underflow could have changed the sign of b^2 - 4ac.
bool is_sign_reliable(scalar_holder_t const &a, scalar_holder_t const &b,
                      scalar_holder_t const &c, scalar_holder_t const &b_sq,
                      scalar_holder_t const &four_ac,
                      scalar_holder_t const &disc) {
  using traits = domain_traits<scalar_expression>;
  bool const exact = !any_number(a, is_inexact) && !any_number(b, is_inexact) &&
                     !any_number(c, is_inexact);
  auto const lhs = traits::try_numeric(b_sq);
  auto const rhs = traits::try_numeric(four_ac);
  auto const value = traits::try_numeric(disc);
  if (!lhs || !rhs || !value) {
    for (auto const &term : {b_sq, four_ac})
      if (any_number(term, is_underflowed) ||
          (exact && any_number(term, is_inexact)))
        return false;
    return (!is_zero(b_sq) || is_zero(b)) && (!is_zero(four_ac) || is_zero(c));
  }
  // a difference of rounded terms can cancel to an exact zero
  if (!is_inexact(*lhs) && !is_inexact(*rhs) && !is_inexact(*value))
    return true;

  using limits = std::numeric_limits<double>;
  auto const scale = std::max(magnitude(*lhs), magnitude(*rhs));
  if (scale < limits::min() / limits::epsilon())
    return is_zero(b) && is_zero(c);
  return !exact || magnitude(*value) > 8 * limits::epsilon() * scale;
}

std::optional<int> known_sign(scalar_holder_t const &e);

// Sign of a product: every factor must be known.
std::optional<int> product_sign(scalar_mul const &mul) {
  int sign = 1;
  if (mul.coeff().is_valid()) {
    auto s = known_sign(mul.coeff());
    if (!s)
      return std::nullopt;
    sign *= *s;
  }
  for (auto const &child : mul.symbol_map() | std::views::values) {
    auto s = known_sign(child);
    if (!s)
      return std::nullopt;
    sign *= *s;
  }
  return sign;
}

// Sign of a sum whose terms all share one sign.
std::optional<int> sum_sign(scalar_add const &add) {
  std::optional<int> sign;
  if (add.coeff().is_valid()) {
    sign = known_sign(add.coeff());
    if (!sign)
      return std::nullopt;
  }
  for (auto const &child : add.symbol_map() | std::views::values) {
    auto s = known_sign(child);
    if (!s || (sign && *sign != *s))
      return std::nullopt;
    sign = s;
  }
  return sign;
}

// Sign of an expression when it is provable: a finite number, an assumed sign,
// or one that follows from its operands.
std::optional<int> known_sign(scalar_holder_t const &e) {
  if (auto val = domain_traits<scalar_expression>::try_numeric(e)) {
    if (is_non_finite(*val))
      return std::nullopt;
    scalar_number const zero{0};
    if (numeric_less(*val, zero))
      return -1;
    if (numeric_less(zero, *val))
      return 1;
    return 0;
  }
  if (is_positive(e))
    return 1;
  if (is_negative(e))
    return -1;
  if (is_same<scalar_negative>(e)) {
    auto sign = known_sign(e.get<scalar_negative>().expr());
    return sign ? std::optional<int>(-*sign) : std::nullopt;
  }
  if (is_same<scalar_sqrt>(e)) {
    if (known_sign(e.get<scalar_sqrt>().expr()) == 1)
      return 1;
    return std::nullopt;
  }
  if (is_same<scalar_mul>(e))
    return product_sign(e.get<scalar_mul>());
  if (is_same<scalar_add>(e))
    return sum_sign(e.get<scalar_add>());
  return std::nullopt;
}

enum class truth { yes, no, unknown };

truth holds(solve_condition<scalar_expression> const &c) {
  auto const sign = known_sign(c.expr);
  if (c.kind == condition_kind::nonzero) {
    if (is_provably_nonzero(c.expr))
      return truth::yes;
    return sign == 0 ? truth::no : truth::unknown;
  }
  if (sign)
    return *sign >= 0 ? truth::yes : truth::no;
  return is_nonnegative(c.expr) ? truth::yes : truth::unknown;
}

bool is_prime(std::int64_t n) {
  if (n < 2)
    return false;
  for (std::int64_t d = 2; d <= n / d; ++d)
    if (n % d == 0)
      return false;
  return true;
}

// Assumptions that solve_condition cannot express. Rounded values decide
// nothing: the exact root may still be an integer.
truth satisfies(scalar_holder_t const &value,
                numeric_assumption const &property) {
  auto const truth_of = [](bool b) { return b ? truth::yes : truth::no; };
  if (auto number = domain_traits<scalar_expression>::try_numeric(value)) {
    auto const *i = std::get_if<std::int64_t>(&number->raw());
    if (!i && !std::holds_alternative<rational_t>(number->raw()))
      return truth::unknown;
    if (std::holds_alternative<rational>(property))
      return truth::yes;
    if (!i || std::holds_alternative<irrational>(property))
      return truth::no;
    if (std::holds_alternative<even>(property))
      return truth_of(*i % 2 == 0);
    if (std::holds_alternative<odd>(property))
      return truth_of(*i % 2 != 0);
    if (std::holds_alternative<prime>(property))
      return *i < (std::int64_t{1} << 40) ? truth_of(is_prime(*i))
                                          : truth::unknown;
    return truth::yes;
  }
  static_cast<void>(is_integer(value)); // infers the assumptions read below
  return value.get().assumptions().contains(property) ? truth::yes
                                                      : truth::unknown;
}

bool is_arithmetic(numeric_assumption const &property) {
  return std::visit(
      [](auto tag) {
        using T = decltype(tag);
        return std::is_same_v<T, integer> || std::is_same_v<T, even> ||
               std::is_same_v<T, odd> || std::is_same_v<T, prime> ||
               std::is_same_v<T, rational> || std::is_same_v<T, irrational>;
      },
      property);
}

} // namespace

bool is_provably_nonzero(expression_holder<scalar_expression> const &expr) {
  if (auto sign = known_sign(expr))
    return *sign != 0;
  return !any_number(expr, is_non_finite) && is_nonzero(expr);
}

admissibility admit(expression_holder<scalar_expression> const &x,
                    solve_result<scalar_expression>::branch &branch) {
  using kind = condition_kind;
  auto &conditions = branch.conditions;
  if (is_positive(x) || is_nonnegative(x))
    conditions.push_back({kind::nonnegative, branch.value});
  if (is_negative(x) || is_nonpositive(x))
    conditions.push_back({kind::nonnegative, -branch.value});
  if (is_positive(x) || is_negative(x) || is_nonzero(x))
    conditions.push_back({kind::nonzero, branch.value});

  std::vector<solve_condition<scalar_expression>> open;
  for (auto &c : conditions) {
    switch (holds(c)) {
    case truth::yes:
      break;
    case truth::no:
      return admissibility::inadmissible;
    case truth::unknown:
      open.push_back(std::move(c));
      break;
    }
  }
  conditions = std::move(open);

  auto result = admissibility::admissible;
  for (auto const &property : x.get().assumptions().data()) {
    if (!is_arithmetic(property))
      continue;
    auto const known = satisfies(branch.value, property);
    if (known == truth::no)
      return admissibility::inadmissible;
    if (known == truth::unknown)
      result = admissibility::undecidable;
  }
  return result;
}

solve_result<scalar_expression> polynomial_solver::solve() const {
  using result = solve_result<scalar_expression>;

  auto coeffs_opt = classify_term(m_expr);
  if (!coeffs_opt)
    return result::without_solution(solve_status::unsupported);
  auto &coeffs = *coeffs_opt;
  std::erase_if(coeffs,
                [](auto const &item) { return is_numeric_zero(item.second); });

  auto get_coeff = [&](long long deg) -> expr_holder_t {
    auto it = coeffs.find(deg);
    return it == coeffs.end() ? get_scalar_zero() : it->second;
  };

  long long const degree = coeffs.empty() ? 0 : coeffs.rbegin()->first;

  // x cancelled out, so the constant that remains decides
  if (degree == 0)
    return result::without_solution(detail::residual_status(get_coeff(0)));

  if (degree > 2 ||
      std::ranges::any_of(coeffs | std::views::values, [](auto const &coeff) {
        return any_number(coeff, is_non_finite);
      }))
    return result::without_solution(solve_status::unsupported);

  auto const a = get_coeff(degree);
  solve_condition<scalar_expression> const leading{condition_kind::nonzero, a};

  auto const c = get_coeff(0);

  // zero is a root only when c is zero; otherwise the quotient underflowed
  auto const solved = [&c](std::vector<result::branch> branches) {
    if (!is_zero(c) && std::ranges::any_of(branches, [](auto const &branch) {
          return is_zero(branch.value);
        }))
      return result::without_solution(solve_status::unsupported);
    return result::solved(std::move(branches));
  };

  if (degree == 1)
    return solved({{-c / a, {leading}}});

  auto const b = get_coeff(1);
  auto const two = get_scalar_one() + get_scalar_one();
  auto const b_sq = b * b;
  auto const four_ac = two * two * a * c;
  auto const disc = b_sq - four_ac;

  // b^2 can leave the double range while the coefficients are finite
  if (any_number(disc, is_non_finite) ||
      !is_sign_reliable(a, b, c, b_sq, four_ac, disc))
    return result::without_solution(solve_status::unsupported);
  if (is_numeric_zero(disc))
    return solved({{-b / (two * a), {leading}}});

  auto const disc_sign = known_sign(disc);
  if (disc_sign && *disc_sign < 0)
    return result::without_solution(solve_status::no_solution);

  std::vector<solve_condition<scalar_expression>> const conditions{
      leading, {condition_kind::nonnegative, disc}};
  auto const sqrt_disc = sqrt(disc);
  auto const b_sign = known_sign(b);
  if (!b_sign || *b_sign == 0) {
    // With b = 0 the textbook form has no cancelling pair; with b of unknown
    // sign it is the only closed form available.
    auto const two_a = two * a;
    return solved({{(-b + sqrt_disc) / two_a, conditions},
                   {(-b - sqrt_disc) / two_a, conditions}});
  }

  // q = -(b + sign(b) sqrt(disc)) / 2 adds terms of equal sign, so the roots
  // q/a and c/q do not cancel when b^2 >> 4ac, and q is never zero.
  auto const signed_sqrt = *b_sign > 0 ? sqrt_disc : -sqrt_disc;
  auto const q = -(b + signed_sqrt) / two;
  return solved({{q / a, conditions}, {c / q, conditions}});
}

std::optional<std::map<long long, expression_holder<scalar_expression>>>
polynomial_coefficients(expression_holder<scalar_expression> const &expr,
                        expression_holder<scalar_expression> const &x) {
  return polynomial_solver(expr, x).polynomial_coefficients();
}

solve_result<scalar_expression>
tag_invoke(detail::solve_fn, std::type_identity<scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<scalar_expression> const &expr,
           expression_holder<scalar_expression> const &x) {
  return polynomial_solver(expr, x).solve();
}

} // namespace numsim::cas
