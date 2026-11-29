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

polynomial_solver::poly_map
polynomial_solver::multiply_poly(poly_map const &a, poly_map const &b) {
  poly_map result;
  for (auto const &[da, ca] : a) {
    for (auto const &[db, cb] : b) {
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
      result = multiply_poly(result, *child_poly);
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

// Numeric value that is not NaN or infinite.
bool is_finite_number(scalar_number const &value) {
  auto const *d = std::get_if<double>(&value.raw());
  return d == nullptr || std::isfinite(*d);
}

bool is_not_finite(scalar_holder_t const &e) {
  auto value = domain_traits<scalar_expression>::try_numeric(e);
  return value && !is_finite_number(*value);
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
    if (!is_finite_number(*val))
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

} // namespace

bool is_provably_nonzero(expression_holder<scalar_expression> const &expr) {
  if (auto sign = known_sign(expr))
    return *sign != 0;
  return !is_not_finite(expr) && is_nonzero(expr);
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
  return admissibility::admissible;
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
      std::ranges::any_of(coeffs | std::views::values, is_not_finite))
    return result::without_solution(solve_status::unsupported);

  auto const a = get_coeff(degree);
  solve_condition<scalar_expression> const leading{condition_kind::nonzero, a};

  if (degree == 1)
    return result::solved({{-get_coeff(0) / a, {leading}}});

  auto const b = get_coeff(1);
  auto const c = get_coeff(0);
  auto const two = get_scalar_one() + get_scalar_one();
  auto const disc = b * b - two * two * a * c;

  // b^2 can leave the double range while the coefficients are finite
  if (is_not_finite(disc))
    return result::without_solution(solve_status::unsupported);
  if (is_numeric_zero(disc))
    return result::solved({{-b / (two * a), {leading}}});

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
    return result::solved({{(-b + sqrt_disc) / two_a, conditions},
                           {(-b - sqrt_disc) / two_a, conditions}});
  }

  // q = -(b + sign(b) sqrt(disc)) / 2 adds terms of equal sign, so the roots
  // q/a and c/q do not cancel when b^2 >> 4ac, and q is never zero.
  auto const signed_sqrt = *b_sign > 0 ? sqrt_disc : -sqrt_disc;
  auto const q = -(b + signed_sqrt) / two;
  return result::solved({{q / a, conditions}, {c / q, conditions}});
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
