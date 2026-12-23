#include <numsim_cas/scalar/scalar_solve.h>

#include <numsim_cas/basic_functions.h>
#include <numsim_cas/scalar/scalar_all.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_functions.h>
#include <numsim_cas/scalar/scalar_operators.h>
#include <numsim_cas/scalar/scalar_std.h>

#include <numsim_cas/core/require_valid.h>
#include <numsim_cas/scalar/scalar_assume.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <ranges>
#include <string>
#include <utility>

namespace numsim::cas {

// Forward declare only the scalar overload to avoid pulling in tensor headers
// from contains_expression.h.
bool contains_expression(expression_holder<scalar_expression> const &haystack,
                         expression_holder<scalar_expression> const &needle);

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
using scalar_result_t = solve_result<scalar_expression>;
using scalar_branch_t = solve_branch<scalar_expression>;

scalar_result_t no_roots() { return solve_roots<scalar_expression>{}; }

scalar_result_t unsupported(std::string reason) {
  return solve_unsupported{std::move(reason)};
}

std::optional<scalar_number> numeric(scalar_holder_t const &expr) {
  return domain_traits<scalar_expression>::try_numeric(expr);
}

bool is_zero_number(scalar_holder_t const &expr) {
  auto const value = numeric(expr);
  return value && *value == scalar_number{0};
}

// A complex, infinite or NaN number cannot be reasoned about over the reals.
bool is_finite_real(scalar_number const &value) {
  return std::visit(
      [](auto const &v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, double>)
          return std::isfinite(v);
        else
          return !std::is_same_v<T, std::complex<double>>;
      },
      value.raw());
}

// The value as a double, and whether the conversion is exact.
std::pair<double, bool> to_double_exact(scalar_number const &value) {
  return std::visit(
      [](auto const &v) -> std::pair<double, bool> {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, double>) {
          return {v, true};
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
          auto const d = static_cast<double>(v);
          return {d, d < 0x1p63 && static_cast<std::int64_t>(d) == v};
        } else if constexpr (std::is_same_v<T, rational_t>) {
          // num/den rounds unless den is a power of two and num fits.
          auto const n = to_double_exact(scalar_number{v.num});
          auto const d = static_cast<double>(v.den);
          return {n.first / d, n.second && (v.den & (v.den - 1)) == 0};
        } else {
          return {v.real(), false};
        }
      },
      value.raw());
}

// The sign of b^2 - 4ac from double coefficients, or nullopt when rounding
// could change it. b^2 and 4ac are split exactly into value and error (fma),
// so p - q is the discriminant up to the tail compared below; a coefficient
// rounded to double (by up to 2u) moves b^2 and 4ac by up to 5u.
std::optional<int> discriminant_sign(double a, double b, double c,
                                     bool coefficients_exact) {
  constexpr double u = 0x1p-53;
  constexpr double tiny = 0x1p-900; // fma error terms are exact above this
  double const a4 = 4.0 * a;
  double const p = b * b, ep = std::fma(b, b, -p);
  double const q = a4 * c, eq = std::fma(a4, c, -q);
  if (!std::isfinite(p) || !std::isfinite(q) ||
      (p != 0 && std::abs(p) < tiny) || (q != 0 && std::abs(q) < tiny))
    return std::nullopt;
  double const s = p - q;
  double const z = s - p;
  double const r = (p - (s - z)) + (-q - z); // s + r == p - q exactly
  double const tail = std::abs(r) + std::abs(ep) + std::abs(eq);
  if (coefficients_exact && tail == 0)
    return (s > 0) - (s < 0);
  double const slack = coefficients_exact ? 0.0 : 6 * u * (p + std::abs(q));
  if (std::abs(s) > (tail + slack) * (1 + 8 * u))
    return (s > 0) - (s < 0);
  return std::nullopt;
}

// The sign of a numeric discriminant: exact for an exact value, else decided
// from the coefficients in floating point; nullopt when it is not decided.
std::optional<int>
numeric_discriminant_sign(scalar_number const &disc,
                          std::optional<scalar_number> const &a,
                          std::optional<scalar_number> const &b,
                          std::optional<scalar_number> const &c) {
  if (!is_finite_real(disc))
    return std::nullopt;
  scalar_number const zero{std::int64_t{0}};
  if (is_exact(disc))
    return numeric_less(zero, disc) - numeric_less(disc, zero);
  if (!a || !b || !c)
    return std::nullopt;
  auto const [da, ea] = to_double_exact(*a);
  auto const [db, eb] = to_double_exact(*b);
  auto const [dc, ec] = to_double_exact(*c);
  return discriminant_sign(da, db, dc, ea && eb && ec);
}

// The sign of a coefficient: +1, -1, or 0 when it is not known.
int known_sign(scalar_holder_t const &expr) {
  if (auto const value = numeric(expr)) {
    scalar_number const zero{std::int64_t{0}};
    return numeric_less(zero, *value) - numeric_less(*value, zero);
  }
  if (is_positive(expr))
    return 1;
  if (is_negative(expr))
    return -1;
  return 0;
}

// Adds `expr != 0` unless it is known.
void need_nonzero(std::vector<solve_condition> &conditions,
                  scalar_holder_t const &expr) {
  if (known_sign(expr) == 0 && !is_nonzero(expr))
    conditions.emplace_back(nonzero_condition{expr});
}

scalar_result_t solve_linear(scalar_holder_t const &a,
                             scalar_holder_t const &b) {
  // a*x = 0 holds at x = 0 for every a.
  if (is_zero_number(b))
    return solve_roots<scalar_expression>{{{get_scalar_zero(), {}}}};
  scalar_branch_t branch{-b / a, {}};
  need_nonzero(branch.conditions, a);
  return solve_roots<scalar_expression>{{std::move(branch)}};
}

scalar_result_t solve_quadratic(scalar_holder_t const &a,
                                scalar_holder_t const &b,
                                scalar_holder_t const &c) {
  auto const two = make_scalar_constant(2);
  bool const no_b = is_zero_number(b);

  if (is_zero_number(c)) {
    // x*(a*x + b) = 0: x = 0 for every a, and -b/a where a != 0.
    std::vector<scalar_branch_t> branches{{get_scalar_zero(), {}}};
    if (!no_b) {
      branches.push_back({-b / a, {}});
      need_nonzero(branches.back().conditions, a);
    }
    return solve_roots<scalar_expression>{std::move(branches)};
  }

  auto const disc = b * b - make_scalar_constant(4) * a * c;
  bool disc_nonnegative = false;
  if (auto const value = numeric(disc)) {
    auto const sign =
        numeric_discriminant_sign(*value, numeric(a), numeric(b), numeric(c));
    if (!sign)
      return unsupported("the sign of the discriminant " + to_string(disc) +
                         " is not decided by floating-point arithmetic");
    if (*sign < 0)
      return no_roots();
    if (*sign == 0) {
      scalar_branch_t branch{-b / (two * a), {}};
      need_nonzero(branch.conditions, a);
      return solve_roots<scalar_expression>{{std::move(branch)}};
    }
    disc_nonnegative = true;
  } else if (is_negative(disc)) {
    return no_roots();
  } else {
    disc_nonnegative = is_nonnegative(disc);
  }

  // The root needing a != 0 gets it; a nonnegative discriminant for both.
  auto branch = [&](scalar_holder_t root, bool divides_by_a) {
    scalar_branch_t result{std::move(root), {}};
    if (divides_by_a)
      need_nonzero(result.conditions, a);
    if (!disc_nonnegative)
      result.conditions.emplace_back(nonnegative_condition{disc});
    return result;
  };

  auto const sqrt_disc = sqrt(disc);
  int const sign_b = no_b ? 0 : known_sign(b);
  if (sign_b == 0) {
    // b = 0 has no cancelling pair; an unknown sign of b leaves the
    // textbook form, which can cancel when b^2 >> 4ac.
    auto const two_a = two * a;
    return solve_roots<scalar_expression>{
        {branch((-b + sqrt_disc) / two_a, true),
         branch((-b - sqrt_disc) / two_a, true)}};
  }

  // b and sign(b)*sqrt(disc) have one sign, so q cannot cancel and
  // |q| >= |b|/2 > 0; c/q is the root -c/b also at a = 0.
  auto const q = sign_b > 0 ? -(b + sqrt_disc) / two : (sqrt_disc - b) / two;
  auto large = branch(q / a, true);
  auto small = branch(c / q, false);
  // The root with +sqrt(disc) first, as in (-b + sqrt(disc)) / (2a).
  if (sign_b > 0)
    return solve_roots<scalar_expression>{{std::move(small), std::move(large)}};
  return solve_roots<scalar_expression>{{std::move(large), std::move(small)}};
}

// A nonzero equation without x has no solution; a numeric one is nonzero
// here, since zero coefficients are removed first.
scalar_result_t solve_constant(scalar_holder_t const &value) {
  if (numeric(value) || is_nonzero(value))
    return no_roots();
  return solve_independent{};
}

} // namespace

solve_result<scalar_expression> polynomial_solver::solve() const {
  auto coeffs_opt = classify_term(m_expr);
  if (!coeffs_opt)
    return unsupported("the equation is not a polynomial in " + to_string(m_x));

  auto &coeffs = *coeffs_opt;

  for (auto const &coeff : coeffs | std::views::values) {
    auto const value = numeric(coeff);
    if (value && !is_finite_real(*value))
      return unsupported("a coefficient is not a finite real number");
  }

  // Remove zero-valued coefficients
  for (auto it = coeffs.begin(); it != coeffs.end();) {
    if (is_zero_number(it->second)) {
      it = coeffs.erase(it);
    } else {
      ++it;
    }
  }

  if (coeffs.empty())
    return solve_all_values{};

  auto get_coeff = [&](long long deg) -> expr_holder_t {
    auto it = coeffs.find(deg);
    if (it == coeffs.end())
      return get_scalar_zero();
    return it->second;
  };

  switch (coeffs.rbegin()->first) {
  case 0:
    return solve_constant(get_coeff(0));
  case 1:
    return solve_linear(get_coeff(1), get_coeff(0));
  case 2:
    return solve_quadratic(get_coeff(2), get_coeff(1), get_coeff(0));
  default:
    return unsupported("polynomials of degree above 2 are not solved");
  }
}

std::optional<std::map<long long, expression_holder<scalar_expression>>>
polynomial_coefficients(expression_holder<scalar_expression> const &expr,
                        expression_holder<scalar_expression> const &x) {
  return polynomial_solver(expr, x).polynomial_coefficients();
}

solve_result<scalar_expression>
solve(expression_holder<scalar_expression> const &expr,
      expression_holder<scalar_expression> const &x) {
  require_valid("solve", expr, x);
  return polynomial_solver(expr, x).solve();
}

} // namespace numsim::cas
