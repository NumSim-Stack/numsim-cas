#include <numsim_tenscas/scalar/scalar_solve.h>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_domain_traits.h>
#include <numsim_tenscas/scalar/scalar_functions.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>

#include <numsim_tenscas/core/holds_nonfinite.h>
#include <numsim_tenscas/core/require_valid.h>
#include <numsim_tenscas/scalar/scalar_assume.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <initializer_list>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

namespace numsim::tenscas {

// Forward declare only the scalar overload to avoid pulling in tensor headers
// from contains_expression.h.
bool contains_expression(expression_holder<scalar_expression> const &haystack,
                         expression_holder<scalar_expression> const &needle);

namespace {

using scalar_holder_t = expression_holder<scalar_expression>;

std::optional<scalar_number> numeric(scalar_holder_t const &expr) {
  return domain_traits<scalar_expression>::try_numeric(expr);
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
        } else if constexpr (std::is_same_v<T, big_exact>) {
          // Past int64: counted as rounded, so a double step refuses.
          return {v.to_double(), false};
        } else {
          return {v.real(), false};
        }
      },
      value.raw());
}

// Whether a + b and a * b of numbers are exact: exact numbers are, and a
// double one is when no conversion rounds and the TwoSum or fma error is 0.
bool exact_number_sum(scalar_number const &a, scalar_number const &b) {
  if (is_exact(a) && is_exact(b))
    return true;
  auto const [da, ea] = to_double_exact(a);
  auto const [db, eb] = to_double_exact(b);
  double const s = da + db, z = s - da;
  return ea && eb && std::isfinite(s) && (da - (s - z)) + (db - z) == 0;
}

bool exact_number_product(scalar_number const &a, scalar_number const &b) {
  if (is_exact(a) && is_exact(b))
    return true;
  auto const [da, ea] = to_double_exact(a);
  auto const [db, eb] = to_double_exact(b);
  if (!ea || !eb)
    return false;
  if (da == 0 || db == 0)
    return true;
  // A product with a set bit below 2^-1074 rounds; above, the fma error
  // term is a double, so it is 0 exactly when the product is.
  auto const lowest_bit = [](double v) {
    int e = 0;
    auto const m =
        static_cast<std::uint64_t>(std::ldexp(std::frexp(std::abs(v), &e), 53));
    return e - 53 + std::countr_zero(m);
  };
  if (lowest_bit(da) + lowest_bit(db) < -1074)
    return false;
  double const p = da * db;
  return std::isfinite(p) && std::fma(da, db, -p) == 0;
}

// Whether expr holds a double; node types not walked here count as holding.
bool holds_double(scalar_holder_t const &expr) {
  if (auto const value = numeric(expr))
    return !is_exact(*value);
  if (is_same<scalar>(expr))
    return false;
  auto const any = [](auto const &node) {
    return (node.coeff().is_valid() && holds_double(node.coeff())) ||
           std::ranges::any_of(node.symbol_map() | std::views::values,
                               [](auto const &e) { return holds_double(e); });
  };
  if (is_same<scalar_add>(expr))
    return any(expr.get<scalar_add>());
  if (is_same<scalar_mul>(expr))
    return any(expr.get<scalar_mul>());
  if (is_same<scalar_negative>(expr))
    return holds_double(expr.get<scalar_negative>().expr());
  if (is_same<scalar_pow>(expr))
    return holds_double(expr.get<scalar_pow>().expr_lhs()) ||
           holds_double(expr.get<scalar_pow>().expr_rhs());
  return true;
}

// The terms of a sum and the factors of a product as the cas keeps them; a
// count that drops tells that like terms or like bases merged.
std::size_t term_count(scalar_holder_t const &expr) {
  if (auto const value = numeric(expr))
    return *value == scalar_number{0} ? 0 : 1;
  if (is_same<scalar_negative>(expr))
    return term_count(expr.get<scalar_negative>().expr());
  if (is_same<scalar_add>(expr)) {
    auto const &add = expr.get<scalar_add>();
    return add.symbol_map().size() + (add.coeff().is_valid() ? 1 : 0);
  }
  return 1;
}

std::size_t factor_count(scalar_holder_t const &expr) {
  if (numeric(expr))
    return 0;
  if (is_same<scalar_negative>(expr))
    return factor_count(expr.get<scalar_negative>().expr());
  if (is_same<scalar_mul>(expr))
    return expr.get<scalar_mul>().symbol_map().size();
  return 1;
}

// The number a sum (Node = scalar_add) or a product (scalar_mul) folds
// another number into, with the sign of a negation around it.
template <typename Node>
std::optional<scalar_number> folded_number(scalar_holder_t const &expr) {
  if (is_same<scalar_negative>(expr)) {
    auto const inner = folded_number<Node>(expr.get<scalar_negative>().expr());
    return inner ? std::optional{-*inner} : std::nullopt;
  }
  if (is_same<Node>(expr) && expr.get<Node>().coeff().is_valid())
    return numeric(expr.get<Node>().coeff());
  return std::nullopt;
}

// Whether the cas formed lhs + rhs, or lhs * rhs, without rounding. A
// symbolic sum or product that merged terms is exact only without doubles.
bool exact_sum(scalar_holder_t const &lhs, scalar_holder_t const &rhs,
               scalar_holder_t const &sum) {
  auto const nl = numeric(lhs), nr = numeric(rhs);
  if (nl && nr)
    return exact_number_sum(*nl, *nr);
  if (nl || nr) {
    auto const folded = folded_number<scalar_add>(nl ? rhs : lhs);
    return !folded || exact_number_sum(nl ? *nl : *nr, *folded);
  }
  return term_count(sum) == term_count(lhs) + term_count(rhs) ||
         (!holds_double(lhs) && !holds_double(rhs));
}

bool exact_product(scalar_holder_t const &lhs, scalar_holder_t const &rhs,
                   scalar_holder_t const &product) {
  auto const nl = numeric(lhs), nr = numeric(rhs);
  if (nl && nr)
    return exact_number_product(*nl, *nr);
  if (nl || nr) {
    auto const folded = folded_number<scalar_mul>(nl ? rhs : lhs);
    return !folded || exact_number_product(nl ? *nl : *nr, *folded);
  }
  if (factor_count(product) == factor_count(lhs) + factor_count(rhs)) {
    auto const fl = folded_number<scalar_mul>(lhs);
    auto const fr = folded_number<scalar_mul>(rhs);
    return !fl || !fr || exact_number_product(*fl, *fr);
  }
  return !holds_double(lhs) && !holds_double(rhs);
}

} // namespace

polynomial_solver::polynomial_solver(expr_holder_t const &expr,
                                     expr_holder_t const &x)
    : m_expr(expr), m_x(x) {}

void polynomial_solver::merge_into(poly_map &pm, long long degree,
                                   expr_holder_t const &coeff, bool &exact) {
  auto it = pm.find(degree);
  if (it == pm.end()) {
    pm[degree] = coeff;
  } else {
    auto sum = it->second + coeff;
    exact = exact && exact_sum(it->second, coeff, sum);
    it->second = std::move(sum);
  }
}

polynomial_solver::poly_map polynomial_solver::negate_poly(poly_map const &pm) {
  poly_map result;
  for (auto const &[deg, coeff] : pm) {
    result[deg] = -coeff;
  }
  return result;
}

polynomial_solver::poly_map polynomial_solver::multiply_poly(poly_map const &a,
                                                             poly_map const &b,
                                                             bool &exact) {
  poly_map result;
  for (auto const &[da, ca] : a) {
    for (auto const &[db, cb] : b) {
      auto product = ca * cb;
      exact = exact && exact_product(ca, cb, product);
      merge_into(result, da + db, product, exact);
    }
  }
  return result;
}

polynomial_solver::poly_map
polynomial_solver::add_poly(poly_map const &a, poly_map const &b, bool &exact) {
  poly_map result = a;
  for (auto const &[deg, coeff] : b) {
    merge_into(result, deg, coeff, exact);
  }
  return result;
}

std::optional<polynomial_solver::poly_map>
polynomial_solver::classify_term(expr_holder_t const &expr, bool &exact) const {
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
    auto inner = classify_term(neg.expr(), exact);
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
      auto child_poly = classify_term(child, exact);
      if (!child_poly)
        return std::nullopt;
      result = add_poly(result, *child_poly, exact);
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
      auto child_poly = classify_term(child, exact);
      if (!child_poly)
        return std::nullopt;
      result = multiply_poly(result, *child_poly, exact);
    }
    return result;
  }

  // scalar_named_expression: unwrap and recurse
  if (is_same<scalar_named_expression>(expr)) {
    auto const &named = expr.get<scalar_named_expression>();
    return classify_term(named.expr(), exact);
  }

  // Transcendental functions containing x: not polynomial
  // (sin, cos, tan, asin, acos, atan, sqrt, log, exp, sign, abs)
  return std::nullopt;
}

std::optional<polynomial_solver::poly_map>
polynomial_solver::polynomial_coefficients() const {
  bool exact = true;
  return classify_term(m_expr, exact);
}

namespace {

using scalar_result_t = solve_result<scalar_expression>;
using scalar_branch_t = solve_branch<scalar_expression>;

scalar_result_t no_roots() { return solve_roots<scalar_expression>{}; }

scalar_result_t unsupported(std::string reason) {
  return solve_unsupported{std::move(reason)};
}

scalar_result_t out_of_range() {
  return unsupported("a root is outside the range of a double");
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

// The sign of s + r + ep - eq, all exact: Shewchuk's grow-expansion keeps
// the parts nonoverlapping, so the largest nonzero one has the sum's sign.
std::pair<int, double> exact_sign_of_sum(std::array<double, 4> const &terms) {
  std::vector<double> parts;
  for (double q : terms) {
    for (auto &h : parts) {
      double const s = q + h, bv = s - q;
      h = (q - (s - bv)) + (h - bv);
      q = s;
    }
    parts.push_back(q);
  }
  int sign = 0;
  double sum = 0;
  for (double const h : parts) {
    sum += h;
    if (h != 0)
      sign = (h > 0) - (h < 0);
  }
  return {sign, sum};
}

// The sign of b^2 - 4ac from double coefficients and the real roots in
// solve's order, or nullopt when rounding could change the sign.
struct double_quadratic {
  int sign;
  std::vector<double> roots;
};

// Scaling (a, b, c) by 2^k, and a, c by 2^m, 2^-m, keeps the sign and puts
// the largest near 1, so b^2 and 4ac cannot both underflow; the roots of the
// scaled equation are x / 2^m, so they are formed there and scaled back.
std::optional<double_quadratic>
quadratic_from_doubles(double a, double b, double c, bool coefficients_exact) {
  if (a == 0 || c == 0)
    return std::nullopt;
  int const m = (std::ilogb(c) - std::ilogb(a)) / 2;
  int top = std::max(std::ilogb(a) + m, std::ilogb(c) - m);
  if (b != 0)
    top = std::max(top, std::ilogb(b));
  int const k = -top;
  double const as = std::ldexp(a, m + k), cs = std::ldexp(c, k - m);
  double const bs = std::ldexp(b, k);
  // The roots for the scaled discriminant d: +sqrt(d) first, as in
  // (-b + sqrt(d)) / (2a); q cannot cancel, c/q is the small root.
  auto const roots = [&](int sign, double d) {
    double_quadratic result{sign, {}};
    if (sign < 0)
      return result;
    if (sign == 0) {
      result.roots = {std::ldexp(-bs / (2 * as), m)};
      return result;
    }
    double const sd = std::sqrt(d);
    if (b == 0) {
      double const y = sd / (2 * as);
      result.roots = {std::ldexp(y, m), std::ldexp(-y, m)};
      return result;
    }
    double const qs = -(bs + std::copysign(sd, b)) / 2;
    double const large = std::ldexp(qs / as, m), small = std::ldexp(cs / qs, m);
    result.roots =
        b > 0 ? std::vector{small, large} : std::vector{large, small};
    return result;
  };
  // Below `tiny` an fma error term or a scaled coefficient may have rounded.
  constexpr double u = 0x1p-53, tiny = 0x1p-900;
  double const a4 = 4.0 * as;
  double const p = bs * bs, ep = std::fma(bs, bs, -p);
  double const q = a4 * cs, eq = std::fma(a4, cs, -q);
  bool const p_exact = bs == 0 || (std::ldexp(bs, -k) == b && p >= tiny);
  bool const q_exact = std::ldexp(as, -(m + k)) == a &&
                       std::ldexp(cs, m - k) == c && std::abs(q) >= tiny;
  if (!p_exact || !q_exact) {
    // The rounded term is below 2^-899; the other one is scaled to >= 1.
    if (p_exact && p >= 1) {
      // 4ac is negligible: the roots are -b/a and -c/b, formed unscaled, as
      // a or c may have underflowed in the scaling.
      double const large = -b / a, small = c / -b;
      return double_quadratic{1, b > 0 ? std::vector{small, large}
                                       : std::vector{large, small}};
    }
    if (q_exact && std::abs(q) >= 1)
      return q > 0 ? roots(-1, 0.0) : roots(1, -q);
    return std::nullopt;
  }
  double const s = p - q;
  double const z = s - p;
  double const r = (p - (s - z)) + (-q - z); // s + r == p - q exactly
  if (coefficients_exact) {
    auto const [sign, d] = exact_sign_of_sum({s, r, ep, -eq});
    if (sign > 0 && !(d > 0))
      return std::nullopt;
    return roots(sign, d);
  }
  // A coefficient converted to double rounds up to three times (num, den,
  // quotient), so b^2 and 4ac move by under 8u.
  double const tail = std::abs(r) + std::abs(ep) + std::abs(eq);
  double const slack = 8 * u * (p + std::abs(q));
  if (!(std::abs(s) > (tail + slack) * (1 + 8 * u)))
    return std::nullopt;
  int const sign = (s > 0) - (s < 0);
  // The compensated value; its sign must agree with the decided one.
  double const d = s + ((r + ep) - eq);
  if (sign > 0 && !(d > 0))
    return std::nullopt;
  return roots(sign, d);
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
void need_nonzero(std::vector<scalar_branch_t::condition_type> &conditions,
                  scalar_holder_t const &expr) {
  if (known_sign(expr) == 0 && !is_nonzero(expr))
    conditions.emplace_back(nonzero_condition<scalar_expression>{expr});
}

// The coefficients as doubles when the equation is solved in doubles: all
// are numbers and one of them, or a cancelled one, is a double.
struct in_doubles_t {
  std::vector<double> values;
  bool exact = true;
};

std::optional<in_doubles_t>
as_doubles(std::initializer_list<scalar_holder_t> coeffs, bool in_doubles) {
  in_doubles_t result;
  for (auto const &coeff : coeffs) {
    auto const value = numeric(coeff);
    if (!value)
      return std::nullopt;
    in_doubles = in_doubles || !is_exact(*value);
    auto const [d, exact] = to_double_exact(*value);
    result.values.push_back(d);
    result.exact = result.exact && exact;
  }
  if (!in_doubles)
    return std::nullopt;
  return result;
}

// A root in doubles; c != 0 makes every root nonzero, so 0 is an underflow.
bool in_range(double root) { return std::isfinite(root) && root != 0; }

// -b/a, b != 0, in the number kind of the equation; nullopt when it is out of
// the range of a double.
std::optional<scalar_holder_t> quotient_root(scalar_holder_t const &a,
                                             scalar_holder_t const &b,
                                             bool in_doubles) {
  if (auto const d = as_doubles({a, b}, in_doubles)) {
    double const root = -d->values[1] / d->values[0];
    if (!in_range(root))
      return std::nullopt;
    return make_scalar_constant(root);
  }
  return -b / a;
}

// `zero` is the root 0 in the number kind of the equation.
scalar_result_t solve_linear(scalar_holder_t const &a, scalar_holder_t const &b,
                             scalar_holder_t const &zero, bool in_doubles) {
  // a*x = 0 holds at x = 0 for every a.
  if (is_zero_number(b))
    return solve_roots<scalar_expression>{{{zero, {}}}};
  auto const root = quotient_root(a, b, in_doubles);
  if (!root)
    return out_of_range();
  scalar_branch_t branch{*root, {}};
  need_nonzero(branch.conditions, a);
  return solve_roots<scalar_expression>{{std::move(branch)}};
}

scalar_result_t solve_quadratic(scalar_holder_t const &a,
                                scalar_holder_t const &b,
                                scalar_holder_t const &c,
                                scalar_holder_t const &zero, bool in_doubles) {
  auto const two = make_scalar_constant(2);
  bool const no_b = is_zero_number(b);

  if (is_zero_number(c)) {
    // x*(a*x + b) = 0: x = 0 for every a, and -b/a where a != 0.
    std::vector<scalar_branch_t> branches{{zero, {}}};
    if (!no_b) {
      auto const root = quotient_root(a, b, in_doubles);
      if (!root)
        return out_of_range();
      branches.push_back({*root, {}});
      need_nonzero(branches.back().conditions, a);
    }
    return solve_roots<scalar_expression>{std::move(branches)};
  }

  auto const undecided = [&]() {
    return unsupported("the sign of b^2 - 4ac for a = " + to_string(a) +
                       ", b = " + to_string(b) + ", c = " + to_string(c) +
                       " is not decided by floating-point arithmetic");
  };

  // Numbers with a double: the roots are formed in doubles.
  if (auto const d = as_doubles({a, b, c}, in_doubles)) {
    auto const solved = quadratic_from_doubles(d->values[0], d->values[1],
                                               d->values[2], d->exact);
    if (!solved)
      return undecided();
    std::vector<scalar_branch_t> branches;
    for (double const root : solved->roots) {
      if (!in_range(root))
        return out_of_range();
      branches.push_back({make_scalar_constant(root), {}});
    }
    return solve_roots<scalar_expression>{std::move(branches)};
  }

  auto const four = make_scalar_constant(4);
  auto const bb = b * b, a4 = four * a, ac4 = a4 * c;
  auto const disc = bb - ac4;
  // With a double in a, b or c, a rounded step would move the roots.
  if ((holds_double(a) || holds_double(b) || holds_double(c)) &&
      !(exact_product(b, b, bb) && exact_product(four, a, a4) &&
        exact_product(a4, c, ac4) && exact_sum(bb, -ac4, disc)))
    return unsupported("forming b^2 - 4ac rounds");
  auto const double_root = [&]() -> scalar_result_t {
    scalar_branch_t branch{-b / (two * a), {}};
    need_nonzero(branch.conditions, a);
    return solve_roots<scalar_expression>{{std::move(branch)}};
  };
  bool disc_nonnegative = false;
  scalar_number const zero_number{std::int64_t{0}};
  auto const na = numeric(a), nb = numeric(b), nc = numeric(c);
  if (auto const value = numeric(disc); na && nb && nc) {
    // Exact numbers: an exact discriminant, or one kept unfolded for its
    // size, whose sign doubles decide; the roots keep the exact kind.
    int sign = 0;
    if (value && is_exact(*value)) {
      sign =
          numeric_less(zero_number, *value) - numeric_less(*value, zero_number);
    } else {
      auto const [da, ea] = to_double_exact(*na);
      auto const [db, eb] = to_double_exact(*nb);
      auto const [dc, ec] = to_double_exact(*nc);
      auto const decided = quadratic_from_doubles(da, db, dc, ea && eb && ec);
      if (!decided)
        return undecided();
      sign = decided->sign;
    }
    if (sign < 0)
      return no_roots();
    if (sign == 0)
      return double_root();
    disc_nonnegative = true;
  } else if (value && !is_exact(*value)) {
    return unsupported("the discriminant " + to_string(disc) +
                       " is a rounded number");
  } else if (value) {
    if (numeric_less(*value, zero_number))
      return no_roots();
    if (*value == zero_number)
      return double_root();
    disc_nonnegative = true;
  } else if (is_negative(disc)) {
    return no_roots();
  } else {
    disc_nonnegative = is_nonnegative(disc);
  }
  auto const sqrt_disc = sqrt(disc);

  // The root needing a != 0 gets it; a nonnegative discriminant for both.
  auto branch = [&](scalar_holder_t root, bool divides_by_a) {
    scalar_branch_t result{std::move(root), {}};
    if (divides_by_a)
      need_nonzero(result.conditions, a);
    if (!disc_nonnegative)
      result.conditions.emplace_back(
          nonnegative_condition<scalar_expression>{disc});
    return result;
  };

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

// A symbolic root or condition can hold an inf or NaN number or a power of
// numbers that is not real: its value is not a double.
bool holds_out_of_range(scalar_result_t const &result) {
  if (!result.is<solve_roots<scalar_expression>>())
    return false;
  for (auto const &branch : result.roots()) {
    if (detail::holds_nonfinite(branch.root))
      return true;
    for (auto const &condition : branch.conditions)
      if (std::visit(
              [](auto const &c) { return detail::holds_nonfinite(c.expr); },
              condition))
        return true;
  }
  return false;
}

scalar_result_t solve_coefficients(polynomial_solver::poly_map coeffs) {
  bool in_doubles = false;
  for (auto const &coeff : coeffs | std::views::values) {
    auto const value = numeric(coeff);
    if (!value)
      continue;
    if (!is_finite_real(*value))
      return unsupported("a coefficient is not a finite real number");
    in_doubles = in_doubles || !is_exact(*value);
  }
  auto const zero = in_doubles ? make_scalar_constant(0.0) : get_scalar_zero();

  // Remove zero-valued coefficients; the expansion that formed them is exact.
  std::erase_if(coeffs,
                [](auto const &entry) { return is_zero_number(entry.second); });

  if (coeffs.empty())
    return solve_all_values{};

  auto get_coeff = [&](long long deg) -> scalar_holder_t {
    auto it = coeffs.find(deg);
    if (it == coeffs.end())
      return get_scalar_zero();
    return it->second;
  };

  switch (coeffs.rbegin()->first) {
  case 0:
    return solve_constant(get_coeff(0));
  case 1:
    return solve_linear(get_coeff(1), get_coeff(0), zero, in_doubles);
  case 2:
    return solve_quadratic(get_coeff(2), get_coeff(1), get_coeff(0), zero,
                           in_doubles);
  default:
    return unsupported("polynomials of degree above 2 are not solved");
  }
}

} // namespace

solve_result<scalar_expression> polynomial_solver::solve() const {
  bool exact = true;
  auto coeffs = classify_term(m_expr, exact);
  if (!coeffs)
    return unsupported("the equation is not a polynomial in " + to_string(m_x));
  if (!exact)
    return unsupported("expanding " + to_string(m_expr) +
                       " rounds a sum or product of doubles");
  auto result = solve_coefficients(std::move(*coeffs));
  if (holds_out_of_range(result))
    return out_of_range();
  return result;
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

} // namespace numsim::tenscas
