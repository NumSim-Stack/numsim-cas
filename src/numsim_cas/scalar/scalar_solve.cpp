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

void polynomial_solver::merge_into(rounded_map &pm, long long degree,
                                   rounded_expr const &coeff) {
  auto it = pm.find(degree);
  if (it == pm.end()) {
    pm.emplace(degree, coeff);
  } else {
    it->second = add(it->second, coeff);
  }
}

polynomial_solver::rounded_map
polynomial_solver::negate_poly(rounded_map const &pm) {
  rounded_map result;
  for (auto const &[deg, coeff] : pm) {
    result.emplace(deg, negate(coeff));
  }
  return result;
}

std::optional<polynomial_solver::rounded_map>
polynomial_solver::multiply_poly(rounded_map const &a, rounded_map const &b) {
  rounded_map result;
  for (auto const &[da, ca] : a) {
    for (auto const &[db, cb] : b) {
      if (da > std::numeric_limits<long long>::max() - db)
        return std::nullopt;
      merge_into(result, da + db, multiply(ca, cb));
    }
  }
  return result;
}

polynomial_solver::rounded_map
polynomial_solver::add_poly(rounded_map const &a, rounded_map const &b) {
  rounded_map result = a;
  for (auto const &[deg, coeff] : b) {
    merge_into(result, deg, coeff);
  }
  return result;
}

std::optional<polynomial_solver::rounded_map>
polynomial_solver::classify_term(expr_holder_t const &expr) const {
  // If expr doesn't contain x, it's a degree-0 constant.
  if (!contains_expression(expr, m_x)) {
    return rounded_map{{0, {expr}}};
  }

  // If expr IS x, it's degree 1 with coefficient 1.
  if (expr == m_x) {
    return rounded_map{{1, {get_scalar_one()}}};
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
        return rounded_map{{*n, {get_scalar_one()}}};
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
    rounded_map result;

    // The terms of a sum are already combined, so adding up those without x
    // loses nothing and needs no bound.
    auto constant = add.coeff().is_valid() ? add.coeff() : get_scalar_zero();
    for (auto const &child : add.symbol_map() | std::views::values) {
      if (!contains_expression(child, m_x)) {
        constant = constant + child;
        continue;
      }
      auto child_poly = classify_term(child);
      if (!child_poly)
        return std::nullopt;
      result = add_poly(result, *child_poly);
    }
    if (!is_same<scalar_zero>(constant))
      merge_into(result, 0, {constant});
    return result;
  }

  // scalar_mul: coeff * product of children
  if (is_same<scalar_mul>(expr)) {
    auto const &mul = expr.get<scalar_mul>();

    // Start with the numeric coefficient
    rounded_map result;
    if (mul.coeff().is_valid()) {
      result.emplace(0, rounded_expr{mul.coeff()});
    } else {
      result.emplace(0, rounded_expr{get_scalar_one()});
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
  auto const terms = classify_term(m_expr);
  if (!terms)
    return std::nullopt;
  poly_map coeffs;
  for (auto const &[degree, coeff] : *terms)
    coeffs.emplace(degree, coeff.expr);
  return coeffs;
}

namespace {

using scalar_holder_t = expression_holder<scalar_expression>;

bool is_zero(scalar_holder_t const &e) {
  return domain_traits<scalar_expression>::try_numeric(e) == scalar_number{0};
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

// sqrt that stays exact for a perfect square.
scalar_holder_t exact_sqrt(scalar_holder_t const &e) {
  if (auto value = domain_traits<scalar_expression>::try_numeric(e)) {
    auto const *i = std::get_if<std::int64_t>(&value->raw());
    constexpr std::int64_t limit = std::int64_t{1} << 52;
    if (i && *i > 0 && *i <= limit) {
      auto const root =
          static_cast<std::int64_t>(std::llround(std::sqrt(double(*i))));
      if (root * root == *i)
        return domain_traits<scalar_expression>::make_constant(
            scalar_number{root});
    }
  }
  return sqrt(e);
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

// Whether the known properties imply the one asked for.
bool implied(numeric_assumption_manager const &known,
             numeric_assumption const &property) {
  if (known.contains(property))
    return true;
  bool const whole = known.contains(integer{}) || known.contains(even{}) ||
                     known.contains(odd{}) || known.contains(prime{});
  return whole && (std::holds_alternative<integer>(property) ||
                   std::holds_alternative<rational>(property));
}

// Assumptions that solve_condition cannot express. A rounded value can show a
// property but not refute it: the exact root may still have it.
truth satisfies(scalar_holder_t const &value,
                numeric_assumption const &property) {
  auto const truth_of = [](bool b) { return b ? truth::yes : truth::no; };
  if (auto number = domain_traits<scalar_expression>::try_numeric(value)) {
    auto const &raw = number->raw();
    if (auto const *d = std::get_if<double>(&raw)) {
      if (std::abs(*d) < 0x1p53 && *d == std::trunc(*d))
        return satisfies(domain_traits<scalar_expression>::make_constant(
                             scalar_number{static_cast<std::int64_t>(*d)}),
                         property) == truth::yes
                   ? truth::yes
                   : truth::unknown;
      return truth::unknown;
    }
    auto const *i = std::get_if<std::int64_t>(&raw);
    if (!i && !std::holds_alternative<rational_t>(raw))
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
  // every one of these but prime survives a negation
  if (is_same<scalar_negative>(value) &&
      !std::holds_alternative<prime>(property))
    return satisfies(value.get<scalar_negative>().expr(), property);
  if (std::holds_alternative<integer>(property) ||
      std::holds_alternative<rational>(property)) {
    // closed under sums and products
    auto const all_satisfy = [&](auto const &node) {
      auto const ok = [&](auto const &e) {
        return satisfies(e, property) == truth::yes;
      };
      return (!node.coeff().is_valid() || ok(node.coeff())) &&
             std::ranges::all_of(node.symbol_map() | std::views::values, ok);
    };
    if ((is_same<scalar_add>(value) && all_satisfy(value.get<scalar_add>())) ||
        (is_same<scalar_mul>(value) && all_satisfy(value.get<scalar_mul>())))
      return truth::yes;
  }
  static_cast<void>(is_integer(value)); // infers the assumptions read below
  return implied(value.get().assumptions(), property) ? truth::yes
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
  // a coefficient that may or may not be zero settles nothing
  if (!std::ranges::all_of(coeffs | std::views::values, is_sign_reliable))
    return result::without_solution(solve_status::unsupported);
  std::erase_if(coeffs,
                [](auto const &item) { return is_zero(item.second.expr); });

  auto get_coeff = [&](long long deg) -> rounded_expr {
    auto it = coeffs.find(deg);
    return it == coeffs.end() ? rounded_expr{get_scalar_zero()} : it->second;
  };

  long long const degree = coeffs.empty() ? 0 : coeffs.rbegin()->first;

  // x cancelled out, so the constant that remains decides
  if (degree == 0)
    return result::without_solution(detail::residual_status(get_coeff(0).expr));

  if (degree > 2 ||
      std::ranges::any_of(coeffs | std::views::values, [](auto const &coeff) {
        return any_number(coeff.expr, is_non_finite);
      }))
    return result::without_solution(solve_status::unsupported);

  auto const lead = get_coeff(degree);
  auto const constant = get_coeff(0);
  auto const &a = lead.expr;
  auto const &c = constant.expr;
  solve_condition<scalar_expression> const leading{condition_kind::nonzero, a};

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

  auto const linear = get_coeff(1);
  auto const &b = linear.expr;
  auto const two = get_scalar_one() + get_scalar_one();
  auto const b_sq = multiply(linear, linear);
  auto const four_ac = multiply(multiply({two * two}, lead), constant);
  auto const difference = subtract(b_sq, four_ac);
  auto const &disc = difference.expr;

  // b^2 can leave the double range while the coefficients are finite
  if (any_number(disc, is_non_finite) || !is_sign_reliable(difference))
    return result::without_solution(solve_status::unsupported);
  if (is_zero(disc))
    return solved({{-b / (two * a), {leading}}});

  auto const disc_sign = known_sign(disc);
  if (disc_sign && *disc_sign < 0)
    return result::without_solution(solve_status::no_solution);

  std::vector<solve_condition<scalar_expression>> const conditions{
      leading, {condition_kind::nonnegative, disc}};
  auto const sqrt_disc = exact_sqrt(disc);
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
