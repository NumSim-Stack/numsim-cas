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
#include <unordered_map>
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
    pm.emplace(degree, coeff);
  } else {
    it->second = it->second + coeff;
  }
}

polynomial_solver::poly_map polynomial_solver::negate_poly(poly_map const &pm) {
  poly_map result;
  for (auto const &[deg, coeff] : pm) {
    result.emplace(deg, -coeff);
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

    // the terms of a sum are already combined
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
    poly_map result;
    if (mul.coeff().is_valid()) {
      result.emplace(0, mul.coeff());
    } else {
      result.emplace(0, get_scalar_one());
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

bool is_zero(scalar_holder_t const &e) {
  return domain_traits<scalar_expression>::try_numeric(e) == scalar_number{0};
}

// Sign of an expression when it is provable: a finite number, an assumed sign,
// or one that follows from its operands. Shared nodes are judged once.
class sign_query {
public:
  std::optional<int> operator()(scalar_holder_t const &e) {
    auto const *key = e.data().get();
    if (auto const pos = m_known.find(key); pos != m_known.end())
      return pos->second;
    auto const sign = judge(e);
    m_known.emplace(key, sign);
    return sign;
  }

private:
  std::optional<int> judge(scalar_holder_t const &e) {
    if (auto val = domain_traits<scalar_expression>::try_numeric(e)) {
      if (is_non_finite(*val))
        return std::nullopt;
      scalar_number const zero{0};
      if (numeric_less(*val, zero))
        return -1;
      return numeric_less(zero, *val) ? 1 : 0;
    }
    if (is_positive(e))
      return 1;
    if (is_negative(e))
      return -1;
    if (is_same<scalar_negative>(e)) {
      auto sign = (*this)(e.get<scalar_negative>().expr());
      return sign ? std::optional<int>(-*sign) : std::nullopt;
    }
    if (is_same<scalar_sqrt>(e)) {
      if ((*this)(e.get<scalar_sqrt>().expr()) == 1)
        return 1;
      return std::nullopt;
    }
    if (is_same<scalar_pow>(e))
      return judge_power(e.get<scalar_pow>());
    if (is_same<scalar_mul>(e))
      return judge_product(e.get<scalar_mul>());
    if (is_same<scalar_add>(e))
      return judge_sum(e.get<scalar_add>());
    return std::nullopt;
  }

  // A positive base keeps its sign under any finite real exponent; any other
  // base needs an integer exponent for the power to have a sign at all.
  std::optional<int> judge_power(scalar_pow const &power) {
    auto const exponent =
        domain_traits<scalar_expression>::try_numeric(power.expr_rhs());
    if (!exponent || is_non_finite(*exponent))
      return std::nullopt;
    auto const *n = std::get_if<std::int64_t>(&exponent->raw());
    bool const real = n ||
                      std::holds_alternative<rational_t>(exponent->raw()) ||
                      std::holds_alternative<double>(exponent->raw());
    auto const base = (*this)(power.expr_lhs());
    if (!base || !real)
      return std::nullopt;
    if (*base > 0)
      return 1;
    if (!n)
      return std::nullopt;
    if (*base == 0)
      return *n > 0 ? std::optional<int>(0) : std::nullopt;
    return *n % 2 == 0 ? 1 : -1;
  }

  // Every factor must be known.
  std::optional<int> judge_product(scalar_mul const &mul) {
    int sign = 1;
    if (mul.coeff().is_valid()) {
      auto s = (*this)(mul.coeff());
      if (!s)
        return std::nullopt;
      sign *= *s;
    }
    for (auto const &child : mul.symbol_map() | std::views::values) {
      auto s = (*this)(child);
      if (!s)
        return std::nullopt;
      sign *= *s;
    }
    return sign;
  }

  // All terms must share one sign.
  std::optional<int> judge_sum(scalar_add const &add) {
    std::optional<int> sign;
    if (add.coeff().is_valid()) {
      sign = (*this)(add.coeff());
      if (!sign)
        return std::nullopt;
    }
    for (auto const &child : add.symbol_map() | std::views::values) {
      auto s = (*this)(child);
      if (!s || (sign && *sign != *s))
        return std::nullopt;
      sign = s;
    }
    return sign;
  }

  std::unordered_map<void const *, std::optional<int>> m_known;
};

std::optional<int> known_sign(scalar_holder_t const &e) {
  return sign_query{}(e);
}

// The integer root of a positive perfect square, in exact integer arithmetic.
std::optional<std::int64_t> perfect_root(std::int64_t n) {
  if (n <= 0)
    return std::nullopt;
  auto const square = static_cast<std::uint64_t>(n);
  // the double root is off by at most a few units; both squares fit in 64 bits
  auto root = static_cast<std::uint64_t>(std::sqrt(static_cast<double>(n)));
  while (root * root > square)
    --root;
  while ((root + 1) * (root + 1) <= square)
    ++root;
  if (root * root != square)
    return std::nullopt;
  return static_cast<std::int64_t>(root);
}

// sqrt that stays exact for a perfect square; a reduced fraction is one
// exactly when its numerator and denominator are.
scalar_holder_t exact_sqrt(scalar_holder_t const &e) {
  auto const constant = [](scalar_number const &value) {
    return domain_traits<scalar_expression>::make_constant(value);
  };
  if (auto value = domain_traits<scalar_expression>::try_numeric(e)) {
    if (auto const *i = std::get_if<std::int64_t>(&value->raw())) {
      if (auto const root = perfect_root(*i))
        return constant(scalar_number{*root});
    } else if (auto const *r = std::get_if<rational_t>(&value->raw())) {
      auto const num = perfect_root(r->num);
      auto const den = perfect_root(r->den);
      if (num && den)
        return constant(scalar_number{*num, *den});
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

// Assumptions that solve_condition cannot express. A rounded value decides
// nothing: the exact root may differ.
class property_query {
public:
  explicit property_query(numeric_assumption const &property)
      : m_property(property) {}

  truth operator()(scalar_holder_t const &value) {
    auto const *key = value.data().get();
    if (auto const pos = m_known.find(key); pos != m_known.end())
      return pos->second;
    auto const result = judge(value);
    m_known.emplace(key, result);
    return result;
  }

private:
  template <class T> bool asks_for() const {
    return std::holds_alternative<T>(m_property);
  }

  truth judge(scalar_holder_t const &value) {
    if (auto number = domain_traits<scalar_expression>::try_numeric(value))
      return judge_number(*number);
    // every one of these but prime survives a negation
    if (is_same<scalar_negative>(value) && !asks_for<prime>())
      return (*this)(value.get<scalar_negative>().expr());
    if (asks_for<integer>() || asks_for<rational>()) {
      // closed under sums and products
      if ((is_same<scalar_add>(value) &&
           all_satisfy(value.get<scalar_add>())) ||
          (is_same<scalar_mul>(value) && all_satisfy(value.get<scalar_mul>())))
        return truth::yes;
    }
    static_cast<void>(is_integer(value)); // infers the assumptions read below
    return implied(value.get().assumptions(), m_property) ? truth::yes
                                                          : truth::unknown;
  }

  truth judge_number(scalar_number const &number) const {
    auto const truth_of = [](bool b) { return b ? truth::yes : truth::no; };
    auto const *i = std::get_if<std::int64_t>(&number.raw());
    if (!i && !std::holds_alternative<rational_t>(number.raw()))
      return truth::unknown;
    if (asks_for<rational>())
      return truth::yes;
    if (!i || asks_for<irrational>())
      return truth::no;
    if (asks_for<even>())
      return truth_of(*i % 2 == 0);
    if (asks_for<odd>())
      return truth_of(*i % 2 != 0);
    if (asks_for<prime>())
      return *i < (std::int64_t{1} << 40) ? truth_of(is_prime(*i))
                                          : truth::unknown;
    return truth::yes;
  }

  template <class Node> bool all_satisfy(Node const &node) {
    auto const ok = [this](auto const &e) { return (*this)(e) == truth::yes; };
    return (!node.coeff().is_valid() || ok(node.coeff())) &&
           std::ranges::all_of(node.symbol_map() | std::views::values, ok);
  }

  numeric_assumption m_property;
  std::unordered_map<void const *, truth> m_known;
};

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
                    solve_result<scalar_expression>::branch &branch,
                    bool exact) {
  using kind = condition_kind;
  auto &conditions = branch.conditions;
  if (is_positive(x) || is_nonnegative(x))
    conditions.push_back({kind::nonnegative, branch.value});
  if (is_negative(x) || is_nonpositive(x))
    conditions.push_back({kind::nonnegative, -branch.value});
  if (is_positive(x) || is_negative(x) || is_nonzero(x))
    conditions.push_back({kind::nonzero, branch.value});

  auto const &assumptions = x.get().assumptions().data();
  if (!exact)
    return std::ranges::any_of(assumptions, is_arithmetic) ||
                   std::ranges::any_of(
                       conditions,
                       [](auto const &c) { return holds(c) == truth::no; })
               ? admissibility::undecidable
               : admissibility::admissible;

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
  for (auto const &property : assumptions) {
    if (!is_arithmetic(property))
      continue;
    auto const known = property_query(property)(branch.value);
    if (known == truth::no)
      return admissibility::inadmissible;
    if (known == truth::unknown)
      result = admissibility::undecidable;
  }
  return result;
}

solve_result<scalar_expression> polynomial_solver::solve() const {
  using result = solve_result<scalar_expression>;

  // A rounded coefficient may have lost a term, and the degree with it.
  exactness_scope const scope;
  auto coeffs_opt = classify_term(m_expr);
  if (!coeffs_opt || scope.lost())
    return result::without_solution(solve_status::unsupported);
  auto &coeffs = *coeffs_opt;
  std::erase_if(coeffs, [](auto const &item) { return is_zero(item.second); });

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
  auto const c = get_coeff(0);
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

  auto const b = get_coeff(1);
  auto const two = get_scalar_one() + get_scalar_one();
  auto const disc = b * b - two * two * a * c;

  // b^2 can leave the double range while the coefficients are finite
  if (any_number(disc, is_non_finite))
    return result::without_solution(solve_status::unsupported);
  if (is_zero(disc)) {
    if (scope.lost())
      return result::without_solution(solve_status::unsupported);
    return solved({{-b / (two * a), {leading}}});
  }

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
