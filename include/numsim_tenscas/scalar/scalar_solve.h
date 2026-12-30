#ifndef SCALAR_SOLVE_H
#define SCALAR_SOLVE_H

#include <map>
#include <optional>
#include <vector>

#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/solve_result.h>

namespace numsim::tenscas {

class polynomial_solver {
public:
  using expr_holder_t = expression_holder<scalar_expression>;
  using poly_map = std::map<long long, expr_holder_t>;

  polynomial_solver(expr_holder_t const &expr, expr_holder_t const &x);

  std::optional<poly_map> polynomial_coefficients() const;
  solve_result<scalar_expression> solve() const;

private:
  // `exact` turns false where a sum or product of doubles rounded.
  std::optional<poly_map> classify_term(expr_holder_t const &expr,
                                        bool &exact) const;

  static void merge_into(poly_map &pm, long long degree,
                         expr_holder_t const &coeff, bool &exact);
  static poly_map negate_poly(poly_map const &pm);
  static poly_map multiply_poly(poly_map const &a, poly_map const &b,
                                bool &exact);
  static poly_map add_poly(poly_map const &a, poly_map const &b, bool &exact);

  expr_holder_t m_expr;
  expr_holder_t m_x;
};

// Extract polynomial coefficients: expr decomposed as sum of coeff_i * x^i.
// Returns nullopt if not polynomial in x (e.g., sin(x), pow(x, non-integer)).
std::optional<std::map<long long, expression_holder<scalar_expression>>>
polynomial_coefficients(expression_holder<scalar_expression> const &expr,
                        expression_holder<scalar_expression> const &x);

// Solve expr == 0 for x over the reals: linear and quadratic polynomials in
// x. Each root carries the conditions under which it is real and defined; a
// quadratic with a known sign of b uses the cancellation-free roots q/a and
// c/q, q = -(b + sign(b)*sqrt(b^2 - 4ac))/2. Other shapes are unsupported.
// A subnormal root in doubles is returned as it rounds to the subnormal
// spacing, so its relative error can be large.
solve_result<scalar_expression>
solve(expression_holder<scalar_expression> const &expr,
      expression_holder<scalar_expression> const &x);

} // namespace numsim::tenscas

#endif // SCALAR_SOLVE_H
