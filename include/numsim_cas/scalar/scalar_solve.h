#ifndef SCALAR_SOLVE_H
#define SCALAR_SOLVE_H

#include <map>
#include <optional>
#include <type_traits>

#include <numsim_cas/core/solve.h>
#include <numsim_cas/scalar/scalar_domain_traits.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <numsim_cas/scalar/scalar_rounding.h>

namespace numsim::cas {

// The scalar overload alone; contains_expression.h needs the tensor headers.
bool contains_expression(expression_holder<scalar_expression> const &haystack,
                         expression_holder<scalar_expression> const &needle);

class polynomial_solver {
public:
  using expr_holder_t = expression_holder<scalar_expression>;
  using poly_map = std::map<long long, expr_holder_t>;

  polynomial_solver(expr_holder_t const &expr, expr_holder_t const &x);

  std::optional<poly_map> polynomial_coefficients() const;
  solve_result<scalar_expression> solve() const;

private:
  using rounded_map = std::map<long long, rounded_expr>;

  std::optional<rounded_map> classify_term(expr_holder_t const &expr) const;

  static void merge_into(rounded_map &pm, long long degree,
                         rounded_expr const &coeff);
  static rounded_map negate_poly(rounded_map const &pm);
  // Empty when a degree does not fit.
  static std::optional<rounded_map> multiply_poly(rounded_map const &a,
                                                  rounded_map const &b);
  static rounded_map add_poly(rounded_map const &a, rounded_map const &b);

  expr_holder_t m_expr;
  expr_holder_t m_x;
};

// Extract polynomial coefficients: expr decomposed as sum of coeff_i * x^i.
// Returns nullopt if not polynomial in x (e.g., sin(x), pow(x, non-integer)).
std::optional<std::map<long long, expression_holder<scalar_expression>>>
polynomial_coefficients(expression_holder<scalar_expression> const &expr,
                        expression_holder<scalar_expression> const &x);

// A nonzero finite number, or an expression whose assumptions exclude zero.
bool is_provably_nonzero(expression_holder<scalar_expression> const &expr);

// Drops the conditions that are provable, and adds those the unknown's sign
// assumptions impose on the solution. The other assumptions (integer, prime,
// ...) have no condition, so they must be decidable.
admissibility admit(expression_holder<scalar_expression> const &x,
                    solve_result<scalar_expression>::branch &branch);

// Solve expr == 0 for x over the reals; supports degree <= 2 in x.
solve_result<scalar_expression>
tag_invoke(detail::solve_fn, std::type_identity<scalar_expression>,
           std::type_identity<scalar_expression>,
           expression_holder<scalar_expression> const &expr,
           expression_holder<scalar_expression> const &x);

} // namespace numsim::cas

#endif // SCALAR_SOLVE_H
