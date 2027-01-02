#ifndef TERM_ORDER_H
#define TERM_ORDER_H

#include <cstddef>
#include <memory>
#include <numsim_tenscas/core/expression_holder.h>
#include <vector>

namespace numsim::tenscas {

class scalar_expression;
class tensor_to_scalar_expression;
class tensor_expression;

/// Strict weak order on the operands of a commutative sum or product of one
/// domain. It decides only the printed layout; the stored order of the terms
/// (by hash, the key of the n-ary containers) does not change.
template <typename ExprBase> class term_order {
public:
  using expr_holder_t = expression_holder<ExprBase>;

  virtual ~term_order() = default;

  [[nodiscard]] virtual bool less(expr_holder_t const &lhs,
                                  expr_holder_t const &rhs) const = 0;

  /// The order of the factors of a product; the term order unless overridden.
  [[nodiscard]] virtual bool less_factor(expr_holder_t const &lhs,
                                         expr_holder_t const &rhs) const {
    return less(lhs, rhs);
  }

  /// Stable sorts by less() and less_factor(); an order may override them to
  /// compute the key of each operand once. Defined in term_order.cpp, where
  /// all three domains are complete.
  virtual void sort_terms(std::vector<expr_holder_t> &terms) const;
  virtual void sort_factors(std::vector<expr_holder_t> &factors) const;
};

extern template class term_order<scalar_expression>;
extern template class term_order<tensor_to_scalar_expression>;
extern template class term_order<tensor_expression>;

/// A term order for every domain, since a printer of one domain prints the
/// operands of the others.
class print_order : public term_order<scalar_expression>,
                    public term_order<tensor_to_scalar_expression>,
                    public term_order<tensor_expression> {
public:
  using term_order<scalar_expression>::less;
  using term_order<tensor_to_scalar_expression>::less;
  using term_order<tensor_expression>::less;
  using term_order<scalar_expression>::less_factor;
  using term_order<tensor_to_scalar_expression>::less_factor;
  using term_order<tensor_expression>::less_factor;
  using term_order<scalar_expression>::sort_terms;
  using term_order<tensor_to_scalar_expression>::sort_terms;
  using term_order<tensor_expression>::sort_terms;
  using term_order<scalar_expression>::sort_factors;
  using term_order<tensor_to_scalar_expression>::sort_factors;
  using term_order<tensor_expression>::sort_factors;

  /// An order for one print that keeps what it reads of each node; null if
  /// this order keeps nothing. A printer holds it and uses it instead.
  [[nodiscard]] virtual std::unique_ptr<print_order> for_one_print() const {
    return nullptr;
  }
};

/// The documented order (docs/core.md, "Printed Term Order"): numbers first,
/// then by degree, then by node id, then symbols by name byte-wise, then by
/// operands; factors of a product by their base first. It reads no hash, so
/// it is the same on every platform and for every node list.
class structural_term_order final : public print_order {
public:
  using print_order::less_factor;
  using print_order::sort_factors;

  [[nodiscard]] std::unique_ptr<print_order> for_one_print() const override;

  [[nodiscard]] bool
  less(expression_holder<scalar_expression> const &lhs,
       expression_holder<scalar_expression> const &rhs) const override;
  [[nodiscard]] bool less(
      expression_holder<tensor_to_scalar_expression> const &lhs,
      expression_holder<tensor_to_scalar_expression> const &rhs) const override;
  [[nodiscard]] bool
  less(expression_holder<tensor_expression> const &lhs,
       expression_holder<tensor_expression> const &rhs) const override;
  [[nodiscard]] bool
  less_factor(expression_holder<scalar_expression> const &lhs,
              expression_holder<scalar_expression> const &rhs) const override;
  [[nodiscard]] bool less_factor(
      expression_holder<tensor_to_scalar_expression> const &lhs,
      expression_holder<tensor_to_scalar_expression> const &rhs) const override;

  void sort_terms(
      std::vector<expression_holder<scalar_expression>> &terms) const override;
  void sort_terms(std::vector<expression_holder<tensor_to_scalar_expression>>
                      &terms) const override;
  void sort_terms(
      std::vector<expression_holder<tensor_expression>> &terms) const override;
  void sort_factors(std::vector<expression_holder<scalar_expression>> &factors)
      const override;
  void sort_factors(std::vector<expression_holder<tensor_to_scalar_expression>>
                        &factors) const override;
};

/// The layout before the structural order: the stored hash order, with powers
/// next to their base for scalars and scalar parts first in the tensor-to-
/// scalar domain. It changes with symbol names and node hashes.
class hash_term_order final : public print_order {
public:
  using print_order::sort_factors;
  using print_order::sort_terms;

  [[nodiscard]] bool
  less(expression_holder<scalar_expression> const &lhs,
       expression_holder<scalar_expression> const &rhs) const override;
  [[nodiscard]] bool less(
      expression_holder<tensor_to_scalar_expression> const &lhs,
      expression_holder<tensor_to_scalar_expression> const &rhs) const override;
  [[nodiscard]] bool
  less(expression_holder<tensor_expression> const &lhs,
       expression_holder<tensor_expression> const &rhs) const override;

  void sort_terms(
      std::vector<expression_holder<scalar_expression>> &terms) const override;
  void sort_terms(std::vector<expression_holder<tensor_to_scalar_expression>>
                      &terms) const override;
  void sort_factors(std::vector<expression_holder<scalar_expression>> &factors)
      const override;
  void sort_factors(std::vector<expression_holder<tensor_to_scalar_expression>>
                        &factors) const override;
};

/// The order printers use when none is given: a structural_term_order.
[[nodiscard]] print_order const &default_print_order() noexcept;

namespace detail {

/// The index of the first of `terms` in the structural term order; each key
/// is built once and a shared subexpression is read once.
template <typename ExprBase>
[[nodiscard]] std::size_t first_in_structural_order(
    std::vector<expression_holder<ExprBase>> const &terms);

/// How many nodes the structural order has read the degree of on this thread,
/// for tests that bound its work.
[[nodiscard]] std::size_t structural_degree_visits() noexcept;

} // namespace detail

} // namespace numsim::tenscas

#endif // TERM_ORDER_H
