#ifndef TENSOR_SUM_FORM_H
#define TENSOR_SUM_FORM_H

#include <numsim_cas/core/simplifier/sum_form.h>
#include <numsim_cas/scalar/scalar_expression.h>
#include <numsim_cas/tensor/operators/tensor/tensor_add.h>
#include <numsim_cas/tensor/simplifier/tensor_function_rules.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>

namespace numsim::cas {

// The normal form of a tensor sum. A scaled term is c*T with a scalar
// expression c, so the coefficient of like terms is a scalar sum, which
// always joins.
template <> struct normal_form_traits<domain_traits<tensor_expression>> {
  using holder_t = expression_holder<tensor_expression>;
  using coeff_t = expression_holder<scalar_expression>;

  // A term as coeff * core, negated as a whole if `negated`: the sign of a
  // negated term stays beside its coefficient, so -(c*T) and -(d*T) join to
  // -((c+d)*T) whatever c and d are.
  struct split_term {
    coeff_t coeff;
    holder_t core;
    bool negated{false};
  };

  // c*u is (c*c_u, T_u), -(u) flips the sign of u, T is (1, T).
  static split_term split(holder_t const &term);

  // Two terms of one sign add their coefficients under it; of two signs the
  // negated coefficient is subtracted from the other.
  static void join(split_term &x, split_term const &y);

  static bool is_zero(split_term const &s);

  // -x: the sign flipped.
  static split_term negated(split_term s) {
    s.negated = !s.negated;
    return s;
  }

  // Whether the coefficient holds no inf, NaN or other non-finite part.
  static bool is_finite(split_term const &s);

  // A number c takes the kind of the zero it meets: a double zero makes it a
  // double, as a like term of a double does. A scalar expression keeps its
  // kind, as x-1.0*x is an exact 0.
  static void spread_kind(split_term &c, split_term const &zero);

  // coeff * core as the operators build it: the sign is outside.
  static holder_t scale(split_term const &s);

  static holder_t empty_sum(holder_t const &like) {
    return make_expression<tensor_add>(like.get().dim(), like.get().rank());
  }

  // The numeric content of a sum, as the generic form reads it: the largest
  // number of which every coefficient is an integer multiple. The number of
  // a term is that of its scalar coefficient. Nothing if it is 1 or the sum
  // is not plain.
  static std::optional<scalar_number> content_number(tensor_add const &sum);

  // A sum as g*S for its content g.
  static std::optional<std::pair<scalar_number, holder_t>>
  content(tensor_add const &sum);

  // g*S term by term for a plain sum S and an exact number g other than 0.
  static holder_t with_content(scalar_number const &g, tensor_add const &sum);

  // The facts of a sum are derived from its terms when they are read.
  static void finish(tensor_add &) {}
};

} // namespace numsim::cas

#endif // TENSOR_SUM_FORM_H
