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
  static bool join(split_term &x, split_term const &y);

  static bool is_zero(split_term const &s);

  // coeff * core as the operators build it: the sign is outside.
  static holder_t scale(split_term const &s);

  // A core with a number that is not finite is not zero times anything:
  // the slot stays as 0*core.
  static bool keeps_cancelled(holder_t const &core);

  static bool stays_apart(holder_t const &, split_term const &) {
    return false;
  }

  static holder_t twice(holder_t const &term);

  static holder_t empty_sum(holder_t const &like) {
    return make_expression<tensor_add>(like.get().dim(), like.get().rank());
  }

  // The facts of a sum are derived from its terms when they are read.
  static void finish(tensor_add &) {}
};

} // namespace numsim::cas

#endif // TENSOR_SUM_FORM_H
