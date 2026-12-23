#include <numsim_cas/basic_functions.h>
#include <numsim_cas/core/tag_invoke.h>
#include <numsim_cas/functions.h>
#include <numsim_cas/tensor/operators/tensor/tensor_add.h>
#include <numsim_cas/tensor/tensor_domain_traits.h>
#include <numsim_cas/tensor/tensor_expression.h>
#include <numsim_cas/tensor/tensor_negative.h>
#include <numsim_cas/tensor/tensor_zero.h>

namespace numsim::cas {

expression_holder<tensor_expression>
tag_invoke(detail::neg_fn, std::type_identity<tensor_expression>,
           expression_holder<tensor_expression> const &e) {
  if (is_same<tensor_zero>(e))
    return e;

  // -(-x) = x
  if (is_same<tensor_negative>(e)) {
    return e.get<tensor_negative>().expr();
  }

  // -(B - 2*A) is 2*A - B: a sum with a negated term negates term by term,
  // so it has the form its terms give when added
  if (is_same<tensor_add>(e)) {
    auto const &sum{e.get<tensor_add>()};
    if (count_negated_terms(sum) > 0) {
      auto flipped{negate_terms(
          sum, make_expression<tensor_add>(sum.dim(), sum.rank()))};
      flipped.get<tensor_add>().recompute_space();
      return flipped;
    }
  }

  return make_expression<tensor_negative>(e);
}

} // namespace numsim::cas
