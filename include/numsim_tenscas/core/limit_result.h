#ifndef LIMIT_RESULT_H
#define LIMIT_RESULT_H

namespace numsim::tenscas {

struct growth_rate {
  enum class type { constant, logarithmic, polynomial, exponential, unknown };
  type rate = type::constant;
  double exponent = 0; // poly: degree, log: power of log, exp: always 1
};

struct limit_result {
  enum class direction {
    zero,            // -> 0
    finite_positive, // -> c > 0
    finite_negative, // -> c < 0
    pos_infinity,    // -> +inf
    neg_infinity,    // -> -inf
    indeterminate,   // 0/0, inf-inf, 0*inf
    unknown          // can't determine
  };
  direction dir = direction::unknown;
  growth_rate rate{};

  /// A direction that says nothing also says nothing about growth.
  [[nodiscard]] limit_result normalized() const {
    if (dir == direction::unknown || dir == direction::indeterminate)
      return {dir, {growth_rate::type::unknown, 0.0}};
    return *this;
  }
};

struct limit_target {
  enum class point { zero_plus, zero_minus, pos_infinity, neg_infinity };
  point target;
};

} // namespace numsim::tenscas

#endif // LIMIT_RESULT_H
