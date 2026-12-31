#ifndef NUMSIM_TENSCAS_CORE_SIGN_RULES_H
#define NUMSIM_TENSCAS_CORE_SIGN_RULES_H

#include <numsim_tenscas/core/assumptions.h>
#include <numsim_tenscas/core/scalar_number.h>

#include <cmath>

// The sign facts of a sum, a product, a power, a negation, min, max and a
// choice between two values, from the facts of the operands. The rules are
// pure (facts in, facts out), so every domain's fact inference reads them.
// Each rule closes its operands' facts and returns a closed set.

namespace numsim::tenscas::sign_rules {

using facts = numeric_assumption_manager;

// "positive or nonnegative" / "negative or nonpositive": robust to a manager
// holding `positive` without the joint `nonnegative`.
inline bool at_least_nonneg(facts const &m) {
  return m.contains(positive{}) || m.contains(nonnegative{});
}
inline bool at_least_nonpos(facts const &m) {
  return m.contains(negative{}) || m.contains(nonpositive{});
}

inline bool provably_negative(facts const &a) {
  return a.contains(negative{}) ||
         (a.contains(nonpositive{}) && a.contains(nonzero{}));
}

// `m` with everything its facts imply, as the scalar assertion closures
// (scalar_assume.h) state them, plus the strict sign of a nonzero
// nonnegative (nonpositive) value. One ordered pass reaches the fixpoint.
inline facts closed(facts m) {
  if (m.contains(prime{})) {
    m.insert(integer{});
    m.insert(positive{});
  }
  if (m.contains(odd{}))
    m.insert(nonzero{});
  if (m.contains(even{}) || m.contains(odd{}))
    m.insert(integer{});
  if (m.contains(integer{}))
    m.insert(rational{});
  if (m.contains(rational{}))
    m.insert(real_tag{});
  if (m.contains(positive{})) {
    m.insert(nonnegative{});
    m.insert(nonzero{});
  }
  if (m.contains(negative{})) {
    m.insert(nonpositive{});
    m.insert(nonzero{});
  }
  if (m.contains(nonzero{}) && m.contains(nonnegative{}))
    m.insert(positive{});
  if (m.contains(nonzero{}) && m.contains(nonpositive{}))
    m.insert(negative{});
  if (m.contains(nonnegative{}) || m.contains(nonpositive{}))
    m.insert(real_tag{});
  return m;
}

// A sum, one term at a time. A sum of nonnegatives is positive as soon as one
// term is; the empty sum is zero.
class sum {
public:
  void account(facts const &operand) {
    seen_ = true;
    auto const term = closed(operand);
    const bool pos = term.contains(positive{});
    const bool neg = term.contains(negative{});
    all_pos_ &= pos;
    all_neg_ &= neg;
    all_nonneg_ &= pos || term.contains(nonnegative{});
    all_nonpos_ &= neg || term.contains(nonpositive{});
    any_pos_ |= pos;
    any_neg_ |= neg;
  }

  facts result() const {
    if (!seen_) {
      facts zero;
      zero.insert(nonnegative{});
      zero.insert(nonpositive{});
      zero.insert(real_tag{});
      zero.insert(integer{});
      zero.insert(rational{});
      return zero;
    }
    const bool sum_pos = all_pos_ || (all_nonneg_ && any_pos_);
    const bool sum_neg = all_neg_ || (all_nonpos_ && any_neg_);
    facts m;
    if (sum_pos)
      m.insert(positive{});
    if (sum_neg)
      m.insert(negative{});
    if (all_nonneg_)
      m.insert(nonnegative{});
    if (all_nonpos_)
      m.insert(nonpositive{});
    if (sum_pos || sum_neg)
      m.insert(nonzero{});
    return closed(m);
  }

private:
  bool all_pos_{true}, all_neg_{true}, all_nonneg_{true}, all_nonpos_{true};
  bool any_pos_{false}, any_neg_{false};
  bool seen_{false};
};

// A product, one factor at a time. With every factor signed, the count of
// negative factors gives the sign; nonzero factors make it strict.
class product {
public:
  void account(facts const &operand) {
    auto const factor = closed(operand);
    if (factor.contains(negative{}))
      ++neg_count_;
    else if (!factor.contains(positive{}) && !factor.contains(nonnegative{}))
      all_have_sign_ = false;
    all_nonzero_ &= factor.contains(nonzero{});
    all_real_ &= factor.contains(real_tag{});
    any_zero_ |= factor.contains(nonnegative{}) &&
                 factor.contains(nonpositive{}) && !factor.contains(nonzero{});
  }

  facts result() const {
    facts m;
    if (all_real_)
      m.insert(real_tag{});
    // a zero factor makes the product zero where it has a value: 0*log(x)
    if (any_zero_) {
      m.insert(nonnegative{});
      m.insert(nonpositive{});
      return closed(m);
    }
    if (all_nonzero_)
      m.insert(nonzero{});
    if (all_have_sign_ && (neg_count_ % 2 == 0)) {
      m.insert(nonnegative{});
      if (all_nonzero_)
        m.insert(positive{});
    } else if (all_have_sign_ && (neg_count_ % 2 == 1)) {
      m.insert(nonpositive{});
      if (all_nonzero_)
        m.insert(negative{});
    }
    return closed(m);
  }

private:
  int neg_count_{0};
  bool all_nonzero_{true}, all_real_{true}, all_have_sign_{true};
  bool any_zero_{false};
};

// What a domain knows of an exponent's value beyond its facts: it is a number
// that is an integer, an even one or an odd one.
struct exponent_number {
  bool integer{false};
  bool even{false};
  bool odd{false};
};

// The exponent_number of an exponent node, from the domain's numeric reading:
// a whole number is an integer, and its parity is known for an exact integer
// of any size, a whole rational and a whole double in the int64 range. A
// double outside that range is claimed neither even nor odd.
template <typename Traits>
exponent_number
exponent_number_of(typename Traits::expr_holder_t const &exponent) {
  exponent_number number;
  auto const value = Traits::try_numeric(exponent);
  if (!value)
    return number;
  std::visit(
      [&number, &value](auto const &x) {
        using V = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<V, std::int64_t>) {
          number.integer = true;
          number.even = x % 2 == 0;
          number.odd = !number.even;
        } else if constexpr (std::is_same_v<V, rational_t>) {
          number.integer = x.den == 1;
          number.even = number.integer && x.num % 2 == 0;
          number.odd = number.integer && !number.even;
        } else if constexpr (std::is_same_v<V, double>) {
          number.integer = std::isfinite(x) && std::floor(x) == x;
          bool const in_range = x >= -0x1p63 && x < 0x1p63;
          number.even = number.integer && in_range && std::fmod(x, 2.0) == 0.0;
          number.odd = number.integer && in_range && !number.even;
        } else if constexpr (std::is_same_v<V, big_exact>) {
          // an integer past int64 is even when its exact half is an integer
          number.integer = x.is_integer();
          number.even = number.integer && is_integer(*value / scalar_number{2});
          number.odd = number.integer && !number.even;
        }
      },
      value->raw());
  return number;
}

// base^exponent: base^even ≥ 0, negative^odd < 0, positive^real > 0,
// nonnegative^nonnegative ≥ 0 (0^0 = 1; a negative or non-real exponent gets no
// sign). A negative base has a real power only for an integer exponent. No
// complex guard: complex is rejected at construction.
// finite_operands() is false for a base or exponent holding inf or nan, which
// gets no sign: pow(x,inf) - abs(pow(x,inf)) is nan for x > 1, so no fact may
// cancel the two.
template <typename FiniteOperands>
inline facts power(facts const &base_operand, facts const &exponent_operand,
                   exponent_number number,
                   FiniteOperands const &finite_operands) {
  auto const base = closed(base_operand);
  auto const exponent = closed(exponent_operand);
  facts m;
  if (finite_operands()) {
    if (number.even || exponent.contains(even{})) {
      m.insert(nonnegative{});
      m.insert(real_tag{});
      if (base.contains(nonzero{}))
        m.insert(positive{});
    }
    if (base.contains(positive{})) {
      m.insert(positive{});
      m.insert(nonnegative{});
      m.insert(nonzero{});
      m.insert(real_tag{});
    }
    if (provably_negative(base) && (number.odd || exponent.contains(odd{}))) {
      m.insert(negative{});
      m.insert(real_tag{});
    }
    if (base.contains(nonnegative{}) && exponent.contains(nonnegative{})) {
      m.insert(nonnegative{});
      m.insert(real_tag{});
    }
  }
  const bool integer_exponent = number.integer || exponent.contains(integer{});
  if ((base.contains(real_tag{}) || at_least_nonneg(base)) &&
      exponent.contains(real_tag{}) &&
      !(provably_negative(base) && !integer_exponent))
    m.insert(real_tag{});
  return closed(m);
}

// -u: the sign facts of u flipped.
inline facts negated(facts const &operand) {
  auto const u = closed(operand);
  facts r;
  for (numeric_assumption const f :
       {numeric_assumption{nonzero{}}, numeric_assumption{real_tag{}},
        numeric_assumption{integer{}}, numeric_assumption{rational{}},
        numeric_assumption{even{}}, numeric_assumption{odd{}}})
    if (u.contains(f))
      r.insert(f);
  if (u.contains(positive{}))
    r.insert(negative{});
  if (u.contains(negative{}))
    r.insert(positive{});
  if (u.contains(nonnegative{}))
    r.insert(nonpositive{});
  if (u.contains(nonpositive{}))
    r.insert(nonnegative{});
  return closed(r);
}

// max(a, b) ≥ max(lower(a), lower(b)): either side positive (nonnegative)
// makes it so; both negative (nonpositive) make it so.
inline facts maximum(facts const &a_operand, facts const &b_operand) {
  auto const a = closed(a_operand);
  auto const b = closed(b_operand);
  facts m;
  if (a.contains(real_tag{}) && b.contains(real_tag{}))
    m.insert(real_tag{});
  if (a.contains(positive{}) || b.contains(positive{})) {
    m.insert(positive{});
    m.insert(nonnegative{});
    m.insert(nonzero{});
  } else if (a.contains(nonnegative{}) || b.contains(nonnegative{})) {
    m.insert(nonnegative{});
  } else if (a.contains(negative{}) && b.contains(negative{})) {
    m.insert(negative{});
    m.insert(nonpositive{});
    m.insert(nonzero{});
  } else if (a.contains(nonpositive{}) && b.contains(nonpositive{})) {
    m.insert(nonpositive{});
  }
  return closed(m);
}

// min(a, b) ≤ min(upper(a), upper(b)): the mirror of maximum.
inline facts minimum(facts const &a_operand, facts const &b_operand) {
  auto const a = closed(a_operand);
  auto const b = closed(b_operand);
  facts m;
  if (a.contains(real_tag{}) && b.contains(real_tag{}))
    m.insert(real_tag{});
  if (a.contains(negative{}) || b.contains(negative{})) {
    m.insert(negative{});
    m.insert(nonpositive{});
    m.insert(nonzero{});
  } else if (a.contains(nonpositive{}) || b.contains(nonpositive{})) {
    m.insert(nonpositive{});
  } else if (a.contains(positive{}) && b.contains(positive{})) {
    m.insert(positive{});
    m.insert(nonnegative{});
    m.insert(nonzero{});
  } else if (a.contains(nonnegative{}) && b.contains(nonnegative{})) {
    m.insert(nonnegative{});
  }
  return closed(m);
}

// One of two values (if_then_else): the facts both carry once closed. The
// intersection of closed sets is closed.
inline facts either(facts const &a_operand, facts const &b_operand) {
  auto const a = closed(a_operand);
  auto const b = closed(b_operand);
  facts m;
  for (numeric_assumption const f :
       {numeric_assumption{positive{}}, numeric_assumption{negative{}},
        numeric_assumption{nonzero{}}, numeric_assumption{nonnegative{}},
        numeric_assumption{nonpositive{}}, numeric_assumption{real_tag{}},
        numeric_assumption{integer{}}, numeric_assumption{rational{}}})
    if (a.contains(f) && b.contains(f))
      m.insert(f);
  return m;
}

// A comparison's value, 0 or 1.
inline facts indicator() {
  facts m;
  m.insert(real_tag{});
  m.insert(integer{});
  m.insert(nonnegative{});
  return closed(m);
}

} // namespace numsim::tenscas::sign_rules

#endif // NUMSIM_TENSCAS_CORE_SIGN_RULES_H
