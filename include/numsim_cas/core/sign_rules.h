#ifndef NUMSIM_CAS_CORE_SIGN_RULES_H
#define NUMSIM_CAS_CORE_SIGN_RULES_H

#include <numsim_cas/core/assumptions.h>

// The sign facts of a sum, a product, a power, a negation, min, max and a
// choice between two values, from the facts of the operands. The rules are
// pure (facts in, facts out), so every domain's fact inference reads them.

namespace numsim::cas::sign_rules {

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

// A sum, one term at a time. A sum of nonnegatives is positive as soon as one
// term is; the empty sum is zero.
class sum {
public:
  void account(facts const &term) {
    seen_ = true;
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
    if (all_nonneg_ || all_nonpos_)
      m.insert(real_tag{});
    return m;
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
  void account(facts const &factor) {
    if (factor.contains(negative{}))
      ++neg_count_;
    else if (!factor.contains(positive{}) && !factor.contains(nonnegative{}))
      all_have_sign_ = false;
    all_nonzero_ &= factor.contains(nonzero{});
    all_real_ &= factor.contains(real_tag{});
  }

  facts result() const {
    facts m;
    if (all_real_)
      m.insert(real_tag{});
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
    return m;
  }

private:
  int neg_count_{0};
  bool all_nonzero_{true}, all_real_{true}, all_have_sign_{true};
};

// What a domain knows of an exponent's value beyond its facts: it is a number
// that is an integer, or an even one.
struct exponent_number {
  bool integer{false};
  bool even{false};
};

// base^exponent: base^even ≥ 0, positive^real > 0. A negative base has a real
// power only for an integer exponent. No complex guard: complex is rejected
// at construction.
inline facts power(facts const &base, facts const &exponent,
                   exponent_number number) {
  facts m;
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
  const bool integer_exponent = number.integer || exponent.contains(integer{});
  if ((base.contains(real_tag{}) || at_least_nonneg(base)) &&
      exponent.contains(real_tag{}) &&
      !(provably_negative(base) && !integer_exponent))
    m.insert(real_tag{});
  return m;
}

// -u: the sign facts of u flipped.
inline facts negated(facts const &u) {
  facts r;
  for (numeric_assumption const f :
       {numeric_assumption{nonzero{}}, numeric_assumption{real_tag{}},
        numeric_assumption{integer{}}})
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
  return r;
}

// max(a, b) ≥ max(lower(a), lower(b)): either side positive (nonnegative)
// makes it so; both negative (nonpositive) make it so.
inline facts maximum(facts const &a, facts const &b) {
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
  return m;
}

// min(a, b) ≤ min(upper(a), upper(b)): the mirror of maximum.
inline facts minimum(facts const &a, facts const &b) {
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
  return m;
}

// One of two values (if_then_else): the facts both carry.
inline facts either(facts const &a, facts const &b) {
  facts m;
  for (numeric_assumption const f :
       {numeric_assumption{positive{}}, numeric_assumption{negative{}},
        numeric_assumption{nonzero{}}, numeric_assumption{nonnegative{}},
        numeric_assumption{nonpositive{}}, numeric_assumption{real_tag{}},
        numeric_assumption{integer{}}})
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
  return m;
}

} // namespace numsim::cas::sign_rules

#endif // NUMSIM_CAS_CORE_SIGN_RULES_H
