#ifndef SIGNRULESAGREEMENTTEST_H
#define SIGNRULESAGREEMENTTEST_H

// Temporary: the scalar fact rules as both visitors wrote them, against
// core/sign_rules.h, for every set of the facts the rules read. Removed with
// the old rules.

#include "numsim_cas/core/sign_rules.h"
#include "numsim_cas/core/simplifier/function_domains.h"
#include "numsim_cas/numsim_cas.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace numsim::cas {
namespace sign_rules_agreement {

using expr_t = expression_holder<scalar_expression>;

// The facts any of the rules reads.
inline const std::array<numeric_assumption, 8> read_facts{
    positive{},    negative{}, nonzero{}, nonnegative{},
    nonpositive{}, integer{},  even{},    real_tag{}};

inline numeric_assumption_manager from_mask(unsigned mask) {
  numeric_assumption_manager m;
  for (std::size_t i = 0; i < read_facts.size(); ++i)
    if (mask & (1u << i))
      m.insert(read_facts[i]);
  return m;
}

// ── The old rules, as scalar_assumption_propagator.cpp had them. ──────────

class old_add_sign_rule {
public:
  void account(numeric_assumption_manager const &ca) {
    seen_ = true;
    const bool pos = ca.contains(positive{});
    const bool neg = ca.contains(negative{});
    all_pos_ &= pos;
    all_neg_ &= neg;
    all_nonneg_ &= pos || ca.contains(nonnegative{});
    all_nonpos_ &= neg || ca.contains(nonpositive{});
    any_pos_ |= pos;
    any_neg_ |= neg;
  }
  numeric_assumption_manager result() const {
    if (!seen_) {
      numeric_assumption_manager zero;
      zero.insert(nonnegative{});
      zero.insert(nonpositive{});
      zero.insert(real_tag{});
      zero.insert(integer{});
      zero.insert(rational{});
      return zero;
    }
    const bool sum_pos = all_pos_ || (all_nonneg_ && any_pos_);
    const bool sum_neg = all_neg_ || (all_nonpos_ && any_neg_);
    numeric_assumption_manager m;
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

inline numeric_assumption_manager
old_mul(std::vector<numeric_assumption_manager> const &children) {
  int neg_count = 0;
  bool all_nonzero = true, all_real = true, all_have_sign = true;
  for (auto const &ca : children) {
    if (ca.contains(negative{}))
      ++neg_count;
    else if (!ca.contains(positive{}) && !ca.contains(nonnegative{}))
      all_have_sign = false;
    all_nonzero &= ca.contains(nonzero{});
    all_real &= ca.contains(real_tag{});
  }
  numeric_assumption_manager m_result;
  if (all_real)
    m_result.insert(real_tag{});
  if (all_nonzero)
    m_result.insert(nonzero{});
  if (all_have_sign && (neg_count % 2 == 0)) {
    m_result.insert(nonnegative{});
    if (all_nonzero)
      m_result.insert(positive{});
  } else if (all_have_sign && (neg_count % 2 == 1)) {
    m_result.insert(nonpositive{});
    if (all_nonzero)
      m_result.insert(negative{});
  }
  return m_result;
}

inline bool old_is_provably_integer(expr_t const &exponent,
                                    numeric_assumption_manager const &exp_a) {
  if (try_int_constant(exponent) || exp_a.contains(integer{}))
    return true;
  auto value = domain_traits<scalar_expression>::try_numeric(exponent);
  if (!value)
    return false;
  return std::visit(
      [](auto const &x) {
        using V = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<V, rational_t>) {
          return x.den == 1;
        } else if constexpr (std::is_same_v<V, double>) {
          return std::isfinite(x) && std::floor(x) == x;
        } else {
          return false;
        }
      },
      value->raw());
}

inline numeric_assumption_manager
old_pow_assumptions(numeric_assumption_manager const &base_a,
                    numeric_assumption_manager const &exp_a,
                    expr_t const &exponent) {
  numeric_assumption_manager m;
  bool exp_even = false;
  if (auto iv = try_int_constant(exponent))
    exp_even = (*iv % 2 == 0);
  if (exp_a.contains(even{}))
    exp_even = true;
  if (exp_even) {
    m.insert(nonnegative{});
    m.insert(real_tag{});
    if (base_a.contains(nonzero{}))
      m.insert(positive{});
  }
  if (base_a.contains(positive{})) {
    m.insert(positive{});
    m.insert(nonnegative{});
    m.insert(nonzero{});
    m.insert(real_tag{});
  }
  const bool nonneg_base =
      base_a.contains(nonnegative{}) || base_a.contains(positive{});
  if ((base_a.contains(real_tag{}) || nonneg_base) &&
      exp_a.contains(real_tag{}) &&
      !(detail::provably_negative(base_a) &&
        !old_is_provably_integer(exponent, exp_a)))
    m.insert(real_tag{});
  return m;
}

inline void old_max_signs(numeric_assumption_manager const &cl,
                          numeric_assumption_manager const &cr,
                          numeric_assumption_manager &out) {
  if (cl.contains(real_tag{}) && cr.contains(real_tag{}))
    out.insert(real_tag{});
  if (cl.contains(positive{}) || cr.contains(positive{})) {
    out.insert(positive{});
    out.insert(nonnegative{});
    out.insert(nonzero{});
  } else if (cl.contains(nonnegative{}) || cr.contains(nonnegative{})) {
    out.insert(nonnegative{});
  } else if (cl.contains(negative{}) && cr.contains(negative{})) {
    out.insert(negative{});
    out.insert(nonpositive{});
    out.insert(nonzero{});
  } else if (cl.contains(nonpositive{}) && cr.contains(nonpositive{})) {
    out.insert(nonpositive{});
  }
}

inline void old_min_signs(numeric_assumption_manager const &cl,
                          numeric_assumption_manager const &cr,
                          numeric_assumption_manager &out) {
  if (cl.contains(real_tag{}) && cr.contains(real_tag{}))
    out.insert(real_tag{});
  if (cl.contains(negative{}) || cr.contains(negative{})) {
    out.insert(negative{});
    out.insert(nonpositive{});
    out.insert(nonzero{});
  } else if (cl.contains(nonpositive{}) || cr.contains(nonpositive{})) {
    out.insert(nonpositive{});
  } else if (cl.contains(positive{}) && cr.contains(positive{})) {
    out.insert(positive{});
    out.insert(nonnegative{});
    out.insert(nonzero{});
  } else if (cl.contains(nonnegative{}) && cr.contains(nonnegative{})) {
    out.insert(nonnegative{});
  }
}

inline void old_ite(numeric_assumption_manager const &ct,
                    numeric_assumption_manager const &ce,
                    numeric_assumption_manager &out) {
  auto intersect = [&](auto tag) {
    if (ct.contains(tag) && ce.contains(tag))
      out.insert(tag);
  };
  intersect(positive{});
  intersect(negative{});
  intersect(nonzero{});
  intersect(nonnegative{});
  intersect(nonpositive{});
  intersect(real_tag{});
  intersect(integer{});
}

inline void old_indicator(numeric_assumption_manager &r) {
  r = {};
  r.insert(real_tag{});
  r.insert(integer{});
  r.insert(nonnegative{});
}

// ── The new exponent reading, as the visitors will have it. ─────────────

inline sign_rules::exponent_number exponent_number_of(expr_t const &exponent) {
  sign_rules::exponent_number number;
  if (auto iv = try_int_constant(exponent)) {
    number.integer = true;
    number.even = *iv % 2 == 0;
    return number;
  }
  auto value = domain_traits<scalar_expression>::try_numeric(exponent);
  if (!value)
    return number;
  number.integer = std::visit(
      [](auto const &x) {
        using V = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<V, rational_t>) {
          return x.den == 1;
        } else if constexpr (std::is_same_v<V, double>) {
          return std::isfinite(x) && std::floor(x) == x;
        } else {
          return false;
        }
      },
      value->raw());
  return number;
}

inline bool same(numeric_assumption_manager const &a,
                 numeric_assumption_manager const &b) {
  auto const da = a.data();
  auto const db = b.data();
  return da.size() == db.size() && std::equal(da.begin(), da.end(), db.begin(),
                                              [](auto const &x, auto const &y) {
                                                return x.index() == y.index();
                                              });
}

} // namespace sign_rules_agreement

TEST(SignRulesAgreement, UnaryAndBinaryRules) {
  using namespace sign_rules_agreement;
  constexpr unsigned n = 1u << read_facts.size();
  for (unsigned i = 0; i < n; ++i) {
    auto const a = from_mask(i);
    ASSERT_TRUE(same(detail::range_negated::of(a), sign_rules::negated(a)))
        << i;
    for (unsigned j = 0; j < n; ++j) {
      auto const b = from_mask(j);
      numeric_assumption_manager mx, mn, ite;
      old_max_signs(a, b, mx);
      old_min_signs(a, b, mn);
      old_ite(a, b, ite);
      ASSERT_TRUE(same(mx, sign_rules::maximum(a, b))) << i << ' ' << j;
      ASSERT_TRUE(same(mn, sign_rules::minimum(a, b))) << i << ' ' << j;
      ASSERT_TRUE(same(ite, sign_rules::either(a, b))) << i << ' ' << j;
    }
  }
  numeric_assumption_manager ind;
  old_indicator(ind);
  EXPECT_TRUE(same(ind, sign_rules::indicator()));
}

TEST(SignRulesAgreement, Power) {
  using namespace sign_rules_agreement;
  auto [x] = make_scalar_variable("x");
  std::vector<expr_t> exponents{
      x,
      -x,
      get_scalar_zero(),
      get_scalar_one(),
      -get_scalar_one(),
      make_expression<scalar_constant>(2),
      make_expression<scalar_constant>(3),
      make_expression<scalar_constant>(-2),
      make_expression<scalar_constant>(-3),
      make_expression<scalar_constant>(0),
      make_scalar_constant(2),
      make_scalar_constant(-5),
      make_expression<scalar_constant>(2.0),
      make_expression<scalar_constant>(-3.0),
      make_expression<scalar_constant>(2.5),
      make_expression<scalar_constant>(-0.5),
      make_expression<scalar_constant>(rational_t{1, 2}),
      make_expression<scalar_constant>(rational_t{-3, 2}),
      make_scalar_constant(rational_t{4, 2}),
      make_scalar_constant(rational_t{1, 3}),
      -make_scalar_constant(4),
      -make_scalar_constant(2.5),
      x + make_scalar_constant(1)};
  constexpr unsigned n = 1u << read_facts.size();
  for (std::size_t k = 0; k < exponents.size(); ++k) {
    auto const number = exponent_number_of(exponents[k]);
    for (unsigned i = 0; i < n; ++i) {
      auto const base = from_mask(i);
      for (unsigned j = 0; j < n; ++j) {
        auto const exponent = from_mask(j);
        ASSERT_TRUE(same(old_pow_assumptions(base, exponent, exponents[k]),
                         sign_rules::power(base, exponent, number)))
            << k << ' ' << i << ' ' << j;
      }
    }
  }
}

TEST(SignRulesAgreement, SumAndProductUpToFourOperands) {
  using namespace sign_rules_agreement;
  constexpr unsigned n = 1u << read_facts.size();
  {
    old_add_sign_rule old_rule;
    sign_rules::sum rule;
    EXPECT_TRUE(same(old_rule.result(), rule.result()));
  }
  EXPECT_TRUE(same(old_mul({}), sign_rules::product{}.result()));
  // Every sequence of up to four operands over the 2^8 fact sets would be
  // 2^32; the sum reads 4 facts and the product 5, so their subsets suffice
  // beyond two operands.
  constexpr std::array<unsigned, 4> sum_bits{0, 1, 3, 4};
  constexpr std::array<unsigned, 5> product_bits{0, 1, 2, 3, 7};
  auto spread = [](unsigned code, auto const &bits) {
    unsigned mask = 0;
    for (std::size_t b = 0; b < bits.size(); ++b)
      if (code & (1u << b))
        mask |= 1u << bits[b];
    return mask;
  };
  auto check = [&](std::vector<numeric_assumption_manager> const &ops) {
    old_add_sign_rule old_rule;
    sign_rules::sum rule;
    sign_rules::product prod;
    for (auto const &op : ops) {
      old_rule.account(op);
      rule.account(op);
      prod.account(op);
    }
    return same(old_rule.result(), rule.result()) &&
           same(old_mul(ops), prod.result());
  };
  for (unsigned i = 0; i < n; ++i) {
    ASSERT_TRUE(check({from_mask(i)})) << i;
    for (unsigned j = 0; j < n; ++j)
      ASSERT_TRUE(check({from_mask(i), from_mask(j)})) << i << ' ' << j;
  }
  constexpr unsigned ns = 1u << sum_bits.size();
  for (unsigned a = 0; a < ns; ++a)
    for (unsigned b = 0; b < ns; ++b)
      for (unsigned c = 0; c < ns; ++c)
        for (unsigned d = 0; d < ns; ++d) {
          std::vector ops{from_mask(spread(a, sum_bits)),
                          from_mask(spread(b, sum_bits)),
                          from_mask(spread(c, sum_bits))};
          ASSERT_TRUE(check(ops)) << a << ' ' << b << ' ' << c;
          ops.push_back(from_mask(spread(d, sum_bits)));
          ASSERT_TRUE(check(ops)) << a << ' ' << b << ' ' << c << ' ' << d;
        }
  constexpr unsigned np = 1u << product_bits.size();
  for (unsigned a = 0; a < np; ++a)
    for (unsigned b = 0; b < np; ++b)
      for (unsigned c = 0; c < np; ++c)
        for (unsigned d = 0; d < np; ++d) {
          std::vector ops{from_mask(spread(a, product_bits)),
                          from_mask(spread(b, product_bits)),
                          from_mask(spread(c, product_bits))};
          ASSERT_TRUE(check(ops)) << a << ' ' << b << ' ' << c;
          ops.push_back(from_mask(spread(d, product_bits)));
          ASSERT_TRUE(check(ops)) << a << ' ' << b << ' ' << c << ' ' << d;
        }
}

} // namespace numsim::cas

#endif // SIGNRULESAGREEMENTTEST_H
