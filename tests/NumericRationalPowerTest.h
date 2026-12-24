#ifndef NUMERICRATIONALPOWERTEST_H
#define NUMERICRATIONALPOWERTEST_H

#include "numsim_cas/numsim_cas.h"
#include "numsim_cas/scalar/visitors/scalar_evaluator.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace numsim::cas {

namespace rational_power_test {

using holder = expression_holder<scalar_expression>;

inline holder num(std::int64_t n, std::int64_t d = 1) {
  return make_scalar_constant(scalar_number{n, d});
}

// pow(2,1/2) as a node, the remainder power every spelling must share.
inline holder root_two() { return pow(num(2), num(1, 2)); }

inline void expect_one_form(holder const &a, holder const &b) {
  EXPECT_EQ(a, b) << to_string(a) << " vs " << to_string(b);
  EXPECT_EQ(a.get().hash_value(), b.get().hash_value())
      << to_string(a) << " vs " << to_string(b);
}

// Every order and both bracketings of the product of items equal expected.
inline void expect_every_order(std::vector<holder> items,
                               holder const &expected) {
  std::vector<std::size_t> idx(items.size());
  for (std::size_t i = 0; i < idx.size(); ++i)
    idx[i] = i;
  do {
    auto l = items[idx.front()];
    for (std::size_t i = 1; i < idx.size(); ++i)
      l = l * items[idx[i]];
    auto r = items[idx.back()];
    for (std::size_t i = idx.size() - 1; i-- > 0;)
      r = items[idx[i]] * r;
    expect_one_form(l, expected);
    expect_one_form(r, expected);
  } while (std::ranges::next_permutation(idx).found);
}

inline double value_of(holder const &e) {
  scalar_evaluator<double> ev;
  return ev.apply(e);
}

} // namespace rational_power_test

// floor and remainder of an exact, non-integer rational exponent.
TEST(RationalExponentSplit, RemainderLiesBetweenZeroAndOne) {
  using detail::rational_exponent_split;
  auto const a = rational_exponent_split::of(scalar_number{5, 2});
  ASSERT_TRUE(a.has_value());
  EXPECT_EQ(a->whole(), scalar_number{2});
  EXPECT_EQ(a->remainder(), (scalar_number{1, 2}));

  auto const b = rational_exponent_split::of(scalar_number{-1, 2});
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(b->whole(), scalar_number{-1});
  EXPECT_EQ(b->remainder(), (scalar_number{1, 2}));

  auto const c = rational_exponent_split::of(scalar_number{-5, 3});
  ASSERT_TRUE(c.has_value());
  EXPECT_EQ(c->whole(), scalar_number{-2});
  EXPECT_EQ(c->remainder(), (scalar_number{1, 3}));

  auto const d = rational_exponent_split::of(scalar_number{2, 3});
  ASSERT_TRUE(d.has_value());
  EXPECT_EQ(d->whole(), scalar_number{0});
  EXPECT_EQ(d->remainder(), (scalar_number{2, 3}));
}

// The remainder is taken first: floor * den would leave the int64 range.
TEST(RationalExponentSplit, NumeratorNearTheInt64MinimumDoesNotOverflow) {
  using detail::rational_exponent_split;
  auto const lowest = std::numeric_limits<std::int64_t>::min() + 1;
  auto const a = rational_exponent_split::of(scalar_number{lowest, 3});
  ASSERT_TRUE(a.has_value());
  EXPECT_EQ(a->whole(), scalar_number{lowest / 3 - 1});
  EXPECT_EQ(a->remainder(), (scalar_number{2, 3}));

  auto const highest = std::numeric_limits<std::int64_t>::max();
  auto const b = rational_exponent_split::of(scalar_number{highest, 2});
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(b->whole(), scalar_number{highest / 2});
  EXPECT_EQ(b->remainder(), (scalar_number{1, 2}));
}

TEST(RationalExponentSplit, OnlyExactNonIntegerRationalsSplit) {
  using detail::rational_exponent_split;
  EXPECT_FALSE(rational_exponent_split::of(scalar_number{2}).has_value());
  EXPECT_FALSE(rational_exponent_split::of(scalar_number{4, 2}).has_value());
  EXPECT_FALSE(rational_exponent_split::of(scalar_number{2.5}).has_value());
  EXPECT_FALSE(rational_exponent_split::of(scalar_number{0.5}).has_value());
}

TEST(NumericRationalPower, WholePartLeavesThePower) {
  using namespace rational_power_test;
  auto const r = root_two();
  ASSERT_TRUE(is_same<scalar_pow>(r));
  expect_one_form(pow(num(2), num(5, 2)), num(4) * r);
  expect_one_form(pow(num(2), num(3, 2)), num(2) * r);
  expect_one_form(pow(num(3), num(7, 3)), num(9) * pow(num(3), num(1, 3)));
  EXPECT_EQ(to_string(pow(num(2), num(5, 2))), to_string(num(4) * r));
}

TEST(NumericRationalPower, NegativeExponentKeepsAPositiveRemainder) {
  using namespace rational_power_test;
  auto const r = root_two();
  expect_one_form(pow(num(2), num(-1, 2)), num(1, 2) * r);
  expect_one_form(pow(num(2), num(-3, 2)), num(1, 4) * r);
  expect_one_form(pow(num(2), num(-1, 2)), r / num(2));
  expect_one_form(num(1) / r, num(1, 2) * r);
}

TEST(NumericRationalPower, RemainderBelowOneStaysOnePower) {
  using namespace rational_power_test;
  auto const r = pow(num(2), num(2, 3));
  ASSERT_TRUE(is_same<scalar_pow>(r));
  auto const &p = r.get<scalar_pow>();
  EXPECT_EQ(p.expr_lhs(), num(2));
  EXPECT_EQ(p.expr_rhs(), num(2, 3));
}

TEST(NumericRationalPower, EverySpellingOfOneValueIsOneForm) {
  using namespace rational_power_test;
  auto const r = root_two();
  auto const expected = num(4) * r;
  expect_one_form(pow(num(2), num(5, 2)), expected);
  expect_one_form(r * pow(num(2), num(2)), expected);
  expect_one_form(pow(num(2), num(2)) * r, expected);
  expect_one_form(r * pow(num(2), 2), expected);
  expect_one_form(pow(r, num(5)), expected);
  expect_one_form(pow(num(2), num(3, 2)) * num(2), expected);
  expect_one_form(pow(num(2), num(3, 2)) * pow(num(2), num(1)), expected);
  expect_one_form(pow(num(2), num(7, 2)) * pow(num(2), num(-1)), expected);
  expect_every_order({r, num(2), num(2)}, expected);
  expect_every_order({r, r, r, num(2)}, expected);
  expect_every_order({pow(num(2), num(1, 4)), pow(num(2), num(1, 4)), num(4)},
                     expected);
}

TEST(NumericRationalPower, OneFormWithASymbolFactor) {
  using namespace rational_power_test;
  auto [x, y] = make_scalar_variable("x", "y");
  auto const r = root_two();
  auto const expected = num(4) * r * x;
  expect_one_form(x * pow(num(2), num(5, 2)), expected);
  expect_one_form(pow(num(2), num(5, 2)) * x, expected);
  expect_every_order({x, r, pow(num(2), num(2))}, expected);
  expect_every_order({x, r, num(4)}, expected);
  expect_every_order({x, pow(num(2), num(3, 2)), num(2)}, expected);
  expect_every_order({x, y, r, num(4)}, num(4) * r * x * y);
  expect_every_order({x, y, pow(num(2), num(5, 2))}, num(4) * r * x * y);

  auto const negative = num(1, 2) * r * x;
  expect_every_order({x, pow(num(2), num(-1, 2))}, negative);
  expect_every_order({x, r, num(1, 2)}, negative);
  expect_every_order({x, pow(num(2), num(-3, 2)), num(2)}, negative);
}

TEST(NumericRationalPower, ProductsOfOneBaseStillMerge) {
  using namespace rational_power_test;
  auto [x] = make_scalar_variable("x");
  auto const r = root_two();
  expect_one_form(r * r, num(2));
  expect_one_form(r * pow(num(2), num(-1, 2)), num(1));
  expect_one_form(pow(num(2), num(-1, 2)) * r, num(1));
  expect_one_form(pow(num(2), num(-1, 2)) * pow(num(2), num(-1, 2)), num(1, 2));
  expect_one_form(pow(num(2), num(2, 3)) * pow(num(2), num(2, 3)),
                  num(2) * pow(num(2), num(1, 3)));
  expect_every_order({x, r, r}, num(2) * x);
  expect_every_order({x, r, pow(num(2), num(-1, 2))}, x);
}

TEST(NumericRationalPower, RationalBaseIsNotNormalised) {
  using namespace rational_power_test;
  auto const r = pow(num(1, 2), num(1, 2));
  ASSERT_TRUE(is_same<scalar_pow>(r));
  EXPECT_EQ(r.get<scalar_pow>().expr_lhs(), num(1, 2));
  expect_one_form(pow(num(1, 2), num(3, 2)), num(1, 2) * r);
  expect_one_form(pow(num(1, 2), num(-1, 2)), num(2) * r);
  expect_one_form(pow(num(2, 3), num(-3, 2)),
                  num(9, 4) * pow(num(2, 3), num(1, 2)));
}

// A negative base is not real for a fractional exponent: it keeps its form.
TEST(NumericRationalPower, NegativeBaseIsLeftAlone) {
  using namespace rational_power_test;
  auto const p = pow(num(-2), num(3, 2));
  ASSERT_TRUE(is_same<scalar_pow>(p));
  EXPECT_EQ(p.get<scalar_pow>().expr_rhs(), num(3, 2));
}

TEST(NumericRationalPower, ZeroBaseIsLeftAlone) {
  using namespace rational_power_test;
  auto const p = pow(num(0), num(3, 2));
  ASSERT_TRUE(is_same<scalar_pow>(p));
  EXPECT_EQ(p.get<scalar_pow>().expr_lhs(), num(0));
  EXPECT_EQ(p.get<scalar_pow>().expr_rhs(), num(3, 2));
}

// A split power raised again composes as the single power it stands for.
TEST(NumericRationalPower, PowerOfASplitPowerComposes) {
  using namespace rational_power_test;
  auto [y] = make_scalar_variable("y");
  expect_one_form(pow(pow(num(2), num(5, 2)), num(1, 2)),
                  num(2) * pow(num(2), num(1, 4)));
  expect_one_form(pow(pow(num(2), num(5, 2)), num(1, 2)),
                  pow(num(2), num(5, 4)));
  expect_one_form(pow(pow(num(2), num(5, 2)), num(2, 5)), num(2));
  expect_one_form(pow(pow(num(2), num(-1, 2)), num(1, 2)),
                  pow(num(2), num(-1, 4)));
  expect_one_form(pow(pow(num(2), num(-1, 2)), num(1, 2)),
                  num(1, 2) * pow(num(2), num(3, 4)));
  expect_one_form(pow(pow(num(3), num(5, 2)), num(1, 2)),
                  num(3) * pow(num(3), num(1, 4)));
  expect_one_form(pow(pow(num(2), num(3, 2)), num(2, 3)), num(2));
  expect_one_form(pow(pow(num(1, 2), num(3, 2)), num(1, 2)),
                  pow(num(1, 2), num(3, 4)));
  // Integer and symbolic outer exponents agree with the single power.
  expect_one_form(pow(pow(num(2), num(5, 2)), num(2)), num(32));
  expect_one_form(pow(pow(num(2), num(5, 2)), num(-2)), num(1, 32));
  expect_one_form(pow(num(4) * root_two(), num(1, 2)), pow(num(2), num(5, 4)));
  expect_one_form(pow(pow(num(2), num(5, 2)), y), pow(num(2), num(5, 2) * y));
}

// Only c^k * pow(c,r) is one power of c; other products keep their path.
TEST(NumericRationalPower, OtherProductsAreNotReadAsOnePower) {
  using namespace rational_power_test;
  auto [x] = make_scalar_variable("x");
  auto const three_roots = pow(num(3) * root_two(), num(2));
  expect_one_form(three_roots, num(18));
  auto const with_symbol = pow(num(4) * root_two() * x, num(2));
  expect_one_form(with_symbol, num(32) * pow(x, num(2)));
}

// A split power next to other factors, or under a coefficient that is not a
// power of its base, composes as the direct spelling does.
TEST(NumericRationalPower, PowerOfAProductWithASplitPowerComposes) {
  using namespace rational_power_test;
  auto [p, x] = make_scalar_variable("p", "x");
  p.assumption(positive{});
  auto const half = num(1, 2);
  auto const big = pow(num(2), num(5, 2));

  auto const with_number = num(2) * pow(num(2), num(1, 4)) * pow(num(3), half);
  expect_one_form(pow(num(3) * big, half), with_number);
  expect_one_form(pow(num(3) * big, half),
                  pow(num(3), half) * pow(num(2), num(5, 4)));
  expect_one_form(pow(num(12) * root_two(), half), with_number);

  auto const with_symbol = num(2) * pow(p, half) * pow(num(2), num(1, 4));
  expect_one_form(pow(p * big, half), with_symbol);
  expect_one_form(pow(big * p, half), with_symbol);
  expect_one_form(pow(p * big, half), pow(p, half) * pow(num(2), num(5, 4)));

  auto const two_bases =
      num(2) * pow(num(2), num(1, 4)) * pow(num(3), num(1, 4));
  expect_one_form(pow(big * pow(num(3), half), half), two_bases);
  expect_one_form(pow(pow(num(3), half) * big, half), two_bases);
  expect_one_form(pow(big * pow(num(3), half), half),
                  pow(num(2), num(5, 4)) * pow(num(3), num(1, 4)));

  // Negative whole parts and a rest on both sides of the fraction.
  expect_one_form(pow(num(3) * pow(num(2), num(-1, 2)), half),
                  pow(num(3), half) * pow(num(2), num(-1, 4)));
  expect_one_form(pow(num(3, 5) * big, half),
                  pow(num(3, 5), half) * pow(num(2), num(5, 4)));
  // An integer outer exponent gives the same number either way.
  expect_one_form(pow(num(3) * big * x, num(2)), num(288) * pow(x, num(2)));
}

TEST(BaseMultiplicity, CountsWholePowersOfTheBase) {
  using detail::base_multiplicity;
  auto const a = base_multiplicity::of(scalar_number{12}, scalar_number{2});
  ASSERT_TRUE(a.has_value());
  EXPECT_EQ(a->exponent(), 2);
  EXPECT_EQ(a->rest(), scalar_number{3});

  auto const b = base_multiplicity::of(scalar_number{3, 8}, scalar_number{2});
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(b->exponent(), -3);
  EXPECT_EQ(b->rest(), scalar_number{3});

  auto const c = base_multiplicity::of(scalar_number{2}, scalar_number{1, 2});
  ASSERT_TRUE(c.has_value());
  EXPECT_EQ(c->exponent(), -1);
  EXPECT_EQ(c->rest(), scalar_number{1});

  auto const d =
      base_multiplicity::of(scalar_number{4, 3}, scalar_number{2, 3});
  ASSERT_TRUE(d.has_value());
  EXPECT_EQ(d->exponent(), 1);
  EXPECT_EQ(d->rest(), scalar_number{2});

  auto const e = base_multiplicity::of(scalar_number{5}, scalar_number{2});
  ASSERT_TRUE(e.has_value());
  EXPECT_EQ(e->exponent(), 0);
  EXPECT_EQ(e->rest(), scalar_number{5});

  EXPECT_FALSE(base_multiplicity::of(scalar_number{4}, scalar_number{1}));
  EXPECT_FALSE(base_multiplicity::of(scalar_number{4.0}, scalar_number{2}));
  EXPECT_FALSE(base_multiplicity::of(scalar_number{4}, scalar_number{-2}));
}

// 2 + 1/2^62 is no exact number: the factor is not read as one power, and
// the product does not turn into the double 2.
TEST(NumericRationalPower, ExponentLeavingTheExactRangeIsNotRejoined) {
  using namespace rational_power_test;
  auto const tiny = scalar_number{1, std::int64_t{1} << 62};
  auto const product = num(4) * pow(num(2), make_scalar_constant(tiny));
  ASSERT_TRUE(is_same<scalar_mul>(product));
  EXPECT_FALSE(detail::rejoined_powers<domain_traits<scalar_expression>>::of(
                   product.get<scalar_mul>())
                   .has_value());
  auto const root = pow(product, num(1, 2));
  EXPECT_FALSE(domain_traits<scalar_expression>::try_numeric(root).has_value())
      << to_string(root);
  EXPECT_NEAR(value_of(root), 2.0, 1e-12);
}

TEST(NumericRationalPower, DivisionByASplitPower) {
  using namespace rational_power_test;
  auto [x] = make_scalar_variable("x");
  auto const r = root_two();
  expect_one_form(x / pow(num(2), num(3, 2)), num(1, 4) * r * x);
  expect_one_form(num(1) / (num(4) * r), num(1, 8) * r);
  expect_one_form(pow(num(2), num(5, 2)) / r, num(4));
  expect_one_form(pow(num(2), num(5, 2)) / pow(num(2), num(3, 2)), num(2));
}

TEST(NumericRationalPower, LikeTermsCollect) {
  using namespace rational_power_test;
  auto const r = root_two();
  expect_one_form(pow(num(2), num(5, 2)) + r, num(5) * r);
  expect_one_form(r + pow(num(2), num(5, 2)), num(5) * r);
  expect_one_form(pow(num(2), num(5, 2)) - pow(num(2), num(3, 2)), num(2) * r);
}

TEST(NumericRationalPower, SubstitutionReachesTheSameForm) {
  using namespace rational_power_test;
  auto [x] = make_scalar_variable("x");
  expect_one_form(substitute(pow(x, num(5, 2)), x, num(2)),
                  num(4) * root_two());
  expect_one_form(substitute(pow(num(2), x), x, num(5, 2)),
                  num(4) * root_two());
  expect_one_form(substitute(x * pow(x, num(1, 2)), x, num(2)),
                  num(2) * root_two());
}

// A double stays a double: neither a double base nor a double exponent splits.
TEST(NumericRationalPower, DoublesKeepTheNumberKindRule) {
  using namespace rational_power_test;
  expect_one_form(pow(make_scalar_constant(2.0), num(2)),
                  make_scalar_constant(4.0));
  EXPECT_FALSE(is_same<scalar_mul>(pow(num(2), make_scalar_constant(2.5))));
  EXPECT_FALSE(is_same<scalar_mul>(pow(make_scalar_constant(2.0), num(5, 2))));
}

TEST(NumericRationalPower, WholePartTooLargeForAnExactNumberIsKept) {
  using namespace rational_power_test;
  auto const p = pow(num(10), num(81, 2));
  ASSERT_TRUE(is_same<scalar_pow>(p));
  EXPECT_EQ(p.get<scalar_pow>().expr_rhs(), num(81, 2));
}

// A power whose value no exact number holds stays one power node, and the
// powers of its base in the numbers of a product join its exponent.
TEST(NumericRationalPower, PowerPastTheExactRangeHasOneForm) {
  using namespace rational_power_test;
  auto [x] = make_scalar_variable("x");
  auto const p = pow(num(10), num(81, 2));
  ASSERT_TRUE(is_same<scalar_pow>(p));
  EXPECT_EQ(p.get<scalar_pow>().expr_lhs(), num(10));
  EXPECT_EQ(p.get<scalar_pow>().expr_rhs(), num(81, 2));
  auto const root = pow(num(10), num(1, 2));
  auto const e18 = num(1000000000000000000);
  expect_every_order({root, pow(num(10), num(40))}, p);
  expect_every_order({root, pow(num(10), num(20)), pow(num(10), num(20))}, p);
  expect_every_order({root, e18, pow(num(10), num(22))}, p);
  expect_every_order({e18, pow(num(10), num(45, 2))}, p);
  expect_one_form(pow(pow(num(10), num(81)), num(1, 2)), p);
  expect_one_form(pow(root, num(81)), p);
  expect_one_form(pow(num(10), num(41)) * pow(num(10), num(-1, 2)), p);
  expect_one_form(pow(num(10), num(41)) / root, p);
  expect_every_order({x, root, pow(num(10), num(40))}, p * x);

  auto const q = pow(num(10), num(41));
  ASSERT_TRUE(is_same<scalar_pow>(q));
  expect_every_order({num(10), pow(num(10), num(40))}, q);
  expect_every_order({x, num(10), pow(num(10), num(40))}, q * x);
  expect_every_order({num(3), num(10), pow(num(10), num(40))}, num(3) * q);
  expect_one_form(pow(root, num(2)) * pow(num(10), num(40)), q);
  expect_one_form(pow(num(10), num(40)) * num(-10), -q);
  expect_one_form(num(1, 10) * pow(num(10), num(-40)), pow(num(10), num(-41)));
}

// Powers of the base that leave the product bring the value back into the
// exact range, where it is a number or the split form.
TEST(NumericRationalPower, PowerBackInTheExactRangeFolds) {
  using namespace rational_power_test;
  auto const e18 = num(1000000000000000000);
  expect_one_form(pow(num(10), num(20)) / num(100), e18);
  expect_one_form(pow(num(10), num(40)) / e18, pow(num(10), num(22)));
  expect_one_form(pow(num(10), num(81, 2)) / e18 / num(1000000000000),
                  num(10000000000) * pow(num(10), num(1, 2)));
  expect_one_form(pow(num(10), num(81, 2)) / e18 / num(1000000000000),
                  pow(num(10), num(21, 2)));
  EXPECT_NEAR(value_of(pow(num(10), num(81, 2)) / e18) / std::pow(10.0, 22.5),
              1.0, 1e-12);
}

// The coefficient of a tensor-to-scalar or tensor product joins such a power.
TEST(NumericRationalPower, PowerPastTheExactRangeHasOneFormInEveryDomain) {
  using namespace rational_power_test;
  auto A = make_expression<tensor>("A", 3, 2);
  auto const t = trace(A);
  auto const q = pow(num(10), num(41));
  auto const big = pow(num(10), num(40));
  auto const expected = q * t;
  for (auto const &e : {num(10) * t * big, t * num(10) * big,
                        (num(10) * t) * big, big * (num(10) * t)})
    EXPECT_EQ(e, expected) << to_string(e) << " vs " << to_string(expected);
  auto const negated = num(-10) * t * big;
  EXPECT_EQ(negated, -expected) << to_string(negated);
  EXPECT_EQ(num(10) * (big * A), q * A) << to_string(num(10) * (big * A));
}

TEST(NumericRationalPower, ValueIsUnchanged) {
  using namespace rational_power_test;
  EXPECT_NEAR(value_of(pow(num(2), num(5, 2))), std::pow(2.0, 2.5), 1e-12);
  EXPECT_NEAR(value_of(pow(num(2), num(-3, 2))), std::pow(2.0, -1.5), 1e-12);
  EXPECT_NEAR(value_of(pow(num(1, 2), num(3, 2))), std::pow(0.5, 1.5), 1e-12);
  EXPECT_NEAR(value_of(pow(num(3), num(-7, 3))), std::pow(3.0, -7.0 / 3.0),
              1e-12);
}

} // namespace numsim::cas

#endif // NUMERICRATIONALPOWERTEST_H
