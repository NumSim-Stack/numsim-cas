#ifndef SUMFORMTEST_H
#define SUMFORMTEST_H

#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/scalar/visitors/scalar_evaluator.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::cas {

// sin(x)^2 + cos(x)^2 is a rule on the terms of a sum, so the two meet
// wherever they stand in the operands.
TEST(SumForm, PythagoreanPairMeetsInALongerSum) {
  auto [x, y, z] = make_scalar_variable("sf_x", "sf_y", "sf_z");
  auto const s2 = pow(sin(x), 2);
  auto const c2 = pow(cos(x), 2);
  auto const expected = 1 + y + z;
  EXPECT_EQ((s2 + y) + (c2 + z), expected);
  EXPECT_EQ((c2 + z) + (s2 + y), expected);
  EXPECT_EQ((s2 + y + z) + c2, expected);
  EXPECT_EQ(s2 + (y + z + c2), expected);
  EXPECT_EQ((s2 + y) - (-c2 - z), expected);
  EXPECT_EQ((2 * s2 + c2 + y + z) - s2, expected);
  EXPECT_EQ((3 + s2) + (c2 - 4), get_scalar_zero());
  EXPECT_EQ((y - s2) - c2, y - 1);
  EXPECT_EQ(-s2 - c2, make_scalar_constant(-1));
  // only a pair of one sign is one: a scaled term or one negated term stays
  EXPECT_EQ((2 * s2 + y) + c2, 2 * s2 + c2 + y);
  EXPECT_EQ((y - s2) + c2, y - s2 + c2);
  EXPECT_EQ((s2 + y) + pow(cos(y), 2), s2 + y + pow(cos(y), 2));
}

// A negated or scaled term is appended to the node of an unshared sum, as a
// bare one is.
TEST(SumForm, NegatedAndScaledTermsAreAppendedInPlace) {
  auto [x, y, z, w] = make_scalar_variable("sn_x", "sn_y", "sn_z", "sn_w");
  auto s = x + y;
  auto const *node = s.data().get();
  s += -z;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, x + y - z);
  s += -2 * w;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, x + y - z - 2 * w);
  s = std::move(s) - x;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, y - z - 2 * w);
  s += 2 * w;
  EXPECT_EQ(s.data().get(), node);
  EXPECT_EQ(s, y - z);
  auto const other = s;
  s += -x;
  EXPECT_EQ(other, y - z);
  EXPECT_EQ(s, y - z - x);
}

// A sum is the same whether its terms come one by one, in reverse, as two
// halves or flipped and subtracted.
TEST(SumForm, SumIsRebuiltFromItsTerms) {
  auto [x, y, z] = make_scalar_variable("sr_x", "sr_y", "sr_z");
  std::vector<expression_holder<scalar_expression>> const sums{
      x + y,
      2 * x - y + 3,
      x - 2 * y * z - z,
      make_scalar_constant(0.5) + sin(x) - 3 * pow(y, 2) + x * y,
      2 * (x + y) + z - x,
      1 + pow(sin(x), 2) + pow(cos(y), 2) - exp(z)};
  for (auto const &sum : sums) {
    ASSERT_TRUE(is_same<scalar_add>(sum)) << to_string(sum);
    auto const &node = sum.get<scalar_add>();
    std::vector<expression_holder<scalar_expression>> terms;
    if (node.coeff().is_valid())
      terms.push_back(node.coeff());
    for (auto const &[key, term] : node.symbol_map())
      terms.push_back(term);
    expression_holder<scalar_expression> forward, backward, first, second;
    expression_holder<scalar_expression> flipped = get_scalar_zero();
    for (std::size_t i = 0; i < terms.size(); ++i) {
      forward += terms[i];
      backward += terms[terms.size() - 1 - i];
      (i % 2 ? first : second) += terms[i];
      flipped = flipped - terms[i];
    }
    EXPECT_EQ(forward, sum) << to_string(sum);
    EXPECT_EQ(backward, sum) << to_string(sum);
    EXPECT_EQ(first + second, sum) << to_string(sum);
    EXPECT_EQ(get_scalar_zero() - flipped, sum) << to_string(sum);
    EXPECT_EQ(sum - sum, get_scalar_zero());
    EXPECT_EQ(sum + (-sum), get_scalar_zero());
  }
}

// Like terms whose coefficients overflow when added are still one term: the
// sum of the two is kept as written and is its coefficient.
TEST(SumForm, LikeTermsJoinWhenTheirCoefficientsOverflow) {
  auto [x, y, z] = make_scalar_variable("so_x", "so_y", "so_z");
  auto const a = make_scalar_constant(1e308);
  auto const b = make_scalar_constant(1.5e308);
  auto const scaled = [](expression_holder<scalar_expression> coeff,
                         expression_holder<scalar_expression> const &core) {
    auto term = make_expression<scalar_mul>();
    term.get<scalar_mul>().push_back(core);
    term.get<scalar_mul>().set_coeff(std::move(coeff));
    return term;
  };
  auto const joined = scaled(a + b, x);
  EXPECT_EQ(to_string(joined), "(1e+308+1.5e+308)*so_x");
  EXPECT_EQ(a * x + b * x, joined);
  EXPECT_EQ(b * x + a * x, joined);
  EXPECT_EQ(x * a + x * b, joined);
  EXPECT_EQ(a * x - (-(b * x)), joined);
  EXPECT_EQ(a * x - (-b) * x, joined);
  EXPECT_EQ(-(a * x) - b * x, -joined);
  EXPECT_EQ(-(b * x) - a * x, -joined);
  EXPECT_EQ(to_string(-(a * x) - b * x), "-(1e+308+1.5e+308)*so_x");

  auto const twice = scaled(a + a, x);
  EXPECT_EQ(to_string(twice), "(1e+308+1e+308)*so_x");
  EXPECT_EQ(a * x + a * x, twice);
  EXPECT_EQ(-(a * x) - a * x, -twice);

  // in a longer sum, and for a product as the like term
  for (auto const &sum : {(a * x + y) + (b * x + z), (b * x + z) + (a * x + y),
                          y + a * x + z + b * x, (y + a * x) - (-z - b * x)}) {
    ASSERT_TRUE(is_same<scalar_add>(sum)) << to_string(sum);
    EXPECT_EQ(sum.get<scalar_add>().size(), 3u) << to_string(sum);
    EXPECT_EQ(sum, joined + y + z) << to_string(sum);
  }
  EXPECT_EQ((a * x + y) + a * x, twice + y);
  EXPECT_EQ(to_string(a * x * y + b * x * y), "(1e+308+1.5e+308)*so_x*so_y");
  EXPECT_EQ(a * x * y + y * x * b, b * y * x + x * y * a);

  // coefficients of opposite signs fold
  EXPECT_EQ(a * x - b * x, make_scalar_constant(-5e307) * x);
}

namespace sum_form_test {
using holder = expression_holder<scalar_expression>;

// The product of core with coeff as its coefficient, as like terms join.
inline holder scaled(holder coeff, holder const &core) {
  auto term = make_expression<scalar_mul>();
  term.get<scalar_mul>().push_back(core);
  term.get<scalar_mul>().set_coeff(std::move(coeff));
  return term;
}

inline long double as_long_double(scalar_number const &v) {
  return std::visit(
      [](auto const &n) -> long double {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, rational_t>)
          return static_cast<long double>(n.num) /
                 static_cast<long double>(n.den);
        else if constexpr (std::is_same_v<T, std::complex<double>>)
          return n.real();
        else if constexpr (std::is_same_v<T, big_exact>)
          return n.to_double();
        else
          return static_cast<long double>(n);
      },
      v.raw());
}

// The like terms c*x of `coeffs` in every order and grouping, as sums,
// differences and negations, alone and among y and z.
struct like_terms {
  holder x, y, z;
  std::vector<scalar_number> coeffs;
  // a symbol inside x, for an x that is not a symbol itself
  holder inner{};

  holder term(std::size_t i) const {
    if (coeffs[i] == scalar_number{1})
      return x;
    if (coeffs[i] == scalar_number{-1})
      return -x;
    return make_scalar_constant(coeffs[i]) * x;
  }

  // Calls check(sum, whether y and whether z are in it, the spelling).
  template <typename Check> void each_spelling(Check const &check) const {
    std::vector<std::size_t> order(coeffs.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    do {
      std::string name;
      for (auto const i : order)
        name += std::to_string(i);
      auto const n = order.size();
      auto forward = term(order[0]);
      auto backward = term(order[n - 1]);
      auto differences = term(order[0]);
      auto negated = -term(order[0]);
      auto appended = y;
      for (std::size_t i = 1; i < n; ++i) {
        forward += term(order[i]);
        backward = term(order[n - 1 - i]) + backward;
        differences = differences - (-term(order[i]));
        negated = negated - term(order[i]);
      }
      for (auto const i : order)
        appended += term(i);
      check(forward, false, false, name + " forward");
      check(backward, false, false, name + " backward");
      check(differences, false, false, name + " differences");
      check(-negated, false, false, name + " negated");
      check(appended, true, false, name + " appended to y");
      for (std::size_t k = 1; k < n; ++k) {
        auto left = term(order[0]);
        auto right = term(order[k]);
        for (std::size_t i = 1; i < k; ++i)
          left += term(order[i]);
        for (std::size_t i = k + 1; i < n; ++i)
          right += term(order[i]);
        auto const split = name + " split at " + std::to_string(k);
        check(left + right, false, false, split);
        check((left + y) + right, true, false, split + " with y");
        check((left + y) + (right + z), true, true, split + " with y, z");
        check((y + left) - (-z - right), true, true, split + " subtracted");
      }
    } while (std::next_permutation(order.begin(), order.end()));
  }

  // Every spelling is `expected`, plus y and z where they are in it, and has
  // the value of the sum. The value is checked where a long double holds it
  // and every product on the way to it.
  void expect_one_form(holder const &expected) const {
    long double sum = 0, size = 0;
    for (auto const &c : coeffs) {
      sum += as_long_double(c);
      size += std::fabs(as_long_double(c));
    }
    each_spelling(
        [&](holder const &e, bool has_y, bool has_z, std::string const &name) {
          auto want_form = expected;
          if (has_y)
            want_form = want_form + y;
          if (has_z)
            want_form = want_form + z;
          EXPECT_EQ(e, want_form) << name << ": " << to_string(e);
          scalar_evaluator<long double> ev;
          if (is_same<scalar>(x))
            ev.set(x, 0.5L);
          if (inner.is_valid())
            ev.set(inner, 0.5L);
          ev.set(y, 0.25L);
          ev.set(z, 0.125L);
          auto const at = ev.apply(x);
          // Where long double has the range of a double, a product inside a
          // sum of numbers near that range overflows before the sum is taken.
          using wide = std::numeric_limits<long double>;
          bool const has_headroom =
              wide::max_exponent > std::numeric_limits<double>::max_exponent;
          if (!std::isfinite(size * std::fabs(at)) ||
              (!has_headroom && size > 1e300L))
            return;
          auto const want =
              sum * at + (has_y ? 0.25L : 0.0L) + (has_z ? 0.125L : 0.0L);
          EXPECT_LE(std::fabs(ev.apply(e) - want),
                    1e-12L * (size * std::fabs(at) + 1.0L))
              << name << ": " << to_string(e);
        });
  }
};
} // namespace sum_form_test

// Like terms whose coefficients sum past int64 fold exactly: exact numbers
// are unbounded, so a further like term joins the folded coefficient.
TEST(SumForm, CoefficientPastInt64IsNotOverwritten) {
  using namespace sum_form_test;
  auto [x, y, z] = make_scalar_variable("sk_x", "sk_y", "sk_z");
  auto const B = make_scalar_constant(std::int64_t{9000000000000000000});
  auto const r = make_scalar_constant(scalar_number{1, 3037000507});
  auto const q = make_scalar_constant(scalar_number{1, 3037000493});
  auto const four = scaled(B + B + B + B, x);
  EXPECT_EQ(to_string(four), "36000000000000000000*sk_x");
  EXPECT_EQ(B * x + B * x + B * x + B * x, four);
  EXPECT_EQ((B * x + B * x) + (B * x + B * x), four);
  EXPECT_EQ((B * x + B * x + y) + (B * x + B * x + z), four + y + z);
  auto const rationals = (r * x + q * x + y) + (r * x + q * x + z);
  EXPECT_EQ(to_string(rationals),
            "(12148002000/9223372037000249951)*sk_x+sk_y+sk_z");
  EXPECT_EQ(rationals, (r * x + r * x + q * x + q * x) + y + z);

  // a number or a symbol joins the folded coefficient
  EXPECT_EQ(to_string(B * x + B * x + x), "18000000000000000001*sk_x");
  EXPECT_EQ(B * x + B * x + x, x + B * x + B * x);
  EXPECT_EQ(B * x + B * x + x, B * x + x + B * x);
  EXPECT_EQ(to_string(r * x + q * x + x),
            "(9223372043074250951/9223372037000249951)*sk_x");
  EXPECT_EQ(r * x + q * x + x, x + r * x + q * x);
  EXPECT_EQ(to_string(B * x * y + B * y * x + x * y * B),
            "27000000000000000000*sk_x*sk_y");

  // c*S - S for a sum S and a c past int64
  auto const S = y + z;
  auto const twice = B * S + B * S;
  EXPECT_EQ(to_string(twice), "18000000000000000000*(sk_y+sk_z)");
  EXPECT_EQ(to_string(twice - S), "17999999999999999999*(sk_y+sk_z)");
  EXPECT_EQ(twice - B * S, B * S);

  // a coefficient that is no sum of numbers stays as it is: twice the term
  auto const huge = make_scalar_constant(scalar_number{1e308});
  auto const square = huge * huge;
  ASSERT_FALSE(is_same<scalar_constant>(square)) << to_string(square);
  auto const opaque = scaled(square, x);
  auto const twice_opaque = opaque + scaled(square, x);
  EXPECT_EQ(to_string(twice_opaque), "2*pow(1e+308,2)*sk_x");
  EXPECT_EQ(twice_opaque, 2 * opaque);
  EXPECT_EQ(y + opaque + scaled(square, x), y + twice_opaque);
}

// Like terms of one core are one term in every order and grouping, also when
// their coefficients sum past int64 or to a rational past it: the coefficient
// is the exact sum.
TEST(SumForm, LikeTermsWithCoefficientsPastInt64JoinInEveryOrder) {
  using namespace sum_form_test;
  auto [x, y, z] = make_scalar_variable("sj_x", "sj_y", "sj_z");
  scalar_number const B{std::int64_t{9000000000000000000}};
  scalar_number const r{1, 3037000507};
  scalar_number const q{1, 3037000493};
  scalar_number const one{1};
  auto const c = [](scalar_number const &v) { return make_scalar_constant(v); };
  auto const expect = [&](std::vector<scalar_number> coeffs,
                          holder const &expected, std::string const &printed) {
    EXPECT_EQ(to_string(expected), printed);
    like_terms{x, y, z, std::move(coeffs)}.expect_one_form(expected);
  };
  std::string const b = "9000000000000000000";
  std::string const qs = "1/3037000493";
  std::string const d = "9223372037000249951";

  expect({B, B}, c(B + B) * x, "18000000000000000000*sj_x");
  expect({B, B, B}, c(B + B + B) * x, "27000000000000000000*sj_x");
  expect({B, B, B, B, B}, c(B + B + B + B + B) * x,
         "45000000000000000000*sj_x");
  expect({-B, -B, -B}, -(c(B + B + B) * x), "-27000000000000000000*sj_x");
  // numbers that cancel are gone, whatever stands between them
  expect({B, B, -B}, c(B) * x, b + "*sj_x");
  expect({B, B, -B, -B}, get_scalar_zero(), "0");
  expect({B, B, B, -B}, c(B + B) * x, "18000000000000000000*sj_x");
  expect({B, B, B, -B, -B}, c(B) * x, b + "*sj_x");
  expect({r, q, -r}, c(q) * x, "(" + qs + ")*sj_x");
  expect({B, B, r, -r}, c(B + B) * x, "18000000000000000000*sj_x");
  // a small number joins a coefficient past int64
  expect({B, B, one}, c(B + B + one) * x, "18000000000000000001*sj_x");
  expect({B, B, -one}, c(B + B - one) * x, "17999999999999999999*sj_x");
  expect({-B, -B, one}, -(c(B + B - one) * x), "-17999999999999999999*sj_x");
  expect({B, B, scalar_number{0.5}}, c(scalar_number{1.8e19}) * x,
         "1.8e+19*sj_x");
  // rationals, and both kinds together
  expect({r, q}, c(r + q) * x, "(6074001000/" + d + ")*sj_x");
  expect({r, q, r}, c(r + r + q) * x, "(9111001493/" + d + ")*sj_x");
  expect({B, B, r}, c(B + B + r) * x,
         "(54666009126000000000000000001/3037000507)*sj_x");
  expect({B, B, -r}, c(B + B - r) * x,
         "(54666009125999999999999999999/3037000507)*sj_x");
  expect({-B, -B, r}, -(c(B + B - r) * x),
         "-(54666009125999999999999999999/3037000507)*sj_x");
  expect({B, B, r, q}, c(B + B + r + q) * x,
         "(166020696666004499118000000006074001000/" + d + ")*sj_x");
  expect({q, -r}, c(q - r) * x, "(14/" + d + ")*sj_x");
  expect({r, -q}, -(c(q - r) * x), "-(14/" + d + ")*sj_x");
}

// Coefficients of one sign whose sum is past the range of a double join the
// same way, so the form does not depend on which like term the sum finds
// first.
TEST(SumForm, LikeTermsWithOverflowingCoefficientsJoinInEveryOrder) {
  using namespace sum_form_test;
  auto [x, y, z] = make_scalar_variable("sd_x", "sd_y", "sd_z");
  scalar_number const a{1e308};
  scalar_number const b{1.5e308};
  auto const c = [](scalar_number const &v) { return make_scalar_constant(v); };
  auto const expect = [&](std::vector<scalar_number> coeffs,
                          holder const &expected, std::string const &printed) {
    EXPECT_EQ(to_string(expected), printed);
    like_terms{x, y, z, std::move(coeffs)}.expect_one_form(expected);
  };
  expect({a, b}, scaled(c(a) + c(b), x), "(1e+308+1.5e+308)*sd_x");
  expect({a, a, a}, scaled(c(a) + c(a) + c(a), x),
         "(1e+308+1e+308+1e+308)*sd_x");
  expect({a, b, a}, scaled(c(a) + c(a) + c(b), x),
         "(1e+308+1e+308+1.5e+308)*sd_x");
  expect({a, b, a, b}, scaled(c(a) + c(a) + c(b) + c(b), x),
         "(1e+308+1e+308+1.5e+308+1.5e+308)*sd_x");
  expect({-a, -b, -a, -b}, -scaled(c(a) + c(a) + c(b) + c(b), x),
         "-(1e+308+1e+308+1.5e+308+1.5e+308)*sd_x");
  expect({a, b, a, b, a}, scaled(c(a) + c(a) + c(a) + c(b) + c(b), x),
         "(1e+308+1e+308+1e+308+1.5e+308+1.5e+308)*sd_x");
  // a sum past the range of a double is no real number: a number of the
  // other sign stays a term of its own, in the spelling main has it too
  EXPECT_EQ(to_string((c(a) * x + c(b) * x) - c(a) * x),
            "-1e+308*sd_x+(1e+308+1.5e+308)*sd_x");
  EXPECT_EQ(c(a) * x - c(a) * x + c(b) * x, c(b) * x);
  expect({a, b, scalar_number{1}}, scaled(c(a) + c(b), x),
         "(1e+308+1.5e+308)*sd_x");

  // a term with an inf keeps its own slot, next to the joined ones
  auto const inf = c(scalar_number{std::numeric_limits<double>::infinity()});
  auto const joined = scaled(c(a) + c(b), x);
  auto const ax = c(a) * x;
  auto const bx = c(b) * x;
  for (auto const &sum : {ax + bx + inf * x, inf * x + ax + bx,
                          ax + inf * x + bx, (ax + inf * x) + (bx + y) - y}) {
    ASSERT_TRUE(is_same<scalar_add>(sum)) << to_string(sum);
    EXPECT_EQ(sum, joined + inf * x) << to_string(sum);
  }
  EXPECT_EQ(inf * x + 2 * x + 3 * x, 2 * x + inf * x + 3 * x);
  EXPECT_EQ(to_string(3 * x + inf * x + 2 * x), "5*sd_x+inf*sd_x");
}

// Like terms next to a like term that stays apart (its number is past the
// range of a double) still join each other, in every order and grouping.
TEST(SumForm, LikeTermsJoinNextToATermThatStaysApart) {
  using namespace sum_form_test;
  auto [x, y, z] = make_scalar_variable("sa_x", "sa_y", "sa_z");
  scalar_number const a{1.5e308};
  scalar_number const third{1, 3};
  auto const c = [](scalar_number const &v) { return make_scalar_constant(v); };
  auto const root = sqrt(c(2));
  auto const cube_root = pow(c(2), c(third));
  ASSERT_TRUE(detail::holds_nonfinite(c(a) * root));
  auto const expect = [&](holder const &core, std::vector<scalar_number> coeffs,
                          holder const &expected, std::string const &printed,
                          holder const &inner = {}) {
    EXPECT_EQ(to_string(expected), printed);
    like_terms{core, y, z, std::move(coeffs), inner}.expect_one_form(expected);
  };
  expect(root, {a, 2, 3}, 5 * root + c(a) * root, "5*sqrt(2)+1.5e+308*sqrt(2)");
  expect(root, {a, 1, -1}, c(a) * root, "1.5e+308*sqrt(2)");
  expect(root, {a, third, 1}, c(scalar_number{4, 3}) * root + c(a) * root,
         "(4/3)*sqrt(2)+1.5e+308*sqrt(2)");
  expect(cube_root, {a, 2, 3}, 5 * cube_root + c(a) * cube_root,
         "5*pow(2,1/3)+1.5e+308*pow(2,1/3)");
  expect(root * x, {a, 2, 3}, 5 * (root * x) + c(a) * (root * x),
         "5*sa_x*sqrt(2)+1.5e+308*sa_x*sqrt(2)", x);
}

// The wrapped scalars of a tensor-to-scalar sum are one term, wherever they
// stand in the operands; its number is a number of the sum, and without
// another term the sum is one wrapped scalar.
TEST(SumForm, WrappedScalarsOfATensorToScalarSumAreOneTerm) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  auto [x, y] = make_scalar_variable("sw_x", "sw_y");
  auto const A = make_expression<tensor>("sw_A", 3, 2);
  auto const tr = trace(A);
  auto const d = det(A);
  auto const w = [](expression_holder<scalar_expression> const &s) {
    return traits::from_scalar(s);
  };
  auto const expected = (tr + d) + w(x + y) + 3;
  ASSERT_TRUE(is_same<tensor_to_scalar_add>(expected));
  auto const &sum = expected.get<tensor_to_scalar_add>();
  EXPECT_EQ(sum.size(), 3u);
  EXPECT_EQ(sum.coeff(), traits::make_constant(3));
  EXPECT_TRUE(sum.symbol_map().contains(w(x + y)));
  EXPECT_EQ((tr + w(x)) + (d + w(y + 3)), expected);
  EXPECT_EQ((d + w(y + 3)) + (tr + w(x)), expected);
  EXPECT_EQ((tr + w(x + 1)) - (-d - w(y + 2)), expected);
  EXPECT_EQ(w(x + 3) + ((tr + d) + w(y)), expected);
  EXPECT_EQ(((tr + d) + w(2 * x + y) + 3) - w(x), expected);
  // without another term the sum is one wrapped scalar
  EXPECT_EQ((tr + w(x + y + 3)) - tr, w(x + y + 3));
  EXPECT_EQ((tr + w(x)) + (w(y + 3) - tr), w(x + y + 3));
  EXPECT_EQ((tr + w(x)) - (tr + w(x)), traits::zero());
  EXPECT_EQ((tr + w(x) + 2) - w(x), tr + 2);
}

// A refused join of like terms that hold a number that is not finite keeps
// them as terms of the one flat tensor-to-scalar sum, in every grouping.
TEST(SumForm, RefusedJoinKeepsATensorToScalarSumFlat) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  using holder = expression_holder<tensor_to_scalar_expression>;
  auto const A = make_expression<tensor>("sr_A", 3, 2);
  auto const tr = trace(A);
  auto const d = det(A);
  auto const U =
      traits::make_constant(std::numeric_limits<double>::infinity()) * tr;
  auto const flat = [](holder const &e) {
    if (!is_same<tensor_to_scalar_add>(e))
      return true;
    auto const &terms = e.get<tensor_to_scalar_add>().symbol_map();
    return std::ranges::none_of(terms, [](auto const &t) {
      return is_same<tensor_to_scalar_add>(t.second);
    });
  };
  std::vector<holder> const forms{(U + d) - U,  (d + U) - U,  (tr + d) + U,
                                  U + (tr + d), (d + U) + tr, (3 * tr + d) + U,
                                  d - (U - tr)};
  for (auto const &e : forms)
    EXPECT_TRUE(flat(e)) << to_string(e);
  EXPECT_EQ(to_string((tr + d) + U), to_string((d + U) + tr));
  EXPECT_EQ(to_string((tr + d) + U), to_string(U + (tr + d)));
  EXPECT_EQ(to_string((tr + d) + U), to_string(d - (-U - tr)));
}

// Numbers kept as written are numbers of a tensor-to-scalar sum and no
// wrapped scalar, so the sum has one form in every grouping.
TEST(SumForm, KeptNumbersOfATensorToScalarSumAreNoWrappedScalar) {
  using traits = domain_traits<tensor_to_scalar_expression>;
  using holder = expression_holder<tensor_to_scalar_expression>;
  auto const n = traits::make_constant(1e308);
  auto const d = det(make_expression<tensor>("sk_A", 3, 2));
  auto const numbers = (n + n) + n;
  EXPECT_FALSE(is_same<tensor_to_scalar_scalar_wrapper>(numbers))
      << to_string(numbers);
  auto const expected = numbers + d;
  std::vector<holder> const forms{(n + n) + (n + d), n + (n + (n + d)),
                                  ((n + d) + n) + n, (d + n) + (n + n),
                                  d + ((n + n) + n), (n + (n + n)) + d};
  for (auto const &e : forms) {
    EXPECT_EQ(e, expected) << to_string(e);
    EXPECT_EQ(to_string(e), to_string(expected));
  }
}

} // namespace numsim::cas

#endif // SUMFORMTEST_H
