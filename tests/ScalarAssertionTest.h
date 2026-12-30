#ifndef SCALAR_ASSERTION_TEST_H
#define SCALAR_ASSERTION_TEST_H

#include "SealTestHelpers.h"
#include <functional>
#include <gtest/gtest.h>
#include <initializer_list>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/scalar_assume.h>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace numsim::tenscas {
namespace {
using helper_scalar = expression_holder<scalar_expression>;
// Facts by variant index: the tags themselves have no operator==.
using fact_set = std::set<std::size_t>;

fact_set facts(std::initializer_list<numeric_assumption> tags) {
  fact_set result;
  for (auto const &tag : tags)
    result.insert(tag.index());
  return result;
}

fact_set held(helper_scalar const &s) {
  fact_set result;
  for (auto const &tag : s.get().assumptions().data())
    result.insert(tag.index());
  return result;
}

std::uint64_t epoch() { return detail::current_assumption_epoch(); }

// Asserts `tag` through assumption() on a fresh symbol and checks
// that exactly `expected` is held, published as one new assertion.
template <typename Tag>
void expect_assertion_adds(Tag tag, fact_set const &expected) {
  auto [s] = make_scalar_variable("s");
  auto const before = epoch();
  s.assumption(tag);
  EXPECT_EQ(held(s), expected);
  EXPECT_EQ(epoch(), before + 1);
  // a symbol's facts are asserted; inference never stamps them
  EXPECT_FALSE(s.get().assumptions().inferred());
  s.assumption(tag);
  EXPECT_EQ(epoch(), before + 1);
  EXPECT_EQ(held(s), expected);
}
} // namespace

TEST(ScalarAssertion, EveryTagAddsItsImpliedFacts) {
  expect_assertion_adds(
      positive{}, facts({positive{}, nonnegative{}, nonzero{}, real_tag{}}));
  expect_assertion_adds(
      negative{}, facts({negative{}, nonpositive{}, nonzero{}, real_tag{}}));
  expect_assertion_adds(nonnegative{}, facts({nonnegative{}, real_tag{}}));
  expect_assertion_adds(nonpositive{}, facts({nonpositive{}, real_tag{}}));
  expect_assertion_adds(nonzero{}, facts({nonzero{}}));
  expect_assertion_adds(integer{}, facts({integer{}, rational{}, real_tag{}}));
  expect_assertion_adds(even{},
                        facts({even{}, integer{}, rational{}, real_tag{}}));
  expect_assertion_adds(
      odd{}, facts({odd{}, nonzero{}, integer{}, rational{}, real_tag{}}));
  expect_assertion_adds(prime{},
                        facts({prime{}, integer{}, positive{}, nonnegative{},
                               nonzero{}, rational{}, real_tag{}}));
  expect_assertion_adds(rational{}, facts({rational{}, real_tag{}}));
  expect_assertion_adds(real_tag{}, facts({real_tag{}}));
}

TEST(ScalarAssertion, ImpliedOrHeldFactsLeaveTheEpochAlone) {
  auto [x] = make_scalar_variable("x");
  x.assumption(prime{});
  auto const asserted = held(x);
  auto const before = epoch();
  x.assumption(positive{});
  x.assumption(nonnegative{});
  x.assumption(nonzero{});
  x.assumption(integer{});
  x.assumption(rational{});
  x.assumption(real_tag{});
  EXPECT_EQ(epoch(), before);

  // after use, held facts are still accepted as no-ops
  [[maybe_unused]] auto const used = x + 1;
  EXPECT_NO_THROW(x.assumption(prime{}));
  EXPECT_NO_THROW(x.assumption(positive{}));
  EXPECT_EQ(epoch(), before);
  EXPECT_EQ(held(x), asserted);
}

TEST(ScalarAssertion, ContradictionsAreRejected) {
  auto [x, n] = make_scalar_variable("x", "n");
  x.assumption(positive{});
  n.assumption(even{});
  auto const x_facts = held(x);
  auto const n_facts = held(n);
  auto const before = epoch();
  EXPECT_THROW(x.assumption(negative{}), invalid_assumption_error);
  EXPECT_THROW(x.assumption(nonpositive{}), invalid_assumption_error);
  EXPECT_THROW(n.assumption(odd{}), invalid_assumption_error);
  EXPECT_EQ(epoch(), before);
  EXPECT_EQ(held(x), x_facts);
  EXPECT_EQ(held(n), n_facts);

  // a contradiction is reported as such, also on a used symbol
  [[maybe_unused]] auto const used = x * n;
  try {
    x.assumption(negative{});
    ADD_FAILURE() << "nothing was thrown";
  } catch (invalid_assumption_error const &error) {
    EXPECT_NE(std::string_view{error.what()}, detail::used_symbol_message);
  }
  EXPECT_EQ(held(x), x_facts);
}

// A rejected new fact commits none of its implications.
TEST(ScalarAssertion, ARejectedAssertionCommitsNothing) {
  auto [x] = make_scalar_variable("x");
  x.assumption(nonnegative{});
  [[maybe_unused]] auto const used = x + 1;
  auto const before = epoch();
  EXPECT_SEALED(x.assumption(prime{}));
  EXPECT_EQ(held(x), facts({nonnegative{}, real_tag{}}));
  EXPECT_EQ(epoch(), before);
}

TEST(ScalarAssertion, OnlyNamedSymbolsOwnAssertions) {
  auto [x] = make_scalar_variable("x");
  x.assumption(positive{});
  auto sum = x + 1;
  auto constant = make_expression<scalar_constant>(2);
  auto const sum_facts = held(sum);
  auto const constant_facts = held(constant);
  auto const before = epoch();
  EXPECT_THROW(sum.assumption(nonzero{}), invalid_assumption_error);
  EXPECT_THROW(constant.assumption(integer{}), invalid_assumption_error);
  EXPECT_THROW((make_expression<scalar_zero>()).assumption(real_tag{}),
               invalid_assumption_error);
  EXPECT_EQ(epoch(), before);
  EXPECT_EQ(held(sum), sum_facts);
  EXPECT_EQ(held(constant), constant_facts);

  // the t2s wrapper hands assertions to its scalar symbol
  auto wrapped = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  EXPECT_NO_THROW(wrapped.assumption(positive{}));
  EXPECT_EQ(epoch(), before);
  EXPECT_SEALED(wrapped.assumption(integer{}));
  EXPECT_FALSE(x.get().assumptions().contains(integer{}));
}

namespace {
// Each assertable tag, by name, as a call on a symbol.
struct named_assertion {
  std::string_view name;
  std::function<void(helper_scalar const &)> assert_on;
};

template <typename... Tags> std::vector<named_assertion> assertions_of() {
  return {named_assertion{detail::scalar_fact_closure<Tags>::name,
                          [](helper_scalar s) { s.assumption(Tags{}); }}...};
}

std::vector<named_assertion> all_assertions() {
  return assertions_of<positive, negative, nonnegative, nonpositive, nonzero,
                       integer, even, odd, prime, rational, real_tag>();
}

// Pairs of tags no value satisfies together, written from their meaning.
bool excludes(std::string_view a, std::string_view b) {
  static std::set<std::pair<std::string_view, std::string_view>> const pairs = {
      {"positive", "negative"},    {"positive", "nonpositive"},
      {"negative", "nonnegative"}, {"negative", "prime"},
      {"nonpositive", "prime"},    {"even", "odd"}};
  return pairs.contains({a, b}) || pairs.contains({b, a});
}
} // namespace

TEST(ScalarAssertion, TagsContradictExactlyTheExcludedTags) {
  for (auto const &first : all_assertions()) {
    for (auto const &second : all_assertions()) {
      auto [s] = make_scalar_variable("s");
      first.assert_on(s);
      auto const asserted = held(s);
      auto const before = epoch();
      bool rejected = false;
      try {
        second.assert_on(s);
      } catch (invalid_assumption_error const &) {
        rejected = true;
      }
      EXPECT_EQ(rejected, excludes(first.name, second.name))
          << first.name << " then " << second.name;
      if (rejected) {
        EXPECT_EQ(held(s), asserted) << first.name << " then " << second.name;
        EXPECT_EQ(epoch(), before);
      }
    }
  }
}

// Nonnegative and nonpositive leave only zero: a third fact must allow it.
TEST(ScalarAssertion, ZeroIsTheOnlyValueBothSignedBoundsAllow) {
  for (auto const &third : all_assertions()) {
    auto [s] = make_scalar_variable("s");
    s.assumption(nonnegative{});
    s.assumption(nonpositive{});
    bool rejected = false;
    try {
      third.assert_on(s);
    } catch (invalid_assumption_error const &) {
      rejected = true;
    }
    bool const zero_allowed =
        third.name != "positive" && third.name != "negative" &&
        third.name != "nonzero" && third.name != "odd" && third.name != "prime";
    EXPECT_EQ(rejected, !zero_allowed) << third.name;
  }
}

TEST(ScalarAssertion, MessagesNameTheTag) {
  auto [x, y] = make_scalar_variable("x", "y");
  x.assumption(positive{});
  y.assumption(positive{});
  auto const message = [](auto &&assert_fact) {
    try {
      assert_fact();
    } catch (invalid_assumption_error const &error) {
      return std::string{error.what()};
    }
    return std::string{};
  };
  EXPECT_EQ(
      message([&] { x.assumption(negative{}); }),
      "assumption(negative): contradicts the symbol's existing 'positive' "
      "assumption");
  EXPECT_EQ(message([&] { y.assumption(nonpositive{}); }),
            "assumption(nonpositive): contradicts the symbol's existing "
            "'positive' assumption");
  static_assert(detail::scalar_fact_closure<positive>::name == "positive");
  static_assert(detail::scalar_fact_closure<real_tag>::name == "real");
}

// A used symbol takes no new fact, so the assertions still permitted after
// a compound is built are held facts on its leaves and new facts on unused
// symbols. The compound keeps its proofs and re-derives when the epoch moves.
TEST(ScalarAssertion, BuiltCompoundsFollowLaterPermittedAssertions) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  x.assumption(positive{});
  y.assumption(nonnegative{});
  auto const sum = x + y;
  auto const product = x * y;
  ASSERT_TRUE(is_positive(sum));
  ASSERT_TRUE(is_nonnegative(product));
  ASSERT_FALSE(is_positive(product));

  // held facts on the leaves: no new epoch, nothing to re-derive
  auto const before = epoch();
  x.assumption(nonzero{});
  y.assumption(real_tag{});
  EXPECT_EQ(epoch(), before);
  EXPECT_FALSE(sum.get().assumptions().stale(epoch()));

  // a new fact on an unused symbol moves the epoch; both compounds
  // re-derive and keep what they proved
  z.assumption(negative{});
  EXPECT_GT(epoch(), before);
  EXPECT_TRUE(sum.get().assumptions().stale(epoch()));
  EXPECT_TRUE(is_positive(sum));
  EXPECT_TRUE(is_nonnegative(product));
  EXPECT_FALSE(is_positive(product));
  EXPECT_FALSE(sum.get().assumptions().stale(epoch()));

  // a compound built with the newly asserted symbol learns its fact
  auto const shifted = z - x;
  EXPECT_TRUE(is_negative(shifted));
  EXPECT_TRUE(is_negative(z * sum));

  // a new fact on a leaf of a built compound is rejected and changes nothing
  EXPECT_SEALED(y.assumption(positive{}));
  EXPECT_FALSE(is_positive(product));
}
} // namespace numsim::tenscas

#endif // SCALAR_ASSERTION_TEST_H
