#ifndef SCALAR_ASSUME_HELPER_TEST_H
#define SCALAR_ASSUME_HELPER_TEST_H

#include "SealTestHelpers.h"
#include <gtest/gtest.h>
#include <initializer_list>
#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/scalar/scalar_assume.h>
#include <set>
#include <string_view>

// These tests exercise the deprecated helpers on purpose.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace numsim::cas {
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

// Asserts `tag` through the deprecated helper on a fresh symbol and checks
// that exactly `expected` is held, published as one new assertion.
template <typename Tag>
void expect_helper_adds(Tag tag, fact_set const &expected) {
  auto [s] = make_scalar_variable("s");
  auto const before = epoch();
  assume(s, tag);
  EXPECT_EQ(held(s), expected);
  EXPECT_EQ(epoch(), before + 1);
  // a symbol's facts are asserted; inference never stamps them
  EXPECT_FALSE(s.get().assumptions().inferred());
  assume(s, tag);
  EXPECT_EQ(epoch(), before + 1);
  EXPECT_EQ(held(s), expected);
}
} // namespace

TEST(DeprecatedScalarAssume, EveryHelperAddsItsImpliedFacts) {
  expect_helper_adds(positive{},
                     facts({positive{}, nonnegative{}, nonzero{}, real_tag{}}));
  expect_helper_adds(negative{},
                     facts({negative{}, nonpositive{}, nonzero{}, real_tag{}}));
  expect_helper_adds(nonnegative{}, facts({nonnegative{}, real_tag{}}));
  expect_helper_adds(nonpositive{}, facts({nonpositive{}, real_tag{}}));
  expect_helper_adds(nonzero{}, facts({nonzero{}}));
  expect_helper_adds(integer{}, facts({integer{}, rational{}, real_tag{}}));
  expect_helper_adds(even{},
                     facts({even{}, integer{}, rational{}, real_tag{}}));
  expect_helper_adds(odd{}, facts({odd{}, integer{}, rational{}, real_tag{}}));
  expect_helper_adds(prime{},
                     facts({prime{}, integer{}, positive{}, nonnegative{},
                            nonzero{}, rational{}, real_tag{}}));
  expect_helper_adds(rational{}, facts({rational{}, real_tag{}}));
  expect_helper_adds(real_tag{}, facts({real_tag{}}));
}

TEST(DeprecatedScalarAssume, FluentAssertionTakesTheSamePath) {
  auto [p, q] = make_scalar_variable("p", "q");
  assume(p, prime{});
  auto const before = epoch();
  q.assumption(prime{});
  EXPECT_EQ(epoch(), before + 1);
  EXPECT_EQ(held(q), held(p));
  EXPECT_FALSE(q.get().assumptions().inferred());
}

TEST(DeprecatedScalarAssume, ImpliedOrHeldFactsLeaveTheEpochAlone) {
  auto [x] = make_scalar_variable("x");
  assume(x, prime{});
  auto const asserted = held(x);
  auto const before = epoch();
  assume(x, positive{});
  assume(x, nonnegative{});
  assume(x, nonzero{});
  assume(x, integer{});
  assume(x, rational{});
  assume(x, real_tag{});
  EXPECT_EQ(epoch(), before);

  // after use, held facts are still accepted as no-ops
  [[maybe_unused]] auto const used = x + 1;
  EXPECT_NO_THROW(assume(x, prime{}));
  EXPECT_NO_THROW(assume(x, positive{}));
  EXPECT_EQ(epoch(), before);
  EXPECT_EQ(held(x), asserted);
}

TEST(DeprecatedScalarAssume, ContradictionsAreRejected) {
  auto [x, n] = make_scalar_variable("x", "n");
  assume(x, positive{});
  assume(n, even{});
  auto const x_facts = held(x);
  auto const n_facts = held(n);
  auto const before = epoch();
  EXPECT_THROW(assume(x, negative{}), invalid_assumption_error);
  EXPECT_THROW(assume(x, nonpositive{}), invalid_assumption_error);
  EXPECT_THROW(assume(n, odd{}), invalid_assumption_error);
  EXPECT_EQ(epoch(), before);
  EXPECT_EQ(held(x), x_facts);
  EXPECT_EQ(held(n), n_facts);

  // a contradiction is reported as such, also on a used symbol
  [[maybe_unused]] auto const used = x * n;
  try {
    assume(x, negative{});
    ADD_FAILURE() << "nothing was thrown";
  } catch (invalid_assumption_error const &error) {
    EXPECT_NE(std::string_view{error.what()}, detail::used_symbol_message);
  }
  EXPECT_EQ(held(x), x_facts);
}

// A rejected new fact commits none of its implications.
TEST(DeprecatedScalarAssume, ARejectedAssertionCommitsNothing) {
  auto [x] = make_scalar_variable("x");
  assume(x, nonnegative{});
  [[maybe_unused]] auto const used = x + 1;
  auto const before = epoch();
  EXPECT_SEALED(assume(x, prime{}));
  EXPECT_EQ(held(x), facts({nonnegative{}, real_tag{}}));
  EXPECT_EQ(epoch(), before);
}

TEST(DeprecatedScalarAssume, OnlyNamedSymbolsOwnAssertions) {
  auto [x] = make_scalar_variable("x");
  assume(x, positive{});
  auto const sum = x + 1;
  auto const constant = make_expression<scalar_constant>(2);
  auto const before = epoch();
  EXPECT_THROW(assume(sum, nonzero{}), invalid_assumption_error);
  EXPECT_THROW(assume(constant, integer{}), invalid_assumption_error);
  EXPECT_THROW(assume(make_expression<scalar_zero>(), real_tag{}),
               invalid_assumption_error);
  EXPECT_EQ(epoch(), before);
  EXPECT_FALSE(sum.get().assumptions().contains(nonzero{}));

  // the t2s wrapper hands assertions to its scalar symbol
  auto wrapped = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  EXPECT_NO_THROW(wrapped.assumption(positive{}));
  EXPECT_EQ(epoch(), before);
  EXPECT_SEALED(wrapped.assumption(integer{}));
  EXPECT_FALSE(x.get().assumptions().contains(integer{}));
}

// A used symbol takes no new fact, so the assertions still permitted after
// a compound is built are held facts on its leaves and new facts on unused
// symbols. The compound keeps its proofs and re-derives when the epoch moves.
TEST(DeprecatedScalarAssume, BuiltCompoundsFollowLaterPermittedAssertions) {
  auto [x, y, z] = make_scalar_variable("x", "y", "z");
  assume(x, positive{});
  assume(y, nonnegative{});
  auto const sum = x + y;
  auto const product = x * y;
  ASSERT_TRUE(is_positive(sum));
  ASSERT_TRUE(is_nonnegative(product));
  ASSERT_FALSE(is_positive(product));

  // held facts on the leaves: no new epoch, nothing to re-derive
  auto const before = epoch();
  assume(x, nonzero{});
  assume(y, real_tag{});
  EXPECT_EQ(epoch(), before);
  EXPECT_FALSE(sum.get().assumptions().stale(epoch()));

  // a new fact on an unused symbol moves the epoch; both compounds
  // re-derive and keep what they proved
  assume(z, negative{});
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
  EXPECT_SEALED(assume(y, positive{}));
  EXPECT_FALSE(is_positive(product));
}
} // namespace numsim::cas

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#endif // SCALAR_ASSUME_HELPER_TEST_H
