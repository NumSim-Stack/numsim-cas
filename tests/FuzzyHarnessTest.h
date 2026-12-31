#ifndef FUZZYHARNESSTEST_H
#define FUZZYHARNESSTEST_H

#include "FuzzyDiffBase.h"

#include <gtest/gtest-spi.h>

#include <functional>
#include <stdexcept>

namespace numsim::tenscas::fuzzy_detail {
namespace {

enum class ThrowPhase { Generation, Differentiation, Verification };

struct StubExprInfo {
  std::set<std::string> used_vars;
};

struct StubVarEntry {
  std::string name;
};

// Minimal machine whose hooks throw a chosen exception in a chosen phase.
class ThrowingMachine : public FuzzyDiffBase<ThrowingMachine, StubExprInfo> {
  using Base = FuzzyDiffBase<ThrowingMachine, StubExprInfo>;
  friend Base;

public:
  ThrowingMachine(ThrowPhase phase, std::function<void()> thrower)
      : Base(0, 0), m_phase(phase), m_thrower(std::move(thrower)) {}

  StubExprInfo generate_leaf() {
    maybe_throw(ThrowPhase::Generation);
    return {{"x"}};
  }
  StubExprInfo negation_fallback(std::size_t) { return {{"x"}}; }
  std::vector<StubVarEntry> const &get_diff_vars() const { return m_vars; }
  static std::string get_var_name(StubVarEntry const &v) { return v.name; }
  static bool can_diff_wrt(StubExprInfo const &, StubVarEntry const &) {
    return true;
  }
  std::optional<int> do_diff(StubExprInfo const &, StubVarEntry const &) {
    maybe_throw(ThrowPhase::Differentiation);
    return 0;
  }
  VerifyResult verify(StubExprInfo const &, StubVarEntry const &, int) {
    maybe_throw(ThrowPhase::Verification);
    return {true, {}};
  }
  void report_failure(std::string const &diagnostic, StubExprInfo const &,
                      StubVarEntry const * = nullptr, int const * = nullptr) {
    ADD_FAILURE() << diagnostic;
  }

private:
  void maybe_throw(ThrowPhase phase) {
    if (phase == m_phase)
      m_thrower();
  }

  ThrowPhase m_phase;
  std::function<void()> m_thrower;
  std::vector<StubVarEntry> m_vars{{"x"}};
};

class FuzzyHarnessExceptionTest : public ::testing::TestWithParam<ThrowPhase> {
};

// A non-CAS exception is a library bug, not a capability limit.
TEST_P(FuzzyHarnessExceptionTest, NonTensCasExceptionFails) {
  ThrowingMachine machine(
      GetParam(), [] { throw std::out_of_range("sentinel out_of_range"); });
  TestResult result = TestResult::Pass;
  EXPECT_NONFATAL_FAILURE(result = machine.run_one_test(),
                          "sentinel out_of_range");
  EXPECT_EQ(static_cast<int>(result), static_cast<int>(TestResult::Fail));
}

TEST_P(FuzzyHarnessExceptionTest, InternalErrorFails) {
  ThrowingMachine machine(GetParam(),
                          [] { throw internal_error("sentinel invariant"); });
  TestResult result = TestResult::Pass;
  EXPECT_NONFATAL_FAILURE(result = machine.run_one_test(),
                          "sentinel invariant");
  EXPECT_EQ(static_cast<int>(result), static_cast<int>(TestResult::Fail));
}

TEST_P(FuzzyHarnessExceptionTest, CapabilityLimitSkips) {
  ThrowingMachine machine(GetParam(), [] {
    throw not_implemented_error("sentinel capability limit");
  });
  EXPECT_EQ(static_cast<int>(machine.run_one_test()),
            static_cast<int>(TestResult::Skip));
  EXPECT_NE(machine.skip_reason().find("sentinel capability limit"),
            std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(
    Phases, FuzzyHarnessExceptionTest,
    ::testing::Values(ThrowPhase::Generation, ThrowPhase::Differentiation,
                      ThrowPhase::Verification),
    [](::testing::TestParamInfo<ThrowPhase> const &info) -> std::string {
      switch (info.param) {
      case ThrowPhase::Generation:
        return "Generation";
      case ThrowPhase::Differentiation:
        return "Differentiation";
      case ThrowPhase::Verification:
        return "Verification";
      }
      return "Unknown";
    });

// A seed must name the same expression on every standard library, so the
// draws are pinned to values computed from std::mt19937's specified output.
TEST(FuzzyPortableDraws, MatchReferenceSequence) {
  std::mt19937 g(12345);
  for (int expected : {0, 1, 5, 3, 4, 7, 0, 8})
    EXPECT_EQ((uniform_int<int>(0, 9)(g)), expected);
  for (int expected : {-3, -4, 1, -3})
    EXPECT_EQ((uniform_int<int>(-5, 5)(g)), expected);
  for (std::size_t expected :
       {508773917445ull, 257359537137ull, 452564980739ull})
    EXPECT_EQ((uniform_int<std::size_t>(0, 1ull << 40)(g)), expected);
  for (double expected :
       {1.4803548062776031, 1.6215722139069109, 1.941960104109232})
    EXPECT_DOUBLE_EQ((uniform_real(0.5, 2.0)(g)), expected);
  for (double expected : {0.5933816155149545, 0.57557951610302105})
    EXPECT_DOUBLE_EQ(approx_normal()(g), expected);

  std::vector<int> v(8);
  std::iota(v.begin(), v.end(), 0);
  portable_shuffle(v.begin(), v.end(), g);
  EXPECT_EQ(v, (std::vector<int>{6, 3, 4, 2, 7, 5, 1, 0}));

  std::vector<int> const weights{1, 0, 5, 2};
  for (int expected : {2, 0, 3, 2, 2, 2, 2, 2})
    EXPECT_EQ(weighted_pick(weights, g), expected);
}

} // namespace
} // namespace numsim::tenscas::fuzzy_detail

#endif // FUZZYHARNESSTEST_H
