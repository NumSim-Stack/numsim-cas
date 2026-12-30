#ifndef FUZZYOPHEALTHTEST_H
#define FUZZYOPHEALTHTEST_H

// Every registered op must actually produce evaluable, verifiable
// expressions. A capability-limit exception turns into a silent skip, so an
// op whose arguments land outside its domain would otherwise contribute
// nothing while the suite stayed green.

#include "FuzzyHarnessTest.h"
#include "FuzzyScalarDiffTest.h"
#include "FuzzyT2sDiffTest.h"
#include "FuzzyTensorDiffTest.h"

#include <map>

namespace numsim::tenscas {
namespace {

struct OpOutcome {
  int emitted = 0;      // the named op itself produced the root
  int verified = 0;     // derivative compared against finite differences
  int skipped = 0;      // capability-limit exception
  int failed = 0;       // wrong derivative, or an unexpected exception
  int unverifiable = 0; // non-finite values, or a stencil across a kink
};

constexpr int kRuns = 24;

// Substring the printed root must contain when the op survives
// construction-time simplification. The hyperbolic and log10 functions are
// rewritten to exp/log at construction, so they are checked for those.
inline std::map<std::string, std::string> const &root_tokens() {
  static std::map<std::string, std::string> const tokens{
      {"abs", "abs("},
      {"sign", "sign("},
      {"max", "max("},
      {"min", "min("},
      {"if_then_else", "if_then_else("},
      {"if_then_else_t2s", "if_then_else("},
      {"if_then_else_scalar", "if_then_else("},
      {"t2s_if_then_else", "if_then_else("},
      {"atan", "atan("},
      {"sinh", "sinh("},
      {"cosh", "cosh("},
      {"tanh", "tanh("},
      {"asinh", "asinh("},
      {"log", "log("},
      {"sqrt", "sqrt("},
      {"log10", "log("},
      {"asin", "asin("},
      {"acos", "acos("},
      {"atanh", "atanh("},
      {"acosh", "acosh("},
      {"t2s_sinh", "sinh("},
      {"t2s_cosh", "cosh("},
      {"t2s_tanh", "tanh("},
      {"t2s_asinh", "asinh("},
      {"t2s_log", "log("},
      {"t2s_log10", "log("},
      {"t2s_acosh", "acosh("},
      {"t2s_atanh", "atanh("},
      {"t2s_eigenvalue", "eig_"},
      {"eigenbasis", "E_"},
      {"identity_tensor", "I"},
  };
  return tokens;
}

template <typename Machine, typename Make>
void check_op_health(char const *domain, Make make_machine) {
  Machine probe = make_machine(1u);
  for (auto const &name : probe.op_names()) {
    OpOutcome outcome;
    int survived = 0;
    for (unsigned seed = 1; seed <= kRuns; ++seed) {
      Machine machine = make_machine(seed + 900000u);
      machine.force_root_op(name);
      int const verified_before = fuzzy_detail::global_verified();
      auto result = machine.run_one_test();
      // A run counts for the op only if that op produced the root.
      if (!machine.forced_root_emitted())
        continue;
      ++outcome.emitted;
      auto const tok = root_tokens().find(name);
      if (tok != root_tokens().end() &&
          machine.last_expression().find(tok->second) != std::string::npos)
        ++survived;
      if (result == fuzzy_detail::TestResult::Skip)
        ++outcome.skipped;
      else if (result == fuzzy_detail::TestResult::Fail)
        ++outcome.failed;
      else if (fuzzy_detail::global_verified() > verified_before)
        ++outcome.verified;
      else
        ++outcome.unverifiable;
    }
    EXPECT_GE(outcome.emitted, 16)
        << domain << " op '" << name << "' was the root in only "
        << outcome.emitted << " of " << kRuns << " runs";
    EXPECT_GE(outcome.verified, kRuns / 2)
        << domain << " op '" << name << "': " << outcome.emitted << " emitted, "
        << outcome.verified << " verified, " << outcome.skipped << " skipped, "
        << outcome.failed << " failed, " << outcome.unverifiable
        << " unverifiable of " << kRuns << " runs";
    if (root_tokens().count(name)) {
      EXPECT_GE(survived, outcome.emitted / 2)
          << domain << " op '" << name
          << "' folds away in construction in most runs (" << survived << " of "
          << outcome.emitted << " keep it)";
    }
  }
}

TEST(FuzzyOpHealth, ScalarOpsProduceVerifiableExpressions) {
  check_op_health<fuzzy_detail::FuzzyScalarMachine>("scalar", [](unsigned s) {
    return fuzzy_detail::FuzzyScalarMachine(s, 3);
  });
}

TEST(FuzzyOpHealth, T2sOpsProduceVerifiableExpressions) {
  check_op_health<fuzzy_detail::FuzzyT2sMachine>("t2s", [](unsigned s) {
    return fuzzy_detail::FuzzyT2sMachine(s, 3, true);
  });
}

TEST(FuzzyOpHealth, TensorOpsProduceVerifiableExpressions) {
  check_op_health<fuzzy_detail::FuzzyTensorMachine>("tensor", [](unsigned s) {
    return fuzzy_detail::FuzzyTensorMachine(s, 3);
  });
}

// The hint of a failing forced run must name a test that replays it.
TEST(FuzzyOpHealth, ForcedRunNamesTheTestThatReplaysIt) {
  fuzzy_detail::FuzzyScalarMachine machine(900003u, 3);
  EXPECT_FALSE(machine.forced_reproduction_command().has_value());
  machine.force_root_op("sin");
  (void)machine.run_one_test();
  EXPECT_EQ(machine.forced_reproduction_command().value_or(""),
            "To reproduce: ./numsim_tenscas_fuzz_test "
            "--gtest_filter='FuzzyOpHealth.ForcedRunNamesTheTestThatReplaysIt' "
            "(forced root op 'sin', seed 900003)");
}

// One op whose derivative never matches.
class MismatchMachine
    : public fuzzy_detail::FuzzyDiffBase<MismatchMachine,
                                         fuzzy_detail::StubExprInfo> {
  using Base =
      fuzzy_detail::FuzzyDiffBase<MismatchMachine, fuzzy_detail::StubExprInfo>;
  friend Base;

public:
  explicit MismatchMachine(unsigned seed) : Base(seed, 1) {
    add_op("stub_op", 1, [](MismatchMachine &, std::size_t) {
      return std::optional<fuzzy_detail::StubExprInfo>{
          fuzzy_detail::StubExprInfo{{"x"}}};
    });
  }

  fuzzy_detail::StubExprInfo generate_leaf() { return {{"x"}}; }
  fuzzy_detail::StubExprInfo negation_fallback(std::size_t) { return {{"x"}}; }
  std::vector<fuzzy_detail::StubVarEntry> const &get_diff_vars() const {
    return m_vars;
  }
  static std::string get_var_name(fuzzy_detail::StubVarEntry const &v) {
    return v.name;
  }
  static bool can_diff_wrt(fuzzy_detail::StubExprInfo const &,
                           fuzzy_detail::StubVarEntry const &) {
    return true;
  }
  std::optional<int> do_diff(fuzzy_detail::StubExprInfo const &,
                             fuzzy_detail::StubVarEntry const &) {
    return 0;
  }
  fuzzy_detail::VerifyResult verify(fuzzy_detail::StubExprInfo const &,
                                    fuzzy_detail::StubVarEntry const &, int) {
    return {false, "stub mismatch"};
  }
  void report_failure(std::string const &, fuzzy_detail::StubExprInfo const &,
                      fuzzy_detail::StubVarEntry const * = nullptr,
                      int const * = nullptr) {}

private:
  std::vector<fuzzy_detail::StubVarEntry> m_vars{{"x"}};
};

// A run whose derivative is wrong is reported as failed, not as unverifiable.
TEST(FuzzyOpHealth, MismatchesAreReportedAsFailed) {
  EXPECT_NONFATAL_FAILURE(
      check_op_health<MismatchMachine>(
          "stub", [](unsigned s) { return MismatchMachine(s); }),
      "0 verified, 0 skipped, 24 failed, 0 unverifiable of 24 runs");
}

} // namespace
} // namespace numsim::tenscas

#endif // FUZZYOPHEALTHTEST_H
