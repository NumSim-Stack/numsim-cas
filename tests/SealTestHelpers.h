#ifndef SEAL_TEST_HELPERS_H
#define SEAL_TEST_HELPERS_H

#include <gtest/gtest.h>
#include <numsim_tenscas/core/assumptions.h>
#include <string_view>

namespace numsim::tenscas::seal_test {
// Succeeds only for the used-symbol error: contradictions and withdrawals
// throw the same type with another message.
template <typename F>
::testing::AssertionResult rejected_as_used(F &&assert_fact) {
  try {
    assert_fact();
  } catch (invalid_assumption_error const &error) {
    if (std::string_view{error.what()} == detail::used_symbol_message)
      return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
           << "another assumption error: " << error.what();
  }
  return ::testing::AssertionFailure() << "nothing was thrown";
}
} // namespace numsim::tenscas::seal_test

// Expects `statement` to be rejected because a symbol in it is already used.
#define EXPECT_SEALED(statement)                                               \
  EXPECT_TRUE(                                                                 \
      ::numsim::tenscas::seal_test::rejected_as_used([&] { statement; }))

#endif // SEAL_TEST_HELPERS_H
