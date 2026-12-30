#ifndef VERSIONTEST_H
#define VERSIONTEST_H

#include <gtest/gtest.h>
#include <numsim_tenscas/version.h>
#include <string>

namespace numsim::tenscas {

// The expected values come from CMake's project version, not from version.h.
TEST(Version, MatchesTheProjectVersion) {
  static_assert(version_major() == NUMSIM_TENSCAS_EXPECTED_VERSION_MAJOR);
  static_assert(version_minor() == NUMSIM_TENSCAS_EXPECTED_VERSION_MINOR);
  static_assert(version_patch() == NUMSIM_TENSCAS_EXPECTED_VERSION_PATCH);
  static_assert(version() == NUMSIM_TENSCAS_EXPECTED_VERSION);
  EXPECT_EQ(std::string{NUMSIM_TENSCAS_VERSION_STRING},
            std::to_string(NUMSIM_TENSCAS_VERSION_MAJOR) + '.' +
                std::to_string(NUMSIM_TENSCAS_VERSION_MINOR) + '.' +
                std::to_string(NUMSIM_TENSCAS_VERSION_PATCH));
}

} // namespace numsim::tenscas

#endif // VERSIONTEST_H
