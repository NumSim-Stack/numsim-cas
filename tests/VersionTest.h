#ifndef VERSIONTEST_H
#define VERSIONTEST_H

#include <gtest/gtest.h>
#include <numsim_cas/version.h>
#include <string>

namespace numsim::cas {

// The expected values come from CMake's project version, not from version.h.
TEST(Version, MatchesTheProjectVersion) {
  static_assert(version_major() == NUMSIM_CAS_EXPECTED_VERSION_MAJOR);
  static_assert(version_minor() == NUMSIM_CAS_EXPECTED_VERSION_MINOR);
  static_assert(version_patch() == NUMSIM_CAS_EXPECTED_VERSION_PATCH);
  static_assert(version() == NUMSIM_CAS_EXPECTED_VERSION);
  EXPECT_EQ(std::string{NUMSIM_CAS_VERSION_STRING},
            std::to_string(NUMSIM_CAS_VERSION_MAJOR) + '.' +
                std::to_string(NUMSIM_CAS_VERSION_MINOR) + '.' +
                std::to_string(NUMSIM_CAS_VERSION_PATCH));
}

} // namespace numsim::cas

#endif // VERSIONTEST_H
