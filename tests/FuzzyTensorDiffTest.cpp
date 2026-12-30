// Standalone fuzzy expression tree generator for differentiation testing.
//
// Generates random composite expression trees (seeded RNG) and verifies
// symbolic derivatives against numerical finite differences.
//
// Build target: numsim_tenscas_fuzz_test (separate from the main unit tests)

#include "FuzzyTensorDiffTest.h"
#include "FuzzyHarnessTest.h"
#include "FuzzyOpHealthTest.h"
#include "FuzzyScalarDiffTest.h"
#include "FuzzyT2sDiffTest.h"

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  int result = RUN_ALL_TESTS();
  numsim::tenscas::fuzzy_detail::print_coverage_summary();
  return result;
}
