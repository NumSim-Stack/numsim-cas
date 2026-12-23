// Built by the DeprecatedScalarAssume probe tests with deprecation warnings
// as errors: the deprecated call must fail to build, the control must build.
#include <numsim_cas/numsim_cas.h>

int main() {
  auto [x] = numsim::cas::make_scalar_variable("x");
#ifdef NUMSIM_CAS_PROBE_CONTROL
  x.assumption(numsim::cas::positive{});
#else
  numsim::cas::assume(x, numsim::cas::positive{});
#endif
  return numsim::cas::is_positive(x) ? 0 : 1;
}
