#ifndef NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H
#define NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H

#include <regex>
#include <string>

namespace numsim::cas::sweep {

// Whether a print keeps a double 0 of a sum or a double 1 of a product or
// power, which the policy of #772 drops whatever its neighbour: a
// difference in such a print is no difference of number kind alone. A zero
// divisor is no such zero: x/0.0+y keeps it.
inline bool keeps_a_double_identity(std::string const &print) {
  static const std::regex identity{
      R"((^|[(,+\-*])0\.0[+\-]|[+\-]0\.0($|[^\d.e])|)"
      R"((^|[(,+*/])1\.0[*/]|[*/]1\.0($|[^\d.e])|,1\.0\))"};
  return std::regex_search(print, identity);
}

} // namespace numsim::cas::sweep

#endif // NUMSIM_CAS_TESTS_SWEEP_NUMBER_POLICY_H
