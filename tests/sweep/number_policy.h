#ifndef NUMSIM_TENSCAS_TESTS_SWEEP_NUMBER_POLICY_H
#define NUMSIM_TENSCAS_TESTS_SWEEP_NUMBER_POLICY_H

#include <regex>
#include <string>

namespace numsim::tenscas::sweep {

// Whether a print keeps a double 0 of a sum or a double 1 of a product or
// power, which the policy of #772 drops whatever its neighbour: a
// difference in such a print is no difference of number kind alone.
inline bool keeps_a_double_identity(std::string const &print) {
  static const std::regex identity{
      R"((^|[(,+\-*/])0\.0[+\-]|[+\-]0\.0($|[^\d.e])|)"
      R"((^|[(,+*/])1\.0[*/]|[*/]1\.0($|[^\d.e])|,1\.0\))"};
  return std::regex_search(print, identity);
}

// Whether a print keeps a double 0 of a sum, which drops whatever its
// neighbour (x+0.0 is x); a double 1 of a product stays, as doubles spread.
inline bool keeps_a_double_zero(std::string const &print) {
  static const std::regex zero{
      R"((^|[(,+\-*/])0\.0[+\-]|[+\-]0\.0($|[^\d.e]))"};
  return std::regex_search(print, zero);
}

} // namespace numsim::tenscas::sweep

#endif // NUMSIM_TENSCAS_TESTS_SWEEP_NUMBER_POLICY_H
