#ifndef NUMSIM_TENSCAS_CORE_BIG_RATIONAL_H
#define NUMSIM_TENSCAS_CORE_BIG_RATIONAL_H

// Private to the library's sources: not installed, so the installed headers
// carry no Boost type.
#include <boost/multiprecision/cpp_int.hpp>

namespace numsim::tenscas::detail {

using big_int = boost::multiprecision::cpp_int;
using big_q = boost::multiprecision::cpp_rational;

struct big_rational {
  big_q value;
};

} // namespace numsim::tenscas::detail

#endif // NUMSIM_TENSCAS_CORE_BIG_RATIONAL_H
