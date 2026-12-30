#ifndef SCALARPROGRAMHELPERS_H
#define SCALARPROGRAMHELPERS_H

#include <bit>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <numsim_tenscas/basic_functions.h>
#include <numsim_tenscas/scalar/scalar_all.h>
#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_tenscas/scalar/scalar_std.h>

namespace numsim::tenscas::program_test {

using expr_t = expression_holder<scalar_expression>;

// Equal values, NaN equal to NaN, and the sign of zero kept.
inline bool same(double a, double b) {
  if (std::isnan(a) || std::isnan(b))
    return std::isnan(a) && std::isnan(b);
  return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

// Random expressions over every node type.
class generator {
public:
  generator(unsigned seed, std::vector<expr_t> vars)
      : m_rng(seed), m_vars(std::move(vars)) {}

  expr_t operator()(int depth) {
    std::uniform_int_distribution<int> pick(0, depth <= 0 ? 1 : 30);
    switch (pick(m_rng)) {
    case 0:
      return var();
    case 1:
      return make_scalar_constant(constant());
    case 2:
      return (*this)(depth - 1) + (*this)(depth - 1);
    case 3:
      return (*this)(depth - 1) * (*this)(depth - 1);
    case 4:
      return (*this)(depth - 1) - (*this)(depth - 1);
    case 5:
      return -(*this)(depth - 1);
    case 6:
      return pow((*this)(depth - 1), (*this)(depth - 1));
    case 7:
      return pow((*this)(depth - 1), make_scalar_constant(2));
    case 8:
      return sin((*this)(depth - 1));
    case 9:
      return cos((*this)(depth - 1));
    case 10:
      return tan((*this)(depth - 1));
    case 11:
      return asin((*this)(depth - 1));
    case 12:
      return acos((*this)(depth - 1));
    case 13:
      return atan((*this)(depth - 1));
    case 14:
      return sqrt((*this)(depth - 1));
    case 15:
      return log((*this)(depth - 1));
    case 16:
      return exp((*this)(depth - 1));
    case 17:
      return sign((*this)(depth - 1));
    case 18:
      return abs((*this)(depth - 1));
    case 19:
      return lt((*this)(depth - 1), (*this)(depth - 1));
    case 20:
      return gt((*this)(depth - 1), (*this)(depth - 1));
    case 21:
      return le((*this)(depth - 1), (*this)(depth - 1));
    case 22:
      return ge((*this)(depth - 1), (*this)(depth - 1));
    case 23:
      return eq((*this)(depth - 1), (*this)(depth - 1));
    case 24:
      return ne((*this)(depth - 1), (*this)(depth - 1));
    case 25:
      return max((*this)(depth - 1), (*this)(depth - 1));
    case 26:
      return min((*this)(depth - 1), (*this)(depth - 1));
    case 27:
      return sinh((*this)(depth - 1));
    case 28:
      return cosh((*this)(depth - 1));
    case 29:
      return tanh((*this)(depth - 1));
    default:
      return if_then_else((*this)(depth - 1), (*this)(depth - 1),
                          (*this)(depth - 1));
    }
  }

private:
  expr_t var() {
    std::uniform_int_distribution<std::size_t> d(0, m_vars.size() - 1);
    return m_vars[d(m_rng)];
  }
  int constant() {
    std::uniform_int_distribution<int> d(-3, 3);
    return d(m_rng);
  }
  std::mt19937 m_rng;
  std::vector<expr_t> m_vars;
};

} // namespace numsim::tenscas::program_test

#endif // SCALARPROGRAMHELPERS_H
