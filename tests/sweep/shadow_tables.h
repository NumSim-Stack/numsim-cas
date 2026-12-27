#ifndef SWEEP_SHADOW_TABLES_H
#define SWEEP_SHADOW_TABLES_H

#include "plain_evaluator.h"
#include "shadow_evaluator.h"

#include <algorithm>
#include <cmath>

namespace numsim::cas::sweep {
namespace shadow_detail {

// Closer than this to a boundary, rounding decides the side; on it, only
// an exact value is there on purpose.
inline bool near(double distance, bool exact) {
  return std::abs(distance) < 1e-9 && !(distance == 0 && exact);
}

inline shadow_value number(double v) { return shadow_value::of({v}); }

// value where inside holds, undefined elsewhere, unreliable next to the edge.
inline shadow_value guarded(shadow_value const &operand, bool inside,
                            double distance, double value) {
  if (near(distance, operand.exact))
    return shadow_value::unreliable();
  return inside ? number(value) : shadow_value::undefined();
}

// Real power as the library evaluates it: x > 0; x = 0 with a >= 0; x < 0
// with an integer a. Huge exponents and underflow say nothing.
inline shadow_value power(shadow_value const &base,
                          shadow_value const &exponent) {
  double const x = base.value[0], a = exponent.value[0];
  double const whole = std::round(a);
  bool const edge = near(x, base.exact) ||
                    (x < 0 && near(a - whole, exponent.exact)) ||
                    (x == 0 && near(a, exponent.exact));
  if (edge || std::abs(a) > 64)
    return shadow_value::unreliable();
  if (!(x > 0 || (x == 0 && a >= 0) || (x < 0 && a == whole)))
    return shadow_value::undefined();
  double const r = std::pow(x, a);
  return (r == 0 && x != 0) ? shadow_value::unreliable() : number(r);
}

inline double det(components const &a) {
  return a[0] * (a[4] * a[8] - a[5] * a[7]) -
         a[1] * (a[3] * a[8] - a[5] * a[6]) +
         a[2] * (a[3] * a[7] - a[4] * a[6]);
}

inline double trace(components const &a) { return a[0] + a[4] + a[8]; }

inline components transposed(components const &a) {
  return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]};
}

template <class F>
components zip(components const &a, components const &b, F f) {
  components r(a.size());
  for (std::size_t i = 0; i < a.size(); ++i)
    r[i] = f(a[i], b[i]);
  return r;
}

inline components scaled(double s, components a) {
  for (auto &c : a)
    c *= s;
  return a;
}

inline components volumetric(components const &a) {
  double const m = trace(a) / 3;
  return {m, 0, 0, 0, m, 0, 0, 0, m};
}

inline components product(components const &a, components const &b) {
  components r(9, 0.0);
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        r[3 * i + j] += a[3 * i + k] * b[3 * k + j];
  return r;
}

// The cofactor matrix det(A) A^{-T}, a polynomial in the entries.
inline components cofactor(components const &a) {
  return {a[4] * a[8] - a[5] * a[7], a[5] * a[6] - a[3] * a[8],
          a[3] * a[7] - a[4] * a[6], a[2] * a[7] - a[1] * a[8],
          a[0] * a[8] - a[2] * a[6], a[1] * a[6] - a[0] * a[7],
          a[1] * a[5] - a[2] * a[4], a[2] * a[3] - a[0] * a[5],
          a[0] * a[4] - a[1] * a[3]};
}

inline shadow_value inverse(components const &a) {
  double const d = det(a);
  // Singular up to rounding: skew(A) has determinant 0, computed as 1e-17.
  // The zero matrix has scale 0 and is singular by the same test.
  double scale = 0;
  for (double c : a)
    scale = std::max(scale, std::abs(c));
  if (std::abs(d) <= 1e-12 * scale * scale * scale)
    return shadow_value::at_singular_matrix();
  return shadow_value::of(scaled(1 / d, transposed(cofactor(a))));
}

// f(sym(a)) = sum of f(l) n n^T over the eigenpairs (l, n) of sym(a), found
// by cyclic Jacobi rotations. With `restricted` (log, sqrt) an eigenvalue
// below 0 has no value and one next to 0 is an edge.
template <class F>
shadow_value isotropic(components const &a, bool restricted, F f) {
  double m[3][3], v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double scale = 0;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) {
      m[i][j] = 0.5 * (a[3 * i + j] + a[3 * j + i]);
      scale = std::max(scale, std::abs(m[i][j]));
    }
  for (int sweep = 0; sweep < 64; ++sweep) {
    double const off =
        std::abs(m[0][1]) + std::abs(m[0][2]) + std::abs(m[1][2]);
    if (off <= 1e-17 * scale)
      break;
    for (auto const &[p, q] : {std::pair{0, 1}, {0, 2}, {1, 2}}) {
      if (m[p][q] == 0)
        continue;
      double const theta = (m[q][q] - m[p][p]) / (2 * m[p][q]);
      double const t = (theta >= 0 ? 1.0 : -1.0) /
                       (std::abs(theta) + std::sqrt(theta * theta + 1));
      double const c = 1 / std::sqrt(t * t + 1), s = t * c;
      for (int k = 0; k < 3; ++k) {
        double const kp = m[k][p], kq = m[k][q];
        m[k][p] = c * kp - s * kq;
        m[k][q] = s * kp + c * kq;
      }
      for (int k = 0; k < 3; ++k) {
        double const pk = m[p][k], qk = m[q][k];
        m[p][k] = c * pk - s * qk;
        m[q][k] = s * pk + c * qk;
      }
      for (int k = 0; k < 3; ++k) {
        double const kp = v[k][p], kq = v[k][q];
        v[k][p] = c * kp - s * kq;
        v[k][q] = s * kp + c * kq;
      }
    }
  }
  double values[3];
  for (int k = 0; k < 3; ++k) {
    double const l = m[k][k];
    if (restricted && near(l, false))
      return shadow_value::unreliable();
    if (restricted && l < 0)
      return shadow_value::undefined();
    values[k] = f(l);
    if (!std::isfinite(values[k]))
      return shadow_value::unreliable();
  }
  components r(9, 0.0);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        r[3 * i + j] += values[k] * v[i][k] * v[j][k];
  return shadow_value::of(std::move(r));
}

} // namespace shadow_detail

// The operations of all three domains in plain double arithmetic.
inline shadow_operations make_shadow_operations() {
  using namespace shadow_detail;
  using args = std::span<const shadow_value>;
  shadow_operations t;
  auto const unary = [&](char const *op, auto f) {
    t.define(op, {1}, [f](args a) { return number(f(a[0].value[0])); });
  };
  // f: the operand and its value to the guarded result.
  auto const partial = [&](char const *op, auto f) {
    t.define(op, {1}, [f](args a) { return f(a[0], a[0].value[0]); });
  };
  auto const binary = [&](char const *op, auto f) {
    t.define(op, {1, 1},
             [f](args a) { return number(f(a[0].value[0], a[1].value[0])); });
  };
  auto const matrix = [&](char const *op, auto f) {
    t.define(op, {9}, [f](args a) { return shadow_value::of(f(a[0].value)); });
  };

  binary("add", [](double a, double b) { return a + b; });
  binary("sub", [](double a, double b) { return a - b; });
  binary("mul", [](double a, double b) { return a * b; });
  t.define("div", {1, 1}, [](args a) {
    double const d = a[1].value[0];
    return guarded(a[1], d != 0, d, a[0].value[0] / d);
  });
  t.define("pow", {1, 1}, [](args a) { return power(a[0], a[1]); });
  unary("neg", [](double a) { return -a; });
  unary("sin", [](double a) { return std::sin(a); });
  unary("cos", [](double a) { return std::cos(a); });
  unary("tan", [](double a) { return std::tan(a); });
  unary("atan", [](double a) { return std::atan(a); });
  unary("sinh", [](double a) { return std::sinh(a); });
  unary("cosh", [](double a) { return std::cosh(a); });
  unary("tanh", [](double a) { return std::tanh(a); });
  unary("asinh", [](double a) { return std::asinh(a); });
  unary("hypot1", [](double a) { return std::hypot(a, 1.0); });
  partial("exp", [](shadow_value const &, double a) {
    double const r = std::exp(a);
    return r == 0 ? shadow_value::unreliable() : number(r);
  });
  // abs has a kink at 0: a value there by rounding has no derivative to
  // compare.
  partial("abs", [](shadow_value const &o, double a) {
    return guarded(o, true, a, std::abs(a));
  });
  // sign jumps at 0, so 0 is an edge although every side is defined.
  partial("sign", [](shadow_value const &o, double a) {
    return guarded(o, true, a, (a > 0) - (a < 0));
  });
  partial("log", [](shadow_value const &o, double a) {
    return guarded(o, a > 0, a, std::log(a));
  });
  partial("sqrt", [](shadow_value const &o, double a) {
    return guarded(o, a >= 0, a, std::sqrt(a));
  });
  partial("asin", [](shadow_value const &o, double a) {
    return guarded(o, std::abs(a) <= 1, 1 - std::abs(a), std::asin(a));
  });
  partial("acos", [](shadow_value const &o, double a) {
    return guarded(o, std::abs(a) <= 1, 1 - std::abs(a), std::acos(a));
  });
  partial("acosh", [](shadow_value const &o, double a) {
    return guarded(o, a >= 1, a - 1, std::acosh(a));
  });
  // The ends are poles.
  partial("atanh", [](shadow_value const &o, double a) {
    return guarded(o, std::abs(a) < 1, 1 - std::abs(a), std::atanh(a));
  });
  for (auto const *op : {"add", "sub", "mul", "neg"})
    t.keeps_exact(op);
  t.cancels("sub");
  t.cancels_negated("add", "neg");
  t.annihilates("vol", "dev");
  t.annihilates("dev", "vol");
  t.absorbs_zero("mul");
  t.commutes("add");
  t.commutes_for_scalars("mul");

  t.define("trace", {9}, [](args a) { return number(trace(a[0].value)); });
  t.define("det", {9}, [](args a) { return number(det(a[0].value)); });
  t.define("norm", {9}, [](args a) {
    double s = 0;
    for (double c : a[0].value)
      s += c * c;
    return number(std::sqrt(s));
  });

  t.define("add", {9, 9}, [](args a) {
    return shadow_value::of(zip(a[0].value, a[1].value, std::plus<>{}));
  });
  t.define("sub", {9, 9}, [](args a) {
    return shadow_value::of(zip(a[0].value, a[1].value, std::minus<>{}));
  });
  t.define("mul", {9, 9}, [](args a) {
    return shadow_value::of(product(a[0].value, a[1].value));
  });
  t.define("mul", {1, 9}, [](args a) {
    return shadow_value::of(scaled(a[0].value[0], a[1].value));
  });
  t.define("mul", {9, 1}, [](args a) {
    return shadow_value::of(scaled(a[1].value[0], a[0].value));
  });
  t.define("inv", {9}, [](args a) { return inverse(a[0].value); });
  t.define("log", {9}, [](args a) {
    return isotropic(a[0].value, true, [](double l) { return std::log(l); });
  });
  t.define("sqrt", {9}, [](args a) {
    return isotropic(a[0].value, true, [](double l) { return std::sqrt(l); });
  });
  t.define("exp", {9}, [](args a) {
    return isotropic(a[0].value, false, [](double l) { return std::exp(l); });
  });
  matrix("neg", [](components const &a) { return scaled(-1, a); });
  matrix("trans", transposed);
  matrix("cof", cofactor);
  matrix("vol", volumetric);
  auto const symmetric = [](components const &a) {
    return scaled(0.5, zip(a, transposed(a), std::plus<>{}));
  };
  matrix("sym", symmetric);
  matrix("skew", [](components const &a) {
    return scaled(0.5, zip(a, transposed(a), std::minus<>{}));
  });
  // The library's deviator is that of the symmetric part.
  matrix("dev", [symmetric](components const &a) {
    return zip(symmetric(a), volumetric(a), std::minus<>{});
  });

  for (auto const &[id, v] :
       std::initializer_list<std::pair<char const *, double>>{{"2", 2},
                                                              {"-1", -1},
                                                              {"3", 3},
                                                              {"1/2", 0.5},
                                                              {"2.0", 2},
                                                              {"-0.5", -0.5},
                                                              {"1/3", 1.0 / 3},
                                                              {"-2", -2},
                                                              {"0", 0},
                                                              {"0.0", 0},
                                                              {"k2", 2},
                                                              {"k3", 3},
                                                              {"k-1", -1},
                                                              {"k-2", -2},
                                                              {"k4", 4},
                                                              {"k1/2", 0.5},
                                                              {"k-1/2", -0.5},
                                                              {"k1/3", 1.0 / 3},
                                                              {"k3/2", 1.5}})
    t.constant(id, v);
  return t;
}

// The scalar functions the shadow guards, without the guard.
inline plain_operations make_plain_operations() {
  using args = std::span<const double>;
  plain_operations t;
  auto const unary = [&](char const *op, double (*f)(double)) {
    t.define(op, [f](args a) { return f(a[0]); });
  };
  t.define("div", [](args a) { return a[0] / a[1]; });
  t.define("pow", [](args a) { return std::pow(a[0], a[1]); });
  unary("exp", [](double a) { return std::exp(a); });
  unary("log", [](double a) { return std::log(a); });
  unary("sqrt", [](double a) { return std::sqrt(a); });
  unary("asin", [](double a) { return std::asin(a); });
  unary("acos", [](double a) { return std::acos(a); });
  unary("acosh", [](double a) { return std::acosh(a); });
  unary("atanh", [](double a) { return std::atanh(a); });
  unary("abs", [](double a) { return std::abs(a); });
  for (auto const &[outer, inner] :
       {std::pair{"tan", "atan"}, std::pair{"sin", "asin"},
        std::pair{"cos", "acos"}, std::pair{"exp", "log"}})
    t.inverts(outer, inner);
  // NaN has no sign; an infinity has one.
  unary("sign", [](double a) {
    return std::isnan(a) ? a : static_cast<double>((a > 0) - (a < 0));
  });
  return t;
}

// Six points: x, y of both signs, p > 0, n < 0, and matrices whose
// determinant and trace take both signs.
inline std::vector<sample_point> make_sample_points() {
  double const scalars[6][4] = {
      {0.7, -1.3, 2.1, -0.6},  {-0.4, 0.9, 0.3, -2.5},
      {-1.7, -0.2, 1.4, -1.1}, {2.3, 1.6, 0.8, -0.3},
      {0.37, 0.52, 1.9, -0.8}, {-0.83, -0.61, 3.3, -4.2}};
  components const a = {1.0, 2.0, 0.3, -0.5, 1.5, 0.7, 0.2, -1.1, -2.0};
  components const b = {0.4, -0.3, 1.2, 0.9, 2.2, -0.6, 0.1, 0.8, 1.3};
  std::vector<sample_point> points;
  for (int k = 0; k < 6; ++k) {
    sample_point pt;
    char const *names[] = {"x", "y", "p", "n"};
    for (int i = 0; i < 4; ++i)
      pt.symbols[names[i]] = {scalars[k][i]};
    components ak = a, bk = b;
    for (int i = 0; i < 9; ++i) {
      ak[i] += 0.25 * ((7 * k + 3 * i) % 5 - 2);
      bk[i] += 0.25 * ((3 * k + 7 * i) % 5 - 2);
    }
    pt.symbols["A"] = ak;
    pt.symbols["B"] = bk;
    points.push_back(std::move(pt));
  }
  return points;
}

} // namespace numsim::cas::sweep

#endif // SWEEP_SHADOW_TABLES_H
