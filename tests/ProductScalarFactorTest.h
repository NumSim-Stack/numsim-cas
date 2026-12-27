#ifndef PRODUCTSCALARFACTORTEST_H
#define PRODUCTSCALARFACTORTEST_H

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <numsim_cas/core/diff.h>
#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/tensor/data/tensor_data.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

namespace numsim::cas {

namespace product_scalar_factor_test {

using scalar_t = expression_holder<scalar_expression>;
using tensor_t = expression_holder<tensor_expression>;
using t2s_t = expression_holder<tensor_to_scalar_expression>;

// Two bracketings of one product.
template <typename Holder> struct bracketings {
  std::string name;
  Holder first;
  Holder second;
};

struct symbols {
  explicit symbols(std::size_t dim)
      : B{make_expression<tensor>("B", dim, 2)},
        C{make_expression<tensor>("C", dim, 2)} {
    std::tie(y, p, n) = make_scalar_variable("y", "p", "n");
  }
  scalar_t y, p, n;
  tensor_t B, C;
};

inline scalar_t c(scalar_number const &v) { return make_scalar_constant(v); }

inline std::vector<bracketings<t2s_t>> t2s_pairs(symbols const &s) {
  auto const &[y, p, n, B, C] = s;
  return {
      {"(y*p)*norm(B)", (y * p) * norm(B), y * (p * norm(B))},
      {"(y*-2)*norm(B)", (y * c(-2)) * norm(B), y * (c(-2) * norm(B))},
      {"(y*tr(B))*(p*det(B))", (y * trace(B)) * (p * det(B)),
       (y * p) * (trace(B) * det(B))},
      {"(2*y)*(tr(B)*(p*det(B)))", (c(2) * y) * (trace(B) * (p * det(B))),
       ((y * trace(B)) * c(2)) * (p * det(B))},
  };
}

inline std::vector<bracketings<tensor_t>> tensor_pairs(symbols const &s) {
  auto const &[y, p, n, B, C] = s;
  return {
      {"B*(n*B)", B * (n * B), (B * n) * B},
      {"B*(B*2)", B * (B * c(2)), (B * B) * c(2)},
      {"(1/3*B)*B", (c({1, 3}) * B) * B, c({1, 3}) * (B * B)},
      {"(2*B)*C", (c(2) * B) * C, c(2) * (B * C)},
      {"(-B)*(y*C)", (-B) * (y * C), -(y * (B * C))},
      {"(tr(B)*B)*(n*C)", (trace(B) * B) * (n * C), n * (trace(B) * (B * C))},
      {"B*(C*B)", B * (C * B), (B * C) * B},
      {"B*(B*C)", B * (B * C), (B * B) * C},
      {"det(B)*(y*C)", det(B) * (y * C), (det(B) * y) * C},
      {"(-1/2*tr(B))*C", (c({-1, 2}) * trace(B)) * C,
       c({-1, 2}) * (trace(B) * C)},
      {"(B*C)*(C*C)", (B * C) * (C * C), B * (C * (C * C))},
      {"(B*(C*C))*C", (B * (C * C)) * C, (B * C) * (C * C)},
      {"(B+B)*(B+B)", (B + B) * (B + B), c(4) * pow(B, 2)},
      {"pow(2*B,2)", pow(c(2) * B, 2), (c(2) * B) * (B * c(2))},
      {"(-B)*(-B)", (-B) * (-B), pow(-B, 2)},
      {"pow(-B,3)", pow(-B, 3), -(B * (B * B))},
      {"pow(tr(C)*B,2)", pow(trace(C) * B, 2), (trace(C) * B) * (B * trace(C))},
      {"dev(C')*((B+B)*(B+B))", dev(trans(C)) * ((B + B) * (B + B)),
       (dev(trans(C)) * (B + B)) * (B + B)},
  };
}

// A non-symmetric point away from the kink of norm, and scalar values.
template <std::size_t Dim> tmech::tensor<double, Dim, 2> point();
template <> inline tmech::tensor<double, 2, 2> point<2>() {
  return {1.3, 0.4, -0.7, 2.1};
}
template <> inline tmech::tensor<double, 3, 2> point<3>() {
  return {1.3, 0.4, -0.7, 0.2, 2.1, 0.5, 0.9, -0.3, 1.7};
}
template <std::size_t Dim> tmech::tensor<double, Dim, 2> other() {
  return tmech::trans(point<Dim>()) + tmech::eye<double, Dim, 2>();
}
constexpr double y_value = 0.7, p_value = -1.9, n_value = 2.3;

template <typename Evaluator, std::size_t Dim>
void bind_values(Evaluator &ev, symbols const &s,
                 std::shared_ptr<tensor_data<double, Dim, 2>> const &b) {
  ev.set(s.B, b);
  ev.set(s.C, std::make_shared<tensor_data<double, Dim, 2>>(other<Dim>()));
  ev.set_scalar(s.y, y_value);
  ev.set_scalar(s.p, p_value);
  ev.set_scalar(s.n, n_value);
}

template <std::size_t Dim>
double value(symbols const &s, t2s_t const &e,
             tmech::tensor<double, Dim, 2> const &b) {
  tensor_to_scalar_evaluator<double> ev;
  bind_values(ev, s, std::make_shared<tensor_data<double, Dim, 2>>(b));
  return ev.apply(e);
}

template <std::size_t Dim>
tmech::tensor<double, Dim, 2> value(symbols const &s, tensor_t const &e,
                                    tmech::tensor<double, Dim, 2> const &b) {
  tensor_evaluator<double> ev;
  bind_values(ev, s, std::make_shared<tensor_data<double, Dim, 2>>(b));
  auto const r = ev.apply(e);
  return static_cast<tensor_data<double, Dim, 2> const &>(*r).data();
}

// The value of each tensor pair in plain tmech arithmetic.
template <std::size_t Dim>
std::vector<tmech::tensor<double, Dim, 2>> tensor_values() {
  auto const B = point<Dim>();
  auto const C = other<Dim>();
  tmech::tensor<double, Dim, 2> const BB = B * B, BC = B * C;
  tmech::tensor<double, Dim, 2> const BBB = BB * B;
  // 4*dev(trans(C))*B*B in index loops; dev is the symmetric deviator.
  tmech::tensor<double, Dim, 2> devCtBB;
  devCtBB.fill(0.0);
  for (std::size_t i = 0; i < Dim; ++i)
    for (std::size_t k = 0; k < Dim; ++k)
      for (std::size_t j = 0; j < Dim; ++j)
        devCtBB(i, j) += 4.0 *
                         (0.5 * (C(k, i) + C(i, k)) -
                          (i == k ? tmech::trace(C) / double(Dim) : 0.0)) *
                         BB(k, j);
  return {n_value * BB,
          2.0 * BB,
          BB / 3.0,
          2.0 * BC,
          -y_value * BC,
          n_value * tmech::trace(B) * BC,
          tmech::tensor<double, Dim, 2>(BC * B),
          tmech::tensor<double, Dim, 2>(BB * C),
          tmech::det(B) * y_value * C,
          -0.5 * tmech::trace(B) * C,
          tmech::tensor<double, Dim, 2>(BC * C * C),
          tmech::tensor<double, Dim, 2>(BC * C * C),
          4.0 * BB,
          4.0 * BB,
          BB,
          -1.0 * BBB,
          tmech::trace(C) * tmech::trace(C) * BB,
          devCtBB};
}

// diff(e, B) at the point against a central difference of e.
template <std::size_t Dim>
std::string check_derivative(symbols const &s, t2s_t const &e) {
  try {
    auto const at = point<Dim>();
    auto const b = std::make_shared<tensor_data<double, Dim, 2>>(at);
    tensor_evaluator<double> ev;
    bind_values(ev, s, b);
    auto const r = ev.apply(diff(e, s.B));
    auto const &symbolic =
        static_cast<tensor_data<double, Dim, 2> const &>(*r).data();
    auto const numeric = tmech::num_diff_central(
        [&](auto const &x) { return value<Dim>(s, e, x); }, at);
    double err = 0;
    for (std::size_t i = 0; i < Dim * Dim; ++i)
      err = std::max(err,
                     std::abs(symbolic.raw_data()[i] - numeric.raw_data()[i]) /
                         std::max(1.0, std::abs(numeric.raw_data()[i])));
    return err < 1e-6 ? std::string{}
                      : "differs from the central difference by " +
                            std::to_string(err);
  } catch (std::exception const &ex) {
    return std::string("throws: ") + ex.what();
  }
}

template <std::size_t Dim> void check_dim() {
  symbols const s{Dim};
  auto const B = point<Dim>();
  for (auto const &[name, first, second] : t2s_pairs(s)) {
    EXPECT_EQ(first, second) << Dim << ": " << name;
    EXPECT_EQ(to_string(first), to_string(second)) << Dim << ": " << name;
    EXPECT_NEAR(value<Dim>(s, first, B), value<Dim>(s, second, B), 1e-12)
        << Dim << ": " << name;
    EXPECT_EQ(check_derivative<Dim>(s, first), "") << Dim << ": " << name;
    EXPECT_EQ(diff(first, s.B), diff(second, s.B)) << Dim << ": " << name;
  }
  auto const pairs = tensor_pairs(s);
  auto const expected = tensor_values<Dim>();
  for (std::size_t k = 0; k < pairs.size(); ++k) {
    auto const &[name, first, second] = pairs[k];
    EXPECT_EQ(first, second) << Dim << ": " << name;
    EXPECT_EQ(to_string(tensor_t{first}), to_string(tensor_t{second}))
        << Dim << ": " << name;
    for (auto const *e : {&first, &second}) {
      auto const got = value<Dim>(s, *e, B);
      for (std::size_t i = 0; i < Dim * Dim; ++i)
        EXPECT_NEAR(got.raw_data()[i], expected[k].raw_data()[i], 1e-12)
            << Dim << ": " << name;
    }
    // The derivative through a tensor-to-scalar function of the product.
    EXPECT_EQ(check_derivative<Dim>(s, trace(first * s.C)), "")
        << Dim << ": " << name;
    EXPECT_EQ(diff(first, s.B), diff(second, s.B)) << Dim << ": " << name;
  }
}

// Products with vectors: a contraction re-associates only across a factor of
// rank >= 2, so each spelling is checked against plain index loops.
template <std::size_t Dim> using mat = tmech::tensor<double, Dim, 2>;
template <std::size_t Dim> using vec = tmech::tensor<double, Dim, 1>;

template <std::size_t Dim> vec<Dim> mv(mat<Dim> const &m, vec<Dim> const &v) {
  vec<Dim> r;
  r.fill(0.0);
  for (std::size_t i = 0; i < Dim; ++i)
    for (std::size_t j = 0; j < Dim; ++j)
      r(i) += m(i, j) * v(j);
  return r;
}

template <std::size_t Dim> vec<Dim> vm(vec<Dim> const &v, mat<Dim> const &m) {
  vec<Dim> r;
  r.fill(0.0);
  for (std::size_t i = 0; i < Dim; ++i)
    for (std::size_t j = 0; j < Dim; ++j)
      r(j) += v(i) * m(i, j);
  return r;
}

template <std::size_t Dim> mat<Dim> mm(mat<Dim> const &a, mat<Dim> const &b) {
  mat<Dim> r;
  r.fill(0.0);
  for (std::size_t i = 0; i < Dim; ++i)
    for (std::size_t j = 0; j < Dim; ++j)
      for (std::size_t k = 0; k < Dim; ++k)
        r(i, k) += a(i, j) * b(j, k);
  return r;
}

template <std::size_t Dim> void check_vector_products() {
  symbols const s{Dim};
  auto const &[y, p, n, B, C] = s;
  auto const A = make_expression<tensor>("A", Dim, 2);
  auto const D = make_expression<tensor>("D", Dim, 2);
  auto const a = make_expression<tensor>("a", Dim, 1);
  auto const b = make_expression<tensor>("b", Dim, 1);
  mat<Dim> const Av = point<Dim>(), Bv = other<Dim>(),
                 Cv = mm<Dim>(point<Dim>(), other<Dim>()), Dv = mm(Cv, Av);
  vec<Dim> av, bv;
  for (std::size_t i = 0; i < Dim; ++i) {
    av(i) = 0.3 + 0.5 * double(i);
    bv(i) = 1.1 - 0.7 * double(i);
  }
  struct vector_case {
    std::string name;
    tensor_t built;
    vec<Dim> expected;
  };
  std::vector<vector_case> const cases{
      {"A*(b*C)", A * (b * C), mv(Av, vm(bv, Cv))},
      {"(A*B)*(b*D)", (A * B) * (b * D), mv(mm(Av, Bv), vm(bv, Dv))},
      {"a*(B*C)", a * (B * C), vm(av, mm(Bv, Cv))},
      {"A*(B*b)", A * (B * b), mv(Av, mv(Bv, bv))},
      {"(A*b)*C", (A * b) * C, vm(mv(Av, bv), Cv)},
      {"A*((b*C)*D)", A * ((b * C) * D), mv(Av, vm(vm(bv, Cv), Dv))},
      {"A*(B*(b*D))", A * (B * (b * D)), mv(Av, mv(Bv, vm(bv, Dv)))},
      {"(a*B)*(C*D)", (a * B) * (C * D), vm(av, mm(Bv, mm(Cv, Dv)))},
      {"(n*A)*(b*(y*C))", (n * A) * (b * (y * C)),
       n_value * y_value * mv(Av, vm(bv, Cv))},
      {"(A*(n*b))*(B*C)", (A * (n * b)) * (B * C),
       n_value * vm(mv(Av, bv), mm(Bv, Cv))},
      {"A*((B*b)*C)", A * ((B * b) * C), mv(Av, vm(mv(Bv, bv), Cv))},
      {"(A*B)*((C*b)*D)", (A * B) * ((C * b) * D),
       mv(mm(Av, Bv), vm(mv(Cv, bv), Dv))},
  };
  tensor_evaluator<double> ev;
  ev.set(A, std::make_shared<tensor_data<double, Dim, 2>>(Av));
  ev.set(B, std::make_shared<tensor_data<double, Dim, 2>>(Bv));
  ev.set(C, std::make_shared<tensor_data<double, Dim, 2>>(Cv));
  ev.set(D, std::make_shared<tensor_data<double, Dim, 2>>(Dv));
  ev.set(a, std::make_shared<tensor_data<double, Dim, 1>>(av));
  ev.set(b, std::make_shared<tensor_data<double, Dim, 1>>(bv));
  ev.set_scalar(y, y_value);
  ev.set_scalar(n, n_value);
  for (auto const &[name, built, expected] : cases) {
    // A product node has the rank of its contraction, which the evaluator of
    // a scaled product reads.
    ASSERT_EQ(built.get().rank(), 1u) << Dim << ": " << name;
    auto const r = ev.apply(built);
    auto const &got =
        static_cast<tensor_data<double, Dim, 1> const &>(*r).data();
    for (std::size_t i = 0; i < Dim; ++i)
      EXPECT_NEAR(got(i), expected(i), 1e-12) << Dim << ": " << name;
  }
  EXPECT_EQ((b * C).get().rank(), 1u) << Dim;
  EXPECT_EQ((A * b).get().rank(), 1u) << Dim;
  EXPECT_EQ(((A * b) * C).get().rank(), 1u) << Dim;
  EXPECT_EQ((A * (b * C)).get().rank(), 1u) << Dim;
  // The scalar factors still leave a product with vectors.
  EXPECT_EQ((n * B) * b, n * (B * b)) << Dim;
  EXPECT_EQ(b * (y * C), y * (b * C)) << Dim;
  EXPECT_EQ((n * A) * (b * (y * C)), (n * y) * (A * (b * C))) << Dim;
}

// A rank-4 factor in a right product re-associates as a rank-2 one does:
// A*(F*C) and A*((F*C)*D) are flat products, checked against index loops.
template <std::size_t Dim> void check_rank4_products() {
  using t4 = tmech::tensor<double, Dim, 4>;
  auto const A = make_expression<tensor>("A", Dim, 2);
  auto const C = make_expression<tensor>("C", Dim, 2);
  auto const D = make_expression<tensor>("D", Dim, 2);
  auto const F = make_expression<tensor>("F", Dim, 4);
  mat<Dim> const Av = point<Dim>(), Cv = other<Dim>(), Dv = mm(Cv, Av);
  t4 Fv;
  for (std::size_t a = 0; a < Dim; ++a)
    for (std::size_t b = 0; b < Dim; ++b)
      for (std::size_t c = 0; c < Dim; ++c)
        for (std::size_t d = 0; d < Dim; ++d)
          Fv(a, b, c, d) = 0.1 * double(1 + a + 2 * b) - 0.3 * double(c * d);
  // A_ia F_abcd M_dl for a rank-2 M.
  auto const expected = [&](mat<Dim> const &M) {
    t4 r;
    r.fill(0.0);
    for (std::size_t i = 0; i < Dim; ++i)
      for (std::size_t a = 0; a < Dim; ++a)
        for (std::size_t b = 0; b < Dim; ++b)
          for (std::size_t c = 0; c < Dim; ++c)
            for (std::size_t d = 0; d < Dim; ++d)
              for (std::size_t l = 0; l < Dim; ++l)
                r(i, b, c, l) += Av(i, a) * Fv(a, b, c, d) * M(d, l);
    return r;
  };
  tensor_evaluator<double> ev;
  ev.set(A, std::make_shared<tensor_data<double, Dim, 2>>(Av));
  ev.set(C, std::make_shared<tensor_data<double, Dim, 2>>(Cv));
  ev.set(D, std::make_shared<tensor_data<double, Dim, 2>>(Dv));
  ev.set(F, std::make_shared<tensor_data<double, Dim, 4>>(Fv));
  struct rank4_case {
    std::string name;
    tensor_t built;
    tensor_t flat;
    t4 expected;
  };
  std::vector<rank4_case> const cases{
      {"A*(F*C)", A * (F * C), (A * F) * C, expected(Cv)},
      {"A*((F*C)*D)", A * ((F * C) * D), ((A * F) * C) * D,
       expected(mm(Cv, Dv))},
  };
  for (auto const &[name, built, flat, want] : cases) {
    EXPECT_EQ(built, flat) << Dim << ": " << name;
    ASSERT_EQ(built.get().rank(), 4u) << Dim << ": " << name;
    auto const r = ev.apply(built);
    auto const &got =
        static_cast<tensor_data<double, Dim, 4> const &>(*r).data();
    for (std::size_t i = 0; i < Dim * Dim * Dim * Dim; ++i)
      EXPECT_NEAR(got.raw_data()[i], want.raw_data()[i], 1e-12)
          << Dim << ": " << name;
  }
}

// A dense tensor in row-major order, the layout of tmech's raw_data, and the
// contraction of the last index of x with the first index of y by loops.
struct dense {
  std::size_t rank;
  std::vector<double> v;
};

inline dense contract(dense const &x, dense const &y, std::size_t dim) {
  std::size_t const outer = x.v.size() / dim, inner = y.v.size() / dim;
  dense r{x.rank + y.rank - 2, std::vector<double>(outer * inner, 0.0)};
  for (std::size_t o = 0; o < outer; ++o)
    for (std::size_t k = 0; k < dim; ++k)
      for (std::size_t i = 0; i < inner; ++i)
        r.v[o * inner + i] += x.v[o * dim + k] * y.v[k * inner + i];
  return r;
}

inline dense contract(std::vector<dense const *> const &factors,
                      std::size_t dim) {
  dense r{*factors.front()};
  for (std::size_t k = 1; k < factors.size(); ++k)
    r = contract(r, *factors[k], dim);
  return r;
}

template <std::size_t Dim, std::size_t Rank>
dense filled(tensor_evaluator<double> &ev, tensor_t const &symbol,
             double seed) {
  tmech::tensor<double, Dim, Rank> t;
  dense d{Rank, std::vector<double>(t.size())};
  for (std::size_t i = 0; i < d.v.size(); ++i)
    d.v[i] = t.raw_data()[i] = seed + 0.1 * double(i % 7) - 0.07 * double(i);
  ev.set(symbol, std::make_shared<tensor_data<double, Dim, Rank>>(t));
  return d;
}

template <std::size_t Dim, std::size_t Rank>
void expect_value(tensor_evaluator<double> &ev, std::string const &name,
                  tensor_t const &e, dense const &want) {
  ASSERT_EQ(e.get().rank(), Rank) << Dim << ": " << name;
  ASSERT_EQ(want.rank, Rank) << Dim << ": " << name;
  auto const r = ev.apply(e);
  auto const &got =
      static_cast<tensor_data<double, Dim, Rank> const &>(*r).data();
  for (std::size_t i = 0; i < want.v.size(); ++i)
    EXPECT_NEAR(got.raw_data()[i], want.v[i], 1e-11) << Dim << ": " << name;
}

inline dense scaled(dense d, double f) {
  for (auto &x : d.v)
    x *= f;
  return d;
}

inline std::size_t factor_count(tensor_t const &e) {
  return is_same<tensor_mul>(e) ? e.get<tensor_mul>().data().size() : 1u;
}

// P*(Y1*...*Yn) joins the factors after the leading part whose prefixes have
// rank < 2: X*(Q*Y) = (X*Q)*Y needs rank(Q) >= 2, not each factor.
template <std::size_t Dim> void check_prefix_rank_products() {
  auto const P = make_expression<tensor>("P", Dim, 2);
  auto const Q = make_expression<tensor>("Q", Dim, 2);
  auto const C = make_expression<tensor>("C", Dim, 2);
  auto const D = make_expression<tensor>("D", Dim, 2);
  auto const a = make_expression<tensor>("a", Dim, 1);
  auto const b = make_expression<tensor>("b", Dim, 1);
  auto const c = make_expression<tensor>("c", Dim, 1);
  auto const T = make_expression<tensor>("T", Dim, 3);
  auto const S = make_expression<tensor>("S", Dim, 3);
  auto const F = make_expression<tensor>("F", Dim, 4);
  tensor_evaluator<double> ev;
  auto const Pv = filled<Dim, 2>(ev, P, 0.9), Qv = filled<Dim, 2>(ev, Q, -0.4),
             Cv = filled<Dim, 2>(ev, C, 0.3), Dv = filled<Dim, 2>(ev, D, 1.2),
             av = filled<Dim, 1>(ev, a, 0.5), bv = filled<Dim, 1>(ev, b, -0.8),
             cv = filled<Dim, 1>(ev, c, 0.6), Tv = filled<Dim, 3>(ev, T, 0.2),
             Sv = filled<Dim, 3>(ev, S, 0.7), Fv = filled<Dim, 4>(ev, F, -0.1);

  // T*b has rank 2, so every factor of T*b*C joins.
  auto const PTbC = P * (T * b * C);
  EXPECT_EQ(PTbC, ((P * T) * b) * C) << Dim;
  EXPECT_EQ(factor_count(PTbC), 4u) << Dim;
  expect_value<Dim, 2>(ev, "P*(T*b*C)", PTbC,
                       contract({&Pv, &Tv, &bv, &Cv}, Dim));
  auto const aTbC = a * (T * b * C);
  EXPECT_EQ(aTbC, ((a * T) * b) * C) << Dim;
  expect_value<Dim, 1>(ev, "a*(T*b*C)", aTbC,
                       contract({&av, &Tv, &bv, &Cv}, Dim));
  auto const FTbC = F * (T * b * C);
  EXPECT_EQ(FTbC, ((F * T) * b) * C) << Dim;
  expect_value<Dim, 4>(ev, "F*(T*b*C)", FTbC,
                       contract({&Fv, &Tv, &bv, &Cv}, Dim));
  auto const STbC = S * (T * b * C);
  EXPECT_EQ(STbC, ((S * T) * b) * C) << Dim;
  expect_value<Dim, 3>(ev, "S*(T*b*C)", STbC,
                       contract({&Sv, &Tv, &bv, &Cv}, Dim));
  auto const PQTbC = (P * Q) * (T * b * C);
  EXPECT_EQ(PQTbC, (((P * Q) * T) * b) * C) << Dim;
  expect_value<Dim, 2>(ev, "(P*Q)*(T*b*C)", PQTbC,
                       contract({&Pv, &Qv, &Tv, &bv, &Cv}, Dim));

  // b has rank 1, so b*F stays one factor and the factors after it join.
  auto const bF = b * F;
  auto const bFv = contract(bv, Fv, Dim);
  auto const PbFC = P * (bF * C);
  EXPECT_EQ(PbFC, (P * bF) * C) << Dim;
  EXPECT_EQ(factor_count(PbFC), 3u) << Dim;
  expect_value<Dim, 3>(ev, "P*((b*F)*C)", PbFC,
                       contract({&Pv, &bFv, &Cv}, Dim));
  auto const PbFcC = P * (bF * c * C);
  EXPECT_EQ(PbFcC, ((P * bF) * c) * C) << Dim;
  EXPECT_EQ(factor_count(PbFcC), 4u) << Dim;
  expect_value<Dim, 2>(ev, "P*((b*F)*c*C)", PbFcC,
                       contract({&Pv, &bFv, &cv, &Cv}, Dim));
  auto const PQbFC = (P * Q) * (bF * C);
  EXPECT_EQ(PQbFC, ((P * Q) * bF) * C) << Dim;
  expect_value<Dim, 3>(ev, "(P*Q)*((b*F)*C)", PQbFC,
                       contract({&Pv, &Qv, &bFv, &Cv}, Dim));

  // Scaled factors inside the operand move out and the rest regroups.
  auto const PT2bC = P * (T * (make_scalar_constant(2) * b) * C);
  EXPECT_EQ(PT2bC, make_scalar_constant(2) * (((P * T) * b) * C)) << Dim;
  expect_value<Dim, 2>(ev, "P*(T*(2*b)*C)", PT2bC,
                       scaled(contract({&Pv, &Tv, &bv, &Cv}, Dim), 2.0));
  auto const PnbFC = P * ((-bF) * C);
  EXPECT_EQ(PnbFC, -((P * bF) * C)) << Dim;
  expect_value<Dim, 3>(ev, "P*(-(b*F)*C)", PnbFC,
                       scaled(contract({&Pv, &bFv, &Cv}, Dim), -1.0));

  // A repeated factor of rank 3 or 4 stays a product: pow takes rank 2 only.
  auto const TT = T * T;
  EXPECT_EQ(factor_count(TT), 2u) << Dim;
  expect_value<Dim, 4>(ev, "T*T", TT, contract(Tv, Tv, Dim));
  auto const FF = F * F;
  EXPECT_EQ(factor_count(FF), 2u) << Dim;
  expect_value<Dim, 6>(ev, "F*F", FF, contract(Fv, Fv, Dim));
  auto const TTbC = T * (T * b * C);
  EXPECT_EQ(TTbC, ((T * T) * b) * C) << Dim;
  expect_value<Dim, 3>(ev, "T*(T*b*C)", TTbC,
                       contract({&Tv, &Tv, &bv, &Cv}, Dim));
  auto const FFbb = F * (F * b * b);
  EXPECT_EQ(FFbb, ((F * F) * b) * b) << Dim;
  expect_value<Dim, 4>(ev, "F*(F*b*b)", FFbb,
                       contract({&Fv, &Fv, &bv, &bv}, Dim));

  // T*b*c has rank 1, so T*b*c*D stays one factor.
  auto const TbcD = T * b * c * D;
  auto const TbcDv = contract({&Tv, &bv, &cv, &Dv}, Dim);
  auto const PTbcD = P * TbcD;
  EXPECT_EQ(factor_count(PTbcD), 2u) << Dim;
  expect_value<Dim, 1>(ev, "P*(T*b*c*D)", PTbcD, contract(Pv, TbcDv, Dim));
  auto const PQTbcD = (P * Q) * TbcD;
  EXPECT_EQ(factor_count(PQTbcD), 3u) << Dim;
  expect_value<Dim, 1>(ev, "(P*Q)*(T*b*c*D)", PQTbcD,
                       contract({&Pv, &Qv, &TbcDv}, Dim));

  // The vector cases keep their forms: A*(b*C) nested, A*(B*b) flat.
  EXPECT_EQ(factor_count(P * (b * C)), 2u) << Dim;
  EXPECT_EQ(factor_count(P * (Q * b)), 3u) << Dim;
  EXPECT_EQ(P * (Q * b), (P * Q) * b) << Dim;
}

} // namespace product_scalar_factor_test

// A vector inside a product keeps its contraction, whatever the bracketing.
TEST(ProductScalarFactor, VectorFactorsKeepTheirContraction) {
  product_scalar_factor_test::check_vector_products<2>();
  product_scalar_factor_test::check_vector_products<3>();
}

TEST(ProductScalarFactor, PrefixRankRegroups) {
  product_scalar_factor_test::check_prefix_rank_products<1>();
  product_scalar_factor_test::check_prefix_rank_products<2>();
  product_scalar_factor_test::check_prefix_rank_products<3>();
}

TEST(ProductScalarFactor, RankFourFactorsRegroup) {
  product_scalar_factor_test::check_rank4_products<2>();
  product_scalar_factor_test::check_rank4_products<3>();
}

// The scalar factors of a product are one coefficient whatever bracketing
// brought them in; both bracketings print alike and keep the value.
TEST(ProductScalarFactor, BracketingGivesOneForm) {
  product_scalar_factor_test::check_dim<2>();
  product_scalar_factor_test::check_dim<3>();
}

// The forms themselves: one wrapped scalar in a tensor-to-scalar product and
// the coefficient outside a tensor product, B*B being pow(B,2).
TEST(ProductScalarFactor, PinnedForms) {
  using product_scalar_factor_test::c;
  auto [y, p, n] = make_scalar_variable("y", "p", "n");
  auto B = make_expression<tensor>("B", 3, 2);
  EXPECT_EQ(to_string(y * (p * norm(B))), to_string((y * p) * norm(B)));
  EXPECT_EQ(y * (p * norm(B)),
            domain_traits<tensor_to_scalar_expression>::from_scalar(y * p) *
                norm(B));
  EXPECT_EQ(y * (c(-2) * norm(B)), -(c(2) * ((y * norm(B)))));
  EXPECT_EQ(B * (n * B), n * pow(B, 2));
  EXPECT_EQ(B * (B * c(2)), c(2) * pow(B, 2));
  EXPECT_EQ((c({1, 3}) * B) * B, c({1, 3}) * pow(B, 2));
  EXPECT_TRUE(is_same<tensor_scalar_mul>(B * (n * B)));
  auto C = make_expression<tensor>("C", 3, 2);
  EXPECT_EQ(B * (B * C), pow(B, 2) * C);
  auto const scaled = (y * det(B)) * C;
  ASSERT_TRUE(is_same<tensor_scalar_mul>(scaled));
  EXPECT_EQ(scaled.get<tensor_scalar_mul>().expr_rhs(), C * det(B));
  // A power merges with the last factor only, not across another one.
  auto const apart = (B * C) * pow(B, 2);
  ASSERT_TRUE(is_same<tensor_mul>(apart));
  EXPECT_EQ(apart.get<tensor_mul>().data().size(), 3u);
  EXPECT_EQ((C * B) * pow(B, 2), C * pow(B, 3));
}

// A power of a scaled or negated operand has the factors outside, so a square
// is one form whatever bracketing built it.
TEST(ProductScalarFactor, PowerOfAScaledOperand) {
  using product_scalar_factor_test::c;
  auto [y, n] = make_scalar_variable("y", "n");
  auto B = make_expression<tensor>("B", 3, 2);
  auto C = make_expression<tensor>("C", 3, 2);
  auto const twoB = B + B;
  EXPECT_EQ(to_string(dev(trans(C)) * (twoB * twoB)),
            to_string((dev(trans(C)) * twoB) * twoB));
  EXPECT_EQ(dev(trans(C)) * (twoB * twoB), c(4) * (dev(trans(C)) * pow(B, 2)));
  EXPECT_EQ(pow(c(2) * B, 2), c(4) * pow(B, 2));
  EXPECT_EQ((c(2) * B) * (c(2) * B), c(4) * pow(B, 2));
  EXPECT_EQ(pow(y * B, 3), pow(y, 3) * pow(B, 3));
  EXPECT_EQ(pow(norm(C) * B, 2), pow(B, 2) * pow(norm(C), 2));
  EXPECT_EQ((norm(C) * B) * (norm(C) * B), pow(B, 2) * pow(norm(C), 2));
  EXPECT_EQ(pow(-B, 2), pow(B, 2));
  EXPECT_EQ((-B) * (-B), pow(B, 2));
  EXPECT_EQ(pow(-B, 3), -pow(B, 3));
  EXPECT_EQ((c(2) * B) * pow(c(2) * B, 2), c(8) * pow(B, 3));
  // The sign of pow(-B,n) needs n, so a symbolic exponent keeps the factor.
  EXPECT_TRUE(is_same<tensor_pow>(pow(-B, n)));
  EXPECT_TRUE(is_same<tensor_pow>(pow(c(2) * B, n)));
}

// A negative power has the factors outside too, pow(s*A,-n) =
// pow(s,-n)*pow(A,-n), so it merges with a power of the scaled operand.
TEST(ProductScalarFactor, NegativePowerOfAScaledOperand) {
  using product_scalar_factor_test::c;
  auto [y] = make_scalar_variable("y");
  auto [P, B] =
      make_tensor_variable(std::tuple{"P", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  P.assumption(positive_definite{});
  EXPECT_EQ(pow(-(y * B), -1), -(pow(y, -1) * pow(B, -1)));
  EXPECT_EQ(pow(-B, -2), pow(B, -2));
  for (auto const &two : {c(2), c(2.0)}) {
    auto const twoP = two * P;
    auto const expected = two * P;
    EXPECT_EQ(pow(twoP, -1), pow(two, -1) * pow(P, -1));
    EXPECT_EQ(pow(twoP, -1) * pow(twoP, 2), expected);
    EXPECT_EQ(pow(twoP, 2) * pow(twoP, -1), expected);
    EXPECT_EQ(pow(twoP, -1) * (twoP * twoP), expected);
    EXPECT_EQ(pow(twoP, -2) * pow(twoP, 3), expected);
  }
}

// A factor moves out of a power or product unless its fold is a zero, which
// would leave the operand in a zero product: 1e-200^2 underflows. Any other
// fold moves out as C computes it: 1e200^2 is inf, 10^400 is exact.
TEST(ProductScalarFactor, FactorWhoseFoldIsZeroStaysInside) {
  using product_scalar_factor_test::c;
  using product_scalar_factor_test::tensor_t;
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", std::size_t{3}, std::size_t{2}},
                           std::tuple{"B", std::size_t{3}, std::size_t{2}});
  auto const at = [&](tensor_t const &e, double a,
                      tmech::tensor<double, 3, 2> const &b) {
    tensor_evaluator<double> ev;
    ev.set(A, std::make_shared<tensor_data<double, 3, 2>>(
                  tmech::tensor<double, 3, 2>(a * tmech::eye<double, 3, 2>())));
    ev.set(B, std::make_shared<tensor_data<double, 3, 2>>(b));
    auto const r = ev.apply(e);
    return static_cast<tensor_data<double, 3, 2> const &>(*r).data();
  };
  tmech::tensor<double, 3, 2> const I = tmech::eye<double, 3, 2>();
  auto const first = [&](tensor_t const &e, double a) {
    return at(e, a, I)(0, 0);
  };
  EXPECT_DOUBLE_EQ(first(pow(c(1e-200) * A, 2), 1e200), 1.0);
  EXPECT_DOUBLE_EQ(first((c(1e-200) * A) * (c(1e-200) * A), 1e200), 1.0);
  EXPECT_DOUBLE_EQ(first(pow(c(0.1) * A, 400), 20.0), std::pow(2.0, 400));
  EXPECT_TRUE(is_same<tensor_pow>(pow(c(10.0) * A, -400)));
  auto const inf = c(std::numeric_limits<double>::infinity());
  EXPECT_EQ(pow(c(1e200) * A, 2), inf * pow(A, 2));
  EXPECT_EQ((c(1e200) * A) * (c(1e200) * A), inf * pow(A, 2));
  EXPECT_EQ(pow(c(10) * A, 400), pow(c(10), 400) * pow(A, 400));
  EXPECT_EQ(pow(c(10.0) * A, 400), inf * pow(A, 400));
  EXPECT_EQ(pow(c(10) * A, -400), pow(c(10), -400) * pow(A, -400));
  EXPECT_EQ(pow(c(10) * A, -2), pow(c(10), -2) * pow(A, -2));
  auto const both = (c(1e-200) * A) * (c(1e-200) * B);
  EXPECT_FALSE(is_same<tensor_zero>(both));
  EXPECT_DOUBLE_EQ(at(both, 1e200, 1e200 * I)(0, 0), 1.0);
  // A singular B has no inverse, which the power keeps.
  tmech::tensor<double, 3, 2> singular = I;
  singular(2, 2) = 0.0;
  auto const r = at(pow(c(1e-200) * inv(B), 2), 1.0, singular);
  bool nan = false;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      nan = nan || std::isnan(r(i, j));
  EXPECT_TRUE(nan);
}

} // namespace numsim::cas

#endif // PRODUCTSCALARFACTORTEST_H
