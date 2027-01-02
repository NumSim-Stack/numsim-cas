#ifndef TENSOR_FACT_INFERENCE_TEST_H
#define TENSOR_FACT_INFERENCE_TEST_H

#include "sweep/library_tables.h"
#include "sweep/recipe_pools.h"

#include <gtest/gtest.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/data/tensor_data.h>
#include <numsim_tenscas/tensor/tensor_fact_inference.h>
#include <numsim_tenscas/tensor/visitors/tensor_evaluator.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace numsim::tenscas {
namespace {

using fact_holder = expression_holder<tensor_expression>;

// Every tensor node of e, operands before the node.
void for_each_tensor_node(fact_holder const &e,
                          std::function<void(fact_holder const &)> const &f) {
  if (!e.is_valid())
    return;
  auto const walk = [&](fact_holder const &c) { for_each_tensor_node(c, f); };
  if (auto const *s = detail::as<tensor_add>(e)) {
    for (auto const &t : s->symbol_map() | std::views::values)
      walk(t);
    walk(s->coeff());
  } else if (auto const *m = detail::as<tensor_mul>(e)) {
    for (auto const &t : m->data())
      walk(t);
  } else if (auto const *o = detail::as<simple_outer_product>(e)) {
    for (auto const &t : o->data())
      walk(t);
  } else if (auto const *n = detail::as<tensor_negative>(e)) {
    walk(n->expr());
  } else if (auto const *p = detail::as<permute_indices_wrapper>(e)) {
    walk(p->expr());
  } else if (auto const *i = detail::as<tensor_inv>(e)) {
    walk(i->expr());
  } else if (auto const *ep = detail::as<tensor_eigenprojection>(e)) {
    walk(ep->expr());
  } else if (auto const *ev = detail::as<tensor_eigenvector>(e)) {
    walk(ev->expr());
  } else if (auto const *fn = detail::as<tensor_isotropic_function>(e)) {
    walk(fn->expr());
  } else if (auto const *ip = detail::as<inner_product_wrapper>(e)) {
    walk(ip->expr_lhs());
    walk(ip->expr_rhs());
  } else if (auto const *op = detail::as<outer_product_wrapper>(e)) {
    walk(op->expr_lhs());
    walk(op->expr_rhs());
  } else if (auto const *pw = detail::as<tensor_pow>(e)) {
    walk(pw->expr_lhs());
  } else if (auto const *sm = detail::as<tensor_scalar_mul>(e)) {
    walk(sm->expr_rhs());
  } else if (auto const *gm = detail::as<tensor_to_scalar_with_tensor_mul>(e)) {
    walk(gm->expr_lhs());
  } else if (auto const *b = detail::as<tensor_if_then_else_scalar>(e)) {
    walk(b->expr_then());
    walk(b->expr_else());
  } else if (auto const *b2 = detail::as<tensor_if_then_else_t2s>(e)) {
    walk(b2->expr_then());
    walk(b2->expr_else());
  }
  f(e);
}

// A tensor value at one sample point, row-major.
using value = std::vector<double>;
struct sampler;
// Draws a value that satisfies a symbol's facts.
using value_kind = value (*)(sampler &);
value any_value(sampler &);
value symmetric_value(sampler &);
value skew_value(sampler &);
value volumetric_value(sampler &);
value deviatoric_value(sampler &);
value definite_value(sampler &);
value semidefinite_value(sampler &);
value rotation_value(sampler &);
value any_value4(sampler &);
value minor_value(sampler &);
value major_value(sampler &);
value minor_major_value(sampler &);

struct fact_corpus {
  std::size_t dim{3};
  std::vector<fact_holder> expressions;
  std::vector<std::pair<fact_holder, value_kind>> tensors;
  // Scalar symbols and the sign of the values they take.
  std::vector<std::pair<expression_holder<scalar_expression>, int>> scalars;
};

// Symbols with each fact a tensor can carry, and the forms built from them.
fact_corpus annotated_corpus(std::size_t dim = 3) {
  auto const symbol = [dim](std::string const &name, std::size_t rank = 2) {
    return make_expression<tensor>(name, dim, rank);
  };
  auto A = symbol("A"), B = symbol("B"), S = symbol("S"), W = symbol("W"),
       V = symbol("V"), D = symbol("D"), P = symbol("P"), Ps = symbol("Ps"),
       Q = symbol("Q"), R = symbol("R"), C = symbol("C", 4), M = symbol("M", 4),
       N = symbol("N", 4);
  S.assumption(Symmetric{});
  W.assumption(Skew{});
  V.assumption(VolumetricTag{});
  D.assumption(DeviatoricTag{});
  P.assumption(positive_definite{});
  Ps.assumption(positive_semidefinite{});
  Q.assumption(orthogonal{});
  assume_proper_rotation(R);
  C.assumption(MinorMajor{});
  M.assumption(Minor{});
  N.assumption(Major{});
  auto x = make_expression<scalar>("x");
  auto p = make_expression<scalar>("p");
  auto n = make_expression<scalar>("n");
  p.assumption(positive{});
  n.assumption(negative{});
  auto const I = make_expression<identity_tensor>(dim, 2);
  fact_corpus out;
  out.dim = dim;
  out.tensors = {
      {A, any_value},      {B, any_value},           {S, symmetric_value},
      {W, skew_value},     {V, volumetric_value},    {D, deviatoric_value},
      {P, definite_value}, {Ps, semidefinite_value}, {Q, rotation_value},
      {R, rotation_value}, {C, minor_major_value},   {M, minor_value},
      {N, major_value}};
  out.scalars = {{x, 0}, {p, 1}, {n, -1}};
  auto const g = trace(A);

  std::vector<fact_holder> const rank2{A, B, S, W, V, D, P, Ps, Q, R, I};
  std::vector<fact_holder> const rank4{C, M, N};
  std::vector<expression_holder<scalar_expression>> const scalars{
      x, p, n, make_scalar_constant(2), make_scalar_constant(-3), p * p, -p};
  std::vector<fact_holder> level1;
  // a construction that throws (a singular inverse) adds nothing
  auto const keep = [](std::vector<fact_holder> &to, auto build) {
    try {
      to.push_back(build());
    } catch (std::exception const &) {
    }
  };
  // tensor-to-scalar factors: positive, negative, nonnegative, nonpositive
  std::vector<expression_holder<tensor_to_scalar_expression>> const factors{
      det(P), -det(P), det(Ps), -det(Ps)};
  for (auto const &X : rank2) {
    for (auto const &f : factors)
      level1.push_back(f * X);
    keep(level1, [&] { return inv(X); });
    level1.insert(level1.end(),
                  {-X, trans(X), pow(X, 2), pow(X, x), sym(X), skew(X), dev(X),
                   vol(X), g * X, trans(X) * X, X * trans(X), X + trans(X),
                   X - trans(X), trans(X) - X, -X + trans(X)});
    for (auto const &c : scalars)
      level1.push_back(c * X);
    for (auto const &Y : rank2) {
      level1.insert(level1.end(),
                    {X + Y, X - Y, X * Y, trans(X) * Y * X, X * Y * trans(X)});
    }
  }
  for (auto const &X : rank4) {
    keep(level1, [&] { return inv(X); });
    level1.insert(level1.end(), {-X, p * X, n * X, X + C, X * X});
  }
  // forms whose written facts depend on how they are built
  level1.insert(level1.end(),
                {(-n) * P, -(n * P), pow(W, 2), trans(W) * W, W * W, pow(W, 4),
                 trans(A) * pow(S, 2) * A, n * (-P), -(det(P) * P),
                 -det(P) * (-Ps), trans(g * A) * (g * A)});
  std::vector<fact_holder> corpus = level1;
  for (std::size_t i = 0; i < level1.size(); i += 7)
    for (std::size_t j = 0; j < level1.size(); j += 11) {
      auto const &X = level1[i];
      auto const &Y = level1[j];
      if (X.get().rank() != Y.get().rank())
        continue;
      corpus.insert(corpus.end(), {X + Y, X - Y, -(X + Y), p * (X - Y)});
      if (X.get().rank() == 2) {
        corpus.insert(corpus.end(),
                      {trans(X) * X, trans(X) * Y * X, trans(X + Y) + X + Y,
                       X + Y - trans(X + Y)});
        keep(corpus, [&] { return inv(X) * X; });
      }
    }
  out.expressions = std::move(corpus);
  return out;
}

// Rank-4 forms: projectors, their contractions and the minor and major
// symmetric spaces.
fact_corpus rank4_corpus(std::size_t dim) {
  auto const symbol = [dim](std::string const &name, std::size_t rank) {
    return make_expression<tensor>(name, dim, rank);
  };
  auto A = symbol("A", 2), S = symbol("S", 2), W = symbol("W", 2),
       G = symbol("G", 4), C = symbol("C", 4), M = symbol("M", 4),
       N = symbol("N", 4);
  S.assumption(Symmetric{});
  W.assumption(Skew{});
  C.assumption(MinorMajor{});
  M.assumption(Minor{});
  N.assumption(Major{});
  auto x = make_expression<scalar>("x");
  fact_corpus out;
  out.dim = dim;
  out.tensors = {{A, any_value},  {S, symmetric_value},   {W, skew_value},
                 {G, any_value4}, {C, minor_major_value}, {M, minor_value},
                 {N, major_value}};
  out.scalars = {{x, 0}};
  std::vector<fact_holder> const projectors{P_sym(dim), P_skew(dim), P_vol(dim),
                                            P_devi(dim)};
  std::vector<fact_holder> forms{G, C, M, N};
  auto const contract = [](fact_holder const &l, fact_holder const &r) {
    return inner_product(l, sequence{3, 4}, r, sequence{1, 2});
  };
  for (auto const &P : projectors) {
    forms.insert(forms.end(), {P, -P, x * P, inv(C) + P});
    for (auto const &X : {A, S, W, G, C, M, N})
      forms.push_back(contract(P, X));
    for (auto const &Q : projectors)
      forms.insert(forms.end(), {P + Q, P - Q, contract(P, Q)});
  }
  for (auto const &X : {C, M, N}) {
    forms.insert(forms.end(), {-X, x * X, X + C, X + M, X + N, contract(X, A),
                               contract(X, C), contract(X, G)});
    forms.push_back(inv(X));
    forms.push_back(inv(X) + X);
  }
  forms.insert(forms.end(), {otimes(S, S), otimes(S, A), otimes(W, S)});
  out.expressions = std::move(forms);
  return out;
}

// The tensor recipes of the sweep pools, built through the public operators.
fact_corpus sweep_corpus(std::vector<std::uint64_t> const &seeds, long count) {
  using namespace sweep;
  auto const pool = sweep_domain<tensor_expression>::pool();
  auto const leaves = make_library_leaves();
  auto const operations = make_library_operations();
  library_builder const builder{leaves, operations};
  fact_corpus out;
  for (auto const &[id, t] : leaves.tensors())
    out.tensors.emplace_back(t, any_value);
  for (auto const &[id, entry] : leaves.scalars())
    out.scalars.emplace_back(entry.symbol,
                             id == "p" ? 1 : (id == "n" ? -1 : 0));
  for (auto const seed : seeds) {
    random_recipe_generator generator{seed, 3, sorts::tensor, pool.leaves,
                                      pool.operations};
    for (long i = 0; i < count; ++i) {
      auto const recipe = generator.next();
      try {
        out.expressions.push_back(
            std::get<tensor_holder>(builder.interpret(recipe)));
      } catch (std::exception const &) {
        // a recipe whose construction throws (a singular inverse) has no node
      }
    }
  }
  return out;
}

// Eigenvalues of the symmetric part of an n x n matrix (Jacobi).
std::vector<double> symmetric_eigenvalues(value const &t, std::size_t n) {
  value a(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      a[n * i + j] = 0.5 * (t[n * i + j] + t[n * j + i]);
  for (int sweep = 0; sweep < 50; ++sweep)
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = p + 1; q < n; ++q) {
        if (std::abs(a[n * p + q]) < 1e-300)
          continue;
        double const theta = (a[n * q + q] - a[n * p + p]) / (2 * a[n * p + q]);
        double const tt = (theta >= 0 ? 1.0 : -1.0) /
                          (std::abs(theta) + std::sqrt(theta * theta + 1));
        double const c = 1 / std::sqrt(tt * tt + 1), sn = tt * c;
        for (std::size_t k = 0; k < n; ++k) {
          double const akp = a[n * k + p], akq = a[n * k + q];
          a[n * k + p] = c * akp - sn * akq;
          a[n * k + q] = sn * akp + c * akq;
        }
        for (std::size_t k = 0; k < n; ++k) {
          double const apk = a[n * p + k], aqk = a[n * q + k];
          a[n * p + k] = c * apk - sn * aqk;
          a[n * q + k] = sn * apk + c * aqk;
        }
      }
  std::vector<double> eig;
  for (std::size_t i = 0; i < n; ++i)
    eig.push_back(a[n * i + i]);
  return eig;
}

double determinant(value a, std::size_t n) {
  double det{1};
  for (std::size_t c = 0; c < n; ++c) {
    std::size_t pivot{c};
    for (std::size_t r = c + 1; r < n; ++r)
      if (std::abs(a[n * r + c]) > std::abs(a[n * pivot + c]))
        pivot = r;
    if (a[n * pivot + c] == 0)
      return 0;
    if (pivot != c) {
      det = -det;
      for (std::size_t k = 0; k < n; ++k)
        std::swap(a[n * c + k], a[n * pivot + k]);
    }
    det *= a[n * c + c];
    for (std::size_t r = c + 1; r < n; ++r) {
      double const f = a[n * r + c] / a[n * c + c];
      for (std::size_t k = c; k < n; ++k)
        a[n * r + k] -= f * a[n * c + k];
    }
  }
  return det;
}

// The inferred facts of t that its value contradicts. A rank-4 value is a
// matrix over index pairs; Symmetric, Skew and the trace tags describe its
// first pair, the space it maps into.
std::vector<std::string>
unsound_facts(detail::inferred_tensor_facts const &facts, value const &t,
              std::size_t dim, std::size_t rank) {
  std::size_t const d = dim, n = rank == 2 ? d : d * d;
  // entries of the first index pair, one column per remaining index
  std::size_t const cols = rank == 2 ? 1 : d * d;
  auto const at = [&](std::size_t i, std::size_t j, std::size_t c) {
    return t[(d * i + j) * cols + c];
  };
  double scale{1};
  for (double v : t)
    scale = std::max(scale, std::abs(v));
  double const tol = 1e-8 * scale * scale;
  auto const deviation = [&](auto f) {
    double dev{0};
    for (std::size_t i = 0; i < d; ++i)
      for (std::size_t j = 0; j < d; ++j)
        for (std::size_t c = 0; c < cols; ++c)
          dev = std::max(dev, std::abs(f(i, j, c)));
    return dev;
  };
  auto const trace_of = [&](std::size_t c) {
    double tr{0};
    for (std::size_t m = 0; m < d; ++m)
      tr += at(m, m, c);
    return tr;
  };
  auto const first_pair_symmetric = [&] {
    return deviation([&](auto i, auto j, auto c) {
             return at(i, j, c) - at(j, i, c);
           }) <= tol;
  };
  // rank 4 only: the second pair and the pair swap
  auto const second_pair_symmetric = [&] {
    return deviation([&](auto i, auto j, auto c) {
             return at(i, j, c) - at(i, j, d * (c % d) + c / d);
           }) <= tol;
  };
  auto const pairs_swap = [&] {
    return deviation([&](auto i, auto j, auto c) {
             return at(i, j, c) - at(c / d, c % d, d * i + j);
           }) <= tol;
  };
  std::vector<std::string> bad;
  if (auto const &sp = facts.space) {
    if (std::holds_alternative<Symmetric>(sp->perm) && !first_pair_symmetric())
      bad.emplace_back("symmetric");
    if (std::holds_alternative<Skew>(sp->perm) &&
        deviation([&](auto i, auto j, auto c) {
          return at(i, j, c) + at(j, i, c);
        }) > tol)
      bad.emplace_back("skew");
    bool const minor = std::holds_alternative<Minor>(sp->perm) ||
                       std::holds_alternative<MinorMajor>(sp->perm);
    bool const major = std::holds_alternative<Major>(sp->perm) ||
                       std::holds_alternative<MinorMajor>(sp->perm);
    if (rank == 4 && minor &&
        !(first_pair_symmetric() && second_pair_symmetric()))
      bad.emplace_back("minor");
    if (rank == 4 && major && !pairs_swap())
      bad.emplace_back("major");
    if (std::holds_alternative<VolumetricTag>(sp->trace) &&
        deviation([&](auto i, auto j, auto c) {
          return at(i, j, c) -
                 (i == j ? trace_of(c) / static_cast<double>(d) : 0.0);
        }) > tol)
      bad.emplace_back("volumetric");
    if (std::holds_alternative<DeviatoricTag>(sp->trace) &&
        deviation([&](auto, auto, auto c) { return trace_of(c); }) > tol)
      bad.emplace_back("deviatoric");
  }
  auto const &a = facts.algebra;
  auto const eig = symmetric_eigenvalues(t, n);
  double const lowest = *std::min_element(eig.begin(), eig.end());
  if (a.contains(positive_semidefinite{}) && lowest < -tol)
    bad.emplace_back("positive_semidefinite");
  if (a.contains(positive_definite{}) && lowest <= tol)
    bad.emplace_back("positive_definite");
  bool const any_orthogonal = a.contains(orthogonal{}) ||
                              a.contains(proper_rotation{}) ||
                              a.contains(improper_rotation{});
  if (any_orthogonal) {
    double dev{0};
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        double s{0};
        for (std::size_t k = 0; k < n; ++k)
          s += t[n * k + i] * t[n * k + j];
        dev = std::max(dev, std::abs(s - (i == j ? 1.0 : 0.0)));
      }
    if (dev > tol)
      bad.emplace_back("orthogonal");
  }
  if (a.contains(proper_rotation{}) && std::abs(determinant(t, n) - 1) > tol)
    bad.emplace_back("proper_rotation");
  if (a.contains(improper_rotation{}) && std::abs(determinant(t, n) + 1) > tol)
    bad.emplace_back("improper_rotation");
  return bad;
}

struct sampler {
  std::size_t dim{3};
  sweep::portable_random random{4711};
  double uniform(double lo, double hi) {
    return lo + (hi - lo) * static_cast<double>(random.below(1u << 20)) /
                    static_cast<double>(1u << 20);
  }
  value entries(std::size_t count) {
    value g(count);
    for (auto &v : g)
      v = uniform(-1, 1);
    return g;
  }
  value matrix() { return entries(dim * dim); }
};

value any_value(sampler &s) { return s.matrix(); }

// (g + sign * g^T) / 2
value transpose_part(sampler &s, double sign) {
  auto const d = s.dim;
  auto const g = s.matrix();
  value t(d * d);
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t j = 0; j < d; ++j)
      t[d * i + j] = 0.5 * (g[d * i + j] + sign * g[d * j + i]);
  return t;
}

value symmetric_value(sampler &s) { return transpose_part(s, 1); }

value skew_value(sampler &s) { return transpose_part(s, -1); }

value volumetric_value(sampler &s) {
  auto const d = s.dim;
  auto const c = s.uniform(-1, 1);
  value t(d * d, 0.0);
  for (std::size_t i = 0; i < d; ++i)
    t[(d + 1) * i] = c;
  return t;
}

value deviatoric_value(sampler &s) {
  auto const d = s.dim;
  auto t = symmetric_value(s);
  double tr{0};
  for (std::size_t i = 0; i < d; ++i)
    tr += t[(d + 1) * i];
  for (std::size_t i = 0; i < d; ++i)
    t[(d + 1) * i] -= tr / static_cast<double>(d);
  return t;
}

// G*G^T: PSD and, almost surely, invertible, so that inverses mean something
value semidefinite_value(sampler &s) {
  auto const d = s.dim;
  auto const g = s.matrix();
  value t(d * d, 0.0);
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t j = 0; j < d; ++j)
      for (std::size_t k = 0; k < d; ++k)
        t[d * i + j] += g[d * i + k] * g[d * j + k];
  return t;
}

value definite_value(sampler &s) {
  auto t = semidefinite_value(s);
  for (std::size_t i = 0; i < s.dim; ++i)
    t[(s.dim + 1) * i] += 0.5;
  return t;
}

// A proper rotation: in the plane, or (Rodrigues) about a random axis.
value rotation_value(sampler &s) {
  if (s.dim == 2) {
    double const angle = s.uniform(-3, 3);
    return {std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle)};
  }
  auto const g = s.matrix();
  double const n = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  double const k[3] = {g[0] / n, g[1] / n, g[2] / n};
  double const angle = 3 * g[3], c = std::cos(angle), sn = std::sin(angle);
  value t(9);
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      t[3 * i + j] = (i == j ? c : 0.0) + (1 - c) * k[i] * k[j];
  t[1] -= sn * k[2];
  t[2] += sn * k[1];
  t[3] += sn * k[2];
  t[5] -= sn * k[0];
  t[6] -= sn * k[1];
  t[7] += sn * k[0];
  return t;
}

value any_value4(sampler &s) {
  return s.entries(s.dim * s.dim * s.dim * s.dim);
}

// A random rank-4 value averaged over the minor and/or major symmetries.
value symmetrized4(sampler &s, bool minor, bool major) {
  auto const d = s.dim, n = d * d;
  auto t = any_value4(s);
  auto const swapped = [d](std::size_t p) { return d * (p % d) + p / d; };
  if (minor) {
    auto const g = t;
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q < n; ++q)
        t[n * p + q] =
            0.25 * (g[n * p + q] + g[n * swapped(p) + q] +
                    g[n * p + swapped(q)] + g[n * swapped(p) + swapped(q)]);
  }
  if (major) {
    auto const g = t;
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q < n; ++q)
        t[n * p + q] = 0.5 * (g[n * p + q] + g[n * q + p]);
  }
  return t;
}

value minor_value(sampler &s) { return symmetrized4(s, true, false); }
value major_value(sampler &s) { return symmetrized4(s, false, true); }
value minor_major_value(sampler &s) { return symmetrized4(s, true, true); }

template <std::size_t Dim, std::size_t Rank>
std::shared_ptr<tensor_data_base<double>> make_data(value const &v) {
  auto data = std::make_shared<tensor_data<double, Dim, Rank>>();
  std::copy(v.begin(), v.end(), data->raw_data());
  return data;
}

std::shared_ptr<tensor_data_base<double>>
make_data(value const &v, std::size_t dim, std::size_t rank) {
  if (dim == 2)
    return rank == 2 ? make_data<2, 2>(v) : make_data<2, 4>(v);
  return rank == 2 ? make_data<3, 2>(v) : make_data<3, 4>(v);
}

struct fact_report {
  std::size_t checked{0}, checked_rank4{0};
  std::vector<std::string> unsound;
};

// Checks every inferred fact of every distinct rank-2 and rank-4 node at a few
// sample points.
fact_report check_facts(fact_corpus const &c) {
  fact_report r;
  sampler s{c.dim};
  std::vector<std::unique_ptr<tensor_evaluator<double>>> points;
  for (int k = 0; k < 3; ++k) {
    auto ev = std::make_unique<tensor_evaluator<double>>();
    for (auto const &[t, kind] : c.tensors) {
      ev->set(t, make_data(kind(s), c.dim, t.get().rank()));
    }
    for (auto const &[x, sign] : c.scalars)
      ev->set_scalar(x,
                     sign == 0 ? s.uniform(-2, 2) : sign * s.uniform(0.5, 2));
    points.push_back(std::move(ev));
  }
  std::set<void const *> seen;
  std::set<std::string> unsound;
  for (auto const &e : c.expressions)
    for_each_tensor_node(e, [&](fact_holder const &n) {
      // each node once: one form built two ways may carry other facts
      if (!seen.insert(n.data().get()).second)
        return;
      auto copy = n;
      auto const text = to_string(copy);
      auto const inferred = detail::inferred_tensor_facts_of(n);
      auto const rank = n.get().rank();
      if ((rank != 2 && rank != 4) || n.get().dim() != c.dim)
        return;
      std::size_t const size =
          rank == 2 ? c.dim * c.dim : c.dim * c.dim * c.dim * c.dim;
      for (auto const &ev : points) {
        value v(size);
        try {
          auto const data = ev->apply(n);
          std::copy(data->raw_data(), data->raw_data() + size, v.begin());
        } catch (std::exception const &) {
          continue;
        }
        if (!std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
          continue;
        ++r.checked;
        r.checked_rank4 += rank == 4;
        for (auto const &f : unsound_facts(inferred, v, c.dim, rank))
          unsound.insert(text + ": " + f);
      }
    });
  r.unsound = {unsound.begin(), unsound.end()};
  return r;
}

std::string all_lines(std::vector<std::string> const &lines) {
  std::string s;
  for (auto const &l : lines)
    s += "  " + l + "\n";
  return s;
}

void expect_sound(fact_report const &r) {
  EXPECT_GT(r.checked, 0u);
  EXPECT_TRUE(r.unsound.empty()) << all_lines(r.unsound);
  std::cout << "[ facts    ] " << r.checked << " values checked ("
            << r.checked_rank4 << " rank 4)\n";
}

TEST(TensorFactInference, AnnotatedFormsAreSound) {
  expect_sound(check_facts(annotated_corpus()));
}

TEST(TensorFactInference, SweepPoolsAreSound) {
  expect_sound(check_facts(
      sweep_corpus({609, 12000, 12001, 12002, 12003, 12004, 12005}, 4000)));
}

TEST(TensorFactInference, AnnotatedFormsAreSoundInTwoDimensions) {
  auto const r = check_facts(annotated_corpus(2));
  EXPECT_GT(r.checked, 0u);
  EXPECT_TRUE(r.unsound.empty()) << all_lines(r.unsound);
}

TEST(TensorFactInference, Rank4FormsAreSound) {
  for (std::size_t const dim : {2u, 3u}) {
    auto const r = check_facts(rank4_corpus(dim));
    EXPECT_GT(r.checked_rank4, 0u);
    EXPECT_TRUE(r.unsound.empty()) << dim << "\n" << all_lines(r.unsound);
    std::cout << "[ facts    ] dim " << dim << ": " << r.checked
              << " values checked (" << r.checked_rank4 << " rank 4)\n";
  }
}

TEST(TensorFactInference, ProjectorContractionNeedsARankTwoArgument) {
  auto const C = make_expression<tensor>("C", 3, 4);
  auto const T = make_expression<tensor>("T", 3, 3);
  for (auto [P, X] : {std::pair<fact_holder, fact_holder>{P_skew(3), C},
                      {P_sym(3), C},
                      {P_vol(3), C},
                      {P_sym(3), T}}) {
    auto e = inner_product(P, sequence{3, 4}, X, sequence{1, 2});
    ASSERT_TRUE(as_projector_contraction(e).has_value())
        << to_string(fact_holder{e});
    EXPECT_FALSE(detail::inferred_tensor_facts_of(e).space.has_value())
        << to_string(fact_holder{e});
  }
}

TEST(TensorFactInference, FactsReadBeforeAnEditStayValid) {
  auto const A = make_expression<tensor>("A", 3, 2);
  auto const B = make_expression<tensor>("B", 3, 2);
  fact_holder e = make_expression<tensor_add>(3, 2);
  e.get<tensor_add>().push_back(A);
  e.get<tensor_add>().push_back(trans(A));
  auto const before = detail::inferred_tensor_facts_of(e);
  auto const &space = detail::inferred_tensor_facts_of(e).space;
  e.get<tensor_add>().push_back(B); // frees the cached facts
  ASSERT_TRUE(before.space.has_value());
  EXPECT_TRUE(std::holds_alternative<Symmetric>(before.space->perm));
  EXPECT_EQ(space, before.space);
  EXPECT_FALSE(detail::inferred_tensor_facts_of(e).space.has_value());
}

// Operators write no facts: a compound's own fact storage stays empty, also
// on a node that an operation returns shared.
bool stores_no_facts(fact_holder const &e) {
  return e.get().tensor_algebra_assumptions().data().empty();
}

TEST(TensorFactInference, TransposeOfASharedOrthogonalLeavesItUnchanged) {
  auto [Q] = make_tensor_variable(std::tuple{"Q", 3, 2});
  Q.assumption(orthogonal{});
  auto [W] = make_tensor_variable(std::tuple{"W", 2, 2});
  W.assumption(Skew{}, orthogonal{});
  auto [A, C] =
      make_tensor_variable(std::tuple{"A", 2, 2}, std::tuple{"C", 3, 2});
  // T and R are shared with other expressions when they are transposed
  auto const T = trans(Q);
  auto const R = -W;
  auto const uses_T = T * C;
  auto const uses_R = R + A;
  ASSERT_TRUE(is_orthogonal(T));
  ASSERT_TRUE(is_orthogonal(R) && is_skew(R));
  auto const back = trans(T);
  auto const flipped = trans(R);
  EXPECT_EQ(back, Q);
  EXPECT_EQ(flipped, W);
  EXPECT_TRUE(is_orthogonal(back) && is_orthogonal(flipped));
  for (auto e : {T, R, uses_T, uses_R})
    EXPECT_TRUE(stores_no_facts(e)) << to_string(fact_holder{e});
  EXPECT_TRUE(is_orthogonal(T) && is_orthogonal(R));
  EXPECT_FALSE(is_orthogonal(uses_R));
  EXPECT_TRUE(is_orthogonal(trans(trans(T))));
}

TEST(TensorFactInference, ScaledTensorReturningAnOperandLeavesItUnchanged) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [x] = make_scalar_variable("x");
  x.assumption(positive{});
  // a symmetric PSD compound, not PD
  auto const G = trans(A) * A;
  ASSERT_TRUE(is_positive_semidefinite(G));
  ASSERT_FALSE(is_positive_definite(G));
  auto const half = make_scalar_constant(rational_t{1, 2});
  for (auto r : {2 * (half * G), -(-G), x * (G / x), -1 * (-G)}) {
    EXPECT_EQ(r, G) << to_string(r);
    EXPECT_TRUE(stores_no_facts(r)) << to_string(r);
  }
  EXPECT_TRUE(stores_no_facts(G));
  EXPECT_TRUE(is_positive_semidefinite(G) && is_symmetric(G));
  EXPECT_FALSE(is_positive_definite(G));
  // a fresh c*T derives its facts
  EXPECT_TRUE(is_positive_semidefinite(x * G));
  EXPECT_TRUE(stores_no_facts(x * G));
}

TEST(TensorFactInference, ProductFoldedToAnOperandLeavesItUnchanged) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  auto const S = A + B;
  auto const I = make_expression<identity_tensor>(3, 2);
  ASSERT_FALSE(is_symmetric(S));
  for (auto r : {S * I, I * S}) {
    EXPECT_EQ(r, S) << to_string(r);
    EXPECT_FALSE(is_symmetric(r) || is_positive_semidefinite(r));
  }
  EXPECT_TRUE(stores_no_facts(S));
}

TEST(TensorFactInference, CompoundsAndConstantsRefuseASpace) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  auto const sum = A + B;
  EXPECT_THROW(sum.data()->set_space({Symmetric{}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_FALSE(sum.get().space().has_value());
  auto const zero = make_expression<tensor_zero>(3, 2);
  EXPECT_THROW(zero.data()->set_space({Skew{}, AnyTraceTag{}}),
               invalid_assumption_error);
  EXPECT_FALSE(zero.get().space().has_value());
  auto const eps = make_expression<levi_civita_tensor>(3);
  EXPECT_THROW(eps.data()->set_space({General{}, AnyTraceTag{}}),
               invalid_assumption_error);
}

// A copy of a compound derives the facts of the original.
TEST(TensorFactInference, ACopyOfAGramProductKeepsItsFacts) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto const G = trans(A) * A;
  ASSERT_TRUE(is_same<tensor_mul>(G));
  fact_holder const copy = make_expression<tensor_mul>(G.get<tensor_mul>());
  EXPECT_TRUE(is_symmetric(copy) && is_positive_semidefinite(copy));
  EXPECT_TRUE(stores_no_facts(copy));
}

// g*T keeps the PSD of T for an even power g of a tensor-to-scalar, not for
// an odd one.
TEST(TensorFactInference, EvenPowerOfATensorToScalarFactorKeepsPsd) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto const [Ps] =
      make_tensor_variable(std::tuple{"Ps", 3, 2}, positive_semidefinite{});
  EXPECT_TRUE(is_positive_semidefinite(pow(trace(A), 2) * Ps));
  EXPECT_FALSE(is_positive_semidefinite(pow(trace(A), 3) * Ps));
  EXPECT_FALSE(is_positive_definite(pow(trace(A), 2) * Ps));
}

TEST(TensorFactInference, CompoundFactsCannotBeRemoved) {
  auto [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto const G = trans(A) * A;
  EXPECT_THROW(remove_assumption(G, positive_semidefinite{}),
               invalid_assumption_error);
  EXPECT_TRUE(is_positive_semidefinite(G));
}

// One form has one set of facts, however it is built; a query computes them
// once and does not advance the assumption epoch.
TEST(TensorFactInference, FactsDoNotDependOnTheBuildPath) {
  auto [B, W] =
      make_tensor_variable(std::tuple{"B", 3, 2}, std::tuple{"W", 3, 2});
  W.assumption(Skew{});
  auto [n] = make_scalar_variable("n");
  n.assumption(negative{});
  auto const [P] =
      make_tensor_variable(std::tuple{"P", 3, 2}, positive_definite{});
  auto const before = detail::current_assumption_epoch();
  auto const sym1 = B + trans(B);
  auto const sym2 = trans(B) - (-B);
  EXPECT_EQ(sym1, sym2);
  EXPECT_TRUE(is_symmetric(sym1) && is_symmetric(sym2));
  EXPECT_TRUE(is_symmetric(pow(W, 2)) && is_symmetric(-pow(W, 2)));
  EXPECT_TRUE(is_positive_semidefinite(pow(W, 4)));
  EXPECT_TRUE(is_positive_definite(-(n * P)));
  EXPECT_TRUE(is_positive_definite((-n) * P));
  EXPECT_TRUE(is_symmetric(sym1));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
}

// A sum pairs each term with its transpose, signed or scaled alike, into a
// symmetric or skew part and joins it with the other terms' spaces.
TEST(TensorFactInference, SumsPairTermsWithTheirTransposes) {
  auto [A, B, S, W] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2},
                           std::tuple{"S", 3, 2}, std::tuple{"W", 3, 2});
  S.assumption(Symmetric{});
  W.assumption(Skew{});
  auto [x] = make_scalar_variable("x");
  auto const two = make_scalar_constant(2);
  auto const X = A * B;
  auto const g = trace(B);
  for (auto const &e :
       {A + trans(A), -A - trans(A), x * A + x * trans(A),
        two * A + two * trans(A), X + trans(X), pow(A, 2) + pow(trans(A), 2),
        inv(A) + inv(trans(A)), g * A + g * trans(A), A + trans(A) + S,
        A + trans(A) - x * S, X + trans(X) + two * (B + trans(B))})
    EXPECT_TRUE(is_symmetric(e)) << to_string(fact_holder{e});
  for (auto const &e :
       {A - trans(A), trans(A) - A, x * A - x * trans(A), X - trans(X),
        pow(A, 3) - pow(trans(A), 3), inv(A) - inv(trans(A)),
        g * A - g * trans(A), A - trans(A) + W, -(A - trans(A)) - x * W,
        two * (A - trans(A)) + B - trans(B)})
    EXPECT_TRUE(is_skew(e)) << to_string(fact_holder{e});
  // a symmetric and a skew part, or a term without its transpose
  for (auto const &e :
       {A + trans(A) + W, A - trans(A) + S, A + trans(B), x * A + trans(A),
        two * A + trans(A), A + trans(A) + B, X + trans(A) * trans(B), S + W})
    EXPECT_FALSE(is_symmetric(e) || is_skew(e)) << to_string(fact_holder{e});
}

// A scalar or tensor-to-scalar factor maps definiteness by its sign alike: a
// positive one keeps it, a negative one flips it, and a nonnegative or
// nonpositive one, which may be zero, keeps or flips only the semidefinite
// part. An unknown sign keeps nothing. The operators pull a sign out of the
// factor, so the nodes are also built as written.
TEST(TensorFactInference, AFactorOfKnownSignMapsDefiniteness) {
  auto const [P] =
      make_tensor_variable(std::tuple{"P", 3, 2}, positive_definite{});
  auto const [Ps] =
      make_tensor_variable(std::tuple{"Ps", 3, 2}, positive_semidefinite{});
  auto const [A] = make_tensor_variable(std::tuple{"A", 3, 2});
  auto [p, n, k, m, a] = make_scalar_variable("p", "n", "k", "m", "a");
  p.assumption(positive{});
  n.assumption(negative{});
  k.assumption(nonnegative{});
  m.assumption(nonpositive{});
  using t2s_holder = expression_holder<tensor_to_scalar_expression>;
  // expected PD and PSD of c*P, -(c*P), c*(-P), c*Ps and -(c*Ps)
  struct sign_class {
    expression_holder<scalar_expression> scalar;
    t2s_holder factor;
    std::array<std::pair<bool, bool>, 5> expected;
  };
  std::pair const def{true, true}, semi{false, true}, none{false, false};
  std::vector<sign_class> const classes{
      {p, det(P), {def, none, none, semi, none}},
      {n, -det(P), {none, def, def, none, semi}},
      {k, det(Ps), {semi, none, none, semi, none}},
      {m, -det(Ps), {none, semi, semi, none, semi}},
      {a, trace(A), {none, none, none, none, none}}};
  auto const check = [](std::array<fact_holder, 5> const &forms,
                        auto const &expected) {
    for (std::size_t i = 0; i < forms.size(); ++i) {
      EXPECT_EQ(is_positive_definite(forms[i]), expected[i].first)
          << to_string(forms[i]);
      EXPECT_EQ(is_positive_semidefinite(forms[i]), expected[i].second)
          << to_string(forms[i]);
    }
  };
  auto const neg = [](fact_holder const &X) {
    return make_expression<tensor_negative>(X);
  };
  for (auto const &c : classes) {
    auto const &s = c.scalar;
    auto const &g = c.factor;
    check({s * P, -(s * P), s * (-P), s * Ps, -(s * Ps)}, c.expected);
    check({g * P, -(g * P), g * (-P), g * Ps, -(g * Ps)}, c.expected);
    auto const by_s = [&](fact_holder const &X) {
      return make_expression<tensor_scalar_mul>(s, X);
    };
    auto const by_g = [&](fact_holder const &X) {
      return make_expression<tensor_to_scalar_with_tensor_mul>(X, g);
    };
    check({by_s(P), neg(by_s(P)), by_s(neg(P)), by_s(Ps), neg(by_s(Ps))},
          c.expected);
    check({by_g(P), neg(by_g(P)), by_g(neg(P)), by_g(Ps), neg(by_g(Ps))},
          c.expected);
  }
}

// trans(g*A)*(g*A) is pow(g,2)*trans(A)*A, PSD as trans(2*A)*(2*A) is.
TEST(TensorFactInference, AScaledGramProductIsSemidefinite) {
  auto [A, B] =
      make_tensor_variable(std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
  auto const g = trace(B);
  EXPECT_TRUE(is_positive_semidefinite(trans(g * A) * (g * A)));
  EXPECT_TRUE(is_positive_semidefinite(trans(2 * A) * (2 * A)));
  EXPECT_FALSE(is_positive_definite(trans(g * A) * (g * A)));
}

// The inverse and the square of a scaled definite tensor follow its facts.
TEST(TensorFactInference, InverseAndPowersOfAScaledDefiniteTensor) {
  auto const [P] =
      make_tensor_variable(std::tuple{"P", 3, 2}, positive_definite{});
  auto [p, n] = make_scalar_variable("p", "n");
  p.assumption(positive{});
  n.assumption(negative{});
  for (auto const &X : {p * P, det(P) * P, -det(P) * (-P)}) {
    EXPECT_TRUE(is_positive_definite(inv(X))) << to_string(X);
    EXPECT_TRUE(is_positive_semidefinite(pow(X, 2))) << to_string(X);
  }
  EXPECT_TRUE(is_positive_semidefinite(pow(-(n * P), 2)));
  for (auto const &X : {n * P, -det(P) * P}) {
    EXPECT_TRUE(is_positive_semidefinite(pow(X, 2))) << to_string(X);
    EXPECT_FALSE(is_positive_semidefinite(pow(X, 3))) << to_string(X);
  }
}

// A factor holding an inf or NaN number has no sign for the rule: inf*P
// holds no definite value.
TEST(TensorFactInference, ANonfiniteFactorKeepsNoDefiniteness) {
  auto const [P] =
      make_tensor_variable(std::tuple{"P", 3, 2}, positive_definite{});
  auto [p] = make_scalar_variable("p");
  p.assumption(positive{});
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  auto const nan =
      make_scalar_constant(std::numeric_limits<double>::quiet_NaN());
  for (auto const &c : {inf, -inf, nan, p * inf, -(p * inf)}) {
    for (auto const &X :
         {c * P, -(c * P), c * (-P), (c * det(P)) * P, -((c * det(P)) * P)}) {
      EXPECT_FALSE(is_positive_definite(X)) << to_string(X);
      EXPECT_FALSE(is_positive_semidefinite(X)) << to_string(X);
    }
  }
}

} // namespace
} // namespace numsim::tenscas

#endif // TENSOR_FACT_INFERENCE_TEST_H
