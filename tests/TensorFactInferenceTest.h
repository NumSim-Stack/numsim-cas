#ifndef TENSOR_FACT_INFERENCE_TEST_H
#define TENSOR_FACT_INFERENCE_TEST_H

#include "sweep/library_tables.h"
#include "sweep/recipe_pools.h"

#include <gtest/gtest.h>
#include <numsim_cas/numsim_cas.h>
#include <numsim_cas/tensor/data/tensor_data.h>
#include <numsim_cas/tensor/tensor_fact_inference.h>
#include <numsim_cas/tensor/visitors/tensor_evaluator.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace numsim::cas {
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
using value3 = std::array<double, 9>;
struct sampler;
// Draws a value that satisfies a symbol's facts.
using value_kind = value3 (*)(sampler &);
value3 any_value(sampler &);
value3 symmetric_value(sampler &);
value3 skew_value(sampler &);
value3 volumetric_value(sampler &);
value3 deviatoric_value(sampler &);
value3 definite_value(sampler &);
value3 semidefinite_value(sampler &);
value3 rotation_value(sampler &);

struct fact_corpus {
  std::vector<fact_holder> expressions;
  std::vector<std::pair<fact_holder, value_kind>> tensors;
  // Scalar symbols and the sign of the values they take.
  std::vector<std::pair<expression_holder<scalar_expression>, int>> scalars;
};

// Symbols with each fact a tensor can carry, and the forms built from them.
fact_corpus annotated_corpus() {
  auto const symbol = [](std::string const &name, std::size_t rank = 2) {
    return make_expression<tensor>(name, 3, rank);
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
  auto const I = make_expression<identity_tensor>(3, 2);
  fact_corpus out;
  out.tensors = {{A, any_value},        {B, any_value},
                 {S, symmetric_value},  {W, skew_value},
                 {V, volumetric_value}, {D, deviatoric_value},
                 {P, definite_value},   {Ps, semidefinite_value},
                 {Q, rotation_value},   {R, rotation_value}};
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
  for (auto const &X : rank2) {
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
  level1.insert(level1.end(), {(-n) * P, -(n * P), pow(W, 2), trans(W) * W,
                               W * W, pow(W, 4), trans(A) * pow(S, 2) * A});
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

double entry(value3 const &t, std::size_t i, std::size_t j) {
  return t[3 * i + j];
}

// Eigenvalues of the symmetric part (Jacobi).
std::array<double, 3> symmetric_eigenvalues(value3 const &t) {
  double a[3][3];
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      a[i][j] = 0.5 * (entry(t, i, j) + entry(t, j, i));
  for (int sweep = 0; sweep < 50; ++sweep)
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        if (std::abs(a[p][q]) < 1e-300)
          continue;
        double const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        double const tt = (theta >= 0 ? 1.0 : -1.0) /
                          (std::abs(theta) + std::sqrt(theta * theta + 1));
        double const c = 1 / std::sqrt(tt * tt + 1), sn = tt * c;
        for (int k = 0; k < 3; ++k) {
          double const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - sn * akq;
          a[k][q] = sn * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          double const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - sn * aqk;
          a[q][k] = sn * apk + c * aqk;
        }
      }
  return {a[0][0], a[1][1], a[2][2]};
}

double determinant(value3 const &t) {
  return entry(t, 0, 0) * (entry(t, 1, 1) * entry(t, 2, 2) -
                           entry(t, 1, 2) * entry(t, 2, 1)) -
         entry(t, 0, 1) * (entry(t, 1, 0) * entry(t, 2, 2) -
                           entry(t, 1, 2) * entry(t, 2, 0)) +
         entry(t, 0, 2) * (entry(t, 1, 0) * entry(t, 2, 1) -
                           entry(t, 1, 1) * entry(t, 2, 0));
}

// The inferred facts of t that its value contradicts.
std::vector<std::string> unsound_facts(tensor_fact_view const &facts,
                                       value3 const &t) {
  double scale{1};
  for (double v : t)
    scale = std::max(scale, std::abs(v));
  double const tol = 1e-8 * scale * scale;
  auto const deviation = [&](auto f) {
    double d{0};
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j)
        d = std::max(d, std::abs(f(i, j)));
    return d;
  };
  double const tr = entry(t, 0, 0) + entry(t, 1, 1) + entry(t, 2, 2);
  std::vector<std::string> bad;
  if (auto const &sp = facts.space) {
    if (std::holds_alternative<Symmetric>(sp->perm) &&
        deviation([&](auto i, auto j) {
          return entry(t, i, j) - entry(t, j, i);
        }) > tol)
      bad.emplace_back("symmetric");
    if (std::holds_alternative<Skew>(sp->perm) &&
        deviation([&](auto i, auto j) {
          return entry(t, i, j) + entry(t, j, i);
        }) > tol)
      bad.emplace_back("skew");
    if (std::holds_alternative<VolumetricTag>(sp->trace) &&
        deviation([&](auto i, auto j) {
          return entry(t, i, j) - (i == j ? tr / 3 : 0.0);
        }) > tol)
      bad.emplace_back("volumetric");
    if (std::holds_alternative<DeviatoricTag>(sp->trace) && std::abs(tr) > tol)
      bad.emplace_back("deviatoric");
  }
  auto const &a = facts.algebra;
  auto const eig = symmetric_eigenvalues(t);
  double const lowest = std::min({eig[0], eig[1], eig[2]});
  if (a.contains(positive_semidefinite{}) && lowest < -tol)
    bad.emplace_back("positive_semidefinite");
  if (a.contains(positive_definite{}) && lowest <= tol)
    bad.emplace_back("positive_definite");
  bool const any_orthogonal = a.contains(orthogonal{}) ||
                              a.contains(proper_rotation{}) ||
                              a.contains(improper_rotation{});
  if (any_orthogonal && deviation([&](auto i, auto j) {
                          double s{0};
                          for (std::size_t k = 0; k < 3; ++k)
                            s += entry(t, k, i) * entry(t, k, j);
                          return s - (i == j ? 1.0 : 0.0);
                        }) > tol)
    bad.emplace_back("orthogonal");
  if (a.contains(proper_rotation{}) && std::abs(determinant(t) - 1) > tol)
    bad.emplace_back("proper_rotation");
  if (a.contains(improper_rotation{}) && std::abs(determinant(t) + 1) > tol)
    bad.emplace_back("improper_rotation");
  return bad;
}

struct sampler {
  sweep::portable_random random{4711};
  double uniform(double lo, double hi) {
    return lo + (hi - lo) * static_cast<double>(random.below(1u << 20)) /
                    static_cast<double>(1u << 20);
  }
  value3 matrix() {
    value3 g{};
    for (auto &v : g)
      v = uniform(-1, 1);
    return g;
  }
};

value3 any_value(sampler &s) { return s.matrix(); }

value3 symmetric_value(sampler &s) {
  auto const g = s.matrix();
  value3 t{};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      t[3 * i + j] = 0.5 * (g[3 * i + j] + g[3 * j + i]);
  return t;
}

value3 skew_value(sampler &s) {
  auto const g = s.matrix();
  value3 t{};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      t[3 * i + j] = 0.5 * (g[3 * i + j] - g[3 * j + i]);
  return t;
}

value3 volumetric_value(sampler &s) {
  auto const c = s.uniform(-1, 1);
  return {c, 0, 0, 0, c, 0, 0, 0, c};
}

value3 deviatoric_value(sampler &s) {
  auto t = symmetric_value(s);
  double const tr = (t[0] + t[4] + t[8]) / 3;
  for (std::size_t i = 0; i < 3; ++i)
    t[4 * i] -= tr;
  return t;
}

// G*G^T: PSD and, almost surely, invertible, so that inverses mean something
value3 semidefinite_value(sampler &s) {
  auto const g = s.matrix();
  value3 t{};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        t[3 * i + j] += g[3 * i + k] * g[3 * j + k];
  return t;
}

value3 definite_value(sampler &s) {
  auto t = semidefinite_value(s);
  for (std::size_t i = 0; i < 3; ++i)
    t[4 * i] += 0.5;
  return t;
}

// Rodrigues: a proper rotation about a random axis
value3 rotation_value(sampler &s) {
  auto const g = s.matrix();
  double const n = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  double const k[3] = {g[0] / n, g[1] / n, g[2] / n};
  double const angle = 3 * g[3], c = std::cos(angle), sn = std::sin(angle);
  value3 t{};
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

struct fact_report {
  std::size_t checked{0};
  std::vector<std::string> unsound, inferred_more, written_more;
};

std::string describe_space(std::optional<tensor_space> const &sp) {
  auto const name = [](auto const &v) {
    return std::visit(
        [](auto const &a) {
          return std::string(
              detail::tag_name<std::decay_t<decltype(a)>>::value);
        },
        v);
  };
  return sp ? name(sp->perm) + "/" + name(sp->trace) : "none";
}

// Checks every inferred fact at a few sample points and compares the
// inferred facts with the written ones, once per distinct node.
fact_report check_facts(fact_corpus const &c) {
  fact_report r;
  sampler s;
  std::vector<std::unique_ptr<tensor_evaluator<double>>> points;
  for (int k = 0; k < 3; ++k) {
    auto ev = std::make_unique<tensor_evaluator<double>>();
    for (auto const &[t, kind] : c.tensors) {
      auto data = std::make_shared<tensor_data<double, 3, 2>>();
      auto const v = kind(s);
      std::copy(v.begin(), v.end(), data->raw_data());
      ev->set(t, data);
    }
    for (auto const &[x, sign] : c.scalars)
      ev->set_scalar(x,
                     sign == 0 ? s.uniform(-2, 2) : sign * s.uniform(0.5, 2));
    points.push_back(std::move(ev));
  }
  std::set<void const *> seen;
  std::set<std::string> evaluated, unsound, more, less;
  for (auto const &e : c.expressions)
    for_each_tensor_node(e, [&](fact_holder const &n) {
      // each node once: one form built two ways may carry other facts
      if (!seen.insert(n.data().get()).second)
        return;
      auto copy = n;
      auto const text = to_string(copy);
      auto const inferred = detail::inferred_tensor_facts_of(n);
      auto const written = tensor_facts(n);
      auto const facts = [](tensor_algebra_assumption_manager const &m) {
        std::set<std::string> names;
        for (auto const &f : m.data())
          names.insert(std::visit(
              [](auto const &a) {
                return std::string(
                    detail::tag_name<std::decay_t<decltype(a)>>::value);
              },
              f));
        return names;
      };
      auto const fi = facts(inferred.algebra), fw = facts(written.algebra);
      bool const space_differs = inferred.space != written.space;
      for (auto const &f : fi)
        if (!fw.contains(f))
          more.insert(text + ": inferred " + f);
      for (auto const &f : fw)
        if (!fi.contains(f))
          less.insert(text + ": written " + f);
      // a finer space counts as more
      if (space_differs) {
        auto const &i = inferred.space;
        auto const &w = written.space;
        auto const join = i && w ? join_tensor_space(*i, *w) : std::nullopt;
        bool const finer = i && (!w || join == w);
        bool const coarser = w && (!i || join == i);
        if (finer || !coarser)
          more.insert(text + ": inferred " + describe_space(i) + ", written " +
                      describe_space(w));
        if (coarser || !finer)
          less.insert(text + ": written " + describe_space(w) + ", inferred " +
                      describe_space(i));
      }
      if (n.get().rank() != 2 || n.get().dim() != 3 ||
          !evaluated.insert(text).second)
        return;
      for (auto const &ev : points) {
        value3 v{};
        try {
          auto const data = ev->apply(n);
          std::copy(data->raw_data(), data->raw_data() + 9, v.begin());
        } catch (std::exception const &) {
          continue;
        }
        if (!std::ranges::all_of(v, [](double x) { return std::isfinite(x); }))
          continue;
        ++r.checked;
        for (auto const &f : unsound_facts(inferred, v))
          unsound.insert(text + ": " + f);
      }
    });
  r.unsound = {unsound.begin(), unsound.end()};
  r.inferred_more = {more.begin(), more.end()};
  r.written_more = {less.begin(), less.end()};
  return r;
}

std::string all_lines(std::vector<std::string> const &lines) {
  std::string s;
  for (auto const &l : lines)
    s += "  " + l + "\n";
  return s;
}

// The differences from the written facts may only fall; they go when the
// operators stop writing facts (G5-b2).
void expect_report(fact_report const &r, std::size_t inferred_more,
                   std::size_t written_more) {
  EXPECT_GT(r.checked, 0u);
  EXPECT_TRUE(r.unsound.empty()) << all_lines(r.unsound);
  EXPECT_LE(r.inferred_more.size(), inferred_more)
      << all_lines(r.inferred_more);
  EXPECT_LE(r.written_more.size(), written_more) << all_lines(r.written_more);
  std::cout << "[ facts    ] " << r.checked << " values checked; inferred more "
            << r.inferred_more.size() << " (budget " << inferred_more
            << "), written more " << r.written_more.size() << " (budget "
            << written_more << ")\n";
}

TEST(TensorFactInference, AnnotatedFormsAreSoundAndDifferAsListed) {
  expect_report(check_facts(annotated_corpus()), 12126, 3);
}

TEST(TensorFactInference, SweepPoolsAreSoundAndDifferAsListed) {
  expect_report(check_facts(sweep_corpus(
                    {609, 12000, 12001, 12002, 12003, 12004, 12005}, 4000)),
                29, 0);
}

} // namespace
} // namespace numsim::cas

#endif // TENSOR_FACT_INFERENCE_TEST_H
