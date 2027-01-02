#ifndef TENSOR_TO_SCALAR_FACT_INFERENCE_TEST_H
#define TENSOR_TO_SCALAR_FACT_INFERENCE_TEST_H

#include "sweep/library_builder.h"
#include "sweep/library_tables.h"
#include "sweep/recipe_pools.h"

#include <gtest/gtest.h>
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/scalar/scalar_operands.h>
#include <numsim_tenscas/tensor/data/tensor_data.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_assumption_inference.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_positivity_propagation.h>
#include <numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h>

#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace numsim::tenscas {
namespace t2s_fact_inference_test {

using t2s = expression_holder<tensor_to_scalar_expression>;
using scalar_holder = expression_holder<scalar_expression>;
using tensor_holder = expression_holder<tensor_expression>;

// The tensor-to-scalar operands of e.
inline std::vector<t2s> operands(t2s const &e) {
  std::vector<t2s> out;
  auto const add = [&](t2s const &c) {
    if (c.is_valid())
      out.push_back(c);
  };
  if (auto const *s = detail::as<tensor_to_scalar_add>(e)) {
    add(s->coeff());
    for (auto const &t : s->symbol_map() | std::views::values)
      add(t);
  } else if (auto const *m = detail::as<tensor_to_scalar_mul>(e)) {
    add(m->coeff());
    for (auto const &t : m->symbol_map() | std::views::values)
      add(t);
  } else if (auto const *p = detail::as<tensor_to_scalar_pow>(e)) {
    add(p->expr_lhs());
    add(p->expr_rhs());
  } else if (auto const *b = detail::as<tensor_to_scalar_if_then_else>(e)) {
    add(b->expr_cond());
    add(b->expr_then());
    add(b->expr_else());
  } else {
    auto const unary = [&]<typename Node>(std::type_identity<Node>) {
      if (auto const *u = detail::as<Node>(e))
        add(u->expr());
    };
    unary(std::type_identity<tensor_to_scalar_negative>{});
    unary(std::type_identity<tensor_to_scalar_log>{});
    unary(std::type_identity<tensor_to_scalar_exp>{});
    unary(std::type_identity<tensor_to_scalar_sqrt>{});
    unary(std::type_identity<tensor_to_scalar_sinh>{});
    unary(std::type_identity<tensor_to_scalar_cosh>{});
    unary(std::type_identity<tensor_to_scalar_tanh>{});
    unary(std::type_identity<tensor_to_scalar_asinh>{});
    unary(std::type_identity<tensor_to_scalar_acosh>{});
    unary(std::type_identity<tensor_to_scalar_atanh>{});
    unary(std::type_identity<tensor_to_scalar_hypot1>{});
  }
  return out;
}

// Every tensor-to-scalar node of e, operands before the node.
inline void for_each_node(t2s const &e,
                          std::function<void(t2s const &)> const &f) {
  for (auto const &c : operands(e))
    for_each_node(c, f);
  f(e);
}

// A 3x3 tensor value, row-major, and the facts of the symbol it is drawn for.
using value3 = std::array<double, 9>;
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
using value_kind = value3 (*)(sampler &);

inline value3 any_value(sampler &s) { return s.matrix(); }
inline value3 symmetric_value(sampler &s) {
  auto const g = s.matrix();
  value3 t{};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      t[3 * i + j] = 0.5 * (g[3 * i + j] + g[3 * j + i]);
  return t;
}
// G*G^T
inline value3 semidefinite_value(sampler &s) {
  auto const g = s.matrix();
  value3 t{};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        t[3 * i + j] += g[3 * i + k] * g[3 * j + k];
  return t;
}
inline value3 definite_value(sampler &s) {
  auto t = semidefinite_value(s);
  for (std::size_t i = 0; i < 3; ++i)
    t[4 * i] += 0.5;
  return t;
}
// Rodrigues: a proper rotation about a random axis
inline value3 rotation_value(sampler &s) {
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

struct fact_corpus {
  std::vector<t2s> expressions;
  std::vector<std::pair<tensor_holder, value_kind>> tensors;
  // Scalar symbols and the sign of the values they take.
  std::vector<std::pair<scalar_holder, int>> scalars;
};

// Leaves with each fact a tensor-to-scalar can draw from, and the forms
// built from them, also through differentiation and substitution.
inline fact_corpus annotated_corpus() {
  auto const symbol = [](std::string const &name) {
    return make_expression<tensor>(name, 3, 2);
  };
  auto A = symbol("A"), B = symbol("B"), S = symbol("S"), P = symbol("P"),
       Ps = symbol("Ps"), R = symbol("R");
  S.assumption(Symmetric{});
  P.assumption(positive_definite{});
  Ps.assumption(positive_semidefinite{});
  assume_proper_rotation(R);
  auto x = make_expression<scalar>("x");
  auto y = make_expression<scalar>("y");
  auto p = make_expression<scalar>("p");
  auto n = make_expression<scalar>("n");
  p.assumption(positive{});
  n.assumption(negative{});
  fact_corpus out;
  out.tensors = {{A, any_value},           {B, any_value},
                 {S, symmetric_value},     {P, definite_value},
                 {Ps, semidefinite_value}, {R, rotation_value}};
  out.scalars = {{x, 0}, {y, 0}, {p, 1}, {n, -1}};
  auto const w = [](scalar_holder const &s) {
    return domain_traits<tensor_to_scalar_expression>::from_scalar(s);
  };
  auto const number = [&](scalar_number const &v) {
    return domain_traits<tensor_to_scalar_expression>::make_constant(v);
  };

  std::vector<tensor_holder> const tensors{A, B, S, P, Ps, R};
  std::vector<t2s> leaves{w(x),
                          w(p),
                          w(n),
                          number(2),
                          number(-3),
                          number(scalar_number{1, 2}),
                          make_expression<tensor_to_scalar_one>()};
  for (auto const &X : tensors)
    leaves.insert(leaves.end(), {trace(X), det(X), norm(X), dot(X)});
  leaves.push_back(dot_product(A, sequence{1, 2}, P, sequence{1, 2}));
  std::vector<t2s> level1 = leaves;
  // a construction that throws adds nothing
  auto const keep = [](std::vector<t2s> &to, auto build) {
    try {
      to.push_back(build());
    } catch (std::exception const &) {
    }
  };
  for (auto const &g : leaves) {
    for (auto build : std::initializer_list<std::function<t2s()>>{
             [&] { return -g; },
             [&] { return exp(g); },
             [&] { return log(g); },
             [&] { return sqrt(g); },
             [&] { return sinh(g); },
             [&] { return cosh(g); },
             [&] { return tanh(g); },
             [&] { return asinh(g); },
             [&] { return acosh(g); },
             [&] { return atanh(g); },
             [&] { return hypot1(g); },
             [&] { return pow(g, 2); },
             [&] { return pow(g, 3); },
             [&] { return pow(g, -1); },
             [&] { return pow(g, number(scalar_number{1, 2})); },
             [&] { return pow(g, w(x)); },
             [&] { return g * g; },
             [&] { return g / g; },
             [&] { return g * w(p); },
             [&] { return w(n) * g; }})
      keep(level1, build);
    for (auto const &h : leaves) {
      keep(level1, [&] { return g + h; });
      keep(level1, [&] { return g - h; });
      keep(level1, [&] { return g * h; });
      keep(level1, [&] { return g / h; });
      keep(level1, [&] { return pow(g, h); });
    }
  }
  // a power whose base is negative by construction
  auto const I = make_expression<identity_tensor>(3, 2);
  keep(level1,
       [&] { return pow(pow(trace(I) / 10, 10) / -trace(A), trace(A)); });
  std::vector<t2s> corpus = level1;
  for (std::size_t i = 0; i < level1.size(); i += 97)
    for (std::size_t j = 0; j < level1.size(); j += 101) {
      auto const &g = level1[i];
      auto const &h = level1[j];
      keep(corpus, [&] { return g * h; });
      keep(corpus, [&] { return g + h; });
      keep(corpus, [&] { return -(g * h); });
      keep(corpus, [&] { return pow(g * h, 2); });
      keep(corpus, [&] { return if_then_else(h, g, g * g); });
    }
  // other build paths: derivatives and substitutions rebuild the forms
  std::size_t const built = corpus.size();
  for (std::size_t i = 0; i < built; i += 11) {
    auto const e = corpus[i];
    keep(corpus, [&] { return diff(e, x); });
    keep(corpus, [&] { return substitute(e, x, p); });
    keep(corpus, [&] { return substitute(e, A, P); });
  }
  out.expressions = std::move(corpus);
  return out;
}

// The tensor-to-scalar recipes of the sweep pools.
inline fact_corpus sweep_corpus(std::vector<std::uint64_t> const &seeds,
                                long count) {
  using namespace sweep;
  auto pool = sweep_domain<tensor_to_scalar_expression>::pool();
  // The facts are checked against doubles, where exp(-1e300) underflows to
  // the 0.0 that its exact value is not.
  std::erase_if(pool.leaves,
                [](auto const &l) { return l.id.starts_with("1e"); });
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
    random_recipe_generator generator{seed, 3, sorts::t2s, pool.leaves,
                                      pool.operations};
    for (long i = 0; i < count; ++i) {
      auto const recipe = generator.next();
      try {
        out.expressions.push_back(std::get<t2s>(builder.interpret(recipe)));
      } catch (std::exception const &) {
        // a recipe whose construction throws has no node
      }
    }
  }
  return out;
}

inline std::set<std::string> names(numeric_assumption_manager const &m) {
  std::set<std::string> out;
  for (auto const &f : m.data())
    out.emplace(detail::numeric_assumption_name(f));
  return out;
}

// The facts of m that the value v contradicts.
inline std::vector<std::string>
unsound_facts(numeric_assumption_manager const &m, double v) {
  double const tol = 1e-9 * std::max(1.0, std::abs(v));
  std::vector<std::string> bad;
  if (m.contains(positive{}) && v <= -tol)
    bad.emplace_back("positive");
  if (m.contains(negative{}) && v >= tol)
    bad.emplace_back("negative");
  if (m.contains(nonnegative{}) && v < -tol)
    bad.emplace_back("nonnegative");
  if (m.contains(nonpositive{}) && v > tol)
    bad.emplace_back("nonpositive");
  if (m.contains(nonzero{}) && v == 0.0)
    bad.emplace_back("nonzero");
  if (m.contains(integer{}) && std::abs(v - std::round(v)) > tol)
    bad.emplace_back("integer");
  return bad;
}

struct fact_report {
  std::size_t checked{0};
  std::vector<std::string> unsound, differ;
};

// Checks every inferred fact at a few sample points where the node and its
// operands have finite values (a fact holds where the node is defined), and
// compares the facts stored on the node with the ones derived afresh, once
// per distinct node.
// Whether every node of a wrapped scalar is finite at the point: it is one
// leaf to operands(), and may hold a pole that its value hides.
inline bool finite_throughout(scalar_holder const &e,
                              tensor_to_scalar_evaluator<double> &ev) {
  double v{std::nan("")};
  try {
    v = ev.apply(domain_traits<tensor_to_scalar_expression>::from_scalar(e));
  } catch (std::exception const &) {
  }
  return std::isfinite(v) &&
         std::ranges::all_of(numsim::tenscas::operands(e), [&](auto const &c) {
           return finite_throughout(c, ev);
         });
}

inline fact_report check_facts(fact_corpus const &c) {
  fact_report r;
  sampler s;
  std::vector<std::unique_ptr<tensor_to_scalar_evaluator<double>>> points;
  for (int k = 0; k < 3; ++k) {
    auto ev = std::make_unique<tensor_to_scalar_evaluator<double>>();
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
  // whether a node and all its operands are finite, per point
  std::vector<std::map<std::string, bool>> finite(points.size());
  auto const text_of = [](t2s const &n) {
    auto copy = n;
    return to_string(copy);
  };
  std::set<void const *> seen;
  std::set<std::string> unsound, differ;
  for (auto const &e : c.expressions)
    for_each_node(e, [&](t2s const &n) {
      // each node once: one form built two ways may carry other facts
      if (!seen.insert(n.data().get()).second)
        return;
      auto const text = text_of(n);
      auto const stored = positivity::read(n);
      auto const inferred = detail::derived_t2s_facts(n);
      auto const fs = names(stored), fi = names(inferred);
      for (auto const &f : fi)
        if (!fs.contains(f))
          differ.insert(text + ": derived " + f);
      for (auto const &f : fs)
        if (!fi.contains(f))
          differ.insert(text + ": stored " + f);
      for (std::size_t k = 0; k < points.size(); ++k) {
        if (finite[k].contains(text))
          continue;
        double v{std::nan("")};
        try {
          v = points[k]->apply(n);
        } catch (std::exception const &) {
        }
        bool ok = std::isfinite(v);
        for (auto const &o : operands(n))
          ok = ok && finite[k][text_of(o)];
        if (auto const *w = detail::as<tensor_to_scalar_scalar_wrapper>(n))
          ok = ok && finite_throughout(w->expr(), *points[k]);
        finite[k][text] = ok;
        if (!ok)
          continue;
        ++r.checked;
        for (auto const &f : unsound_facts(inferred, v))
          unsound.insert(text + ": " + f);
      }
    });
  r.unsound = {unsound.begin(), unsound.end()};
  r.differ = {differ.begin(), differ.end()};
  return r;
}

inline std::string all_lines(std::vector<std::string> const &lines) {
  std::string s;
  for (auto const &l : lines)
    s += "  " + l + "\n";
  return s;
}

// Inferred facts must hold, and the stored facts do not depend on how or in
// which order the forms were built.
inline void expect_report(fact_report const &r) {
  EXPECT_GT(r.checked, 0u);
  EXPECT_TRUE(r.unsound.empty()) << all_lines(r.unsound);
  EXPECT_TRUE(r.differ.empty()) << all_lines(r.differ);
}

} // namespace t2s_fact_inference_test

TEST(TensorToScalarFactInference, AnnotatedFormsAreSoundOnEveryBuildPath) {
  using namespace t2s_fact_inference_test;
  expect_report(check_facts(annotated_corpus()));
}

TEST(TensorToScalarFactInference, SweepPoolsAreSoundOnEveryBuildPath) {
  using namespace t2s_fact_inference_test;
  expect_report(check_facts(
      sweep_corpus({609, 12000, 12001, 12002, 12003, 12004, 12005}, 4000)));
}

// Facts are derived when asked, whatever the build path.
TEST(TensorToScalarFactInference, QueriesLearnFactsOnEveryBuildPath) {
  using namespace t2s_fact_inference_test;
  auto [A, P, Q] = make_tensor_variable(
      std::tuple{"A", 3, 2}, std::tuple{"P", 3, 2}, std::tuple{"Q", 3, 2});
  P.assumption(positive_definite{});
  Q.assumption(positive_definite{});
  auto [x] = make_scalar_variable("x");
  auto [p] = make_scalar_variable("p", positive{});
  auto const w = [](auto const &s) {
    return domain_traits<tensor_to_scalar_expression>::from_scalar(s);
  };
  auto const positive_ = [](t2s const &e) {
    return positivity::read(e).contains(positive{});
  };
  auto const nested = pow(det(P) * w(p), 3) + norm(A);
  EXPECT_TRUE(positive_(nested));
  EXPECT_TRUE(positive_(det(P) + det(Q)));
  EXPECT_TRUE(positive_(exp(trace(A)) * hypot1(det(A))));
  EXPECT_TRUE(positivity::read(sqrt(det(P)) * norm(A)).contains(nonnegative{}));
  EXPECT_TRUE(positivity::read(-det(P) - det(Q)).contains(negative{}));
  // rebuilt by substitution and differentiation
  EXPECT_TRUE(positive_(substitute(det(A) * w(p), A, P)));
  EXPECT_TRUE(positive_(substitute(det(P) * w(x), x, p)));
  EXPECT_TRUE(positive_(diff(w(x) * det(P) * trace(Q), x)));
  // unknown signs stay unknown
  EXPECT_FALSE(positive_(det(A) * det(P)));
  EXPECT_FALSE(positivity::read(det(P) - det(Q)).contains(nonnegative{}));
  EXPECT_FALSE(positivity::read(trace(A) + det(P)).contains(nonzero{}));
}

TEST(TensorToScalarFactInference, RepeatedQueriesKeepTheEpochAndTheFacts) {
  using namespace t2s_fact_inference_test;
  auto [P] = make_tensor_variable(std::tuple{"P", 3, 2});
  P.assumption(positive_definite{});
  auto const g = pow(det(P), 2) * trace(P);
  auto const before = detail::current_assumption_epoch();
  auto const first = positivity::read(g);
  EXPECT_TRUE(first.contains(positive{}));
  for (int i = 0; i < 3; ++i)
    EXPECT_EQ(names(positivity::read(g)), names(first));
  EXPECT_EQ(detail::current_assumption_epoch(), before);
  // a new symbol fact makes the cache due again; the proof stays
  auto [y] = make_scalar_variable("y", positive{});
  EXPECT_NE(detail::current_assumption_epoch(), before);
  EXPECT_TRUE(positivity::read(g).contains(positive{}));
  EXPECT_TRUE(is_positive(y));
}

// A base negative by construction meets no written tag, so it builds.
TEST(TensorToScalarFactInference, NegativeBaseByConstructionBuilds) {
  using namespace t2s_fact_inference_test;
  auto [F] = make_tensor_variable(std::tuple{"F", 3, 2});
  auto const I = make_expression<identity_tensor>(3, 2);
  t2s e;
  ASSERT_NO_THROW(e = pow(pow(trace(I) / 10, 10) / -trace(F), trace(F)));
  auto const facts = positivity::read(e);
  EXPECT_FALSE(facts.contains(positive{}) && facts.contains(negative{}));
}

// A sum is signed when its terms agree: nonnegative and nonpositive terms add
// to a nonnegative or nonpositive sum, a negative term makes it strict.
TEST(TensorToScalarFactInference, SumSignsFollowTheTerms) {
  using namespace t2s_fact_inference_test;
  auto [A, P, Ps] = make_tensor_variable(
      std::tuple{"A", 3, 2}, std::tuple{"P", 3, 2}, std::tuple{"Ps", 3, 2});
  P.assumption(positive_definite{});
  Ps.assumption(positive_semidefinite{});
  auto const nonneg_sum = positivity::read(det(Ps) + norm(A));
  EXPECT_TRUE(nonneg_sum.contains(nonnegative{}));
  EXPECT_FALSE(nonneg_sum.contains(positive{}));
  auto const neg_sum = positivity::read(-det(P) - norm(A));
  EXPECT_TRUE(neg_sum.contains(negative{}));
  EXPECT_TRUE(neg_sum.contains(nonzero{}));
  auto const nonpos_sum = positivity::read(-det(Ps) - norm(A));
  EXPECT_TRUE(nonpos_sum.contains(nonpositive{}));
  EXPECT_FALSE(nonpos_sum.contains(negative{}));
  auto const mixed = positivity::read(det(Ps) - norm(A));
  EXPECT_FALSE(mixed.contains(nonnegative{}));
  EXPECT_FALSE(mixed.contains(nonpositive{}));
  EXPECT_FALSE(mixed.contains(nonzero{}));
}

// det, tr, norm and A:A of a tensor holding an inf number may be inf or NaN,
// so they keep no sign; those of a finite tensor keep theirs.
TEST(TensorToScalarFactInference, FunctionsOfANonfiniteTensorHaveNoSign) {
  using namespace t2s_fact_inference_test;
  auto [A, B, S] = make_tensor_variable(
      std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2}, std::tuple{"S", 3, 2});
  S.assumption(Symmetric{});
  auto [P] = make_tensor_variable(std::tuple{"P", 3, 2});
  P.assumption(positive_definite{});
  auto const two = make_scalar_constant(2);
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  auto const forms = [&](expression_holder<scalar_expression> const &c) {
    auto const Y = A + c * B;
    return std::vector<expression_holder<tensor_to_scalar_expression>>{
        norm(Y),
        dot(Y),
        det(trans(Y) * Y),
        trace(trans(Y) * Y),
        trace(pow(S + c * P, 2)),
        norm(Y) + det(P)};
  };
  for (auto const &c : {inf, -inf}) {
    for (auto const &g : forms(c)) {
      auto const facts = positivity::read(g);
      EXPECT_FALSE(facts.contains(positive{})) << to_string(g);
      EXPECT_FALSE(facts.contains(nonnegative{})) << to_string(g);
      EXPECT_FALSE(facts.contains(nonzero{})) << to_string(g);
    }
  }
  // det(trans(Y)*Y) of a finite Y is pow(det(Y),2), whose parity t2s does
  // not read
  for (auto const &g : forms(two)) {
    if (!is_same<tensor_to_scalar_pow>(g)) {
      EXPECT_TRUE(positivity::read(g).contains(nonnegative{})) << to_string(g);
    }
  }
}

// The operators take an inf factor out of the tensor: norm(inf*A) is
// inf*norm(A), NaN at A = 0, so it keeps only a strict sign.
TEST(TensorToScalarFactInference, AnInfFactorKeepsOnlyAStrictSign) {
  using namespace t2s_fact_inference_test;
  auto [A, P, Ps] = make_tensor_variable(
      std::tuple{"A", 3, 2}, std::tuple{"P", 3, 2}, std::tuple{"Ps", 3, 2});
  P.assumption(positive_definite{});
  Ps.assumption(positive_semidefinite{});
  auto const two = make_scalar_constant(2);
  auto const inf =
      make_scalar_constant(std::numeric_limits<double>::infinity());
  for (auto const &g : {norm(inf * A), dot(inf * A), det(inf * Ps),
                        trace(inf * Ps), inf * norm(A), (-inf) * det(Ps)}) {
    auto const facts = positivity::read(g);
    EXPECT_FALSE(facts.contains(nonnegative{})) << to_string(g);
    EXPECT_FALSE(facts.contains(nonpositive{})) << to_string(g);
  }
  EXPECT_TRUE(positivity::read(inf * det(P)).contains(positive{}));
  EXPECT_TRUE(positivity::read((-inf) * det(P)).contains(negative{}));
  EXPECT_TRUE(positivity::read(det(inf * P)).contains(positive{}));
  for (auto const &g : {norm(two * A), det(two * Ps), trace(two * Ps)})
    EXPECT_TRUE(positivity::read(g).contains(nonnegative{})) << to_string(g);
}

// Derived facts never hold both signs; a raw write that adds the opposite
// sign is caught by the next query in a Debug build.
TEST(TensorToScalarFactInference, BothSignsThrowOnQueryInDebug) {
#ifdef NDEBUG
  GTEST_SKIP() << "the check runs in Debug builds only";
#else
  auto [P] = make_tensor_variable(std::tuple{"P", 3, 2});
  P.assumption(positive_definite{});
  auto const g = trace(P) * det(P);
  ASSERT_TRUE(positivity::read(g).contains(positive{}));
  g.data()->assumptions().insert(negative{});
  EXPECT_THROW(
      { [[maybe_unused]] auto const facts = positivity::read(g); },
      internal_error);
#endif
}

} // namespace numsim::tenscas

#endif // TENSOR_TO_SCALAR_FACT_INFERENCE_TEST_H
