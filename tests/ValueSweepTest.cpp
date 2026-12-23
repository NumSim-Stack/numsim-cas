// Differential sweep: random recipes are built through the public interface
// and compared with an independent double evaluation of the same recipe.

#include "sweep/library_tables.h"
#include "sweep/order_properties.h"
#include "sweep/recipe_pools.h"
#include "sweep/shadow_tables.h"
#include "sweep/sweep_runner.h"
#include "sweep/widening_classes.h"
#ifdef NUMSIM_CAS_PARSER_ENABLED
#include "sweep/reconstruction_property.h"
#endif

#include "gtest/gtest.h"

#include <iostream>
#include <memory>
#include <optional>
#include <regex>

// Debug builds sweep a prefix of the recipe stream; a prefix fails at most
// as often as the whole, so the budgets stay upper bounds.
#ifndef NUMSIM_CAS_SWEEP_DIVISOR
#define NUMSIM_CAS_SWEEP_DIVISOR 1
#endif

namespace numsim::cas::sweep {
namespace {

constexpr std::uint64_t ci_seed = 609;
constexpr unsigned depth = 3;
constexpr long divisor = NUMSIM_CAS_SWEEP_DIVISOR;

// Everything one sweep over a domain needs, wired once. The members refer
// to each other, so it stays where it is built.
template <class Expression> struct domain_setup {
  domain_setup() = default;
  domain_setup(domain_setup const &) = delete;
  domain_setup &operator=(domain_setup const &) = delete;

  recipe_pool pool = sweep_domain<Expression>::pool();
  shadow_operations shadow = make_shadow_operations();
  library_leaves leaves = make_library_leaves();
  library_operations operations = make_library_operations();
  library_builder builder{leaves, operations};
  library_evaluator evaluator{leaves};
  sort_inference sorts{pool.leaves, pool.operations};
  std::vector<sample_point> points = make_sample_points();
  sweep_environment env{builder, evaluator, shadow, sorts, points};
  strict_definedness strict;
  throws_only_where_undefined construction{env};
  value_agrees value{env};
  domain_not_widened domain{env, strict};
  hash_follows_equality hash{env};
  order_independent order{env};
  grouping_independent grouping{env};

  [[nodiscard]] std::string const &name() const {
    return sweep_domain<Expression>::sort();
  }

  random_recipe_generator generator(std::uint64_t seed) const {
    return {seed, depth, name(), pool.leaves, pool.operations};
  }
};

// Set from the command line. --sweep-extra-seeds=N sweeps N further seeds
// after --sweep-seed-base=B (the nightly run), --sweep-examples=N shows more
// failing recipes per class, --sweep-trace prints every recipe before it is
// built, to find the one that crashes, --sweep-strict-budgets makes a gap
// below its budget a failure.
struct sweep_options {
  bool trace = false;
  bool strict_budgets = false;
  long extra_seeds = 0;
  std::uint64_t seed_base = ci_seed;
  std::size_t shown_examples = 3;
};

sweep_options &options() {
  static sweep_options o;
  return o;
}

// The classes of widening, read off the shadow that every domain shares.
widening_classes const &widening() {
  static const shadow_operations operations = make_shadow_operations();
  static const std::vector<sample_point> points = make_sample_points();
  static const recipe_facts facts{
      operations, points, {"asin", "atan", "sin", "tan"}};
  static const widening_classes classes{facts};
  return classes;
}

struct widening_counts {
  long inverse_pair_or_sign, dropped_operand, zero_to_a_symbolic_power,
      infinite_intermediate;
};

// One known gap per class of widening; the first that matches takes the
// failure, and a widening of no class is not allowed.
void allow_widening(budget_table &t, std::string const &domain,
                    widening_counts const &n) {
  auto const &w = widening();
  auto const allow = [&](char const *issue, recipe_pattern pattern,
                         long count) {
    t.allow(domain, "domain_not_widened",
            gap_of_reduced(issue, std::move(pattern), count));
  };
  allow("#607", w.inverse_pair_or_sign(), n.inverse_pair_or_sign);
  allow("#629", w.dropped_operand(), n.dropped_operand);
  allow("#684, pow(0, symbol)", w.zero_to_a_symbolic_power(),
        n.zero_to_a_symbolic_power);
  allow("#684", w.infinite_intermediate(), n.infinite_intermediate);
  // Seen on further seeds only.
  allow("#563", w.overflowing_power(), 0);
  allow("#628", w.merged_powers(), 0);
}

bool any(failure const &) { return true; }

bool has(std::string const &text, char const *part) {
  return text.find(part) != std::string::npos;
}

// The recipe holds a double leaf, which prints like an integer.
bool has_double_leaf(failure const &f) {
  auto const r = f.recipe.to_string();
  return has(r, "2.0") || has(r, "0.5") || has(r, "0.0");
}

bool parser_reads_no_tensor_product(failure const &f) {
  return has(f.detail, "not defined for this combination") ||
         has(f.detail, "no overload of 'pow'");
}

bool zero_is_not_read_back(failure const &f) {
  return has(f.detail, "did not resolve to tensor_to_scalar") ||
         has(f.detail, "unexpected trailing input");
}

bool nested_power(failure const &f) { return has(f.detail, "pow(pow("); }

// A double base under a rational exponent, which prints like an integer
// one and is read back as such.
bool double_base_power(failure const &f) {
  static const std::regex power{R"(pow\((\d+|\d+/\d+),-?\d+/\d+\))"};
  return has_double_leaf(f) && std::regex_search(f.detail, power);
}

// A folded constant that is not a number, which equals nothing, not even
// itself. Seen on further seeds only.
bool non_finite_constant(failure const &f) {
  return has(f.detail, "nan") || has(f.detail, "inf");
}

bool zero_base_or_divisor(failure const &f) {
  return has(f.detail, "pow(0,") || has(f.detail, "/0") || has(f.detail, "(0*");
}

// The gaps of the canonical form: operand order, bracketing, and reading an
// expression back from its print. The last entry of a list takes what the
// earlier ones leave.
void add_form_gaps(budget_table &t) {
  std::string const print = "reconstruction_is_fixed_point (print)";
  std::string const equal = "reconstruction_is_fixed_point (==)";
  struct counts {
    std::string domain;
    long order, grouping;
    // tensor product, zero, nested power, zero base, rest (print); then
    // the same and the double leaf (==).
    long p649, p662, p647, p661, p554, e649, e662, e647, e661, e500, e554;
    // Double bases under rational exponents (print).
    long p_power;
  };
  for (auto const &c : {counts{sorts::scalar, 0, 30, 0, 0, 63, 246, 144, 0, 0,
                               26, 42, 9143, 3, 167},
                        counts{sorts::t2s, 20, 121, 0, 163, 2, 17, 69, 0, 163,
                               2, 7, 388, 85, 7},
                        counts{sorts::tensor, 0, 566, 1629, 406, 0, 4, 16, 1629,
                               406, 0, 1, 106, 13, 2}}) {
    // No entry where nothing is known: a failure there is not allowed on
    // any seed.
    for (auto const *form : {"order_independent", "grouping_independent"})
      t.allow(c.domain, form, {"#563", non_finite_constant, 0});
    if (c.order > 0)
      t.allow(c.domain, "order_independent", {"#554", any, c.order});
    if (c.grouping > 0)
      t.allow(c.domain, "grouping_independent",
              {c.domain == sorts::scalar ? "#663" : "#664", any, c.grouping});
    t.allow(c.domain, print, {"#649", parser_reads_no_tensor_product, c.p649});
    t.allow(c.domain, print, {"#662", zero_is_not_read_back, c.p662});
    t.allow(c.domain, print, {"#647", nested_power, c.p647});
    t.allow(c.domain, print, {"#661", zero_base_or_divisor, c.p661});
    t.allow(c.domain, print, {"#500", double_base_power, c.p_power});
    t.allow(c.domain, print, {"#554", any, c.p554});
    t.allow(c.domain, equal, {"#649", parser_reads_no_tensor_product, c.e649});
    t.allow(c.domain, equal, {"#662", zero_is_not_read_back, c.e662});
    t.allow(c.domain, equal, {"#500", has_double_leaf, c.e500});
    t.allow(c.domain, equal, {"#647", nested_power, c.e647});
    t.allow(c.domain, equal, {"#661", zero_base_or_divisor, c.e661});
    t.allow(c.domain, equal, {"#554", any, c.e554});
  }
}

// The known gaps on the fixed seed. Counts are those of the full sweep.
budget_table const &budgets() {
  static const budget_table table = [] {
    budget_table t;
    allow_widening(t, sorts::scalar, {92, 613, 32, 313});
    allow_widening(t, sorts::t2s, {1, 15, 1, 14});
    allow_widening(t, sorts::tensor, {0, 18, 1, 2});
    t.allow(sorts::scalar, "derivative_agrees",
            {"#654",
             [](failure const &f) {
               return f.detail.find(" is not finite at point ") !=
                          std::string::npos &&
                      (f.detail.find("log(0)") != std::string::npos ||
                       f.detail.find("pow(0,") != std::string::npos);
             },
             54});
    t.allow(sorts::tensor, "derivative_agrees",
            {"#634",
             [](failure const &f) {
               return f.detail.find("skew-symmetric") != std::string::npos;
             },
             1});
    add_form_gaps(t);
    return t;
  }();
  return table;
}

std::string describe(std::vector<failure> const &failures,
                     recipe_shrinker const &shrinker, property const *p) {
  std::string out;
  for (std::size_t i = 0; i < failures.size() && i < options().shown_examples;
       ++i) {
    auto const f = p ? shrinker.shrink(failures[i], *p) : failures[i];
    out += "    " + f.recipe.to_string() + "\n      " + f.detail + "\n";
  }
  return out;
}

// Each failure goes to the first known gap that explains it. A gap may hold
// at most its budget and a failure without a gap is not allowed. On the
// full fixed-seed sweep a gap below its budget is reported, so the budget
// is lowered. On other seeds (fixed_seed == false) only failures without a gap
// count.
void expect_within_budgets(sweep_report const &report,
                           std::string const &domain,
                           recipe_shrinker const &shrinker, bool fixed_seed) {
  EXPECT_TRUE(report.construction_failures.empty())
      << domain << ": construction throws for "
      << report.construction_failures.size() << " recipes, first:\n"
      << describe(report.construction_failures, shrinker, nullptr);
  for (auto const &o : report.outcomes) {
    auto const &gaps = budgets().gaps(domain, o.checked->name());
    std::vector<std::vector<failure>> explained(gaps.size());
    std::vector<failure> unexplained;
    bool const reduce = std::ranges::any_of(gaps, &known_gap::reads_reduced);
    for (auto const &f : o.failures) {
      auto const reduced = reduce ? shrinker.shrink(f, *o.checked) : f;
      auto const gap = std::ranges::find_if(gaps, [&](known_gap const &g) {
        return g.explains(g.reads_reduced ? reduced : f);
      });
      if (gap == gaps.end())
        unexplained.push_back(f);
      else
        explained[static_cast<std::size_t>(gap - gaps.begin())].push_back(f);
    }
    auto const where = domain + ": " + o.checked->name();
    EXPECT_TRUE(unexplained.empty())
        << where << " fails for " << unexplained.size() << " of "
        << report.recipes << " recipes outside the known gaps; reduced:\n"
        << describe(unexplained, shrinker, o.checked);
    for (std::size_t g = 0; fixed_seed && g < gaps.size(); ++g) {
      auto const count = static_cast<long>(explained[g].size());
      EXPECT_LE(count, gaps[g].allowed)
          << where << " (" << gaps[g].issue << "), reduced examples:\n"
          << describe(explained[g], shrinker, o.checked);
      if (divisor != 1 || count >= gaps[g].allowed)
        continue;
      // Below the budget: the nightly holds the ratchet, a pull request
      // only says so, so parallel fixes need not re-record each other.
      auto const notice = where + " (" + gaps[g].issue +
                          "): lower the budget to " + std::to_string(count);
      if (options().strict_budgets)
        ADD_FAILURE() << notice;
      else
        std::cout << "[ sweep    ] " << notice << "\n";
    }
  }
}

// further_seeds: whether the domain also runs on the seeds of the nightly.
template <class Expression>
void run_sweep(domain_setup<Expression> const &d,
               std::vector<property const *> const &properties, long count,
               bool further_seeds = true) {
  recipe_shrinker const shrinker{d.builder, d.sorts};
  long const rounds = further_seeds ? options().extra_seeds : 0;
  for (long round = 0; round <= rounds; ++round) {
    auto const seed =
        round == 0 ? ci_seed
                   : options().seed_base + static_cast<std::uint64_t>(round);
    auto generator = d.generator(seed);
    sweep_runner runner{generator, d.builder, d.construction, properties};
    if (options().trace)
      runner.trace_to(std::cerr);
    SCOPED_TRACE("seed " + std::to_string(seed));
    expect_within_budgets(runner.run(round == 0 ? count / divisor : count),
                          d.name(), shrinker, round == 0);
  }
}

TEST(ValueSweep, Scalar) {
  domain_setup<scalar_expression> d;
  derivative_agrees const derivative{d.env, "x"};
  run_sweep(d, {&d.value, &d.domain, &derivative, &d.hash}, 50000);
}

TEST(ValueSweep, TensorToScalar) {
  domain_setup<tensor_to_scalar_expression> d;
  derivative_agrees const derivative{d.env, "A"};
  run_sweep(d, {&d.value, &d.domain, &derivative, &d.hash}, 5000);
}

TEST(ValueSweep, Tensor) {
  domain_setup<tensor_expression> d;
  derivative_agrees const derivative{d.env, "A"};
  run_sweep(d, {&d.value, &d.domain, &derivative, &d.hash}, 5000);
}

// The canonical form: operand order and bracketing on every seed, reading
// an expression back from its print on the fixed seed and with the parser.
template <class Expression>
void run_form_sweep(long count, bool further_seeds) {
  domain_setup<Expression> d;
  run_sweep(d, {&d.order, &d.grouping}, count, further_seeds);
#ifdef NUMSIM_CAS_PARSER_ENABLED
  same_print const by_print;
  same_expression const by_equality;
  reconstruction_is_fixed_point const reprint{d.env, by_print};
  reconstruction_is_fixed_point const reread{d.env, by_equality};
  run_sweep(d, {&reprint, &reread}, count, false);
#endif
}

TEST(FormSweep, Scalar) { run_form_sweep<scalar_expression>(50000, true); }

TEST(FormSweep, TensorToScalar) {
  run_form_sweep<tensor_to_scalar_expression>(5000, true);
}

TEST(FormSweep, Tensor) { run_form_sweep<tensor_expression>(5000, true); }

// The guard guards: a rule that drops the absolute value is caught by
// value_agrees within the fixed seed, and the failure reduces.
TEST(ValueSweep, DetectsAnUnsoundRule) {
  domain_setup<scalar_expression> d;
  d.operations.define<scalar_holder>(
      "sqrt", [](scalar_holder const &a) -> scalar_holder {
        if (is_same<scalar_pow>(a) &&
            a.get<scalar_pow>().expr_rhs() == make_scalar_constant(2))
          return a.get<scalar_pow>().expr_lhs();
        return sqrt(a);
      });
  auto generator = d.generator(ci_seed);
  std::optional<failure> first;
  long tried = 0;
  for (; tried < 50000 / divisor && !first; ++tried) {
    auto const recipe = generator.next();
    auto const v = checked(d.value, recipe, d.builder.interpret(recipe));
    if (!v.holds)
      first = failure{recipe, v.detail};
  }
  ASSERT_TRUE(first) << "no failure in " << tried << " recipes";
  recipe_shrinker const shrinker{d.builder, d.sorts};
  auto const reduced = shrinker.shrink(*first, d.value);
  EXPECT_LE(reduced.recipe.size(), first->recipe.size());
  EXPECT_FALSE(
      checked(d.value, reduced.recipe, d.builder.interpret(reduced.recipe))
          .holds);
  std::cout << "[ sweep    ] unsound rule: caught at recipe " << tried
            << ", reduced " << first->recipe.to_string() << " to "
            << reduced.recipe.to_string() << "\n";
}

TEST(ValueSweep, GeneratorIsDeterministicAndKeepsTheSort) {
  domain_setup<tensor_expression> d;
  auto first = d.generator(7), second = d.generator(7), other = d.generator(8);
  bool differs = false;
  for (int i = 0; i < 200; ++i) {
    auto const r = first.next();
    EXPECT_EQ(r, second.next());
    EXPECT_EQ(d.sorts.interpret(r), sorts::tensor) << r.to_string();
    differs = differs || !(r == other.next());
  }
  EXPECT_TRUE(differs);
}

TEST(ValueSweep, ShadowPropagatesUndefinedAndUnreliable) {
  domain_setup<scalar_expression> d;
  using r = expression_recipe;
  auto const at = [&](r const &recipe) {
    return d.env.shadow_at(recipe, d.points.front());
  };
  r const log_of_negative{"log", {r{"-1", {}}}};
  EXPECT_FALSE(at(log_of_negative).defined);
  EXPECT_FALSE(at({"add", {log_of_negative, r{"2", {}}}}).defined);
  EXPECT_FALSE(at({"div", {r{"x", {}}, r{"0", {}}}}).defined);
  EXPECT_FALSE(at({"pow", {r{"n", {}}, r{"k1/3", {}}}}).defined);
  EXPECT_TRUE(at({"pow", {r{"n", {}}, r{"k3", {}}}}).usable());
  r const huge{"exp", {r{"exp", {r{"exp", {r{"3", {}}}}}}}};
  EXPECT_FALSE(at(huge).reliable);
  // An operand that cannot be trusted says nothing about definedness.
  EXPECT_FALSE(at({"mul", {huge, log_of_negative}}).reliable);
}

// A zero that cancels in the recipe is a zero; one that only rounds to
// zero is not known to be.
TEST(ValueSweep, ShadowKnowsASymbolicZeroFromARoundedOne) {
  domain_setup<scalar_expression> d;
  using r = expression_recipe;
  auto const at = [&](r const &recipe) {
    return d.env.shadow_at(recipe, d.points.front());
  };
  r const x{"x", {}}, y{"y", {}}, k2{"k2", {}}, third{"1/3", {}},
      three{"3", {}};
  r const x_minus_x{"sub", {x, x}};
  r const commuted{"sub", {r{"mul", {x, y}}, r{"mul", {y, x}}}};
  EXPECT_TRUE(at({"sign", {r{"sub", {k2, k2}}}}).usable());
  EXPECT_TRUE(at({"sign", {x_minus_x}}).usable());
  EXPECT_TRUE(at({"sign", {commuted}}).usable());
  EXPECT_TRUE(at({"sign", {r{"mul", {r{"0", {}}, x}}}}).usable());
  EXPECT_FALSE(at({"log", {x_minus_x}}).defined);
  EXPECT_FALSE(at({"div", {x, r{"sub", {y, y}}}}).defined);
  EXPECT_FALSE(at({"div", {x, commuted}}).defined);
  // x + (-x) and (-x) + x cancel exactly too.
  r const minus_x{"neg", {x}};
  EXPECT_FALSE(at({"log", {r{"add", {x, minus_x}}}}).defined);
  EXPECT_FALSE(at({"div", {y, r{"add", {minus_x, x}}}}).defined);
  EXPECT_TRUE(at({"sign", {r{"add", {x, r{"neg", {y}}}}}}).usable());
  // Constants stay exact through + - *: 1/3 * 3 - 1 is the zero it means.
  r const constant{"sub", {r{"mul", {third, three}}, r{"neg", {r{"-1", {}}}}}};
  EXPECT_FALSE(at({"div", {x, constant}}).defined);
  // sin(2) - sin(2.0) is zero by rounding only, as far as the shadow knows.
  r const rounded{"sub", {r{"sin", {r{"2", {}}}}, r{"sin", {r{"2.0", {}}}}}};
  EXPECT_FALSE(at({"div", {x, rounded}}).reliable);
  // x - y at a point where they differ is not a zero at all.
  EXPECT_TRUE(at({"sign", {r{"sub", {x, y}}}}).usable());
  // A matrix product does not commute, so norm(A*B) - norm(B*A) is no zero.
  domain_setup<tensor_expression> t;
  r const a{"A", {}}, b{"B", {}};
  auto const norm_of = [](r const &u, r const &v) {
    return r{"norm", {r{"mul", {u, v}}}};
  };
  auto const &point = t.points.front();
  EXPECT_FALSE(
      t.env.shadow_at({"sub", {norm_of(a, b), norm_of(b, a)}}, point).exact);
  EXPECT_TRUE(
      t.env.shadow_at({"sub", {norm_of(a, b), norm_of(a, b)}}, point).exact);
}

// A singular inverse is told apart from a value that merely overflowed.
TEST(ValueSweep, ConstructionMayThrowOnlyWhereUndefinedOrSingular) {
  domain_setup<tensor_expression> d;
  using r = expression_recipe;
  r const a{"A", {}};
  EXPECT_TRUE(d.construction.may_throw({"inv", {r{"sub", {a, a}}}}));
  EXPECT_TRUE(d.construction.may_throw({"mul", {r{"log", {r{"-1", {}}}}, a}}));
  r const huge{"exp", {r{"exp", {r{"exp", {r{"3", {}}}}}}}};
  EXPECT_FALSE(d.construction.may_throw({"mul", {huge, a}}));
  EXPECT_FALSE(d.construction.may_throw({"inv", {a}}));
  // vol(dev(A)) is the zero matrix, although it is computed as 1e-17.
  EXPECT_TRUE(d.construction.may_throw({"inv", {r{"vol", {r{"dev", {a}}}}}}));
}

// Each class of widening takes its own causes and leaves the others.
TEST(ValueSweep, WideningClassesTellTheCausesApart) {
  using r = expression_recipe;
  auto const &w = widening();
  r const x{"x", {}}, y{"y", {}}, n{"n", {}}, zero{"0", {}}, two{"2.0", {}};
  r const no_value{"asin", {r{"-2", {}}}}, log_x{"log", {x}};
  r const pole{"div", {two, r{"log", {zero}}}};

  EXPECT_TRUE(w.inverse_pair_or_sign()({"exp", {r{"log", {zero}}}}));
  EXPECT_TRUE(w.inverse_pair_or_sign()({"mul", {x, r{"sign", {log_x}}}}));
  EXPECT_FALSE(w.inverse_pair_or_sign()(pole));

  auto const dropped = w.dropped_operand();
  EXPECT_TRUE(dropped({"mul", {no_value, zero}}));
  EXPECT_TRUE(dropped({"div", {zero, zero}}));
  EXPECT_TRUE(dropped({"pow", {no_value, r{"sub", {y, y}}}}));
  // e - e through a nested sum, between two spellings of one operand, and
  // after asin(-a) became -asin(a).
  EXPECT_TRUE(dropped({"add", {log_x, r{"sub", {r{"-2", {}}, log_x}}}}));
  EXPECT_TRUE(dropped(
      {"sub", {r{"pow", {y, r{"1/3", {}}}}, r{"pow", {y, r{"k1/3", {}}}}}}));
  EXPECT_TRUE(dropped({"add", {no_value, r{"asin", {r{"2", {}}}}}}));
  EXPECT_TRUE(
      dropped({"sym", {r{"mul", {no_value, r{"skew", {r{"A", {}}}}}}}}));
  EXPECT_FALSE(dropped(pole));
  EXPECT_FALSE(dropped({"add", {no_value, x}}));

  EXPECT_TRUE(w.infinite_intermediate()(pole));
  EXPECT_TRUE(w.infinite_intermediate()({"pow", {zero, r{"k-1", {}}}}));
  EXPECT_FALSE(w.infinite_intermediate()({"mul", {no_value, zero}}));
  EXPECT_TRUE(w.zero_to_a_symbolic_power()({"atan", {r{"pow", {zero, y}}}}));
  EXPECT_FALSE(w.zero_to_a_symbolic_power()({"pow", {zero, r{"k-1", {}}}}));

  r const huge{"pow", {r{"pow", {r{"3", {}}, r{"k4", {}}}}, r{"k2", {}}}};
  EXPECT_TRUE(w.overflowing_power()({"pow", {x, huge}}));
  EXPECT_FALSE(w.overflowing_power()({"pow", {x, r{"k4", {}}}}));
  r const power{"pow", {r{"-2", {}}, n}};
  EXPECT_TRUE(w.merged_powers()({"div", {x, r{"mul", {power, power}}}}));
  EXPECT_FALSE(w.merged_powers()({"mul", {power, r{"pow", {x, n}}}}));
}

TEST(ValueSweep, MirrorSwapsCommutativeOperandsOnly) {
  domain_setup<scalar_expression> d;
  using r = expression_recipe;
  r const x{"x", {}}, y{"y", {}}, two{"2", {}};
  r const recipe{"sub", {r{"add", {x, y}}, r{"mul", {two, x}}}};
  r const expected{"sub", {r{"add", {y, x}}, r{"mul", {x, two}}}};
  EXPECT_EQ(mirrored(recipe, d.sorts), expected);
}

} // namespace
} // namespace numsim::cas::sweep

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  auto &options = numsim::cas::sweep::options();
  auto const value = [](std::string const &arg, std::string const &flag) {
    return arg.starts_with(flag) ? arg.substr(flag.size()) : std::string{};
  };
  for (int i = 1; i < argc; ++i) {
    std::string const arg = argv[i];
    if (arg == "--sweep-trace")
      options.trace = true;
    else if (arg == "--sweep-strict-budgets")
      options.strict_budgets = true;
    else if (auto const v = value(arg, "--sweep-extra-seeds="); !v.empty())
      options.extra_seeds = std::stol(v);
    else if (auto const b = value(arg, "--sweep-seed-base="); !b.empty())
      options.seed_base = std::stoull(b);
    else if (auto const n = value(arg, "--sweep-examples="); !n.empty())
      options.shown_examples = std::stoul(n);
  }
  return RUN_ALL_TESTS();
}
