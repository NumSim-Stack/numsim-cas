// Differential sweep: random recipes are built through the public interface
// and compared with an independent double evaluation of the same recipe.

#include "sweep/library_tables.h"
#include "sweep/order_properties.h"
#include "sweep/recipe_pools.h"
#include "sweep/shadow_tables.h"
#include "sweep/sweep_runner.h"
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

// A numeric base under a rational exponent in the printed expression.
bool numeric_rational_power(failure const &f) {
  static const std::regex power{R"(pow\((\d+|\d+/\d+),-?\d+/\d+\))"};
  return std::regex_search(f.detail, power);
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
    // Numeric rational powers, by print and by ==.
    long p_power, e_power;
  };
  for (auto const &c : {counts{sorts::scalar, 0, 30, 0, 0, 63, 246, 144, 0, 0,
                               26, 42, 9143, 3, 167, 0},
                        counts{sorts::t2s, 20, 121, 0, 163, 2, 17, 66, 0, 163,
                               2, 7, 388, 81, 10, 4},
                        counts{sorts::tensor, 0, 566, 1629, 406, 0, 4, 16, 1629,
                               406, 0, 1, 106, 13, 2, 0}}) {
    // No entry where nothing is known: a failure there is not allowed on
    // any seed.
    if (c.order > 0)
      t.allow(c.domain, "order_independent", {"#554", any, c.order});
    if (c.grouping > 0)
      t.allow(c.domain, "grouping_independent",
              {c.domain == sorts::scalar ? "#663" : "#664", any, c.grouping});
    t.allow(c.domain, print, {"#649", parser_reads_no_tensor_product, c.p649});
    t.allow(c.domain, print, {"#662", zero_is_not_read_back, c.p662});
    t.allow(c.domain, print, {"#647", nested_power, c.p647});
    t.allow(c.domain, print, {"#661", zero_base_or_divisor, c.p661});
    t.allow(c.domain, print, {"#668", numeric_rational_power, c.p_power});
    t.allow(c.domain, print, {"#554", any, c.p554});
    t.allow(c.domain, equal, {"#649", parser_reads_no_tensor_product, c.e649});
    t.allow(c.domain, equal, {"#662", zero_is_not_read_back, c.e662});
    t.allow(c.domain, equal, {"#500", has_double_leaf, c.e500});
    t.allow(c.domain, equal, {"#647", nested_power, c.e647});
    t.allow(c.domain, equal, {"#661", zero_base_or_divisor, c.e661});
    t.allow(c.domain, equal, {"#668", numeric_rational_power, c.e_power});
    t.allow(c.domain, equal, {"#554", any, c.e554});
  }
}

// The known gaps on the fixed seed. Counts are those of the full sweep.
budget_table const &budgets() {
  static const budget_table table = [] {
    budget_table t;
    t.allow(sorts::scalar, "domain_not_widened", {"#607", any, 1050});
    t.allow(sorts::t2s, "domain_not_widened", {"#607", any, 31});
    t.allow(sorts::tensor, "domain_not_widened", {"#607", any, 21});
    t.allow(sorts::scalar, "derivative_agrees",
            {"#654",
             [](failure const &f) {
               return f.detail.find("log(0)") != std::string::npos ||
                      f.detail.find("pow(0,") != std::string::npos;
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
    for (auto const &f : o.failures) {
      auto const gap = std::ranges::find_if(
          gaps, [&](known_gap const &g) { return g.explains(f); });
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
  // Fixed seed only: (A - B) - (-B) * 3 does not terminate, #633.
  run_sweep(d, {&d.value, &d.domain, &derivative, &d.hash}, 5000, false);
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

// Fixed seed only, as the value sweep: #633.
TEST(FormSweep, Tensor) { run_form_sweep<tensor_expression>(5000, false); }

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
  // Constants stay exact through + - *: 1/3 * 3 - 1 is the zero it means.
  r const constant{"sub", {r{"mul", {third, three}}, r{"neg", {r{"-1", {}}}}}};
  EXPECT_FALSE(at({"div", {x, constant}}).defined);
  // sin(2) - sin(2.0) is zero by rounding only, as far as the shadow knows.
  r const rounded{"sub", {r{"sin", {r{"2", {}}}}, r{"sin", {r{"2.0", {}}}}}};
  EXPECT_FALSE(at({"div", {x, rounded}}).reliable);
  // x - y at a point where they differ is not a zero at all.
  EXPECT_TRUE(at({"sign", {r{"sub", {x, y}}}}).usable());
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
