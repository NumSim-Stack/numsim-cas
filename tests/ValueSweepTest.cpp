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

#include <algorithm>
#include <array>
#include <cctype>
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
// below its budget a failure, --sweep-classes lists every classified failure
// with its gap, to compare two states of the library when re-recording.
struct sweep_options {
  bool trace = false;
  bool strict_budgets = false;
  bool list_classes = false;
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
  static const recipe_facts facts{
      make_shadow_operations(),
      make_plain_operations(),
      make_sample_points(),
      {"asin", "atan", "sin", "tan"},
      std::make_unique<built_identity>(make_library_leaves(),
                                       make_library_operations())};
  static const widening_classes classes{facts};
  return classes;
}

struct widening_counts {
  long zero_to_a_symbolic_power, infinite_intermediate, dropped_operand,
      inverse_pair_or_sign;
};

// One known gap per class of widening; the first that matches takes the
// failure, so the classes that say most come first. A widening of no class
// is not allowed.
void allow_widening(budget_table &t, std::string const &domain,
                    widening_counts const &n) {
  auto const &w = widening();
  auto const allow = [&](char const *issue, failure_pattern pattern,
                         long count) {
    t.allow(domain, "domain_not_widened",
            gap_of_reduced(issue, std::move(pattern), count));
  };
  allow("#684, pow(0, symbol)", w.zero_to_a_symbolic_power(),
        n.zero_to_a_symbolic_power);
  allow("#684", w.infinite_intermediate(), n.infinite_intermediate);
  allow("#684, inv(inf * A)", w.inverse_of_an_infinite_multiple(), 0);
  allow("#629", w.dropped_operand(), n.dropped_operand);
  allow("#607", w.inverse_pair_or_sign(), n.inverse_pair_or_sign);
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

// The print of the built expression and of what was read back from it.
struct round_trip {
  std::string built, read;

  static std::optional<round_trip> of(failure const &f) {
    static const std::string between = " is read back as ";
    auto const line = f.detail.substr(0, f.detail.find('\n'));
    auto const at = line.find(between);
    if (at == std::string::npos)
      return std::nullopt;
    return round_trip{line.substr(0, at), line.substr(at + between.size())};
  }
};

// The same characters on both sides: only the order of terms or factors
// differs.
bool reordered_only(failure const &f) {
  auto trip = round_trip::of(f);
  if (!trip)
    return false;
  std::ranges::sort(trip->built);
  std::ranges::sort(trip->read);
  return trip->built == trip->read;
}

bool nested_power(failure const &f) {
  return has(f.detail, "pow(pow(") && !reordered_only(f);
}

// How often a symbol stands in a print; function names and the exponent
// letter of a number are none.
long symbol_count(std::string const &text) {
  auto const is_word = [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
  };
  long count = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (std::isalpha(static_cast<unsigned char>(text[i])) == 0 ||
        (i > 0 && (is_word(text[i - 1]) || text[i - 1] == '.')))
      continue;
    auto end = i;
    while (end < text.size() && is_word(text[end]))
      ++end;
    count += (end < text.size() && text[end] == '(') ? 0 : 1;
    i = end;
  }
  return count;
}

// Reading back collected like factors that the built expression holds apart:
// x/y*x is read back as pow(x,2)/y.
bool like_factors_apart(failure const &f) {
  auto const trip = round_trip::of(f);
  return trip && symbol_count(trip->read) < symbol_count(trip->built);
}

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
    // Like factors held apart, by print and by ==.
    long p664, e664;
  };
  // A gap without a budget is left out.
  auto const allow = [&](std::string const &domain, std::string const &property,
                         known_gap gap) {
    if (gap.allowed > 0)
      t.allow(domain, property, std::move(gap));
  };
  for (auto const &c : {counts{sorts::scalar, 0, 30, 0, 0, 50, 132, 17, 0, 0,
                               26, 42, 133, 4, 0, 0, 0},
                        counts{sorts::t2s, 0, 41, 0, 162, 2, 9, 27, 0, 162, 1,
                               6, 34, 51, 1, 3, 3},
                        counts{sorts::tensor, 0, 560, 1627, 407, 0, 3, 3, 1627,
                               407, 0, 1, 5, 3, 0, 0, 0}}) {
    // No entry where nothing is known: a failure there is not allowed on
    // any seed.
    for (auto const *form : {"order_independent", "grouping_independent"})
      t.allow(c.domain, form, {"#563", non_finite_constant, 0});
    allow(c.domain, "order_independent", {"#554", any, c.order});
    allow(c.domain, "grouping_independent",
          {c.domain == sorts::scalar ? "#663" : "#664", any, c.grouping});
    allow(c.domain, print, {"#649", parser_reads_no_tensor_product, c.p649});
    allow(c.domain, print, {"#662", zero_is_not_read_back, c.p662});
    allow(c.domain, print, {"#647", nested_power, c.p647});
    allow(c.domain, print, {"#661", zero_base_or_divisor, c.p661});
    allow(c.domain, print, {"#500", double_base_power, c.p_power});
    allow(c.domain, print, {"#664", like_factors_apart, c.p664});
    allow(c.domain, print, {"#554", any, c.p554});
    allow(c.domain, equal, {"#649", parser_reads_no_tensor_product, c.e649});
    allow(c.domain, equal, {"#662", zero_is_not_read_back, c.e662});
    allow(c.domain, equal, {"#500", has_double_leaf, c.e500});
    allow(c.domain, equal, {"#647", nested_power, c.e647});
    allow(c.domain, equal, {"#661", zero_base_or_divisor, c.e661});
    allow(c.domain, equal, {"#664", like_factors_apart, c.e664});
    allow(c.domain, equal, {"#554", any, c.e554});
  }
}

// The known gaps on the fixed seed. Counts are those of the full sweep.
budget_table const &budgets() {
  static const budget_table table = [] {
    budget_table t;
    allow_widening(t, sorts::scalar, {43, 366, 623, 0});
    allow_widening(t, sorts::t2s, {1, 16, 14, 0});
    allow_widening(t, sorts::tensor, {1, 2, 18, 0});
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
      auto const reduced =
          reduce ? shrinker.shrink_same_failure(f, *o.checked) : f;
      auto const gap = std::ranges::find_if(gaps, [&](known_gap const &g) {
        return g.explains(g.reads_reduced ? reduced : f);
      });
      // A failure that was reduced to be filed is shown as it was filed.
      if (gap == gaps.end())
        unexplained.push_back(reduced);
      else
        explained[static_cast<std::size_t>(gap - gaps.begin())].push_back(
            reduced);
      if (options().list_classes && !gaps.empty())
        std::cout << "[ sweep    ] class | " << domain << " "
                  << o.checked->name() << " | "
                  << (gap == gaps.end() ? "none" : gap->issue) << " | "
                  << f.recipe.to_string() << " | " << reduced.recipe.to_string()
                  << " | " << f.detail.substr(0, f.detail.find('\n')) << "\n";
    }
    auto const where = domain + ": " + o.checked->name();
    auto const *shown_by = reduce ? nullptr : o.checked;
    EXPECT_TRUE(unexplained.empty())
        << where << " fails for " << unexplained.size() << " of "
        << report.recipes << " recipes outside the known gaps; reduced:\n"
        << describe(unexplained, shrinker, shown_by);
    for (std::size_t g = 0; fixed_seed && g < gaps.size(); ++g) {
      auto const count = static_cast<long>(explained[g].size());
      EXPECT_LE(count, gaps[g].allowed)
          << where << " (" << gaps[g].issue << "), reduced examples:\n"
          << describe(explained[g], shrinker, shown_by);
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
      first = failure::of(recipe, v);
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

// The first gap of the table that takes a widening, as the sweep files it.
std::string widening_gap_of(failure const &f) {
  for (auto const &gap : budgets().gaps(sorts::scalar, "domain_not_widened"))
    if (gap.explains(f))
      return gap.issue;
  return "";
}

// The same for the widening the library shows for a recipe; empty when it
// shows none.
std::string widening_gap_of(expression_recipe const &recipe) {
  domain_setup<scalar_expression> d;
  auto const v = checked(d.domain, recipe, d.builder.interpret(recipe));
  return v.holds ? "" : widening_gap_of(failure::of(recipe, v));
}

// Each class of widening takes its own causes and leaves the others.
TEST(ValueSweep, WideningClassesTellTheCausesApart) {
  using r = expression_recipe;
  r const x{"x", {}}, y{"y", {}}, n{"n", {}}, zero{"0", {}}, two{"2.0", {}};
  r const real_zero{"0.0", {}}, no_value{"asin", {r{"-2", {}}}};
  r const log_x{"log", {x}};

  // A pole that evaluation carries to a finite value.
  for (auto const &crossing :
       {r{"div", {two, r{"log", {zero}}}},
        r{"atan", {r{"pow", {real_zero, r{"k-2", {}}}}}},
        r{"pow", {r{"div", {x, real_zero}}, r{"-0.5", {}}}},
        r{"exp", {r{"log", {zero}}}}})
    EXPECT_EQ(widening_gap_of(crossing), "#684") << crossing.to_string();
  for (auto const &crossing : {r{"atan", {r{"pow", {zero, y}}}},
                               r{"div", {r{"3", {}}, r{"pow", {zero, x}}}}})
    EXPECT_EQ(widening_gap_of(crossing), "#684, pow(0, symbol)")
        << crossing.to_string();

  // An operand that the value does not depend on.
  for (auto const &dropped :
       {r{"mul", {no_value, zero}}, r{"div", {zero, zero}},
        r{"pow", {no_value, r{"sub", {y, y}}}},
        r{"pow", {r{"sign", {r{"p", {}}}}, no_value}},
        r{"add", {log_x, r{"sub", {r{"-2", {}}, log_x}}}},
        r{"sub", {r{"pow", {y, r{"1/3", {}}}}, r{"pow", {y, r{"k1/3", {}}}}}},
        r{"add", {no_value, r{"asin", {r{"2", {}}}}}}})
    EXPECT_EQ(widening_gap_of(dropped), "#629") << dropped.to_string();

  // The patterns on failures the library does not produce today.
  auto const &w = widening();
  auto const at_first_point = [](r const &recipe, double observed) {
    return failure{recipe, "", 0, {observed}};
  };
  // tan(atan(-1)) is -1, not its neighbour, and pow(-1, inf) is 1.
  r const minus_one{"tan", {r{"atan", {r{"-1", {}}}}}};
  EXPECT_EQ(widening_gap_of(at_first_point(
                {"pow", {minus_one, r{"pow", {zero, r{"k-1", {}}}}}}, 1)),
            "#684");
  // A sign read off an infinity is a crossing, not a sign rule.
  EXPECT_EQ(widening_gap_of(at_first_point(
                {"sign", {r{"div", {r{"2", {}}, real_zero}}}}, 1)),
            "#684");
  // A pole folded to a finite value is not a crossing: at the root there
  // is nothing that maps it back, and under atan the value differs.
  EXPECT_FALSE(
      w.infinite_intermediate()(at_first_point({"div", {x, zero}}, 0)));
  EXPECT_FALSE(w.infinite_intermediate()(
      at_first_point({"pow", {zero, r{"k-1", {}}}}, 0)));
  EXPECT_FALSE(w.zero_to_a_symbolic_power()(
      at_first_point({"atan", {r{"pow", {zero, y}}}}, 0)));
  EXPECT_FALSE(w.dropped_operand()(at_first_point({"div", {x, zero}}, 0)));
  // The fill has both signs, so a sign is not taken for independence.
  EXPECT_FALSE(w.dropped_operand()(at_first_point({"sign", {no_value}}, 1)));
  EXPECT_FALSE(w.dropped_operand()(at_first_point({"add", {no_value, x}}, 1)));

  // x is positive at the first point and negative at the second.
  EXPECT_TRUE(
      w.inverse_pair_or_sign()(failure{r{"exp", {log_x}}, "", 1, {-0.4}}));
  EXPECT_TRUE(
      w.inverse_pair_or_sign()(at_first_point({"sign", {no_value}}, 1)));
  EXPECT_FALSE(w.inverse_pair_or_sign()(
      at_first_point({"sign", {r{"div", {two, zero}}}}, 1)));
  EXPECT_FALSE(
      w.inverse_pair_or_sign()(at_first_point({"exp", {r{"log", {zero}}}}, 0)));
  // The sign of -1/log(0) = +0 is 0 in plain arithmetic: a 1 is a rule's.
  r const plus_zero{"div", {r{"-1", {}}, r{"log", {zero}}}};
  EXPECT_EQ(widening_gap_of(at_first_point({"sign", {plus_zero}}, 1)), "#607");
  // 1/0 and pow(0,-1) are one term to the library, so their difference
  // drops both.
  r const one_over_zero{"neg", {r{"div", {r{"-1", {}}, real_zero}}}};
  EXPECT_TRUE(w.dropped_operand()(at_first_point(
      {"sub", {one_over_zero, r{"pow", {real_zero, r{"k-1", {}}}}}}, 0)));
  // Two infinities the library does not build to one term stay two
  // operands: a difference of them that came out as 0 is no known fold.
  EXPECT_FALSE(w.dropped_operand()(at_first_point(
      {"sub", {r{"div", {two, zero}}, r{"pow", {zero, r{"k-2", {}}}}}}, 0)));
  EXPECT_FALSE(w.dropped_operand()(at_first_point(
      {"add", {r{"div", {r{"1/2", {}}, zero}}, r{"log", {zero}}}}, 0)));

  r const huge{"pow", {r{"pow", {r{"3", {}}, r{"k4", {}}}}, r{"k2", {}}}};
  EXPECT_TRUE(w.overflowing_power()(at_first_point({"pow", {x, huge}}, 0)));
  EXPECT_FALSE(
      w.overflowing_power()(at_first_point({"pow", {x, r{"k4", {}}}}, 0)));
  r const power{"pow", {r{"-2", {}}, n}};
  EXPECT_TRUE(w.merged_powers()(
      at_first_point({"div", {x, r{"mul", {power, power}}}}, 0)));
  EXPECT_FALSE(
      w.merged_powers()(at_first_point({"mul", {power, r{"pow", {x, n}}}}, 0)));
  EXPECT_TRUE(w.merged_powers()(at_first_point(
      {"mul", {r{"mul", {power, x}}, r{"mul", {two, power}}}}, 0)));
}

// How many of the widenings that an added rule causes, on the first
// recipes of the fixed seed, and how many of them a known gap would take.
struct caused_widenings {
  long caused = 0, excused = 0;
};

template <class AddRule> caused_widenings widenings_caused_by(AddRule add) {
  domain_setup<scalar_expression> sound, changed;
  add(changed.operations);
  recipe_shrinker const shrinker{changed.builder, changed.sorts};
  auto const widens = [](domain_setup<scalar_expression> const &d,
                         expression_recipe const &recipe) {
    try {
      return checked(d.domain, recipe, d.builder.interpret(recipe));
    } catch (std::exception const &) {
      return verdict::pass();
    }
  };
  auto generator = sound.generator(ci_seed);
  caused_widenings out;
  for (long i = 0; i < 20000 / divisor; ++i) {
    auto const recipe = generator.next();
    auto const v = widens(changed, recipe);
    if (v.holds || !widens(sound, recipe).holds)
      continue;
    ++out.caused;
    auto const reduced =
        shrinker.shrink_same_failure(failure::of(recipe, v), changed.domain);
    out.excused += widening_gap_of(reduced).empty() ? 0 : 1;
  }
  return out;
}

// The gaps for a pole that evaluation crosses do not take a pole that a
// rule folds to a finite value, so such a rule shows on any seed. A few of
// its widenings reduce to a recipe that is a known one by itself, as 0/0.
TEST(ValueSweep, AFoldedPoleIsInNoGap) {
  using S = scalar_holder;
  auto const quotient = widenings_caused_by([](library_operations &t) {
    t.define<S, S>("div", [](S const &a, S const &b) -> S {
      return is_same<scalar_zero>(b) ? get_scalar_zero() : a / b;
    });
  });
  EXPECT_GT(quotient.caused, 0);
  EXPECT_LT(4 * quotient.excused, quotient.caused);
  auto const power = widenings_caused_by([](library_operations &t) {
    t.define<S, S>("pow", [](S const &a, S const &b) -> S {
      return is_same<scalar_zero>(a) ? get_scalar_zero() : pow(a, b);
    });
  });
  EXPECT_GT(power.caused, 0);
  EXPECT_LT(4 * power.excused, power.caused);
  // A rule that agrees with the IEEE limit at the pole, exp(log(e)) -> e
  // with e = 0, cannot be told from evaluation: all of it lands in a gap,
  // so only the budget of the fixed seed sees such a rule.
  auto const inverse = widenings_caused_by([](library_operations &t) {
    t.define<S>("exp", [](S const &a) -> S {
      return is_same<scalar_log>(a) ? a.get<scalar_log>().expr() : exp(a);
    });
  });
  EXPECT_GT(inverse.caused, 0);
  EXPECT_EQ(inverse.excused, inverse.caused);
  std::cout << "[ sweep    ] limit-matching rule: " << inverse.excused << " of "
            << inverse.caused
            << " widenings of exp(log(e)) -> e are in a known gap\n";
  std::cout << "[ sweep    ] folded pole: " << quotient.excused << " of "
            << quotient.caused << " widenings of e/0 -> 0 and " << power.excused
            << " of " << power.caused
            << " of pow(0,e) -> 0 are in a known gap\n";
}

// A matrix that is zero by construction has no inverse, a small one has.
TEST(ValueSweep, InverseIsSingularByDeterminantNotBySize) {
  domain_setup<tensor_expression> d;
  using r = expression_recipe;
  r const a{"A", {}};
  auto const &point = d.points.front();
  r const tiny{"mul", {r{"pow", {r{"2", {}}, r{"k-2", {}}}}, a}};
  r scaled = a;
  for (int i = 0; i < 20; ++i)
    scaled = r{"mul", {r{"pow", {r{"2", {}}, r{"k-2", {}}}}, scaled}};
  EXPECT_TRUE(d.env.shadow_at({"inv", {tiny}}, point).usable());
  EXPECT_FALSE(d.env.shadow_at({"inv", {scaled}}, point).singular);
  EXPECT_TRUE(
      d.env.shadow_at({"inv", {r{"vol", {r{"dev", {a}}}}}}, point).singular);
  EXPECT_TRUE(
      d.env.shadow_at({"inv", {r{"dev", {r{"vol", {a}}}}}}, point).singular);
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
    else if (arg == "--sweep-classes")
      options.list_classes = true;
    else if (auto const v = value(arg, "--sweep-extra-seeds="); !v.empty())
      options.extra_seeds = std::stol(v);
    else if (auto const b = value(arg, "--sweep-seed-base="); !b.empty())
      options.seed_base = std::stoull(b);
    else if (auto const n = value(arg, "--sweep-examples="); !n.empty())
      options.shown_examples = std::stoul(n);
  }
  return RUN_ALL_TESTS();
}
