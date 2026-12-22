// Differential sweep: random recipes are built through the public interface
// and compared with an independent double evaluation of the same recipe.

#include "sweep/library_tables.h"
#include "sweep/recipe_pools.h"
#include "sweep/shadow_tables.h"
#include "sweep/sweep_runner.h"
#ifdef NUMSIM_CAS_PARSER_ENABLED
#include "sweep/reconstruction_property.h"
#endif

#include "gtest/gtest.h"

#include <iostream>
#include <memory>

namespace numsim::cas::sweep {
namespace {

constexpr std::uint64_t ci_seed = 609;
constexpr unsigned depth = 3;

// Everything one sweep over a domain needs, wired once.
template <class Expression> struct domain_setup {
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

  random_recipe_generator generator(std::uint64_t seed) const {
    return {seed, depth, sweep_domain<Expression>::sort(), pool.leaves,
            pool.operations};
  }
};

// Set from the command line: --sweep-extra-seeds=N adds seeds beyond the
// fixed one (the nightly run), --sweep-examples=N shows more failing recipes
// per property, to sort failures into classes, --sweep-trace prints every
// recipe before it is built, to find the one that crashes.
struct sweep_options {
  bool trace = false;
  long extra_seeds = 0;
  std::size_t shown_examples = 3;
};

sweep_options &options() {
  static sweep_options o;
  return o;
}

std::string describe(failure const &f) {
  return "    " + f.recipe.to_string() + "\n      " + f.detail + "\n";
}

// Ratchet: a property may fail at most as often as its budget says. With
// exact == false (seeds the budgets were not measured on) only the
// properties that allow no failure are held to it.
void expect_within_budgets(sweep_report const &report,
                           recipe_shrinker const &shrinker, char const *what,
                           bool exact = true) {
  std::string built;
  for (auto const &f : report.construction_examples)
    built += describe(f);
  EXPECT_EQ(report.construction_failures, 0)
      << what << ": construction throws, first:\n"
      << built;
  for (auto const &o : report.outcomes) {
    auto const &b = o.checked->allowance();
    if (!exact && b.allowed != 0)
      continue;
    if (o.failures > b.allowed) {
      std::string minimal;
      for (auto const &f : o.examples)
        minimal += describe(shrinker.shrink(f, *o.checked));
      ADD_FAILURE() << what << ": " << o.checked->name() << " fails for "
                    << o.failures << " of " << report.recipes
                    << " recipes, budget " << b.allowed
                    << (b.tracked_by.empty() ? "" : " (" + b.tracked_by + ")")
                    << "; reduced examples:\n"
                    << minimal;
    } else if (o.failures < b.allowed) {
      std::cout << "[ sweep    ] " << what << ": " << o.checked->name()
                << " fails for " << o.failures << " recipes, budget "
                << b.allowed << " can go down\n";
    }
  }
}

template <class Expression>
void run_sweep(domain_setup<Expression> const &d,
               std::vector<property const *> const &properties, long count,
               char const *what, bool further_seeds = true) {
  recipe_shrinker const shrinker{d.builder, d.sorts};
  long const rounds = further_seeds ? options().extra_seeds : 0;
  for (long round = 0; round <= rounds; ++round) {
    auto generator = d.generator(ci_seed + static_cast<std::uint64_t>(round));
    sweep_runner runner{generator, d.builder, d.construction, properties,
                        options().shown_examples};
    if (options().trace)
      runner.trace_to(std::cerr);
    expect_within_budgets(runner.run(count), shrinker, what, round == 0);
  }
}

TEST(ValueSweep, Scalar) {
  domain_setup<scalar_expression> d;
  value_agrees const value{d.env, {0, ""}};
  domain_not_widened const domain{d.env, d.strict, {1513, "#607"}};
  derivative_agrees const derivative{d.env, "x", {0, ""}};
  hash_follows_equality const hash{d.env, {0, ""}};
  order_independent const order{d.env, {0, "#554"}};
  std::vector<property const *> properties{&value, &domain, &derivative, &hash,
                                           &order};
#ifdef NUMSIM_CAS_PARSER_ENABLED
  same_print const by_print;
  same_expression const by_equality;
  reconstruction_is_fixed_point const reprint{
      d.env,
      by_print,
      {1944, "function at a double zero #573, double exponent #599, factor "
             "order #554, negated term #414 #603"}};
  reconstruction_is_fixed_point const reread{
      d.env,
      by_equality,
      {9392, "the print classes, and doubles printed like integers #500"}};
  properties.insert(properties.end(), {&reprint, &reread});
#endif
  run_sweep(d, properties, 50000, "scalar");
}

TEST(ValueSweep, TensorToScalar) {
  domain_setup<tensor_to_scalar_expression> d;
  value_agrees const value{d.env, {0, ""}};
  domain_not_widened const domain{d.env, d.strict, {37, "#607"}};
  derivative_agrees const derivative{d.env, "A", {0, ""}};
  hash_follows_equality const hash{d.env, {0, ""}};
  order_independent const order{d.env, {19, "sign of a product #554 #600"}};
  std::vector<property const *> properties{&value, &domain, &derivative, &hash,
                                           &order};
#ifdef NUMSIM_CAS_PARSER_ENABLED
  same_print const by_print;
  same_expression const by_equality;
  reconstruction_is_fixed_point const reprint{
      d.env,
      by_print,
      {307, "the scalar classes, coefficient #600, and a product folded to "
            "0 is not read as tensor-to-scalar"}};
  reconstruction_is_fixed_point const reread{
      d.env, by_equality, {671, "the print classes, and #500"}};
  properties.insert(properties.end(), {&reprint, &reread});
#endif
  run_sweep(d, properties, 5000, "tensor-to-scalar");
}

TEST(ValueSweep, Tensor) {
  domain_setup<tensor_expression> d;
  value_agrees const value{d.env, {0, ""}};
  domain_not_widened const domain{d.env, d.strict, {23, "#607"}};
  derivative_agrees const derivative{
      d.env, "A", {1, "diff of det(skew(A)) throws on the inverse"}};
  hash_follows_equality const hash{d.env, {0, ""}};
  order_independent const order{d.env, {0, "#554"}};
  std::vector<property const *> properties{&value, &domain, &derivative, &hash,
                                           &order};
#ifdef NUMSIM_CAS_PARSER_ENABLED
  same_print const by_print;
  same_expression const by_equality;
  reconstruction_is_fixed_point const reprint{
      d.env,
      by_print,
      {2166, "the parser reads no tensor product or tensor power"}};
  reconstruction_is_fixed_point const reread{
      d.env,
      by_equality,
      {2258, "the parser reads no tensor product or tensor power"}};
  properties.insert(properties.end(), {&reprint, &reread});
#endif
  // Fixed seed only: (A - B) - (-B) * 3 does not terminate (found on a
  // further seed; the coefficient of a negated tensor, #600).
  run_sweep(d, properties, 5000, "tensor", false);
}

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
  value_agrees const value{d.env, {0, ""}};
  auto generator = d.generator(ci_seed);
  sweep_runner runner{generator, d.builder, d.construction, {&value}};
  auto const report = runner.run(50000);
  auto const &outcome = report.outcomes.front();
  ASSERT_GT(outcome.failures, 0);
  recipe_shrinker const shrinker{d.builder, d.sorts};
  auto const &first = outcome.examples.front();
  auto const reduced = shrinker.shrink(first, value);
  EXPECT_LE(reduced.recipe.size(), first.recipe.size());
  EXPECT_FALSE(
      checked(value, reduced.recipe, d.builder.interpret(reduced.recipe))
          .holds);
  std::cout << "[ sweep    ] unsound rule: " << outcome.failures
            << " recipes, reduced " << first.recipe.to_string() << " to "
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
  for (int i = 1; i < argc; ++i) {
    std::string const arg = argv[i];
    std::string const seeds = "--sweep-extra-seeds=";
    std::string const examples = "--sweep-examples=";
    if (arg.starts_with(seeds))
      options.extra_seeds = std::stol(arg.substr(seeds.size()));
    else if (arg == "--sweep-trace")
      options.trace = true;
    else if (arg.starts_with(examples))
      options.shown_examples = std::stoul(arg.substr(examples.size()));
  }
  return RUN_ALL_TESTS();
}
