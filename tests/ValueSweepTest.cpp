// Differential sweep: random recipes are built through the public interface
// and compared with an independent double evaluation of the same recipe.

#include "sweep/library_tables.h"
#include "sweep/number_policy.h"
#include "sweep/order_properties.h"
#include "sweep/recipe_pools.h"
#include "sweep/shadow_tables.h"
#include "sweep/sweep_runner.h"
#include "sweep/widening_classes.h"
#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
#include "sweep/reconstruction_property.h"
#endif

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>

// Debug builds sweep a prefix of the recipe stream; a prefix fails at most
// as often as the whole, so the budgets stay upper bounds.
#ifndef NUMSIM_TENSCAS_SWEEP_DIVISOR
#define NUMSIM_TENSCAS_SWEEP_DIVISOR 1
#endif

namespace numsim::tenscas::sweep {
namespace {

constexpr std::uint64_t ci_seed = 609;
constexpr unsigned depth = 3;
constexpr long divisor = NUMSIM_TENSCAS_SWEEP_DIVISOR;

[[nodiscard]] bool holds_range_leaf(expression_recipe const &r) {
  return (r.is_leaf() && r.op.starts_with("1e")) ||
         std::ranges::any_of(r.args, holds_range_leaf);
}

// Each double out of the double range replaced by one of its side of 1.
expression_recipe with_moderate_leaves(expression_recipe r) {
  if (r.is_leaf() && r.op.starts_with("1e"))
    return {r.op.starts_with("1e-") ? "1/2" : "2.0", {}};
  for (auto &a : r.args)
    a = with_moderate_leaves(std::move(a));
  return r;
}

// Out-of-range doubles also fold to the 0.0 that C gives, as 1e-200*1e-200
// does, so an inverse may throw where C arithmetic finds its operand
// singular although the shadow cannot tell.
class throws_where_undefined_or_folded final : public construction_policy {
public:
  explicit throws_where_undefined_or_folded(sweep_environment const &env)
      : m_env(env), m_strict(env) {}

  [[nodiscard]] bool may_throw(expression_recipe const &recipe) const override {
    return m_strict.may_throw(recipe) ||
           (holds_range_leaf(recipe) &&
            std::ranges::all_of(m_env.points, [&](sample_point const &p) {
              return inverts_a_singular(recipe, p);
            }));
  }

private:
  [[nodiscard]] bool inverts_a_singular(expression_recipe const &r,
                                        sample_point const &point) const {
    if (r.op == "inv") {
      auto const value = [&](expression_recipe const &a) {
        return plain_evaluator{m_env.shadow, m_plain, point}.interpret(a);
      };
      auto const no_number = [](components const &c) {
        return std::ranges::any_of(c, [](double x) { return std::isnan(x); });
      };
      auto operand = value(r.args[0]);
      // Out of range leaves no number (0*inf); moderate doubles tell.
      if (!std::ranges::all_of(operand,
                               [](double x) { return std::isfinite(x); })) {
        bool const had_no_number = no_number(operand);
        operand = value(with_moderate_leaves(r.args[0]));
        // Still no number, and not one that moderation made: no real
        // value, so a throw hides none.
        if (had_no_number && no_number(operand))
          return true;
      }
      if (shadow_detail::inverse(operand).singular)
        return true;
    }
    return std::ranges::any_of(
        r.args, [&](auto const &a) { return inverts_a_singular(a, point); });
  }

  sweep_environment const &m_env;
  throws_only_where_undefined m_strict;
  plain_operations m_plain = make_plain_operations();
};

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
  throws_where_undefined_or_folded construction{env};
  value_agrees value{env};
  domain_not_widened domain{env, strict};
  hash_follows_equality hash{env};
  no_zero_product no_zero;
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

// The scalar functions the table states as odd; neg is one by its sign.
std::vector<std::string> odd_functions() {
  std::vector<std::string> out;
  for_each_function(scalar_function_table{}, [&]<class Function>() {
    using parity = typename detail::function_properties<Function>::parity;
    if constexpr (std::is_same_v<parity, detail::odd_function> &&
                  !std::is_same_v<Function, detail::fn_negative>)
      out.push_back(operation_tag<Function>());
  });
  return out;
}

// What the shadow that every domain shares says about a recipe.
recipe_facts const &shadow_facts() {
  static const recipe_facts facts{
      make_shadow_operations(), make_plain_operations(), make_sample_points(),
      odd_functions(),
      std::make_unique<built_identity>(make_library_leaves(),
                                       make_library_operations())};
  return facts;
}

// The classes of widening, read off that shadow.
widening_classes const &widening() {
  static const widening_classes classes{shadow_facts()};
  return classes;
}

bool widened_by_a_double_fold(failure const &f);

// The class of the named exception: a fold whose value does not depend on
// an operand drops it.
constexpr char const *dropped_operand_class =
    "policy, operand dropped by a fold";

struct widening_counts {
  long zero_to_a_symbolic_power, infinite_intermediate, dropped_operand,
      inverse_pair, inverse_of_an_infinite_multiple = 0;
};

// A product, quotient or numeric power as its number, in C arithmetic, times
// the rest; without a rest it is a number.
struct numeric_factor {
  double number = 1;
  std::optional<expression_recipe> rest;
};

// The recipe with every product whose out-of-range number folds to zero
// written as 0.0 times the rest, as pow(1e-200*e, 3) is 0.0*pow(e, 3). A
// power of a power that the library merges is one power whose exponent is
// such a product: pow(pow(e, 1e-300), 1e-200) is pow(e, 0.0).
class explicit_zeros {
public:
  using merge_test = std::function<bool(expression_recipe const &nested,
                                        expression_recipe const &merged)>;

  explicit_zeros(shadow_operations const &numbers, merge_test merges)
      : m_numbers(numbers), m_merges(std::move(merges)) {}

  [[nodiscard]] expression_recipe operator()(expression_recipe r) const {
    if (r.op == "pow" && r.args[0].op == "pow") {
      auto const &inner = r.args[0];
      expression_recipe const exponent{"mul", {inner.args[1], r.args[1]}};
      expression_recipe const merged{"pow", {inner.args[0], exponent}};
      // the base stays as it is: its own merge would drop what it lacks
      if (factor(exponent).number == 0 && holds_range_leaf(exponent) &&
          m_merges(r, merged))
        return {"pow", {(*this)(inner.args[0]), (*this)(exponent)}};
    }
    auto const f = factor(r);
    if (f.number == 0 && holds_range_leaf(r)) {
      expression_recipe const zero{"0.0", {}};
      return f.rest ? expression_recipe{"mul", {zero, (*this)(*f.rest)}} : zero;
    }
    for (auto &a : r.args)
      a = (*this)(std::move(a));
    return r;
  }

private:
  [[nodiscard]] numeric_factor factor(expression_recipe const &r) const {
    if (r.is_leaf()) {
      if (auto const *c = m_numbers.find_constant(r.op))
        return {c->front(), std::nullopt};
      return {1, r};
    }
    if (r.op == "neg") {
      auto f = factor(r.args[0]);
      f.number = -f.number;
      return f;
    }
    if (r.op == "mul" || r.op == "div") {
      auto const a = factor(r.args[0]);
      auto b = factor(r.args[1]);
      // A zero divisor is a pole, not a number the others fold into.
      if (r.op == "div" && b.number == 0 && !b.rest)
        b = {1, r.args[1]};
      bool const quotient = r.op == "div";
      numeric_factor out{quotient ? a.number / b.number : a.number * b.number,
                         a.rest};
      if (b.rest)
        out.rest = a.rest     ? expression_recipe{r.op, {*a.rest, *b.rest}}
                   : quotient ? expression_recipe{"pow", {*b.rest, {"k-1", {}}}}
                              : *b.rest;
      return out;
    }
    if (r.op == "pow") {
      auto const base = factor(r.args[0]), exponent = factor(r.args[1]);
      if (!exponent.rest)
        return {std::pow(base.number, exponent.number),
                base.rest ? std::optional{expression_recipe{
                                "pow", {*base.rest, r.args[1]}}}
                          : std::nullopt};
    }
    return {1, r};
  }

  shadow_operations const &m_numbers;
  merge_test m_merges;
};

// The zeros written out as the library folds them: a power of a power is
// merged where the library builds the two alike.
explicit_zeros const &library_zeros() {
  static const domain_setup<tensor_expression> d;
  static const built_identity identity{d.leaves, d.operations};
  static const explicit_zeros zeros{
      d.shadow,
      [](expression_recipe const &nested, expression_recipe const &merged) {
        return identity.relation(nested, merged) == 1;
      }};
  return zeros;
}

// Whether every innermost node without a value in rebuilt had none in the
// recipe it was made from, which has the same shape.
bool lacked_values_before(sweep_environment const &env,
                          expression_recipe const &rebuilt,
                          expression_recipe const &before,
                          sample_point const &point) {
  auto const without_value = [&](expression_recipe const &r) {
    return !env.shadow_at(r, point).defined;
  };
  if (!without_value(rebuilt))
    return true;
  if (std::ranges::none_of(rebuilt.args, without_value))
    return without_value(before);
  for (std::size_t i = 0; i < rebuilt.args.size(); ++i)
    if (!lacked_values_before(env, rebuilt.args[i], before.args[i], point))
      return false;
  return true;
}

// A zero drops an operand that has no value, where out-of-range numbers
// hide it from the shadow: with the zero a fold underflowed to written out
// and the remaining such numbers moderate, the recipe still widens at the
// same point, and dropped_operand() takes that.
bool dropped_behind_range(failure const &f) {
  if (!f.point || f.detail.starts_with("throws") || !holds_range_leaf(f.recipe))
    return false;
  static const domain_setup<tensor_expression> d;
  auto const zeroed = library_zeros()(f.recipe);
  auto const recipe = with_moderate_leaves(zeroed);
  try {
    auto const &point = d.points.at(*f.point);
    auto const expected = d.env.shadow_at(recipe, point);
    if (expected.defined || !expected.reliable ||
        !lacked_values_before(d.env, recipe, zeroed, point))
      return false;
    auto const got = d.evaluator.evaluate(d.builder.interpret(recipe), point);
    return property_detail::all_finite(got) &&
           widening().dropped_operand()({recipe, "", f.point, got});
  } catch (std::exception const &) {
    return false;
  }
}

// One known gap per class of widening, in a ranked list: the first that
// matches takes the failure. The #684 classes refine one another, so the
// ones that say most come first; the dropped operand, #607, #563, #813 and
// the double fold simply take what the classes before them leave. A
// widening of no class is not allowed. The dropped operand is the named
// exception of docs/definedness.md: its count is that policy on the fixed
// seed, not a gap to close.
void allow_widening(budget_table &t, std::string const &domain,
                    widening_counts const &n) {
  auto const &w = widening();
  t.rank(domain, "domain_not_widened");
  auto const allow = [&](char const *issue, failure_pattern pattern,
                         long count) {
    t.allow(domain, "domain_not_widened",
            gap_of_reduced(issue, std::move(pattern), count));
  };
  allow("#684, pow(0, symbol)", w.zero_to_a_symbolic_power(),
        n.zero_to_a_symbolic_power);
  allow("#684", w.infinite_intermediate(), n.infinite_intermediate);
  allow("#684, inv(inf * A)", w.inverse_of_an_infinite_multiple(),
        n.inverse_of_an_infinite_multiple);
  allow(
      dropped_operand_class,
      [dropped = w.dropped_operand()](failure const &f) {
        return dropped(f) || dropped_behind_range(f);
      },
      n.dropped_operand);
  allow("#607", w.inverse_pair(), n.inverse_pair);
  // Seen on further seeds only.
  allow("#563", w.overflowing_power(), 0);
  allow("#813, powers of a negative base", w.merged_powers(), 0);
  allow("#772 policy, double fold", widened_by_a_double_fold, 0);
}

bool any(failure const &) { return true; }

bool has(std::string const &text, char const *part) {
  return text.find(part) != std::string::npos;
}

// The recipe holds a double leaf, which prints like an integer. A 0.0 leaf
// counts: pow(x,0.0) and cos(0.0) fold to 1.0, which rounds in a sum.
bool has_double_leaf(failure const &f) {
  auto const r = f.recipe.to_string();
  return has(r, "2.0") || has(r, "0.5") || has(r, "0.0") || has(r, "1e");
}

bool parser_reads_no_tensor_product(failure const &f) {
  return has(f.detail, "not defined for this combination") ||
         has(f.detail, "no overload of 'pow'");
}

// The two prints a failure compares: the built expression and what was read
// back from it, or the two bracketings.
struct two_forms {
  std::string first, second;

  static std::optional<two_forms> of(failure const &f) {
    auto const line = f.detail.substr(0, f.detail.find('\n'));
    for (std::string const between : {" is read back as ", " against "}) {
      auto const at = line.find(between);
      if (at == std::string::npos)
        continue;
      auto second = line.substr(at + between.size());
      return two_forms{line.substr(0, at),
                       second.substr(0, second.find(" from "))};
    }
    return std::nullopt;
  }
};

// A tensor-to-scalar print with no tensor in it reads back as a wrapped
// scalar, while the built form keeps a zero of its own domain as a base, a
// divisor or a log argument: the recipe has a tensor, the print has none.
bool zero_is_not_read_back(failure const &f) {
  static const std::regex tensor{"[A-Z]"};
  auto const forms = two_forms::of(f);
  return forms && !std::regex_search(forms->first, tensor) &&
         std::regex_search(f.recipe.to_string(), tensor);
}

// Whether the two prints differ in what `of_print` reads off them.
template <class Read> bool differ_in(failure const &f, Read of_print) {
  auto const forms = two_forms::of(f);
  return forms && of_print(forms->first) != of_print(forms->second);
}

// The same characters on both sides: only the order of terms or factors
// differs.
bool reordered_only(failure const &f) {
  auto forms = two_forms::of(f);
  if (!forms)
    return false;
  std::ranges::sort(forms->first);
  std::ranges::sort(forms->second);
  return forms->first == forms->second;
}

// A nested power in the print, which the read-back lost.
bool nested_power(failure const &f) {
  auto const forms = two_forms::of(f);
  return forms && has(forms->first, "pow(pow(") && !reordered_only(f);
}

std::vector<std::string> matches(std::string const &text,
                                 std::regex const &pattern) {
  std::vector<std::string> out;
  for (std::sregex_iterator it{text.begin(), text.end(), pattern}, end;
       it != end; ++it)
    out.push_back(it->str());
  std::ranges::sort(out);
  return out;
}

// A power of a scaled or negated base, which the other form splits (#731).
bool scaled_power(failure const &f) {
  static const std::regex power{R"(pow\((-|[^,]*\*))"};
  return differ_in(f, [](auto const &t) { return matches(t, power).size(); });
}

// The '+' and binary '-' of the group opened at `open`: those outside every
// function call inside it.
std::string sum_operators(std::string const &text, std::size_t open) {
  auto const ends_an_operand = [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == ')' ||
           c == '}';
  };
  std::string out;
  std::vector<bool> calls{false};
  for (auto i = open + 1; i < text.size() && !calls.empty(); ++i) {
    auto const c = text[i];
    if (c == '(')
      calls.push_back(std::isalnum(static_cast<unsigned char>(text[i - 1])) !=
                      0);
    else if (c == ')')
      calls.pop_back();
    else if ((c == '+' || (c == '-' && ends_an_operand(text[i - 1]))) &&
             std::ranges::find(calls, true) == calls.end())
      out += c;
  }
  return out;
}

// The operators of the negated sums "-(a+b)" of a print, and the number of
// sums "(-a-b)" whose terms are all negated.
std::pair<long, long> negated_sums(std::string const &text) {
  std::pair<long, long> count{0, 0};
  for (std::size_t i = 0; i + 1 < text.size(); ++i) {
    if (text[i] == '-' && text[i + 1] == '(')
      count.first += static_cast<long>(sum_operators(text, i + 1).size());
    if (text[i] == '(' && text[i + 1] == '-') {
      auto const operators = sum_operators(text, i);
      if (!operators.empty() && operators.find('+') == std::string::npos)
        ++count.second;
    }
  }
  return count;
}

// A sum has another sign on one side: negated whole or spread into its
// terms (#701).
bool negated_sum(failure const &f) { return differ_in(f, negated_sums); }

std::vector<std::string> projectors(std::string const &text) {
  static const std::regex projector{R"((sym|skew|vol|dev)\()"};
  return matches(text, projector);
}

// A sum collects with a scaled or projected copy of itself in one order only
// (#709).
bool sum_and_copy_apart(failure const &f) {
  static const std::regex sum{R"(\*\([AB][+-][AB]\))"};
  auto const forms = two_forms::of(f);
  return forms && !reordered_only(f) &&
         (differ_in(f, projectors) ||
          (!matches(forms->first, sum).empty() &&
           matches(forms->first, sum) == matches(forms->second, sum)));
}

// A product of sign and abs, which one bracketing reduces.
bool sign_factors(failure const &f) {
  static const std::regex sign{R"(sign\()"};
  return differ_in(f, [](auto const &t) { return matches(t, sign).size(); });
}

// A power and its base stand next to each other in one order on one side and
// in the other order on the other.
bool power_and_base_swapped(two_forms const &forms) {
  auto const &[first, second] = forms;
  auto const swapped = [&](std::string const &a, std::string const &b) {
    auto const ab = a + "*" + b, ba = b + "*" + a;
    return (has(first, ab.c_str()) && has(second, ba.c_str())) ||
           (has(first, ba.c_str()) && has(second, ab.c_str()));
  };
  for (auto at = first.find("pow("); at != std::string::npos;
       at = first.find("pow(", at + 1)) {
    std::size_t depth = 1, comma = 0, i = at + 4;
    for (; i < first.size() && depth > 0; ++i) {
      if (first[i] == '(')
        ++depth;
      else if (first[i] == ')')
        --depth;
      else if (first[i] == ',' && depth == 1)
        comma = i;
    }
    if (depth != 0 || comma == 0)
      continue;
    auto const power = first.substr(at, i - at);
    auto const base = first.substr(at + 4, comma - at - 4);
    for (auto const &factor : {base, "(" + base + ")"})
      if (swapped(power, factor) ||
          swapped("inv(" + power + ")", "inv(" + factor + ")"))
        return true;
  }
  return false;
}

// Powers of one base that stay apart, or stand in another factor order.
bool powers_of_one_base(failure const &f) {
  static const std::regex apart{R"(pow\((\w+),[^()]*\)\*pow\(\1,)"};
  auto const forms = two_forms::of(f);
  return (forms && reordered_only(f) && power_and_base_swapped(*forms)) ||
         differ_in(f, [](auto const &t) { return matches(t, apart); });
}

// A coefficient of zero that stays in a product.
bool zero_coefficient(failure const &f) {
  auto const forms = two_forms::of(f);
  return forms && forms->second == "0" && forms->first.starts_with("0*");
}

// Both sides print alike and the recipe holds a double.
bool same_print_with_a_double(failure const &f) {
  auto const forms = two_forms::of(f);
  return forms && forms->first == forms->second && has_double_leaf(f);
}

bool zero_base_or_divisor(failure const &f) {
  // A zero factor keeps its kind, so the zero may print as 0.0.
  return two_forms::of(f) &&
         (has(f.detail, "pow(0,") || has(f.detail, "pow(0.0,") ||
          has(f.detail, "/0") || has(f.detail, "(0*") ||
          has(f.detail, "(0.0*"));
}

// A recipe read back from its print: op(arg, ...) or a leaf id.
expression_recipe parse_recipe(std::string const &text, std::size_t &at) {
  auto const end = text.find_first_of("(,)", at);
  expression_recipe out{text.substr(at, end - at), {}};
  at = end;
  if (at == std::string::npos || text[at] != '(')
    return out;
  do {
    ++at;
    while (text[at] == ' ')
      ++at;
    out.args.push_back(parse_recipe(text, at));
  } while (text[at] == ',');
  ++at;
  return out;
}

// The recipe with each double leaf replaced by its exact value.
expression_recipe with_exact_leaves(expression_recipe r) {
  if (r.is_leaf()) {
    if (r.op == "2.0")
      return {"2", {}};
    if (r.op == "0.0")
      return {"0", {}};
    if (r.op == "-0.5")
      return {"neg", {{"1/2", {}}}};
    if (r.op.starts_with("1e"))
      return {"10^" + r.op.substr(2), {}};
    return r;
  }
  for (auto &a : r.args)
    a = with_exact_leaves(std::move(a));
  return r;
}

// Policy of #772: doubles fold with rounding, so a zero of the recipe may be
// built to a residue, which is no pole: pow((1/3-0.5)+(1/2-1/3),-2). That is
// the cause where the expression has a value and loses it once every double
// leaf is exact, and no node of the exact recipe without a value keeps one:
// the exact pole must not hide another widening beside it.
bool widened_by_a_double_fold(failure const &f) {
  static const domain_setup<scalar_expression> d;
  auto const exact = with_exact_leaves(f.recipe);
  if (!f.point || exact == f.recipe)
    return false;
  auto const &point = d.points[*f.point];
  auto const finite_value = [&](expression_recipe const &r) {
    try {
      auto const v = d.evaluator.evaluate(d.builder.interpret(r), point);
      return std::ranges::all_of(v, [](double x) { return std::isfinite(x); });
    } catch (std::exception const &) {
      return false;
    }
  };
  std::function<bool(expression_recipe const &)> const keeps_a_value =
      [&](expression_recipe const &r) {
        return (!r.is_leaf() && shadow_facts().lacks_value(r, *f.point) &&
                finite_value(r)) ||
               std::ranges::any_of(r.args, keeps_a_value);
      };
  return finite_value(f.recipe) && !keeps_a_value(exact);
}

// Whether a bracketing failure goes away once one change is made to every
// leaf of both bracketings; never where the change leaves the recipe as it
// is.
bool vanishes_with(failure const &f,
                   expression_recipe (*change)(expression_recipe)) {
  static const library_leaves leaves = make_library_leaves();
  static const library_operations operations = make_library_operations();
  static const library_builder builder{leaves, operations};
  auto const from = f.detail.find(" from ");
  if (from == std::string::npos || change(f.recipe) == f.recipe)
    return false;
  auto const line = f.detail.substr(from + 6, f.detail.find('\n') - from - 6);
  std::size_t at = 0;
  try {
    auto const other = parse_recipe(line, at);
    return builder.interpret(change(f.recipe)) ==
           builder.interpret(change(other));
  } catch (std::exception const &) {
    return false;
  }
}

// Policy of #772: doubles fold in the order they meet, so the bracketing
// decides which double folds happen, and with them the values, the kinds
// and the shape of the print. That is the cause where the failure goes
// away once every double leaf of both bracketings is exact.
bool double_fold(failure const &f) {
  return two_forms::of(f) && vanishes_with(f, with_exact_leaves);
}

// Whether a failing round trip holds once one change is made to every leaf
// of the recipe; never where the change leaves the recipe as it is.
bool reads_back_with(
    [[maybe_unused]] failure const &f,
    [[maybe_unused]] expression_recipe (*change)(expression_recipe)) {
#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
  if (!two_forms::of(f) || change(f.recipe) == f.recipe)
    return false;
  static const library_leaves leaves = make_library_leaves();
  static const library_operations operations = make_library_operations();
  static const library_builder builder{leaves, operations};
  try {
    auto const built = builder.interpret(change(f.recipe));
    auto table = recipe_symbols(leaves);
    return read_back(built, print(built), table) == built;
  } catch (std::exception const &) {
    return false;
  }
#else
  return false;
#endif
}

// Policy of #772: a fold that leaves the double range can leave another form
// behind, as the 0.0 coefficient of pow(1e-200*det(B), 4). That is the cause
// where a read-back differs and, with moderate doubles, does not.
bool out_of_range(failure const &f) {
  return reads_back_with(f, with_moderate_leaves);
}

// Policy of #772, as for a bracketing: a double has no content, so c*S*f
// prints as one product and reads back with c*S spread into the terms. That
// is the cause where the read-back holds once every double leaf is exact.
bool read_back_double_fold(failure const &f) {
  return reads_back_with(f, with_exact_leaves);
}

// What a node folds: the size of its numbers as an exponent of ten, and
// whether a double takes part.
struct folded_number {
  double exponent = 0;
  bool has_double = false;
};

// A product or quotient adds the sizes of its factors, a power of numbers
// alone takes e*log10|b|, any other node of numbers alone its own. The size
// is nan where that number is zero or has no finite value, and 0 for a node
// with symbols.
folded_number folded(expression_recipe const &r) {
  static const shadow_operations numbers = make_shadow_operations();
  std::function<bool(expression_recipe const &)> const numbers_only =
      [&](expression_recipe const &a) {
        return a.is_leaf() ? numbers.find_constant(a.op) != nullptr
                           : std::ranges::all_of(a.args, numbers_only);
      };
  // A double is written with a point or an exponent: 2.0, -0.5, 1e200.
  std::function<bool(expression_recipe const &)> const has_double =
      [&](expression_recipe const &a) {
        return a.is_leaf() ? numbers.find_constant(a.op) != nullptr &&
                                 a.op.find_first_of(".e") != std::string::npos
                           : std::ranges::any_of(a.args, has_double);
      };
  auto const exponent_of = [](expression_recipe const &a) {
    auto const v = shadow_facts().plain_value(a, 0);
    double const size = v.size() == 1 ? std::abs(v.front()) : 0;
    return std::isfinite(size) && size != 0
               ? std::log10(size)
               : std::numeric_limits<double>::quiet_NaN();
  };
  if (r.op == "neg")
    return folded(r.args[0]);
  if (r.op == "mul" || r.op == "div") {
    auto const a = folded(r.args[0]);
    auto const b = folded(r.args[1]);
    return {r.op == "mul" ? a.exponent + b.exponent : a.exponent - b.exponent,
            a.has_double || b.has_double};
  }
  if (!numbers_only(r))
    return {};
  if (r.op == "pow") {
    auto const e = shadow_facts().plain_value(r.args[1], 0);
    return {e.size() == 1 && std::isfinite(e.front())
                ? e.front() * exponent_of(r.args[0])
                : std::numeric_limits<double>::quiet_NaN(),
            has_double(r)};
  }
  return {exponent_of(r), has_double(r)};
}

// The scope of "#772 policy, out of range", read off the recipe before any
// value: a double past [1e-150, 1e150], written or folded from a product or
// power that a double takes part in; exact numbers are unbounded. There only
// no crash, no hang, no widening and one normal form are required, so its
// values are not compared.
bool out_of_range_scope(expression_recipe const &r) {
  auto const n = folded(r);
  return (n.has_double && std::abs(n.exponent) > 150) ||
         std::ranges::any_of(r.args, out_of_range_scope);
}

// A value or derivative failure of a recipe in that scope. A throw is no
// value and stays checked.
bool out_of_range_value(failure const &f) {
  return !f.detail.starts_with("throws") && out_of_range_scope(f.recipe);
}

// The failures it takes per domain on the fixed seed; on further seeds it
// takes any in scope.
void allow_out_of_range(budget_table &t, std::string const &domain,
                        long allowed) {
  for (auto const *property : {"value_agrees", "derivative_agrees"})
    t.allow(domain, property,
            {"#772 policy, out of range", out_of_range_value, allowed});
}

// Budgets of the bracketing classes, which do not overlap. Absent: the
// class is not known in the domain; 0: it shows on further seeds only.
struct grouping_budgets {
  std::optional<long> scaled_power{}, double_fold{}, negated_sum{},
      sum_and_copy{}, sign_factors{}, one_base{}, zero_coefficient{};
};

// Budgets of the round trip, by print or by ==, in the same sense.
struct round_trip_budgets {
  std::optional<long> double_fold{}, no_tensor_parse{}, zero{}, nested_power{},
      negated_sum{}, range{}, rest{};
};

struct form_budgets {
  std::string domain;
  grouping_budgets grouping;
  round_trip_budgets print, equal;
};

// Measured counts on the fixed seed.
std::array<form_budgets, 3> form_table() {
  return {
      {{.domain = sorts::scalar,
        .grouping = {.double_fold = 46, .negated_sum = 0, .sign_factors = 0},
        // a double has no content: c*S*f is printed as one product and
        // read back with c*S flat
        .print = {.double_fold = 38,
                  .nested_power = 0,
                  .negated_sum = 0,
                  .range = 0,
                  .rest = 0},
        .equal = {.double_fold = 38,
                  .nested_power = 0,
                  .negated_sum = 0,
                  .range = 0,
                  .rest = 0}},
       {.domain = sorts::t2s,
        .grouping = {.double_fold = 6, .negated_sum = 0, .zero_coefficient = 0},
        .print = {.double_fold = 8,
                  .zero = 0,
                  .nested_power = 0,
                  .negated_sum = 0,
                  .range = 0,
                  .rest = 0},
        .equal = {.double_fold = 8,
                  .zero = 0,
                  .nested_power = 0,
                  .negated_sum = 0,
                  .range = 0,
                  .rest = 0}},
       {.domain = sorts::tensor,
        .grouping = {.scaled_power = 0,
                     .double_fold = 10,
                     .negated_sum = 0,
                     .sum_and_copy = 0,
                     .one_base = 0},
        .print =
            {.no_tensor_parse = 1386, .zero = 0, .nested_power = 0, .range = 0},
        .equal = {.no_tensor_parse = 1386,
                  .zero = 0,
                  .nested_power = 0,
                  .range = 0}}}};
}

// pattern, except where cause explains the failure: a class of what a
// cause then shows, which is not a cause of its own.
failure_pattern unless(failure_pattern cause, failure_pattern pattern) {
  return [cause = std::move(cause), pattern = std::move(pattern)](
             failure const &f) { return !cause(f) && pattern(f); };
}

// A class of failures, with its budget in the table.
template <class Budgets> struct failure_class {
  char const *issue;
  failure_pattern explains;
  std::optional<long> Budgets::*budget;
  bool remainder = false;
  failure_pattern uncounted = {};
  // Whether it reads the failure after shrinking (see known_gap).
  bool reads_reduced = false;
};

// Whether a fold of the recipe depends on the platform's libm.
bool platform_fold(failure const &f) {
  return reduces_a_huge_argument(f.recipe);
}

// A double fold is the cause of what it changes.
std::vector<failure_class<grouping_budgets>> const &grouping_classes() {
  using b = grouping_budgets;
  auto const symptom = [](failure_pattern p) {
    return unless(double_fold, std::move(p));
  };
  static const std::vector<failure_class<b>> classes{
      {"#772 policy, double fold", double_fold, &b::double_fold, false,
       platform_fold},
      {"#701", symptom(negated_sum), &b::negated_sum},
      {"#731", symptom(scaled_power), &b::scaled_power},
      {"#709", symptom(sum_and_copy_apart), &b::sum_and_copy},
      {"#683, sign and abs", symptom(sign_factors), &b::sign_factors},
      {"#554, powers of one base", symptom(powers_of_one_base), &b::one_base},
      {"#554, zero coefficient", symptom(zero_coefficient),
       &b::zero_coefficient}};
  return classes;
}

// A print the parser cannot read is no read-back of a zero base or divisor,
// and a zero that is not read back is the cause of a print that reads back to
// another expression. Where no print tells the cause, a double fold that exact
// leaves undo is the cause of what else differs, an out-of-range fold among
// them; then a form that only out-of-range doubles leave. A zero base or
// divisor is no negated sum, whose sign it may move. The remainder takes a
// read-back that none of the others explains.
std::vector<failure_class<round_trip_budgets>> const &round_trip_classes() {
  using b = round_trip_budgets;
  auto const other = [](failure_pattern p) {
    return unless(out_of_range, std::move(p));
  };
  static const failure_pattern told_by_print = other([](failure const &f) {
    return zero_is_not_read_back(f) || nested_power(f) ||
           unless(zero_is_not_read_back, same_print_with_a_double)(f);
  });
  static const failure_pattern double_fold =
      unless(told_by_print, read_back_double_fold);
  auto const rebuilt = [](failure_pattern p) {
    return unless(double_fold, unless(out_of_range, std::move(p)));
  };
  static const std::vector<failure_class<b>> classes{
      // a huge argument of sin, cos or tan folds by the platform's libm
      {"#772 policy, double fold", double_fold, &b::double_fold, false,
       platform_fold},
      {"#772 policy, out of range", unless(double_fold, out_of_range),
       &b::range},
      {"#649", parser_reads_no_tensor_product, &b::no_tensor_parse},
      {"#662", other(zero_is_not_read_back), &b::zero},
      {"#647", other(nested_power), &b::nested_power},
      {"#701",
       rebuilt(unless(parser_reads_no_tensor_product,
                      unless(zero_base_or_divisor, negated_sum))),
       &b::negated_sum},
      {"#554, remainder",
       [](failure const &f) { return two_forms::of(f).has_value(); }, &b::rest,
       true}};
  return classes;
}

// The classes with a budget in the domain.
template <class Budgets>
void add_gaps(budget_table &t, std::string const &domain,
              std::string const &property,
              std::vector<failure_class<Budgets>> const &classes,
              Budgets const &n) {
  for (auto const &c : classes)
    if (auto const count = n.*c.budget)
      t.allow(domain, property,
              {c.issue, c.explains, *count, c.reads_reduced, c.remainder,
               c.uncounted});
}

// The gaps of the canonical form: bracketing, and reading an expression back
// from its print. Operand order has none.
void add_form_gaps(budget_table &t) {
  for (auto const &c : form_table()) {
    add_gaps(t, c.domain, "grouping_independent", grouping_classes(),
             c.grouping);
    add_gaps(t, c.domain, "reconstruction_is_fixed_point (print)",
             round_trip_classes(), c.print);
    add_gaps(t, c.domain, "reconstruction_is_fixed_point (==)",
             round_trip_classes(), c.equal);
  }
}

// The known gaps on the fixed seed. Counts are those of the full sweep.
budget_table const &budgets() {
  static const budget_table table = [] {
    budget_table t;
    allow_widening(t, sorts::scalar, {11, 191, 324, 0});
    allow_widening(t, sorts::t2s, {0, 2, 6, 0});
    allow_widening(t, sorts::tensor, {0, 1, 77, 0, 0});
    allow_out_of_range(t, sorts::scalar, 0);
    allow_out_of_range(t, sorts::t2s, 0);
    allow_out_of_range(t, sorts::tensor, 0);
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

// The issues of the gaps that explain a failure, or "none".
std::string issues_of(gap_list const &list, classification const &c) {
  if (c.gap)
    return list.gaps[*c.gap].issue;
  std::string out = c.matching.empty() ? "none" : "ambiguous:";
  for (auto const i : c.matching)
    out += (out.back() == ':' ? " " : " + ") + list.gaps[i].issue;
  return out;
}

// Each failure goes to the one known gap that explains it. A gap may hold
// at most its budget; a failure without a gap, or with two, is not allowed.
// On the full fixed-seed sweep a gap below its budget is reported, so the
// budget is lowered. On other seeds (fixed_seed == false) only failures
// without exactly one gap count.
void expect_within_budgets(sweep_report const &report,
                           std::string const &domain,
                           recipe_shrinker const &shrinker, bool fixed_seed) {
  EXPECT_TRUE(report.construction_failures.empty())
      << domain << ": construction throws for "
      << report.construction_failures.size() << " recipes, first:\n"
      << describe(report.construction_failures, shrinker, nullptr);
  for (auto const &o : report.outcomes) {
    auto const &list = budgets().gaps(domain, o.checked->name());
    auto const &gaps = list.gaps;
    std::vector<std::vector<failure>> explained(gaps.size());
    std::vector<failure> unexplained, ambiguous;
    std::string ambiguous_classes;
    bool const reduce = std::ranges::any_of(gaps, &known_gap::reads_reduced);
    for (auto const &f : o.failures) {
      auto const reduced =
          reduce ? shrinker.shrink_same_failure(f, *o.checked) : f;
      auto const c = classify(list, f, reduced);
      // A failure that was reduced to be filed is shown as it was filed.
      if (c.gap)
        explained[*c.gap].push_back(reduced);
      else if (c.ambiguous()) {
        ambiguous.push_back(reduced);
        ambiguous_classes += "    " + issues_of(list, c) + "\n";
      } else
        unexplained.push_back(reduced);
      if (options().list_classes && !gaps.empty())
        std::cout << "[ sweep    ] class | " << domain << " "
                  << o.checked->name() << " | " << issues_of(list, c) << " | "
                  << f.recipe.to_string() << " | " << reduced.recipe.to_string()
                  << " | " << f.detail.substr(0, f.detail.find('\n')) << "\n";
    }
    auto const where = domain + ": " + o.checked->name();
    auto const *shown_by = reduce ? nullptr : o.checked;
    EXPECT_TRUE(unexplained.empty())
        << where << " fails for " << unexplained.size() << " of "
        << report.recipes << " recipes outside the known gaps; reduced:\n"
        << describe(unexplained, shrinker, shown_by);
    EXPECT_TRUE(ambiguous.empty())
        << where << " fails for " << ambiguous.size()
        << " recipes that more than one known gap explains:\n"
        << ambiguous_classes << "  reduced:\n"
        << describe(ambiguous, shrinker, shown_by);
    for (std::size_t g = 0; fixed_seed && g < gaps.size(); ++g) {
      auto const count = gaps[g].count(explained[g]);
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
  run_sweep(d, {&d.value, &d.domain, &derivative, &d.hash, &d.no_zero}, 50000);
}

TEST(ValueSweep, TensorToScalar) {
  domain_setup<tensor_to_scalar_expression> d;
  derivative_agrees const derivative{d.env, "A"};
  run_sweep(d, {&d.value, &d.domain, &derivative, &d.hash, &d.no_zero}, 5000);
}

TEST(ValueSweep, Tensor) {
  domain_setup<tensor_expression> d;
  derivative_agrees const derivative{d.env, "A"};
  run_sweep(d, {&d.value, &d.domain, &derivative, &d.hash, &d.no_zero}, 5000);
}

// The canonical form: operand order and bracketing on every seed, reading
// an expression back from its print on the fixed seed and with the parser.
template <class Expression> void run_form_sweep(long count) {
  domain_setup<Expression> d;
  run_sweep(d, {&d.order, &d.grouping}, count);
#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
  same_print const by_print;
  same_expression const by_equality;
  reconstruction_is_fixed_point const reprint{d.env, by_print};
  reconstruction_is_fixed_point const reread{d.env, by_equality};
  run_sweep(d, {&reprint, &reread}, count, false);
#endif
}

TEST(FormSweep, Scalar) { run_form_sweep<scalar_expression>(50000); }

TEST(FormSweep, TensorToScalar) {
  run_form_sweep<tensor_to_scalar_expression>(5000);
}

TEST(FormSweep, Tensor) { run_form_sweep<tensor_expression>(5000); }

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
  // A scalar that folds to 0.0 makes the zero tensor, which has no inverse.
  r const k4{"k4", {}}, b{"B", {}}, tiny{"pow", {r{"1e-200", {}}, k4}};
  EXPECT_TRUE(d.construction.may_throw({"inv", {r{"mul", {b, tiny}}}}));
  EXPECT_FALSE(d.construction.may_throw(
      {"inv", {r{"mul", {b, r{"pow", {r{"2.0", {}}, k4}}}}}}));
  // Past the double range the determinant still tells singular from not.
  r const huge_a{"mul", {r{"1e200", {}}, a}};
  EXPECT_TRUE(d.construction.may_throw({"inv", {r{"skew", {huge_a}}}}));
  EXPECT_FALSE(d.construction.may_throw({"inv", {huge_a}}));
  EXPECT_FALSE(
      d.construction.may_throw({"inv", {r{"mul", {r{"1e300", {}}, huge_a}}}}));
  r const zero_b{"sub", {b, b}};
  // A factor without a real value: the throw hides none.
  r const no_value{"pow", {r{"-0.5", {}}, r{"1e-300", {}}}};
  EXPECT_TRUE(
      d.construction.may_throw({"inv", {r{"mul", {no_value, zero_b}}}}));
  // A NaN that only moderation makes: log(2.0-3) for log(1e300-3).
  r const real_log{"log", {r{"sub", {r{"1e300", {}}, r{"3", {}}}}}};
  r const huge_300{"mul", {r{"1e300", {}}, r{"mul", {r{"1e300", {}}, a}}}};
  EXPECT_FALSE(
      d.construction.may_throw({"inv", {r{"mul", {real_log, huge_300}}}}));
  // 0*inf leaves no number; with moderate doubles it is the zero matrix.
  r const inf{"pow", {r{"p", {}}, r{"1e300", {}}}};
  r const zero{"sub", {a, a}};
  EXPECT_TRUE(d.construction.may_throw({"inv", {r{"mul", {zero, inf}}}}));
  // vol(dev(A)) is the zero matrix, although it is computed as 1e-17.
  EXPECT_TRUE(d.construction.may_throw({"inv", {r{"vol", {r{"dev", {a}}}}}}));
}

// The gap of the table that takes a widening, as the sweep files it.
std::string widening_gap_of(failure const &f) {
  auto const &list = budgets().gaps(sorts::scalar, "domain_not_widened");
  auto const c = classify(list, f, f);
  return c.gap ? list.gaps[*c.gap].issue : "";
}

// The same for the widening the library shows for a recipe; empty when it
// shows none.
std::string widening_gap_of(expression_recipe const &recipe) {
  domain_setup<scalar_expression> d;
  auto const v = checked(d.domain, recipe, d.builder.interpret(recipe));
  return v.holds ? "" : widening_gap_of(failure::of(recipe, v));
}

// A library that builds every recipe to the exact 0.
class builds_zeros final : public operand_identity {
public:
  [[nodiscard]] int relation(expression_recipe const &,
                             expression_recipe const &b) const override {
    return b.op == "0" ? 1 : 0;
  }

  [[nodiscard]] components built_value(expression_recipe const &,
                                       sample_point const &) const override {
    return {0.0};
  }

  [[nodiscard]] bool admits_zero(expression_recipe const &) const override {
    return false;
  }
};

// A library that builds every recipe to an infinity.
class builds_infinities final : public operand_identity {
public:
  [[nodiscard]] int relation(expression_recipe const &,
                             expression_recipe const &) const override {
    return 0;
  }

  [[nodiscard]] components built_value(expression_recipe const &,
                                       sample_point const &) const override {
    return {std::numeric_limits<double>::infinity()};
  }

  [[nodiscard]] bool admits_zero(expression_recipe const &) const override {
    return false;
  }
};

expression_recipe recipe_of(std::string const &text) {
  std::size_t at = 0;
  return parse_recipe(text, at);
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
        r{"exp", {r{"log", {zero}}}},
        r{"div", {two, r{"atanh", {r{"-1", {}}}}}}})
    EXPECT_EQ(widening_gap_of(crossing), "#684") << crossing.to_string();
  // The sign of a number over zero is built to the pole itself, so the
  // crossing is read from the built infinity, not from sign(inf) = 1.
  auto const atan_sign_of = [](r const &numerator, r const &divisor) {
    return r{"atan", {r{"sign", {r{"div", {numerator, divisor}}}}}};
  };
  for (auto const &crossing :
       {atan_sign_of(r{"-0.5", {}}, zero), atan_sign_of(r{"-1", {}}, zero),
        atan_sign_of(r{"2", {}}, real_zero)})
    EXPECT_EQ(widening_gap_of(crossing), "#684") << crossing.to_string();
  // The sign of a quotient is read off its operands: sign(-1/log(0)) is
  // -1/sign(-inf) = 1 as built, sign(0) as written.
  auto const sign_of = [](r const &numerator, r const &divisor) {
    return r{"sign", {r{"div", {numerator, divisor}}}};
  };
  r const negative_one{"-1", {}};
  for (auto const &crossing :
       {sign_of(negative_one, r{"log", {zero}}),
        sign_of(r{"-0.5", {}}, r{"pow", {zero, r{"k-1/2", {}}}}),
        sign_of(r{"-2", {}}, r{"atanh", {negative_one}}),
        sign_of(r{"div", {r{"-2", {}}, r{"1e300", {}}}},
                r{"atanh", {negative_one}})})
    EXPECT_EQ(widening_gap_of(crossing), "#684") << crossing.to_string();
  // Only a node without a value is read as built: were everything built
  // to an infinity, atan(x) would still be its own value.
  recipe_facts const all_poles{make_shadow_operations(),
                               make_plain_operations(),
                               make_sample_points(),
                               {},
                               std::make_unique<builds_infinities>()};
  r const atan_x{"atan", {x}};
  auto const every = [](expression_recipe const &) { return true; };
  auto const none = [](expression_recipe const &) { return false; };
  EXPECT_EQ(all_poles.plain_value_as_built(atan_x, 0, every),
            all_poles.plain_value(atan_x, 0));
  EXPECT_TRUE(std::isinf(
      all_poles.plain_value_as_built({"add", {x, no_value}}, 0, every)[0]));
  // Only a node that holds a pole is read as built.
  EXPECT_FALSE(std::isinf(
      all_poles.plain_value_as_built({"add", {x, no_value}}, 0, none)[0]));
  for (auto const &crossing : {r{"atan", {r{"pow", {zero, y}}}},
                               r{"div", {r{"3", {}}, r{"pow", {zero, x}}}}})
    EXPECT_EQ(widening_gap_of(crossing), "#684, pow(0, symbol)")
        << crossing.to_string();

  // A zero, or a sum that cancels, drops the other operand: the named
  // exception.
  for (auto const &kept :
       {r{"mul", {no_value, zero}}, r{"div", {zero, zero}},
        r{"add", {log_x, r{"sub", {r{"-2", {}}, log_x}}}},
        r{"sub", {r{"pow", {y, r{"1/3", {}}}}, r{"pow", {y, r{"k1/3", {}}}}}},
        r{"sub", {r{"pow", {x, r{"1/2", {}}}}, r{"pow", {x, r{"k1/2", {}}}}}},
        r{"sub", {r{"sqrt", {x}}, r{"pow", {x, r{"1/2", {}}}}}},
        r{"sub",
          {r{"pow", {r{"sqrt", {y}}, r{"k-1", {}}}},
           r{"add", {r{"-2", {}}, r{"pow", {y, r{"k-1/2", {}}}}}}}},
        r{"sub",
          {r{"div", {r{"-1", {}}, zero}},
           r{"sign", {r{"div", {r{"-0.5", {}}, zero}}}}}},
        r{"add", {no_value, r{"asin", {r{"2", {}}}}}}})
    EXPECT_EQ(widening_gap_of(kept), dropped_operand_class) << kept.to_string();
  // So does a tensor term that cancels, spelled alike or not: log(-1*A) is
  // log(-A), and log(log(B)) has a value where log(B) is positive definite.
  for (auto const *text :
       {"sub(log(mul(-1, A)), log(neg(A)))", "sub(log(log(B)), log(log(B)))"})
    EXPECT_EQ(widening_gap_of(recipe_of(text)), dropped_operand_class) << text;
  // Not operands that agree at the point only: abs(x) is x where x > 0.
  for (auto const *text : {"sub(log(mul(abs(x), A)), log(mul(x, A)))",
                           "sub(sqrt(mul(abs(x), B)), sqrt(mul(x, B)))",
                           "sub(log(mul(sign(x), A)), log(A))"})
    EXPECT_EQ(
        widening_gap_of(failure{recipe_of(text), "", 0, components(9, 0.0)}),
        "")
        << text;
  EXPECT_EQ(widening_gap_of(failure{
                recipe_of("sub(acosh(mul(1/3, abs(x))), acosh(mul(1/3, x)))"),
                "",
                0,
                {0.0}}),
            "");
  // An operand that the value does not depend on, or only by its sign.
  for (auto const &dropped :
       {r{"pow", {no_value, r{"sub", {y, y}}}},
        r{"pow", {r{"sign", {r{"p", {}}}}, no_value}},
        r{"sign", {r{"neg", {r{"atanh", {r{"p", {}}}}}}}},
        r{"acos", {r{"sign", {r{"neg", {r{"atanh", {r{"p", {}}}}}}}}}},
        r{"acosh", {r{"cos", {r{"div", {r{"0.0", {}}, r{"0.0", {}}}}}}}}})
    EXPECT_EQ(widening_gap_of(dropped), dropped_operand_class)
        << dropped.to_string();

  // A number out of the double range is no zero: 1e-200/0 is a pole.
  r const tiny{"1e-200", {}};
  r const one_tiny_over_zero{"div", {tiny, zero}};
  for (auto const &pole :
       {r{"atan", {one_tiny_over_zero}},
        r{"div", {r{"-0.5", {}}, r{"div", {r{"1e-300", {}}, zero}}}},
        r{"pow",
          {r{"p", {}}, r{"tanh", {r{"div", {r{"1e-300", {}}, real_zero}}}}}},
        r{"pow", {r{"pow", {r{"2", {}}, x}}, one_tiny_over_zero}}})
    EXPECT_EQ(widening_gap_of(pole), "#684") << pole.to_string();
  // Nor is its product with an ordinary number.
  for (auto const *text :
       {"atan(div(mul(2, 1e-200), 0))", "atan(div(mul(1e-200, x), 0))",
        "div(-0.5, div(mul(1/2, 1e-300), 0))",
        "pow(pow(2, x), div(mul(3, 1e-200), 0))",
        "atan(div(mul(2.0, 1e-200), 0.0))"})
    EXPECT_EQ(widening_gap_of(recipe_of(text)), "#684") << text;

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
  // A sign read off an operand without a value drops it, with the sign the
  // operand would have: of one sign the fills give one value. exp(e) is
  // positive; e itself may be 0, where the sign is 0.
  r const positive{"exp", {no_value}};
  EXPECT_TRUE(w.dropped_operand()(at_first_point({"sign", {positive}}, 1)));
  EXPECT_TRUE(w.dropped_operand()(
      at_first_point({"sign", {r{"neg", {positive}}}}, -1)));
  EXPECT_FALSE(w.dropped_operand()(at_first_point({"sign", {no_value}}, 1)));
  EXPECT_FALSE(w.dropped_operand()(at_first_point({"sign", {no_value}}, 0.5)));
  EXPECT_FALSE(w.dropped_operand()(at_first_point({"add", {no_value, x}}, 1)));
  // No other widening is the named exception: an inverse pair, a pole that
  // two reciprocals cross and powers of a negative base that merge give a
  // value that follows the operand, and a quotient e/e drops a pole.
  r const reciprocal{"pow", {zero, r{"k-1", {}}}};
  for (auto const &other :
       {failure{r{"exp", {log_x}}, "", 1, {-0.4}},
        at_first_point({"sin", {r{"asin", {r{"2", {}}}}}}, 2),
        at_first_point({"pow", {reciprocal, r{"k-1", {}}}}, 0),
        at_first_point({"exp", {no_value}}, 1),
        at_first_point({"mul", {no_value, no_value}}, 1),
        // an inverse pair under a sign or under a tiny factor
        at_first_point({"sign", {r{"sin", {r{"asin", {r{"2", {}}}}}}}}, 1),
        failure{
            r{"mul", {tiny, r{"cos", {r{"acos", {x}}}}}}, "", 2, {-1.7e-200}}})
    EXPECT_FALSE(w.dropped_operand()(other)) << other.recipe.to_string();
  // An operand whose facts admit 0 is also filled with 0: sign(acosh(y))
  // is 0 at y = 1, so a sign of 1 read off acosh(y) >= 0 is no such fold.
  // exp(log(x)) is positive, so it gets no zero fill.
  EXPECT_FALSE(
      w.dropped_operand()(at_first_point({"sign", {r{"acosh", {y}}}}, 1)));
  EXPECT_FALSE(
      w.dropped_operand()(failure{r{"sign", {r{"sqrt", {x}}}}, "", 1, {1}}));
  EXPECT_TRUE(
      w.dropped_operand()(failure{r{"sign", {r{"exp", {log_x}}}}, "", 1, {1}}));
  // A factor built to the exact 0 is a zero, though not in plain arithmetic.
  r const built_zero{"cos", {r{"acos", {zero}}}};
  EXPECT_TRUE(w.dropped_operand()(
      at_first_point({"mul", {built_zero, r{"asin", {two}}}}, 0)));
  EXPECT_TRUE(w.dropped_operand()(
      failure{r{"div", {built_zero, r{"atanh", {x}}}}, "", 2, {0}}));
  // A tiny double is no such zero, even were the library to build it to 0.
  recipe_facts const all_zeros{
      make_shadow_operations(), make_plain_operations(), make_sample_points(),
      odd_functions(), std::make_unique<builds_zeros>()};
  widening_classes const flushed{all_zeros};
  r const tiny_factor{"atan", {r{"div", {x, r{"1e200", {}}}}}};
  r const one_factor{"cos", {r{"pow", {zero, r{"k-2", {}}}}}};
  EXPECT_FALSE(flushed.dropped_operand()(
      at_first_point({"mul", {tiny_factor, one_factor}}, 0)));
  // The folded recipe must have the value that was observed.
  EXPECT_TRUE(w.dropped_operand()(at_first_point({"div", {zero, zero}}, 0)));
  EXPECT_FALSE(w.dropped_operand()(at_first_point({"div", {zero, zero}}, 3)));

  // x is positive at the first point and negative at the second.
  EXPECT_TRUE(w.inverse_pair()(failure{r{"exp", {log_x}}, "", 1, {-0.4}}));
  EXPECT_FALSE(w.inverse_pair()(at_first_point({"sign", {no_value}}, 1)));
  EXPECT_FALSE(
      w.inverse_pair()(at_first_point({"exp", {r{"log", {zero}}}}, 0)));
  // sign(-1/log(0)) is 0 as written and 1 = -1/sign(-inf) as built, which
  // crosses the pole; no other value does.
  r const plus_zero{"div", {r{"-1", {}}, r{"log", {zero}}}};
  EXPECT_EQ(widening_gap_of(at_first_point({"sign", {plus_zero}}, 1)), "#684");
  EXPECT_EQ(widening_gap_of(at_first_point({"sign", {plus_zero}}, 0.5)), "");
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

  // 1/3 - 0.5 is rounded, so the sum is a residue and no zero base; with
  // exact leaves it is the pole pow(0,-2).
  r const third{"1/3", {}}, half{"1/2", {}};
  r const residue{"add",
                  {r{"add", {third, r{"-0.5", {}}}}, r{"sub", {half, third}}}};
  EXPECT_EQ(widening_gap_of(r{"pow", {residue, r{"k-2", {}}}}),
            "#772 policy, double fold");
  EXPECT_TRUE(widened_by_a_double_fold(at_first_point(
      {"mul", {r{"atan", {r{"-1", {}}}}, r{"pow", {residue, r{"k-2", {}}}}}},
      0)));
  // No double leaf, or no value to lose.
  EXPECT_FALSE(widened_by_a_double_fold(
      at_first_point({"div", {two, r{"sub", {half, half}}}}, 0)));
  EXPECT_FALSE(
      widened_by_a_double_fold(at_first_point({"div", {two, real_zero}}, 0)));
  // A residue beside a dropped pair of poles: exact leaves keep the value.
  r const minus_pole{"div", {r{"-1", {}}, zero}};
  EXPECT_FALSE(widened_by_a_double_fold(at_first_point(
      {"add", {r{"sub", {minus_pole, minus_pole}}, residue}}, 0)));
  // The pole that exact leaves restore does not hide another widening
  // beside it: a crossing or a dropped pair of poles keeps its value.
  r const rounded_pole{"pow", {residue, r{"k-2", {}}}};
  r const sign_of_pole{"sign", {r{"div", {r{"-0.5", {}}, zero}}}};
  r const crossing{"atan", {r{"div", {r{"3", {}}, zero}}}};
  for (auto const &mix :
       {r{"mul", {r{"atan", {sign_of_pole}}, rounded_pole}},
        r{"mul", {crossing, rounded_pole}}, r{"add", {crossing, rounded_pole}},
        r{"add", {r{"sub", {minus_pole, minus_pole}}, rounded_pole}}})
    EXPECT_FALSE(widened_by_a_double_fold(at_first_point(mix, 0)))
        << mix.to_string();
  // -1/0 and sign(-0.5/0) are one term, but their sum keeps it.
  EXPECT_FALSE(w.dropped_operand()(
      at_first_point({"add", {minus_pole, sign_of_pole}}, 0)));
  // A value that no fill gives is not the dropped operand's.
  EXPECT_FALSE(w.dropped_operand()(
      at_first_point({"add", {two, r{"sub", {no_value, no_value}}}}, 3)));
  EXPECT_TRUE(w.dropped_operand()(
      at_first_point({"add", {two, r{"sub", {no_value, no_value}}}}, 2)));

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

// The class the sweep files the widening of a recipe under, reduced as the
// sweep reduces it; "holds" when the library shows none.
template <class Expression>
std::string pinned_class(std::string const &domain, std::string const &text) {
  domain_setup<Expression> d;
  auto const recipe = recipe_of(text);
  auto const v = checked(d.domain, recipe, d.builder.interpret(recipe));
  if (v.holds)
    return "holds";
  recipe_shrinker const shrinker{d.builder, d.sorts};
  auto const f = failure::of(recipe, v);
  auto const &list = budgets().gaps(domain, "domain_not_widened");
  return issues_of(
      list, classify(list, f, shrinker.shrink_same_failure(f, d.domain)));
}

// Documented results, each as the sweep found it and as it reduces: powers of
// a zero base merge to a pole, multiples of one pole cancel, and a factor
// built to the exact 0 drops a tensor.
TEST(ValueSweep, DocumentedResultsAreClassified) {
  for (auto const *text : {"atan(div(pow(0, k1/3), mul(1e-200, 0)))",
                           "atan(div(pow(0, k1/3), 0))"})
    EXPECT_EQ(pinned_class<scalar_expression>(sorts::scalar, text), "#684")
        << text;
  for (auto const *text : {"pow(add(div(2.0, 0), div(-2, 0)), k3)",
                           "add(div(2.0, 0), div(-2, 0))"})
    EXPECT_EQ(pinned_class<scalar_expression>(sorts::scalar, text),
              dropped_operand_class)
        << text;
  for (auto const *text :
       {"mul(cos(acos(0)), log(mul(-2, B)))", "mul(cos(acos(0)), log(B))"})
    EXPECT_EQ(pinned_class<tensor_expression>(sorts::tensor, text),
              dropped_operand_class)
        << text;
}

// Near the documented results, a value the library must not give stays a
// widening of no class.
TEST(ValueSweep, NearTheDocumentedResultsAWideningStillFails) {
  auto const &w = widening();
  auto const failed = [](char const *text, components const &observed) {
    return failure{recipe_of(text), "", 0, observed};
  };
  auto const crosses = [&](char const *text, double observed) {
    return w.infinite_intermediate()(failed(text, {observed}));
  };
  auto const drops = [&](char const *text, components const &observed) {
    return w.dropped_operand()(failed(text, observed));
  };
  // pow(0,1/3)/0 is the pole: atan of it is pi/2 and no other value
  double const half_pi = std::atan(HUGE_VAL);
  EXPECT_TRUE(crosses("atan(div(pow(0, k1/3), 0))", half_pi));
  EXPECT_FALSE(crosses("atan(div(pow(0, k1/3), 0))", 1.0));
  EXPECT_FALSE(drops("atan(div(pow(0, k1/3), 0))", {1.0}));
  // numbers that do not sum to a negative value merge to no pole
  EXPECT_FALSE(crosses("atan(div(pow(0, k2), 0))", half_pi));
  EXPECT_FALSE(crosses("atan(div(pow(0, k1/3), pow(0, k1/3)))", half_pi));
  // multiples of one pole cancel only where their numbers do
  EXPECT_TRUE(drops("add(div(2.0, 0), div(-2, 0))", {0.0}));
  EXPECT_FALSE(drops("add(div(2.0, 0), div(-2, 0))", {1.0}));
  EXPECT_FALSE(drops("add(div(2.0, 0), div(-0.5, 0))", {0.0}));
  EXPECT_FALSE(drops("add(div(2.0, 0), mul(-2, log(0)))", {0.0}));
  // cos(acos(1/3)) is no zero, and a zero factor leaves no other value
  components const zero(9, 0.0), one(9, 1.0);
  EXPECT_TRUE(drops("mul(cos(acos(0)), log(B))", zero));
  EXPECT_FALSE(drops("mul(cos(acos(0)), log(B))", one));
  EXPECT_FALSE(drops("mul(cos(acos(1/3)), log(B))", zero));
}

// A list of classes that overlap files a failure under none of them; the
// remainder takes only what no other class explains; a ranked list gives a
// failure to the first class that explains it.
TEST(FormSweep, AFailureOfTwoClassesIsAmbiguous) {
  auto const is = [](char const *text) {
    return [text](failure const &f) { return has(f.detail, text); };
  };
  gap_list list{
      {{"a", is("a"), 1}, {"b", is("b"), 1}, {"rest", any, 1, false, true}}};
  auto const of = [&](char const *detail) {
    failure const f{{"x", {}}, detail};
    return issues_of(list, classify(list, f, f));
  };
  EXPECT_EQ(of("a"), "a");
  EXPECT_EQ(of("ab"), "ambiguous: a + b");
  EXPECT_EQ(of("c"), "rest");
  list.ranked = true;
  EXPECT_EQ(of("ab"), "a");
  list.gaps.pop_back();
  EXPECT_EQ(of("c"), "none");
}

// A double fold of a huge argument of sin, cos or tan is explained but not
// counted: libm differs in the last bit there.
TEST(FormSweep, APlatformFoldIsNotCounted) {
  auto const of = [](char const *text) { return failure{recipe_of(text), ""}; };
  known_gap const gap{"fold", any, 0, false, false, platform_fold};
  EXPECT_EQ(gap.count({of("mul(tan(1e300), atan(1e200))"),
                       of("cos(add(2, mul(1e200, x)))")}),
            0);
  EXPECT_EQ(gap.count({of("sinh(1e300)"), of("tan(1e-300)"),
                       of("add(sin(x), 1e300)")}),
            3);
}

// The class the sweep files a failure under: an issue, "none" or the
// classes that overlap on it.
std::string class_of(std::string const &domain, std::string const &property,
                     expression_recipe const &recipe, std::string detail) {
  auto const &list = budgets().gaps(domain, property);
  failure const f{recipe, std::move(detail)};
  return issues_of(list, classify(list, f, f));
}

// A zero drops an operand without a value also where out-of-range numbers
// hide it: a coefficient or the exponents of a merged power underflow to the
// zero, or the numbers are too large to compare. That is the named exception
// too.
TEST(ValueSweep, AZeroDropsAnOperandBehindOutOfRangeNumbers) {
  for (auto const *text :
       {"pow(mul(1e-200, asin(x)), k3)", "pow(1e-300, mul(0.0, log(x)))",
        "sub(1e200, mul(acosh(x), 0.0))", "pow(mul(1e200, acosh(y)), k-2)",
        "pow(div(1e-200, 0.0), k2)",
        "pow(pow(pow(0, y), 1e-300), mul(-1, neg(1e-200)))"})
    EXPECT_EQ(widening_gap_of(recipe_of(text)), dropped_operand_class) << text;
  // Not an operand that only the moderate doubles leave without a value.
  EXPECT_FALSE(dropped_behind_range(
      failure{recipe_of("mul(0.0, log(sub(1e300, p)))"), "", 0, {0}}));
  // Not where the operand has a value: there is nothing to drop.
  auto const kept = recipe_of("pow(mul(1e-200, asin(x)), k3)");
  EXPECT_FALSE(dropped_behind_range(failure{kept, "", 0, {0}}));
  EXPECT_FALSE(dropped_behind_range(
      failure{recipe_of("pow(mul(1e-200, x), k3)"), "", 0, {0}}));
  EXPECT_FALSE(dropped_behind_range(
      failure{kept, "throws: parse error", std::nullopt, {}}));
  // A power of a power is one power only where the library merges them.
  auto const &zeros = library_zeros();
  EXPECT_EQ(zeros(recipe_of("pow(pow(pow(0, y), 1e-300), 1e-200)")),
            recipe_of("pow(pow(0, y), 0.0)"));
  auto const apart = recipe_of("pow(pow(log(x), 1e-300), 1e-200)");
  EXPECT_EQ(zeros(apart), apart);
}

// The print check behind no_zero_product: a zero number times or over
// something and a zero tensor beside a factor or as an operand, but not a
// number that only ends in 0, the NaN tensor or the zero tensor alone.
TEST(ValueSweep, AZeroProductShowsInThePrint) {
  for (auto const *text :
       {"0*log(x)", "0.0*log(x)", "0/x", "y+0*log(x)", "sin(0*tan(x))",
        "-0*sqrt(-2)", "log(x)*zero_tensor(3,2)", "zero_tensor(3,2)/x",
        "zero_tensor(3,2)*log(tr(A))", "0*inv(A)",
        "outer(zero_tensor(3,2), {1, 2}, inv(A), {3, 4})",
        "A+nan*zero_tensor(3,2)*x", "x*nan*zero_tensor(3,2)*y"})
    EXPECT_TRUE(shows_zero_product(text)) << text;
  for (auto const *text :
       {"0", "0.0", "10*x", "2.0*x", "1e-200*y", "pow(x,0)*y", "x/0", "x/0/y",
        "2/0.0*A", "pow(0,-1)*x", "x0*y", "0.5*x", "zero_tensor(3,2)",
        "nan*zero_tensor(3,2)", "exp(zero_tensor(3,2))",
        "A+nan*zero_tensor(3,2)", "tr(exp(zero_tensor(3,2)))*A"})
    EXPECT_FALSE(shows_zero_product(text)) << text;
}

// Each bracketing class takes its known example and no other class does.
// The examples are failures of the sweep as it printed them, except those
// marked as written by hand to the shape of their issue.
TEST(FormSweep, GroupingClassesTellTheCausesApart) {
  struct example {
    std::string domain, issue, recipe, detail;
  };
  std::string const fold = "#772 policy, double fold";
  std::vector<example> const examples{
      // Exact leaves remove the difference: the numbers differ in value,
      // in kind, or in the shape of the print.
      {sorts::scalar, fold, "cosh(add(add(2, 2.0), 1/3))",
       "cosh(4.333333333333333) against cosh(4.333333333333334) from "
       "cosh(add(2, add(2.0, 1/3)))"},
      {sorts::scalar, fold, "mul(mul(mul(1/2, 2), n), -0.5)",
       "-0.5*n against -(1/2)*n from mul(1/2, mul(mul(2, n), -0.5))"},
      {sorts::scalar, fold, "pow(cos(mul(3, -1)), mul(1/2, mul(-2, -0.5)))",
       "sqrt(cos(3)) against pow(cos(3),0.5) from "
       "pow(cos(mul(3, -1)), mul(mul(1/2, -2), -0.5))"},
      // A cancellation next to a pole.
      {sorts::scalar, fold, "pow(add(add(1/3, -0.5), sub(1/2, 1/3)), k-2)",
       "1.298074214633707e+33 against 3.2451855365842673e+32 from "
       "pow(add(1/3, add(-0.5, sub(1/2, 1/3))), k-2)"},
      {sorts::tensor, fold, "mul(mul(mul(1/3, 2.0), -0.5), mul(y, add(B, A)))",
       "-0.3333333333333333*y*(A+B) against -(1/3)*y*(A+B) from mul(1/3, "
       "mul(mul(2.0, -0.5), mul(y, add(B, A))))"},
      // A zero divisor stays; only the kind of the fold differs.
      {sorts::scalar, fold,
       "add(abs(mul(-1, p)), mul(mul(2, 2.0), div(-0.5, 0.0)))",
       "-2.0/0.0+p against -2/0.0+p from add(abs(mul(-1, p)), mul(2, "
       "mul(2.0, div(-0.5, 0.0))))"},
      // A zero that exact leaves fold away is a double fold.
      {sorts::scalar, fold, "mul(tan(0.0), mul(pow(-2, k3/2), 0))",
       "0.0*0*pow(-2,3/2) against 0*0.0*pow(-2,3/2) from "
       "mul(mul(tan(0.0), pow(-2, k3/2)), 0)"},
      {sorts::tensor, "#709", "add(vol(mul(x, B)), add(vol(B), dev(B)))",
       "sym(B)+x*vol(B) against (1+x)*vol(B)+dev(B) from "
       "add(add(vol(mul(x, B)), vol(B)), dev(B))"},
      {sorts::tensor, "#709", "add(add(vol(A), dev(A)), sub(A, vol(A)))",
       "A+sym(A)-vol(A) against A+dev(A) from "
       "add(vol(A), add(dev(A), sub(A, vol(A))))"},
      {sorts::scalar, "#683, sign and abs",
       "mul(neg(x), mul(sign(x), pow(x, k-2)))",
       "-sign(x)/x against -abs(x)/pow(x,2) from mul(mul(neg(x), sign(x)), "
       "pow(x, k-2))"},
      // Written by hand.
      {sorts::scalar, "#701", "mul(mul(-1, sub(mul(2, x), y)), p)",
       "-(2*x-y)*p against (y-2*x)*p from mul(-1, mul(sub(mul(2, x), y), p))"},
      {sorts::tensor, "#731", "mul(mul(mul(2, A), 2), A)",
       "pow(2*A,2) against 4*pow(A,2) from mul(mul(2, A), mul(2, A))"},
      {sorts::tensor, "#554, powers of one base", "mul(mul(A, A), A)",
       "A*pow(A,2) against pow(A,2)*A from mul(A, mul(A, A))"},
      {sorts::t2s, "#554, zero coefficient", "mul(mul(0, norm(A)), x)",
       "0*norm(A) against 0 from mul(0, mul(norm(A), x))"}};
  for (auto const &e : examples)
    EXPECT_EQ(class_of(e.domain, "grouping_independent", recipe_of(e.recipe),
                       e.detail),
              e.issue)
        << e.detail;
}

// The scope of "#772 policy, out of range" is read off the recipe: a double
// past [1e-150, 1e150] as written, or as a product or power with a double
// folds to.
TEST(ValueSweep, OutOfRangeScopeIsReadOffTheRecipe) {
  for (auto const *text :
       {"1e200", "mul(1e-300, x)", "sub(1e200, 1e200)", "log(sub(1e300, p))",
        // 2^6561 and 0.5^6561 as doubles, from moderate numbers
        "mul(pow(2.0, pow(pow(3, k4), k2)), x)",
        "add(x, pow(-0.5, pow(pow(3, k4), k2)))",
        // 2.0 * 3^324, across a symbol
        "mul(2.0, mul(x, pow(pow(3, pow(3, k4)), k4)))"})
    EXPECT_TRUE(out_of_range_scope(recipe_of(text))) << text;
  for (auto const *text :
       {"mul(x, y)", "pow(3, pow(3, k4))", "pow(1/3, pow(3, k4))",
        "mul(pow(3, pow(3, k4)), pow(3, pow(3, k4)))", "exp(neg(pow(3, k3)))",
        // poles and zeros are no numbers out of range
        "log(0)", "pow(0, k-1)", "mul(0, pow(3, pow(3, k4)))", "pow(-2, k1/2)",
        "div(2, 0)", "div(2, 0.0)",
        // exact numbers are unbounded: 3^6561, 3^324, (2/3)^1458, 2^729
        "mul(pow(3, pow(pow(3, k4), k2)), x)",
        "add(x, pow(1/2, pow(pow(3, k4), k2)))",
        "mul(pow(3, pow(3, k4)), mul(x, pow(pow(3, pow(3, k4)), k3)))",
        "pow(pow(mul(2, 1/3), pow(3, k3)), mul(2, pow(3, k3)))",
        "exp(pow(2, pow(3, k2)))"})
    EXPECT_FALSE(out_of_range_scope(recipe_of(text))) << text;
}

// A value or derivative in that scope is not compared, whatever it is; the
// counter-examples of the value-explaining arms it replaced are in scope by
// their literals. One without such a number is still checked.
TEST(ValueSweep, OutOfRangeTakesAnyValueInScope) {
  struct example {
    std::string domain, property, recipe, detail, issue;
  };
  auto const at = [](char const *recipe_gives, char const *expression_gives) {
    return std::string{"at point 1: recipe gives ["} + recipe_gives +
           "], expression gives [" + expression_gives + "]";
  };
  std::string const range = "#772 policy, out of range";
  std::vector<example> const examples{
      // A fold out of range: inf*pow(e, 3) is nan where e rounds to 0.
      {sorts::scalar, "value_agrees", "pow(mul(1e200, atan(1e-200)), 3)",
       at("1", "nan"), range},
      // Moderate doubles leave no value here, the scope does not ask.
      {sorts::scalar, "value_agrees", "log(sub(1e300, p))", at("1", "nan"),
       range},
      {sorts::t2s, "value_agrees", "det(mul(1e200, A))", at("0", "nan"), range},
      {sorts::scalar, "derivative_agrees", "atan(mul(1e200, pow(0, k3/2)))",
       "d/dx = nan is not finite at point 0", range},
      // A wrong value next to 1e200 or 1e-200 literals: exempt by scope.
      {sorts::t2s, "value_agrees", "mul(1e-200, mul(1e200, trace(A)))",
       at("1.5", "0"), range},
      {sorts::tensor, "value_agrees", "mul(1e-200, mul(1e200, A))",
       at("1 2 3 4 5 6 7 8 9", "0 0 0 0 0 0 0 0 0"), range},
      {sorts::scalar, "value_agrees", "mul(1e-200, mul(1e200, x))",
       at("1.5", "0"), range},
      {sorts::t2s, "value_agrees", "mul(1e200, trace(A))",
       at("1.5e+200", "1.500003e+200"), range},
      {sorts::t2s, "value_agrees",
       "add(div(mul(1e-200, trace(A)), 1e-200), "
       "mul(pow(1e-200, k2), trace(B)))",
       at("1.5", "0"), range},
      // An O(1) component next to one that carries the 1e200 literal.
      {sorts::tensor, "value_agrees", "add(B, mul(sub(1e200, 1e200), vol(A)))",
       at("1 2 3 4 5 6 7 8 9", "1 3 3 4 5 6 7 8 9"), range},
      {sorts::tensor, "value_agrees", "add(B, mul(sub(1e200, 1e200), skew(A)))",
       at("1 2 3 4 5 6 7 8 9", "2 2 3 4 5 6 7 8 9"), range},
      {sorts::scalar, "value_agrees", "mul(1e-300, mul(1e-300, x))",
       at("0", "0.7"), range},
      {sorts::t2s, "value_agrees", "mul(trace(A), mul(1e-300, 1e-300))",
       at("0", "1.25"), range},
      {sorts::tensor, "value_agrees", "mul(mul(1e-300, 1e-300), A)",
       at("0 0 0 0 0 0 0 0 0", "2 3 4 5 6 7 8 9 10"), range},
      {sorts::scalar, "value_agrees", "mul(1e300, mul(1e300, sub(x, x)))",
       at("nan", "1"), range},
      {sorts::scalar, "derivative_agrees",
       "add(mul(x, y), mul(mul(1e-300, 1e-300), y))",
       "d/dx = 3 " + at("0.7", "3"), range},
      {sorts::t2s, "derivative_agrees",
       "add(trace(A), mul(mul(1e-300, 1e-300), trace(B)))",
       "d/dA = 2*I " + at("1 0 0 0 1 0 0 0 1", "2 0 0 0 2 0 0 0 2"), range},
      {sorts::scalar, "value_agrees",
       "add(exp(neg(pow(3, k3))), mul(1e-200, x))", at("1.9e-12", "0.4"),
       range},
      {sorts::scalar, "value_agrees",
       "add(exp(neg(pow(add(2, 2), k3))), mul(1e-200, x))", at("0", "1"),
       range},
      // A number that moderate numbers fold out of range.
      {sorts::scalar, "value_agrees", "mul(pow(2.0, pow(pow(3, k4), k2)), x)",
       at("inf", "0"), range},
      // Checked: the same wrong values without such a number.
      {sorts::tensor, "value_agrees", "add(B, vol(A))",
       at("1 2 3 4 5 6 7 8 9", "1 3 3 4 5 6 7 8 9"), "none"},
      {sorts::tensor, "value_agrees", "add(B, skew(A))",
       at("1 2 3 4 5 6 7 8 9", "2 2 3 4 5 6 7 8 9"), "none"},
      {sorts::scalar, "value_agrees", "mul(1/2, mul(2, x))", at("1.5", "0"),
       "none"},
      {sorts::scalar, "derivative_agrees",
       "add(mul(x, y), mul(mul(1/2, 1/2), y))", "d/dx = 3 " + at("0.7", "3"),
       "none"},
      {sorts::scalar, "value_agrees", "exp(neg(pow(3, k3)))",
       at("1.9e-12", "0.4"), "none"},
      {sorts::scalar, "value_agrees", "mul(pow(3, pow(3, k4)), x)",
       at("6.6e+38", "0"), "none"},
      {sorts::scalar, "value_agrees", "mul(pow(3, pow(pow(3, k4), k2)), x)",
       at("inf", "0"), "none"},
      {sorts::scalar, "value_agrees",
       "pow(pow(mul(2, 1/3), pow(3, k3)), mul(2, pow(3, k3)))",
       at("1.8e-257", "nan"), "none"},
      // A throw is no value; nor is a widening a value.
      {sorts::scalar, "value_agrees", "pow(mul(1e200, atan(1e-200)), 3)",
       "throws: " + at("1", "nan"), "none"},
      {sorts::scalar, "domain_not_widened", "pow(mul(1e200, atan(1e-200)), 3)",
       at("1", "nan"), "none"}};
  for (auto const &e : examples)
    EXPECT_EQ(class_of(e.domain, e.property, recipe_of(e.recipe), e.detail),
              e.issue)
        << e.domain << " " << e.recipe;
}

// The printed values read back to the doubles they show.
TEST(ValueSweep, FailingValuesPrintInFullPrecision) {
  components const values{1.5e200 * (1 + 2e-6), 0.1, -1.0 / 3};
  std::istringstream in{property_detail::show(values)};
  for (double const v : values) {
    std::string word;
    in >> word;
    EXPECT_EQ(std::strtod(word.c_str(), nullptr), v) << word;
  }
}

// Each round-trip class takes its known example and no other class does;
// the remainder takes a read-back of no class, and a throw is no read-back.
// The examples are failures of the sweep, except those marked as written
// by hand.
TEST(FormSweep, RoundTripClassesTellTheCausesApart) {
  struct example {
    std::string domain, property, issue, recipe, detail;
  };
  std::string const by_print = "reconstruction_is_fixed_point (print)",
                    by_equality = "reconstruction_is_fixed_point (==)";
  std::vector<example> examples{
      // Not read at all, though a divisor is zero.
      {sorts::tensor, by_print, "#649",
       "sub(mul(sqrt(A), norm(A)), mul(div(2, 0.0), mul(1/2, A)))",
       "-A/0.0+norm(A)*sqrt(A) throws: parse error at 1:15: operator '*' is "
       "not defined for this combination of operand types"},
      // A zero of the domain, though it prints alike with a double.
      {sorts::t2s, by_equality, "#662", "acosh(mul(sinh(0.0), norm(A)))",
       "acosh(0.0) is read back as acosh(0.0)"},
      {sorts::t2s, by_equality, "#662", "log(mul(0, norm(A)))",
       "log(0) is read back as log(0)"},
      // Written by hand.
      {sorts::scalar, by_print, "#647", "div(mul(2, 2), pow(pow(y, k-1), k2))",
       "4/pow(pow(y,-1),2) is read back as 4*pow(y,2)"},
      {sorts::scalar, by_print, "#701", "neg(sub(mul(2, x), y))",
       "-(2*x-y) is read back as y-2*x"},
      {sorts::scalar, by_print, "none", "neg(mul(sqrt(-2), 0))",
       "-0*sqrt(-2) throws: parse error at 1:2: unexpected input"},
      {sorts::scalar, by_equality, "#554, remainder",
       "mul(asinh(mul(x, 2)), div(pow(x, -2), sign(x)))",
       "asinh(2*x)/(pow(x,2)*sign(x)) is read back as asinh(2*x)/(x*abs(x))"}};
#ifdef NUMSIM_TENSCAS_PARSER_ENABLED
  // The coefficient underflows to a 0.0 that stays beside the power: exact
  // leaves undo the fold, and no print tells another cause.
  for (auto const &property : {by_print, by_equality})
    examples.push_back({sorts::t2s, property, "#772 policy, double fold",
                        "pow(mul(1e-200, det(B)), k4)",
                        "0.0*pow(det(B),4) is read back as 0.0"});
#endif
  for (auto const &e : examples)
    EXPECT_EQ(class_of(e.domain, e.property, recipe_of(e.recipe), e.detail),
              e.issue)
        << e.detail;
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
  // exp(log(e)) is rare among the functions: the sample has to hold some.
  for (long i = 0; i < 100000 / divisor; ++i) {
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

// The shadow is written by hand, apart from the table: every function of a
// table has an entry there, with a value exactly where the table gives one.
template <class... Entries>
void expect_shadow_guards(detail::function_table<Entries...>) {
  auto const shadow = make_shadow_operations();
  auto const check = [&]<class Entry>() {
    auto const tag = operation_tag<typename Entry::function>();
    auto const *entry = shadow.find(tag, {1});
    ASSERT_NE(entry, nullptr) << tag << " has no shadow entry";
    for (double const u : {-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0}) {
      std::array const operand{shadow_value{{u}, true, true, true, false}};
      EXPECT_EQ((*entry)(operand).defined,
                Entry::values::admit_value(u) && !Entry::poles::at(u))
          << tag << " at " << u;
    }
  };
  (check.template operator()<Entries>(), ...);
}

TEST(ValueSweep, ShadowGuardsEveryFunctionOfTheTables) {
  expect_shadow_guards(scalar_function_table{});
  expect_shadow_guards(tensor_to_scalar_function_table{});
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
} // namespace numsim::tenscas::sweep

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  auto &options = numsim::tenscas::sweep::options();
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
