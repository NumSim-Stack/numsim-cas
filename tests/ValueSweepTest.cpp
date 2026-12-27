// Differential sweep: random recipes are built through the public interface
// and compared with an independent double evaluation of the same recipe.

#include "sweep/library_tables.h"
#include "sweep/number_policy.h"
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
#include <cstdio>
#include <iostream>
#include <map>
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

bool rounded_zero(failure const &f);

struct widening_counts {
  long zero_to_a_symbolic_power, infinite_intermediate, dropped_operand,
      inverse_pair_or_sign, inverse_of_an_infinite_multiple = 0;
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
  allow("#684, inv(inf * A)", w.inverse_of_an_infinite_multiple(),
        n.inverse_of_an_infinite_multiple);
  allow("#629", w.dropped_operand(), n.dropped_operand);
  allow("#607", w.inverse_pair_or_sign(), n.inverse_pair_or_sign);
  // Seen on further seeds only.
  allow("#563", w.overflowing_power(), 0);
  allow("#813, powers of a negative base", w.merged_powers(), 0);
  allow("#772 policy, a zero by rounding", rounded_zero, 0);
}

bool any(failure const &) { return true; }

bool has(std::string const &text, char const *part) {
  return text.find(part) != std::string::npos;
}

// The recipe holds a double leaf, which prints like an integer. A 0.0 leaf
// counts: pow(x,0.0) and cos(0.0) fold to 1.0, which rounds in a sum.
bool has_double_leaf(failure const &f) {
  auto const r = f.recipe.to_string();
  return has(r, "2.0") || has(r, "0.5") || has(r, "0.0");
}

// Policy of #772: doubles fold with rounding, so a zero of the recipe may be
// built as a small number, which is no pole: pow((1/3-0.5)+(1/2-1/3),-2).
// The zero is a divisor, the base of a negative power or the argument of a
// log, and with the library's number in its place plain arithmetic gives
// the observed value, so the residue is what makes the value.
bool rounded_zero(failure const &f) {
  static const domain_setup<scalar_expression> d;
  if (!f.point || !has_double_leaf(f))
    return false;
  auto const point = *f.point;
  auto const &facts = shadow_facts();
  std::map<std::string, components> residues;
  // The number the library builds a zero of the recipe to, as a leaf.
  auto const as_residue = [&](expression_recipe const &r) {
    if (r.is_leaf() || !facts.is_zero(r, point))
      return r;
    try {
      auto const built =
          d.evaluator.evaluate(d.builder.interpret(r), d.points[point]);
      if (built.size() != 1 || built.front() == 0 ||
          !(std::abs(built.front()) < 1e-9))
        return r;
      auto const id = "?r" + std::to_string(residues.size());
      residues[id] = built;
      return expression_recipe{id, {}};
    } catch (std::exception const &) {
      return r;
    }
  };
  std::function<expression_recipe(expression_recipe const &)> const filled =
      [&](expression_recipe const &r) {
        auto out = r;
        for (auto &a : out.args)
          a = filled(a);
        if (r.op == "div")
          out.args[1] = as_residue(r.args[1]);
        else if (r.op == "log" ||
                 (r.op == "pow" && facts.is_negative(r.args[1], point)))
          out.args[0] = as_residue(r.args[0]);
        return out;
      };
  auto const with_residues = filled(f.recipe);
  if (residues.empty())
    return false;
  try {
    auto const plain = facts.plain_value(with_residues, point, residues);
    return std::ranges::all_of(plain,
                               [](double x) { return std::isfinite(x); }) &&
           recipe_facts::close(plain, f.observed);
  } catch (std::exception const &) {
    return false;
  }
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
// divisor or a log argument.
bool zero_is_not_read_back(failure const &f) {
  static const std::regex tensor{"[A-Z]"};
  auto const forms = two_forms::of(f);
  return forms && !std::regex_search(forms->first, tensor);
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

// The doubles of the two prints differ (#663).
bool number_kind(failure const &f) {
  static const std::regex number{R"(\d+\.\d+(e[+-]?\d+)?)"};
  return differ_in(f, [](auto const &t) { return matches(t, number); });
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

// Whether a print holds both projectors of a pair that sums to the whole.
std::pair<bool, bool> projector_pairs(std::string const &text) {
  auto const found = projectors(text);
  auto const holds = [&](char const *name) {
    return std::ranges::find(found, name) != found.end();
  };
  return {holds("sym(") && holds("skew("), holds("vol(") && holds("dev(")};
}

// A sum collects with a scaled or projected copy of itself in one order only
// (#709).
bool sum_and_copy_apart(failure const &f) {
  static const std::regex sum{R"(\*\([AB][+-][AB]\))"};
  auto const forms = two_forms::of(f);
  return forms && !reordered_only(f) &&
         (differ_in(f, projector_pairs) ||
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
  return has(f.detail, "pow(0,") || has(f.detail, "pow(0.0,") ||
         has(f.detail, "/0") || has(f.detail, "(0*") || has(f.detail, "(0.0*");
}

// The prints differ only in "3.0" against "3": the number kind (#663).
bool only_number_kind(failure const &f) {
  static const std::regex fraction{R"((\d)\.0(?!\d))"};
  auto const forms = two_forms::of(f);
  return forms && number_kind(f) &&
         std::regex_replace(forms->first, fraction, "$1") ==
             std::regex_replace(forms->second, fraction, "$1");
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
    return r;
  }
  for (auto &a : r.args)
    a = with_exact_leaves(std::move(a));
  return r;
}

// The other bracketing of a grouping failure, read from its detail.
std::optional<expression_recipe> other_bracketing(failure const &f) {
  auto const from = f.detail.find(" from ");
  if (from == std::string::npos)
    return std::nullopt;
  auto const line = f.detail.substr(from + 6, f.detail.find('\n') - from - 6);
  std::size_t at = 0;
  return parse_recipe(line, at);
}

// A number next to one sum is in the terms on one side and outside on the
// other, once a factor between them cancelled (#851): (1/2)*(1+2*p) against
// 1/2+p. One print has a number times a sum, and the quotient of the two
// folds to 1 or to one sum over itself: the value is the same.
bool content_of_one_sum(failure const &f) {
  static const std::regex scaled_sum{R"((^|[^\w.)])\(?\d[\d./]*\)?\*\()"};
  static const library_leaves leaves = make_library_leaves();
  static const library_operations operations = make_library_operations();
  static const library_builder builder{leaves, operations};
  auto const forms = two_forms::of(f);
  if (!forms || (!std::regex_search(forms->first, scaled_sum) &&
                 !std::regex_search(forms->second, scaled_sum)))
    return false;
  try {
    auto const other = other_bracketing(f);
    if (!other)
      return false;
    auto const quotient = std::visit(
        [](auto const &a, auto const &b) -> std::string {
          if constexpr (std::is_same_v<decltype(a), decltype(b)> &&
                        !std::is_same_v<decltype(a), tensor_holder const &>)
            return to_string(a / b);
          else
            return "";
        },
        builder.interpret(f.recipe), builder.interpret(*other));
    auto const half = quotient.size() / 2;
    return quotient == "1" || quotient == "1.0" ||
           (quotient.size() % 2 == 1 && quotient[half] == '/' &&
            quotient.substr(0, half) == quotient.substr(half + 1));
  } catch (std::exception const &) {
    return false;
  }
}

// Policy of #772: a double 0 or 1 drops whatever its neighbour, so where a
// double fold lands on 0.0 or 1.0 the kind of the result depends on the
// bracketing. Such a failure goes away once every double leaf of both
// bracketings is replaced by its exact value, and neither print keeps a
// double 0 or 1 that should have dropped.
bool number_kind_of_a_double_fold(failure const &f) {
  static const library_leaves leaves = make_library_leaves();
  static const library_operations operations = make_library_operations();
  static const library_builder builder{leaves, operations};
  auto const forms = two_forms::of(f);
  if (!forms || keeps_a_double_identity(forms->first) ||
      keeps_a_double_identity(forms->second))
    return false;
  try {
    auto const other = other_bracketing(f);
    return other && builder.interpret(with_exact_leaves(f.recipe)) ==
                        builder.interpret(with_exact_leaves(*other));
  } catch (std::exception const &) {
    return false;
  }
}

// Policy of #772: doubles fold in the order they meet, so the two prints
// of a recipe with a double leaf may differ only by rounding: they agree
// once every number is read as a double rounded to 12 significant digits.
// Prints that differ in the number kind alone (6.0 against 6) are no rounding.
bool rounding_only(failure const &f) {
  static const std::regex number{
      R"(\(?(\d+)/(\d+)\)?|\d+\.\d+(e[+-]?\d+)?|\d+)"};
  auto const rounded = [](std::string const &text) {
    std::string out;
    auto last = text.cbegin();
    for (std::sregex_iterator it{text.begin(), text.end(), number}, end;
         it != end; ++it) {
      auto const &m = *it;
      auto const before = m.position() > 0 ? text[m.position() - 1] : ' ';
      if (std::isalpha(static_cast<unsigned char>(before)) != 0)
        continue;
      out.append(last, m[0].first);
      double const v = m[1].matched
                           ? std::stod(m[1].str()) / std::stod(m[2].str())
                           : std::stod(m.str());
      char buffer[32];
      std::snprintf(buffer, sizeof buffer, "%.12g", v);
      out += buffer;
      last = m[0].second;
    }
    out.append(last, text.cend());
    return out;
  };
  auto const forms = two_forms::of(f);
  return forms && has_double_leaf(f) && !only_number_kind(f) &&
         forms->first != forms->second &&
         rounded(forms->first) == rounded(forms->second);
}

// A zero kept next to a power that is not real, whose numbers then stay in
// more than one form (#741).
bool kept_zero(failure const &f) {
  // A zero leaf in the recipe, or one that folded out of it and is printed.
  static const std::regex leaf{R"([(, ]0(\.0)?[,)])"};
  static const std::regex printed{
      R"((^|[^\d.])0(\.0)?[*/]|/0(\.0)?([^\d.]|$)|zero_tensor\(|pow\(0,)"};
  static const std::regex not_real{
      R"(pow\(-\d[\d./]*,((\([\d./]+\)\*|[\d./]+\*)?(pow|sqrt)\(|-?\d*[./]\d+)|sqrt\(-\d)"};
  return !only_number_kind(f) && std::regex_search(f.detail, not_real) &&
         (std::regex_search(f.detail, printed) ||
          std::regex_search(f.recipe.to_string(), leaf));
}

// Budgets of the bracketing classes. Absent: the class is not known in the
// domain; 0: it shows on further seeds only.
struct grouping_budgets {
  std::optional<long> scaled_power{}, rounding{}, kind{}, negated_sum{},
      kept_zero{}, sum_and_copy{}, sign_factors{}, one_base{},
      zero_coefficient{}, content{};
};

// Budgets of the round trip, by print or by ==.
struct round_trip_budgets {
  long no_tensor_parse = 0, zero = 0, nested_power = 0, zero_base = 0,
       negated_sum = 0, kept_zero = 0, same_print = 0, rest = 0;
};

struct form_budgets {
  std::string domain;
  grouping_budgets grouping;
  round_trip_budgets print, equal;
};

// Measured counts on the fixed seed.
std::array<form_budgets, 3> form_table() {
  return {{{.domain = sorts::scalar,
            .grouping = {.rounding = 3,
                         .kind = 4,
                         .negated_sum = 0,
                         .kept_zero = 5,
                         .sign_factors = 0,
                         .content = 0},
            .print = {.nested_power = 0,
                      .zero_base = 0,
                      .negated_sum = 0,
                      .kept_zero = 5,
                      .rest = 1},
            .equal = {.nested_power = 0,
                      .zero_base = 0,
                      .negated_sum = 0,
                      .kept_zero = 6,
                      .same_print = 0,
                      .rest = 1}},
           {.domain = sorts::t2s,
            .grouping = {.rounding = 0,
                         .kind = 0,
                         .negated_sum = 0,
                         .kept_zero = 0,
                         .zero_coefficient = 0,
                         .content = 0},
            .print = {.zero = 0,
                      .nested_power = 0,
                      .zero_base = 0,
                      .negated_sum = 0,
                      .rest = 0},
            .equal = {.zero = 5,
                      .nested_power = 0,
                      .zero_base = 0,
                      .negated_sum = 0,
                      .same_print = 0,
                      .rest = 0}},
           {.domain = sorts::tensor,
            .grouping = {.scaled_power = 0,
                         .rounding = 0,
                         .kind = 0,
                         .negated_sum = 0,
                         .kept_zero = 0,
                         .sum_and_copy = 0,
                         .one_base = 0},
            .print = {.no_tensor_parse = 1387,
                      .zero = 0,
                      .nested_power = 0,
                      .zero_base = 0},
            .equal = {.no_tensor_parse = 1387,
                      .zero = 0,
                      .nested_power = 0,
                      .zero_base = 0,
                      .same_print = 0}}}};
}

void add_grouping_gaps(budget_table &t, std::string const &domain,
                       grouping_budgets const &n) {
  auto const allow = [&](char const *issue, failure_pattern pattern,
                         std::optional<long> count) {
    if (count)
      t.allow(domain, "grouping_independent",
              {issue, std::move(pattern), *count});
  };
  allow("#701", negated_sum, n.negated_sum);
  allow("#741", kept_zero, n.kept_zero);
  allow("#731", scaled_power, n.scaled_power);
  allow("#772 policy, rounding only", rounding_only, n.rounding);
  allow("#772 policy, number kind of a double fold",
        number_kind_of_a_double_fold, n.kind);
  allow("#709", sum_and_copy_apart, n.sum_and_copy);
  allow("#683, sign and abs", sign_factors, n.sign_factors);
  allow("#554, powers of one base", powers_of_one_base, n.one_base);
  allow("#554, zero coefficient", zero_coefficient, n.zero_coefficient);
  allow("#851, content of one sum", content_of_one_sum, n.content);
}

// The last entry takes what the earlier ones leave.
void add_round_trip_gaps(budget_table &t, std::string const &domain,
                         std::string const &property,
                         round_trip_budgets const &n) {
  auto const allow = [&](char const *issue, failure_pattern pattern,
                         long count) {
    if (count > 0)
      t.allow(domain, property, {issue, std::move(pattern), count});
  };
  allow("#649", parser_reads_no_tensor_product, n.no_tensor_parse);
  allow("#662", zero_is_not_read_back, n.zero);
  allow("#647", nested_power, n.nested_power);
  allow("#661", zero_base_or_divisor, n.zero_base);
  allow("#701", negated_sum, n.negated_sum);
  allow("#741", kept_zero, n.kept_zero);
  allow("#754", same_print_with_a_double, n.same_print);
  allow("#554", any, n.rest);
}

// The gaps of the canonical form: bracketing, and reading an expression back
// from its print. Operand order has none.
void add_form_gaps(budget_table &t) {
  for (auto const &c : form_table()) {
    add_grouping_gaps(t, c.domain, c.grouping);
    add_round_trip_gaps(t, c.domain, "reconstruction_is_fixed_point (print)",
                        c.print);
    add_round_trip_gaps(t, c.domain, "reconstruction_is_fixed_point (==)",
                        c.equal);
  }
}

// The known gaps on the fixed seed. Counts are those of the full sweep.
budget_table const &budgets() {
  static const budget_table table = [] {
    budget_table t;
    allow_widening(t, sorts::scalar, {27, 221, 419, 0});
    allow_widening(t, sorts::t2s, {0, 3, 6, 0});
    allow_widening(t, sorts::tensor, {0, 2, 37, 0, 0});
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
template <class Expression> void run_form_sweep(long count) {
  domain_setup<Expression> d;
  run_sweep(d, {&d.order, &d.grouping}, count);
#ifdef NUMSIM_CAS_PARSER_ENABLED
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
};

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
  // Only a node without a value is read as built: were everything built
  // to an infinity, atan(x) would still be its own value.
  recipe_facts const all_poles{make_shadow_operations(),
                               make_plain_operations(),
                               make_sample_points(),
                               {},
                               std::make_unique<builds_infinities>()};
  r const atan_x{"atan", {x}};
  EXPECT_EQ(all_poles.plain_value_as_built(atan_x, 0),
            all_poles.plain_value(atan_x, 0));
  EXPECT_TRUE(
      std::isinf(all_poles.plain_value_as_built({"add", {x, no_value}}, 0)[0]));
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
        r{"sub", {r{"pow", {x, r{"1/2", {}}}}, r{"pow", {x, r{"k1/2", {}}}}}},
        r{"sub", {r{"sqrt", {x}}, r{"pow", {x, r{"1/2", {}}}}}},
        r{"sub",
          {r{"pow", {r{"sqrt", {y}}, r{"k-1", {}}}},
           r{"add", {r{"-2", {}}, r{"pow", {y, r{"k-1/2", {}}}}}}}},
        r{"sub",
          {r{"div", {r{"-1", {}}, zero}},
           r{"sign", {r{"div", {r{"-0.5", {}}, zero}}}}}},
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

  // 1/3 - 0.5 is rounded, so the sum is a residue and no zero base.
  r const third{"1/3", {}}, half{"1/2", {}};
  r const residue{"add",
                  {r{"add", {third, r{"-0.5", {}}}}, r{"sub", {half, third}}}};
  EXPECT_EQ(widening_gap_of(r{"pow", {residue, r{"k-2", {}}}}),
            "#772 policy, a zero by rounding");
  EXPECT_FALSE(rounded_zero(at_first_point({"div", {two, real_zero}}, 0)));
  EXPECT_FALSE(
      rounded_zero(at_first_point({"div", {two, r{"sub", {half, half}}}}, 0)));
  // A residue that is there but does not make the value: beside a dropped
  // pair of poles, and under a factor whose value is a rule's.
  r const minus_pole{"div", {r{"-1", {}}, zero}};
  EXPECT_FALSE(rounded_zero(
      at_first_point({"add", {r{"sub", {minus_pole, minus_pole}}, residue}},
                     -2.7755575615628914e-17)));
  r const sign_of_pole{"sign", {r{"div", {r{"-0.5", {}}, zero}}}};
  r const beside_a_rule{
      "mul", {r{"atan", {sign_of_pole}}, r{"pow", {residue, r{"k-2", {}}}}}};
  EXPECT_NE(widening_gap_of(beside_a_rule), "#772 policy, a zero by rounding");
  // The same value from plain arithmetic alone is the residue's.
  EXPECT_TRUE(rounded_zero(at_first_point(
      {"mul", {r{"atan", {r{"-1", {}}}}, r{"pow", {residue, r{"k-2", {}}}}}},
      std::atan(-1.0) * 1.298074214633707e+33)));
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

// The first gap of the table that takes the two forms the library shows for
// the bracketings of a recipe; empty when it shows one form.
std::string grouping_gap_of(expression_recipe const &recipe) {
  domain_setup<scalar_expression> d;
  auto const v = checked(d.grouping, recipe, d.builder.interpret(recipe));
  if (v.holds)
    return "";
  auto const f = failure::of(recipe, v);
  for (auto const &gap : budgets().gaps(sorts::scalar, "grouping_independent"))
    if (gap.explains(f))
      return gap.issue;
  return "none";
}

// The bracketing classes take the forms that further seeds showed.
TEST(FormSweep, GroupingClassesTakeTheirForms) {
  using r = expression_recipe;
  r const p{"p", {}}, n{"n", {}}, two{"2", {}}, real_two{"2.0", {}};
  // A zero divisor is kept, so only the kind of the fold differs.
  r const over_zero{"div", {r{"-0.5", {}}, r{"0.0", {}}}};
  r const kind{"mul", {r{"mul", {two, real_two}}, over_zero}};
  EXPECT_EQ(grouping_gap_of(kind), "#772 policy, number kind of a double fold");
  EXPECT_EQ(grouping_gap_of({"add", {p, kind}}),
            "#772 policy, number kind of a double fold");
  // n cancels after the sum gave its content to the product.
  r const sum_over_n{
      "mul", {r{"add", {r{"1/2", {}}, p}}, r{"pow", {n, r{"k-1", {}}}}}};
  EXPECT_EQ(grouping_gap_of({"mul", {sum_over_n, n}}),
            "#851, content of one sum");
  EXPECT_EQ(grouping_gap_of({"mul", {sum_over_n, r{"mul", {real_two, n}}}}),
            "#851, content of one sum");
  // Two forms of other values are not that class, whatever their prints.
  r const sum{"add", {r{"1/2", {}}, p}};
  auto const against = [&](r const &recipe, char const *print) {
    return failure{recipe, std::string{print} + " against 1/2+p from " +
                               sum.to_string()};
  };
  EXPECT_TRUE(
      content_of_one_sum(against({"mul", {sum_over_n, n}}, "(1/2)*(1+2*p)")));
  EXPECT_FALSE(content_of_one_sum(against({"mul", {two, sum}}, "2*(1/2+p)")));
  EXPECT_FALSE(
      content_of_one_sum(against({"mul", {real_two, sum}}, "2.0*(1/2+p)")));
  EXPECT_FALSE(content_of_one_sum(against({"neg", {sum}}, "-1*(1/2+p)")));
  // A double zero that a sum keeps is no difference of kind alone; a zero
  // divisor is kept by rule.
  EXPECT_TRUE(keeps_a_double_identity("p+0.0"));
  EXPECT_TRUE(keeps_a_double_identity("0.0+p"));
  EXPECT_TRUE(keeps_a_double_identity("2/(0.0+p)"));
  EXPECT_FALSE(keeps_a_double_identity("-2.0/0.0+p"));
  r const plus_zero{"add", {p, r{"0.0", {}}}};
  EXPECT_FALSE(number_kind_of_a_double_fold(
      failure{plus_zero, "p+0.0 against p from " + plus_zero.to_string()}));
}

// The exponent of a negative base makes a power not real, not a factor that
// follows the power.
TEST(ValueSweep, KeptZeroReadsTheExponentOfTheNegativeBase) {
  auto const of = [](std::string const &power) {
    return failure{{"0", {}}, "0.0*" + power + " against 0.0*x from x"};
  };
  for (auto const *power :
       {"pow(-2.0,(1/2)*sqrt(1/2))", "pow(-2,2*sqrt(3))", "pow(-2,sqrt(3))"})
    EXPECT_TRUE(kept_zero(of(power))) << power;
  for (auto const *power : {"pow(-2,3)*sqrt(x)", "pow(-3,6561)*sqrt(2)"})
    EXPECT_FALSE(kept_zero(of(power))) << power;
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
