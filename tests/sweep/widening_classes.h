#ifndef NUMSIM_TENSCAS_TESTS_SWEEP_WIDENING_CLASSES_H
#define NUMSIM_TENSCAS_TESTS_SWEEP_WIDENING_CLASSES_H

#include "plain_evaluator.h"
#include "shadow_evaluator.h"
#include "sweep_runner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace numsim::tenscas::sweep {

// Whether two recipes are one operand to the library.
class operand_identity {
public:
  virtual ~operand_identity() = default;

  // 1 when both are built to the same expression, -1 when one is built to
  // the negation of the other, 0 otherwise.
  [[nodiscard]] virtual int relation(expression_recipe const &a,
                                     expression_recipe const &b) const = 0;

  // The value at the point of what the recipe is built to; empty when it
  // does not build or evaluate.
  [[nodiscard]] virtual components
  built_value(expression_recipe const &r, sample_point const &point) const = 0;

  // Whether the facts of the scalar the recipe is built to admit 0: it is
  // not known positive, negative or nonzero.
  [[nodiscard]] virtual bool admits_zero(expression_recipe const &r) const = 0;
};

// Asks the library: builds both and compares the expressions.
class built_identity final : public operand_identity {
public:
  built_identity(library_leaves leaves, library_operations operations)
      : m_leaves(std::move(leaves)), m_operations(std::move(operations)) {}

  [[nodiscard]] int relation(expression_recipe const &a,
                             expression_recipe const &b) const override {
    try {
      library_builder const builder{m_leaves, m_operations};
      return std::visit(
          [](auto const &u, auto const &v) {
            if constexpr (std::is_same_v<decltype(u), decltype(v)>)
              return u == v ? 1 : (u == -v ? -1 : 0);
            else
              return 0;
          },
          builder.interpret(a), builder.interpret(b));
    } catch (std::exception const &) {
      // A recipe that does not build is no operand of the library's.
      return 0;
    }
  }

  [[nodiscard]] components
  built_value(expression_recipe const &r,
              sample_point const &point) const override {
    try {
      library_builder const builder{m_leaves, m_operations};
      return library_evaluator{m_leaves}.evaluate(builder.interpret(r), point);
    } catch (std::exception const &) {
      return {};
    }
  }

  [[nodiscard]] bool admits_zero(expression_recipe const &r) const override {
    try {
      library_builder const builder{m_leaves, m_operations};
      auto const built = builder.interpret(r);
      if (auto const *s = std::get_if<scalar_holder>(&built))
        return !is_positive(*s) && !is_negative(*s) && !is_nonzero(*s);
      if (auto const *g = std::get_if<t2s_holder>(&built)) {
        using traits = domain_traits<tensor_to_scalar_expression>;
        return !traits::positive(*g) && !traits::nonzero(*g);
      }
      return false;
    } catch (std::exception const &) {
      return false;
    }
  }

private:
  library_leaves m_leaves;
  library_operations m_operations;
};

// What the shadow and plain arithmetic say about a recipe at one sample
// point, given by its index.
class recipe_facts {
public:
  // odd_functions: those with f(-a) = -f(a), which the library uses.
  recipe_facts(shadow_operations operations, plain_operations plain,
               std::vector<sample_point> points,
               std::vector<std::string> odd_functions,
               std::unique_ptr<operand_identity const> identity)
      : m_operations(std::move(operations)), m_plain(std::move(plain)),
        m_points(std::move(points)), m_odd(std::move(odd_functions)),
        m_identity(std::move(identity)) {}

  [[nodiscard]] bool lacks_value(expression_recipe const &r,
                                 std::size_t point) const {
    return !at(r, m_points[point]).defined;
  }

  [[nodiscard]] bool is_zero(expression_recipe const &r,
                             std::size_t point) const {
    auto const v = at(r, m_points[point]);
    // Exactly 0, or what a cancellation leaves behind: 1e-200 is no zero.
    double const tolerance = rounding * magnitude(r, m_points[point]);
    return has_value(v) && std::ranges::all_of(v.value, [&](double x) {
             return x == 0 || std::abs(x) < tolerance;
           });
  }

  // What rounding leaves of the exact 0 of a function: small against its
  // argument. atan(x*1e-200) is as small as its argument, so no residue.
  [[nodiscard]] bool is_residue(expression_recipe const &r,
                                std::size_t point) const {
    if (r.op == "neg")
      return is_residue(r.args.front(), point);
    auto const v = at(r, m_points[point]);
    if (r.args.size() != 1 || !has_value(v))
      return false;
    double const tolerance =
        rounding * magnitude(r.args.front(), m_points[point]);
    return largest_of(v.value) <= tolerance;
  }

  [[nodiscard]] bool is_one(expression_recipe const &r,
                            std::size_t point) const {
    auto const v = at(r, m_points[point]);
    return is_scalar(v) && v.value.front() == 1;
  }

  // 1 or -1.
  [[nodiscard]] bool is_unit(expression_recipe const &r,
                             std::size_t point) const {
    auto const v = at(r, m_points[point]);
    return is_scalar(v) && std::abs(v.value.front()) == 1;
  }

  [[nodiscard]] bool is_negative(expression_recipe const &r,
                                 std::size_t point) const {
    auto const v = at(r, m_points[point]);
    return is_scalar(v) && v.value.front() < 0;
  }

  [[nodiscard]] bool is_negative_integer(expression_recipe const &r,
                                         std::size_t point) const {
    auto const v = at(r, m_points[point]);
    return is_negative(r, point) &&
           v.value.front() == std::round(v.value.front());
  }

  // Beyond what a power takes as exponent without leaving the doubles.
  [[nodiscard]] bool is_huge(expression_recipe const &r,
                             std::size_t point) const {
    auto const v = at(r, m_points[point]);
    return is_scalar(v) && std::abs(v.value.front()) > 64;
  }

  // The same value at every point, as a constant has.
  [[nodiscard]] bool is_constant(expression_recipe const &r) const {
    auto const first = at(r, m_points.front());
    return std::ranges::all_of(m_points, [&](sample_point const &p) {
      auto const v = at(r, p);
      return has_value(v) && v.value == first.value;
    });
  }

  // Whether r is a product or quotient of powers of one zero base whose
  // numbers sum to a negative value, as pow(0,1/3)/0, and is built to the
  // pole they merge to (docs/definedness.md).
  [[nodiscard]] bool merges_to_a_pole(expression_recipe const &r,
                                      std::size_t point) const {
    if (r.op != "mul" && r.op != "div")
      return false;
    std::vector<std::pair<expression_recipe, double>> factors;
    collect_powers(r, point, 1, factors);
    double sum = 0;
    for (auto const &[base, exponent] : factors) {
      if (!is_zero(base, point) ||
          m_identity->relation(factors.front().first, base) != 1)
        return false;
      sum += exponent;
    }
    if (!(sum < 0))
      return false;
    auto const built = m_identity->built_value(r, m_points[point]);
    return built.size() == 1 && std::isinf(built.front());
  }

  // What plain arithmetic gives, infinities and NaN included.
  [[nodiscard]] components plain_value(expression_recipe const &r,
                                       std::size_t point) const {
    return plain_evaluator{m_operations, m_plain, m_points[point]}.interpret(r);
  }

  // The same with further leaves, given by their values.
  [[nodiscard]] components
  plain_value(expression_recipe const &r, std::size_t point,
              std::map<std::string, components> const &leaves) const {
    auto with_leaves = m_points[point];
    for (auto const &[id, value] : leaves)
      with_leaves.symbols[id] = value;
    return plain_evaluator{m_operations, m_plain, with_leaves}.interpret(r);
  }

  // What plain arithmetic gives when every node without a value that holds
  // a pole is read as the library builds it, where that is an infinity:
  // sign(-0.5/0) is built to -pow(0,-1), so atan of it is atan(-inf). A node
  // with a value stays.
  [[nodiscard]] components
  plain_value_as_built(expression_recipe const &r, std::size_t point,
                       std::function<bool(expression_recipe const &)> const
                           &holds_a_pole) const {
    std::map<std::string, components> infinities;
    auto const read =
        with_built_infinities(r, m_points[point], holds_a_pole, infinities);
    return plain_value(read, point, infinities);
  }

  // Whether the value does not depend on the operands that have none at
  // the point: with other values in their place, of both signs, it is there,
  // always the same, and the value that was observed.
  [[nodiscard]] bool
  ignores_operands_without_value(expression_recipe const &spelled,
                                 std::size_t point,
                                 components const &observed) const {
    return same_for_fills(spelled, point, observed, {-1.3, 0.61, 1.7}, 0);
  }

  // Whether the value depends on those operands by their signs alone: for
  // one choice of a sign for each, it is there with every size in their
  // place, always the same, and the value that was observed. So is a sign
  // or a comparison that is read off the facts of an operand.
  [[nodiscard]] bool
  reads_signs_of_operands_without_value(expression_recipe const &spelled,
                                        std::size_t point,
                                        components const &observed) const {
    for (unsigned negative = 0; negative < (1u << max_signed_fills); ++negative)
      // the sizes cross the sign changes of sin and cos: sign(sin(e)) is no
      // sign read off e
      if (same_for_fills(spelled, point, observed, {0.61, 3.7, 25.3}, negative,
                         true))
        return true;
    return false;
  }

  // The recipe as the folds that drop an operand build it at the point: a
  // product with a factor that is zero at every point or built to 0, a
  // quotient of such a zero, a power with such an exponent or with a base
  // that is 1 at every point. The dropped operand may have no value. A
  // product of another shape than its zero factor stays, as the recipes have
  // no zero tensor.
  [[nodiscard]] expression_recipe folded(expression_recipe const &r) const {
    if (r.is_leaf())
      return r;
    auto out = r;
    for (auto &a : out.args)
      a = folded(a);
    auto const always = [this](expression_recipe const &e, auto const &is) {
      for (std::size_t i = 0; i < m_points.size(); ++i)
        if (!(this->*is)(e, i))
          return false;
      return true;
    };
    // cos(acos(0)) is 6e-17 in plain arithmetic and the exact 0 as built
    auto const zero = [&](expression_recipe const &e) {
      return always(e, &recipe_facts::is_zero) ||
             (always(e, &recipe_facts::is_residue) &&
              m_identity->relation(e, expression_recipe{"0", {}}) == 1);
    };
    // The number of components where e has a value at some point, else 0.
    auto const size = [this](expression_recipe const &e) {
      for (auto const &point : m_points)
        if (auto const v = at(e, point); has_value(v))
          return v.value.size();
      return std::size_t{0};
    };
    if (out.args.size() != 2)
      return out;
    if (out.op == "mul" && (zero(out.args[0]) || zero(out.args[1]))) {
      auto const &kept = zero(out.args[0]) ? out.args[0] : out.args[1];
      auto const &dropped = zero(out.args[0]) ? out.args[1] : out.args[0];
      if (size(dropped) == 0 || size(dropped) == size(kept) || size(kept) > 1)
        return kept;
      // the exact 0, so that cos(acos(0)) also drops a tensor
      return {"mul", {expression_recipe{"0", {}}, dropped}};
    }
    if (out.op == "div" && zero(out.args[0]))
      return out.args[0];
    if (out.op == "pow" && size(out.args[0]) <= 1 &&
        (zero(out.args[1]) || always(out.args[0], &recipe_facts::is_one)))
      // the pools hold no leaf 1
      return {"neg", {expression_recipe{"-1", {}}}};
    return out;
  }

  // Whether the recipe has the observed value at the point. On the edge of
  // a domain plain arithmetic gives the value: acosh(cos(0.0)) is 0.
  [[nodiscard]] bool has_the_value(expression_recipe const &r,
                                   std::size_t point,
                                   components const &observed) const {
    auto const v = at(r, m_points[point]);
    if (!v.defined || v.singular)
      return false;
    auto const value = has_value(v) ? v.value : plain_value(r, point);
    auto const zero = [](components const &c) {
      return !c.empty() &&
             std::ranges::all_of(c, [](double x) { return x == 0; });
    };
    // a zero number stands for the zero of every shape
    return close(value, observed) || (zero(value) && zero(observed));
  }

private:
  static constexpr std::size_t max_signed_fills = 3;

  // The fills take the values given, each times -1 where its bit of
  // negative is set; operands past max_signed_fills keep the sign given.
  [[nodiscard]] bool same_for_fills(expression_recipe const &spelled,
                                    std::size_t point,
                                    components const &observed,
                                    std::array<double, 3> const &values,
                                    unsigned negative,
                                    bool exact_signs = false) const {
    auto const &at_point = m_points[point];
    std::vector<expression_recipe> without_value;
    collect_without_value(spelled, at_point, without_value);
    if (without_value.empty())
      return false;
    // A node the library builds to one of them is that operand again.
    auto const r = as_built(spelled, at_point, without_value);
    if (r != spelled) {
      without_value.clear();
      collect_without_value(r, at_point, without_value);
    }
    // The fill leaves are not numbers while the operands are compared.
    auto unfilled = at_point;
    for (std::size_t i = 0; i < without_value.size(); ++i)
      unfilled.symbols[fill(i)] =
          components(fill_size(without_value[i], at_point),
                     std::numeric_limits<double>::quiet_NaN());
    auto filled = r;
    std::size_t fills = 0;
    for (auto const &operand : without_value)
      filled = replaced(filled, operand, unfilled, fills);
    if (negative >> std::min(fills, max_signed_fills))
      return false;
    std::vector<components> seen;
    double scale = 0;
    // zero_at: the fill that is 0, or fills for none
    auto const value_with = [&](double value, std::size_t zero_at,
                                bool indefinite = false) {
      auto trial = at_point;
      for (std::size_t i = 0; i < fills; ++i)
        trial.symbols[fill(i)] =
            filler(fill_size(without_value[i], at_point),
                   i == zero_at ? 0.0
                                : (negative >> i & 1u ? -value : value) *
                                      (1 + 0.37 * static_cast<double>(i)),
                   indefinite);
      // a sign is exact, so plain arithmetic gives the value on the edge of
      // a domain: acos(sign(e)) at -1
      if (double const m = magnitude(filled, trial); std::isfinite(m))
        scale = std::max(scale, m);
      auto const v = at(filled, trial);
      if (has_value(v))
        return std::optional<components>{v.value};
      if (exact_signs && v.defined && !v.singular) {
        auto plain =
            plain_evaluator{m_operations, m_plain, trial}.interpret(filled);
        if (std::ranges::all_of(plain,
                                [](double x) { return std::isfinite(x); }))
          return std::optional<components>{std::move(plain)};
      }
      return std::optional<components>{};
    };
    for (double const value : values)
      if (auto v = value_with(value, fills))
        seen.push_back(std::move(*v));
    // A fourth fill makes the tensor fills indefinite; one without a value
    // is skipped, as for log and sqrt, which keep two definite fills.
    bool const has_tensor_fill = std::ranges::any_of(
        std::views::iota(std::size_t{0}, fills), [&](std::size_t i) {
          return fill_size(without_value[i], at_point) > 1;
        });
    if (has_tensor_fill)
      if (auto v = value_with(values[1], fills, true))
        seen.push_back(std::move(*v));
    // An operand whose facts admit 0 is also 0: a fold of sign(e) to 1 for
    // e >= 0 differs from plain arithmetic only there.
    if (!seen.empty())
      for (std::size_t i = 0; i < fills; ++i)
        if (m_identity->admits_zero(without_value[i])) {
          auto v = value_with(values[0], i);
          if (!v)
            return false;
          seen.push_back(std::move(*v));
        }
    // values of the size of 1e-200 differ, though by less than 1e-9
    return seen.size() >= 2 && close(seen[0], observed, scale) &&
           std::ranges::all_of(seen, [&](components const &c) {
             return close(c, seen[0], scale);
           });
  }

public:
  static bool close(components const &a, components const &b) {
    return a.size() == b.size() &&
           std::ranges::equal(a, b, [](double x, double y) {
             return std::abs(x - y) <= 1e-9 * (1 + std::abs(x));
           });
  }
  // The same relative to the values and to scale, the size of the recipe
  // without cancellation (magnitude), not to 1.
  static bool close(components const &a, components const &b, double scale) {
    return a.size() == b.size() &&
           std::ranges::equal(a, b, [scale](double x, double y) {
             return std::abs(x - y) <=
                    1e-9 * (std::max(std::abs(x), std::abs(y)) + scale);
           });
  }

private:
  static constexpr double rounding = 1e-12;

  // The factors of a product or quotient as powers; a factor that is no
  // power with a number as exponent is its own first power.
  void
  collect_powers(expression_recipe const &r, std::size_t point, double sign,
                 std::vector<std::pair<expression_recipe, double>> &out) const {
    if (r.op == "mul" || r.op == "div") {
      collect_powers(r.args[0], point, sign, out);
      collect_powers(r.args[1], point, r.op == "div" ? -sign : sign, out);
      return;
    }
    if (r.op == "pow" && is_constant(r.args[1]))
      if (auto const e = at(r.args[1], m_points[point]); is_scalar(e)) {
        out.emplace_back(r.args[0], sign * e.value.front());
        return;
      }
    out.emplace_back(r, sign);
  }

  static double largest_of(components const &c) {
    double out = 0;
    for (double const x : c)
      out = std::max(out, std::abs(x));
    return out;
  }

  // The size r would have had without cancellation, which its rounding error
  // scales with: that of the terms of a sum, carried through products and
  // quotients. A node that cancels nothing has the size of its value.
  [[nodiscard]] double magnitude(expression_recipe const &r,
                                 sample_point const &point) const {
    double const own = largest_of(at(r, point).value);
    if (r.is_leaf())
      return own;
    auto const of = [&](std::size_t i) { return magnitude(r.args[i], point); };
    if (r.op == "add" || r.op == "sub")
      return std::max({own, of(0), of(1)});
    if (r.op == "neg")
      return of(0);
    if (r.op == "div") {
      double const divisor = largest_of(at(r.args[1], point).value);
      return divisor == 0 ? own : of(0) / divisor;
    }
    // A function of a tensor sums over its components.
    bool const sums =
        r.op != "inv" && std::ranges::any_of(r.args, [&](auto const &a) {
          return at(a, point).value.size() > 1;
        });
    if (r.op == "mul" || sums) {
      double out = 1;
      for (std::size_t i = 0; i < r.args.size(); ++i)
        out *= of(i);
      return out;
    }
    // A function of a residue keeps its scale: sin(e), pow(e,2).
    double const value_of_first = largest_of(at(r.args[0], point).value);
    return value_of_first < rounding * of(0) || value_of_first == 0
               ? std::max(own, of(0))
               : own;
  }

  static std::string fill(std::size_t i) { return "?" + std::to_string(i); }

  // A node without a value has the shape of its first operand: a scalar
  // function a scalar, a tensor function (log, sqrt) a tensor.
  [[nodiscard]] std::size_t fill_size(expression_recipe const &r,
                                      sample_point const &point) const {
    return at(r.args.front(), point).value.size();
  }

  // A number, or a symmetric tensor scaled by it: the tensor functions
  // without a value give symmetric tensors. The tensor is positive definite,
  // so a positive fill is in the domain of log and sqrt, as a number is, or
  // indefinite, so that indefinite operands are checked too.
  static components filler(std::size_t size, double value,
                           bool indefinite = false) {
    if (size == 1)
      return {value};
    static constexpr std::array<double, 9> definite{1.0, 0.3,  -0.2, 0.3, 0.7,
                                                    0.5, -0.2, 0.5,  0.9};
    static constexpr std::array<double, 9> mixed{1.0, 0.3,  -0.2, 0.3, -0.7,
                                                 0.5, -0.2, 0.5,  0.9};
    auto const &symmetric = indefinite ? mixed : definite;
    components c(size);
    for (std::size_t k = 0; k < size; ++k)
      c[k] = value * symmetric[k % symmetric.size()];
    return c;
  }

  static bool has_value(shadow_value const &v) {
    return v.usable() && !v.singular;
  }

  static bool is_scalar(shadow_value const &v) {
    return has_value(v) && v.value.size() == 1;
  }

  [[nodiscard]] shadow_value at(expression_recipe const &r,
                                sample_point const &point) const {
    return shadow_evaluator{m_operations, point}.interpret(r);
  }

  [[nodiscard]] bool is_scalar_function(expression_recipe const &r,
                                        sample_point const &point) const {
    return std::ranges::all_of(
        r.args, [&](auto const &a) { return is_scalar(at(a, point)); });
  }

  // The innermost nodes without a value: their operands all have one.
  void collect_without_value(expression_recipe const &r,
                             sample_point const &point,
                             std::vector<expression_recipe> &out) const {
    if (r.is_leaf() || at(r, point).defined)
      return;
    if (std::ranges::all_of(
            r.args, [&](auto const &a) { return has_value(at(a, point)); }))
      out.push_back(r);
    for (auto const &a : r.args)
      collect_without_value(a, point, out);
  }

  // r with a leaf for each outermost node that has no value, holds a pole
  // and that the library builds to an infinity; the leaves hold the
  // infinities.
  [[nodiscard]] expression_recipe with_built_infinities(
      expression_recipe const &r, sample_point const &point,
      std::function<bool(expression_recipe const &)> const &holds_a_pole,
      std::map<std::string, components> &leaves) const {
    if (r.is_leaf() || at(r, point).defined || !holds_a_pole(r))
      return r;
    if (auto const built = m_identity->built_value(r, point);
        built.size() == 1 && std::isinf(built.front())) {
      auto const id = "?b" + std::to_string(leaves.size());
      leaves[id] = built;
      return {id, {}};
    }
    auto out = r;
    for (auto &a : out.args)
      a = with_built_infinities(a, point, holds_a_pole, leaves);
    return out;
  }

  // r with every node above the operands that has no value either, and
  // that the library builds to one of them or to its negation, spelled as
  // that operand: pow(sqrt(y),-1) as pow(y,-1/2), sign(-0.5/0) as -1/0.
  [[nodiscard]] expression_recipe
  as_built(expression_recipe const &r, sample_point const &point,
           std::vector<expression_recipe> const &operands) const {
    if (r.is_leaf() || at(r, point).defined ||
        std::ranges::find(operands, r) != operands.end())
      return r;
    for (auto const &operand : operands) {
      int const relation = m_identity->relation(r, operand);
      if (relation > 0)
        return operand;
      if (relation < 0)
        return {"neg", {operand}};
    }
    auto out = r;
    for (auto &a : out.args)
      a = as_built(a, point, operands);
    return out;
  }

  // pow(u,1/2) as the library builds it: sqrt(u) (docs/canonical-spellings.md).
  // Both leaves of the pools that are the exact 1/2 count.
  static expression_recipe as_root(expression_recipe const &r) {
    if (r.op == "pow" && r.args.size() == 2 && r.args[1].is_leaf() &&
        (r.args[1].op == "k1/2" || r.args[1].op == "1/2"))
      return {"sqrt", {r.args[0]}};
    return r;
  }

  // Whether a and b apply the same function to operands that have a value
  // at the point and are one up to the given sign: the library builds them
  // alike, as -1*A and -A, or they agree at every point, unlike abs(x) and x.
  [[nodiscard]] bool same_function_of(expression_recipe const &a_spelled,
                                      expression_recipe const &b_spelled,
                                      sample_point const &point,
                                      double sign) const {
    auto const a = as_root(a_spelled);
    auto const b = as_root(b_spelled);
    if (a.op != b.op || a.args.size() != b.args.size())
      return false;
    for (std::size_t i = 0; i < a.args.size(); ++i) {
      auto const &u = a.args[i];
      auto const &v = b.args[i];
      auto const agree = [&](sample_point const &p) {
        return agree_at(u, v, p, sign);
      };
      if (!agree(point) || (!std::ranges::all_of(m_points, agree) &&
                            m_identity->relation(u, v) != (sign > 0 ? 1 : -1)))
        return false;
    }
    return true;
  }

  // Whether u and sign times v have a value at the point, and the same.
  [[nodiscard]] bool agree_at(expression_recipe const &u,
                              expression_recipe const &v,
                              sample_point const &point, double sign) const {
    auto const a = at(u, point);
    auto b = at(v, point);
    if (!has_value(a) || !has_value(b))
      return false;
    for (double &x : b.value)
      x *= sign;
    return close(a.value, b.value);
  }

  // 1 or -1 when both are infinite in plain arithmetic and the library
  // builds them to one expression or to an expression and its negation,
  // as 1/0 and pow(0,-1); 0 otherwise.
  [[nodiscard]] int same_infinity(expression_recipe const &a,
                                  expression_recipe const &b,
                                  sample_point const &point) const {
    auto const is_infinite = [&](expression_recipe const &r) {
      auto const v = plain_evaluator{m_operations, m_plain, point}.interpret(r);
      return v.size() == 1 && std::isinf(v.front());
    };
    return is_infinite(a) && is_infinite(b) ? m_identity->relation(a, b) : 0;
  }

  // r with a fill leaf in place of every node that has the value of
  // operand, and its negation where an odd function makes it minus that.
  // fills counts the leaves used so far.
  [[nodiscard]] expression_recipe replaced(expression_recipe const &r,
                                           expression_recipe const &operand,
                                           sample_point const &point,
                                           std::size_t &fills) const {
    auto const leaf = expression_recipe{fill(fills), {}};
    bool used = false;
    auto out = replaced_by(r, operand, point, leaf, used);
    fills += used ? 1 : 0;
    return out;
  }

  [[nodiscard]] expression_recipe replaced_by(expression_recipe const &r,
                                              expression_recipe const &operand,
                                              sample_point const &point,
                                              expression_recipe const &leaf,
                                              bool &used) const {
    if (r.is_leaf())
      return r;
    int const infinity =
        is_scalar_function(r, point) ? same_infinity(r, operand, point) : 0;
    if (r == operand || same_function_of(r, operand, point, 1) ||
        infinity > 0) {
      used = true;
      return leaf;
    }
    if ((r.args.size() == 1 && std::ranges::find(m_odd, r.op) != m_odd.end() &&
         same_function_of(r, operand, point, -1)) ||
        infinity < 0) {
      used = true;
      return {"neg", {leaf}};
    }
    auto out = r;
    for (auto &a : out.args)
      a = replaced_by(a, operand, point, leaf, used);
    return out;
  }

  shadow_operations m_operations;
  plain_operations m_plain;
  std::vector<sample_point> m_points;
  std::vector<std::string> m_odd;
  std::unique_ptr<operand_identity const> m_identity;
};

using failure_pattern = std::function<bool(failure const &)>;
using node_pattern =
    std::function<bool(expression_recipe const &, std::size_t point)>;

// Whether some node of the recipe matches at the point.
inline bool anywhere(expression_recipe const &r, std::size_t point,
                     node_pattern const &node) {
  return node(r, point) || std::ranges::any_of(r.args, [&](auto const &a) {
           return anywhere(a, point, node);
         });
}

// The ways a built expression is known to be defined where its recipe is
// not, each as a pattern on the reduced failure: its recipe, the point and
// the value the expression has there.
class widening_classes {
public:
  explicit widening_classes(recipe_facts const &facts) : m_facts(facts) {}

  // An infinite value that comes back finite: plain IEEE arithmetic on the
  // recipe gives the expression's value, by evaluation or by a rule that
  // agrees with it. 2/log(0), atan(pow(0,-2)), sign(2/0), exp(log(0)).
  [[nodiscard]] failure_pattern infinite_intermediate() const {
    return [this](failure const &f) {
      return crosses_a_pole(f, [this](auto const &r, std::size_t point) {
        return is_pole(r, point);
      });
    };
  }

  // The same for pow(0, e) with a symbolic e, a pole where e is negative.
  [[nodiscard]] failure_pattern zero_to_a_symbolic_power() const {
    return [this](failure const &f) {
      return crosses_a_pole(f, [this](auto const &r, std::size_t point) {
        return is_pole_of_a_power(r, point) && !m_facts.is_constant(r.args[1]);
      });
    };
  }

  // The named exception of docs/definedness.md, by its cause: an operand
  // is dropped together with the points where it has no value because the
  // value does not depend on it (0*e, e-e, sym(e*skew(A))), depends on it by
  // its sign alone (sign(e), a comparison), because multiples of one pole
  // cancel (2.0/0 + -2/0), or because the recipe with its
  // zero products, zero quotients, zero powers and powers of 1 folded has
  // the observed value there or drops the rest that way (0/0, pow(e,0)).
  [[nodiscard]] failure_pattern dropped_operand() const {
    return [this](failure const &f) {
      if (!f.point)
        return false;
      auto const drops = [&](expression_recipe const &r) {
        return m_facts.ignores_operands_without_value(r, *f.point,
                                                      f.observed) ||
               m_facts.reads_signs_of_operands_without_value(r, *f.point,
                                                             f.observed);
      };
      if (drops(f.recipe))
        return true;
      // a fold of an operand without a value at any point may give a recipe
      // of mixed shapes, which has no value
      try {
        auto const terms = with_reciprocal_terms(f.recipe, *f.point, false);
        if (terms != f.recipe &&
            m_facts.ignores_operands_without_value(terms, *f.point, f.observed))
          return true;
        auto const folded = m_facts.folded(f.recipe);
        return folded != f.recipe &&
               (m_facts.has_the_value(folded, *f.point, f.observed) ||
                drops(folded));
      } catch (std::invalid_argument const &) {
        return false;
      }
    };
  }

  // A function folded with its inverse where the inner operand has no
  // value and is no infinity either: exp(log(e)) for a negative e.
  [[nodiscard]] failure_pattern inverse_pair() const {
    return [this](failure const &f) {
      return f.point &&
             anywhere(f.recipe, *f.point, [this](auto const &r, auto point) {
               static const std::vector<std::pair<std::string, std::string>>
                   pairs = {{"exp", "log"}, {"sin", "asin"}, {"cos", "acos"}};
               if (r.args.size() != 1)
                 return false;
               auto const &inner = r.args[0];
               bool const shape =
                   std::ranges::find(pairs, std::pair{r.op, inner.op}) !=
                   pairs.end();
               return shape && m_facts.lacks_value(inner, point) &&
                      std::ranges::none_of(
                          m_facts.plain_value(inner, point),
                          [](double x) { return std::isinf(x); });
             });
    };
  }

  // The inverse of a matrix times an infinite scalar, which the library
  // takes as the inverse of the matrix over the scalar, hence zero:
  // inv(A * (1/0)).
  [[nodiscard]] failure_pattern inverse_of_an_infinite_multiple() const {
    return [this](failure const &f) {
      return f.point &&
             std::ranges::all_of(f.observed, [](double x) { return x == 0; }) &&
             anywhere(f.recipe, *f.point, [this](auto const &r, auto point) {
               return r.op == "inv" && r.args[0].op == "mul" &&
                      std::ranges::any_of(r.args[0].args, [&](auto const &a) {
                        return is_pole(a, point);
                      });
             });
    };
  }

  // A power so large or small that it folds to inf or 0, and 0 then drops
  // the other factors: pow(e/3, 6561).
  [[nodiscard]] failure_pattern overflowing_power() const {
    return [this](failure const &f) {
      return f.point &&
             anywhere(f.recipe, *f.point, [this](auto const &r, auto point) {
               return r.op == "pow" && m_facts.is_huge(r.args[1], point);
             });
    };
  }

  // Two powers of one base merged in a product or quotient, which loses
  // the points where the single powers have no value: pow(a,e)*pow(a,e),
  // also with other factors between them.
  [[nodiscard]] failure_pattern merged_powers() const {
    return [](failure const &f) {
      return anywhere(f.recipe, 0, [](auto const &r, std::size_t) {
        std::vector<expression_recipe> bases;
        collect_power_bases(r, bases);
        for (std::size_t i = 0; i < bases.size(); ++i)
          if (std::ranges::count(bases, bases[i]) > 1)
            return true;
        return false;
      });
    };
  }

private:
  // Whether the recipe holds such a pole and plain arithmetic carries it
  // to the finite value the expression has: from the recipe as it is spelled,
  // from the infinities the library builds its nodes without a value to, or
  // with the sign of a quotient read off its operands as it is built. A
  // rule that folds the pole to another value does not match; one that agrees
  // with the IEEE limit, as an unguarded exp(log(e)) -> e at e = 0, cannot be
  // told from evaluation.
  [[nodiscard]] bool crosses_a_pole(failure const &f,
                                    node_pattern const &pole) const {
    if (!f.point || !anywhere(f.recipe, *f.point, pole))
      return false;
    auto const carried = [&](components const &plain) {
      return std::ranges::all_of(plain,
                                 [](double x) { return std::isfinite(x); }) &&
             recipe_facts::close(plain, f.observed);
    };
    auto const holds_the_pole = [&](expression_recipe const &r) {
      return anywhere(r, *f.point, pole);
    };
    return carried(m_facts.plain_value(f.recipe, *f.point)) ||
           carried(m_facts.plain_value(
               with_distributed_signs(f.recipe, *f.point), *f.point)) ||
           carried(m_facts.plain_value_as_built(f.recipe, *f.point,
                                                holds_the_pole));
  }

  // r with each term c/0 of a sum, for a nonzero number c, as c*pow(0,-1),
  // as the library builds it: like terms then share one pole.
  [[nodiscard]] expression_recipe with_reciprocal_terms(expression_recipe r,
                                                        std::size_t point,
                                                        bool term) const {
    if (term && r.op == "div" && m_facts.is_zero(r.args[1], point) &&
        m_facts.is_constant(r.args[0]) && !m_facts.is_zero(r.args[0], point))
      return {"mul", {r.args[0], {"pow", {r.args[1], {"k-1", {}}}}}};
    bool const terms =
        r.op == "add" || r.op == "sub" || (term && r.op == "neg");
    for (auto &a : r.args)
      a = with_reciprocal_terms(std::move(a), point, terms);
    return r;
  }

  // r with sign(a/b) as sign(a)/sign(b) and sign(pow(b,-n)) as
  // pow(sign(b),-n), as the library builds them (#893): an infinite b then
  // gives 1 or -1 where a/b gives 0.
  [[nodiscard]] expression_recipe
  with_distributed_signs(expression_recipe r, std::size_t point) const {
    if (r.op == "sign" && r.args.size() == 1) {
      auto const inner = r.args[0];
      if (inner.op == "div")
        r = {"div", {{"sign", {inner.args[0]}}, {"sign", {inner.args[1]}}}};
      else if (inner.op == "pow" &&
               m_facts.is_negative_integer(inner.args[1], point))
        r = {"pow", {{"sign", {inner.args[0]}}, inner.args[1]}};
    }
    for (auto &a : r.args)
      a = with_distributed_signs(std::move(a), point);
    return r;
  }

  // The bases of the powers among the factors of a product or quotient.
  static void collect_power_bases(expression_recipe const &r,
                                  std::vector<expression_recipe> &out) {
    if (r.op == "pow")
      out.push_back(r.args[0]);
    if (r.op == "mul" || r.op == "div")
      for (auto const &a : r.args)
        collect_power_bases(a, out);
  }

  [[nodiscard]] bool is_pole_of_a_power(expression_recipe const &r,
                                        std::size_t point) const {
    return r.op == "pow" && m_facts.is_zero(r.args[0], point) &&
           m_facts.is_negative(r.args[1], point);
  }

  [[nodiscard]] bool is_pole(expression_recipe const &r,
                             std::size_t point) const {
    return (r.op == "div" && m_facts.is_zero(r.args[1], point) &&
            !m_facts.is_zero(r.args[0], point)) ||
           (r.op == "log" && m_facts.is_zero(r.args[0], point)) ||
           (r.op == "atanh" && m_facts.is_unit(r.args[0], point)) ||
           is_pole_of_a_power(r, point) || m_facts.merges_to_a_pole(r, point);
  }

  recipe_facts const &m_facts;
};

// A known gap that holds the failures whose reduced form matches.
inline known_gap gap_of_reduced(std::string issue, failure_pattern pattern,
                                long allowed) {
  return {std::move(issue), std::move(pattern), allowed, true};
}

} // namespace numsim::tenscas::sweep

#endif
