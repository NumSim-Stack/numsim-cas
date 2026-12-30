#ifndef FUNCTIONTABLETEST_H
#define FUNCTIONTABLETEST_H

#include "numsim_tenscas/core/simplifier/function_rules.h"
#include "numsim_tenscas/numsim_tenscas.h"
#include "numsim_tenscas/scalar/visitors/scalar_assumption_propagator.h"
#include "numsim_tenscas/scalar/visitors/scalar_evaluator.h"
#include "numsim_tenscas/tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h"
#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <concepts>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <variant>

namespace numsim::tenscas {

namespace {

// Points on both sides of zero and of the unit interval.
constexpr std::array function_table_grid{-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0};

// A node with one argument of its own domain: a function of that argument.
template <typename Node, typename Expression>
concept function_node_of =
    std::same_as<typename Node::expr_base_t, Expression> &&
    !std::same_as<Node, scalar_named_expression>;

template <typename Table, typename Node>
concept has_table_entry =
    requires { typename detail::function_entry_of<Table, Node>; };

static_assert(has_table_entry<scalar_function_table, scalar_sin>);
static_assert(!has_table_entry<scalar_function_table, scalar_add>);

template <typename... Entries, typename F>
void for_each_entry(detail::function_table<Entries...>, F const &f) {
  (f.template operator()<Entries>(), ...);
}

template <typename... Nodes, typename F>
void for_each_node(type_list<Nodes...>, F const &f) {
  (f.template operator()<Nodes>(), ...);
}

// Whether the number v has the fact.
bool number_has(numeric_assumption const &fact, double v) {
  return std::visit(
      [v]<typename Fact>(Fact const &) {
        if constexpr (std::is_same_v<Fact, positive>)
          return v > 0.0;
        else if constexpr (std::is_same_v<Fact, negative>)
          return v < 0.0;
        else if constexpr (std::is_same_v<Fact, nonnegative>)
          return v >= 0.0;
        else if constexpr (std::is_same_v<Fact, nonpositive>)
          return v <= 0.0;
        else if constexpr (std::is_same_v<Fact, nonzero>)
          return v != 0.0;
        else if constexpr (std::is_same_v<Fact, integer>)
          return std::isfinite(v) && v == std::round(v);
        else if constexpr (std::is_same_v<Fact, rational>) {
          // A small denominator: a double alone cannot show rationality, and
          // the range values that may claim it are small fractions.
          if (!std::isfinite(v))
            return false;
          for (int d = 1; d <= 64; ++d)
            if (std::abs(v * d - std::round(v * d)) <= 1e-12 * d)
              return true;
          return false;
        } else if constexpr (std::is_same_v<Fact, real_tag>)
          return !std::isnan(v);
        else
          return false;
      },
      fact);
}

// The value of Node(u) at u = v: in the scalar domain, or in the
// tensor-to-scalar domain as Node(tr(X)) with tr(X) = v.
template <typename Node> std::function<double(double)> scalar_node_value() {
  auto [x] = make_scalar_variable("x");
  expression_holder<scalar_expression> const e = make_expression<Node>(x);
  return [x, e](double v) {
    scalar_evaluator<double> ev;
    ev.set(x, v);
    return ev.apply(e);
  };
}

template <typename Node> std::function<double(double)> t2s_node_value() {
  auto const X = make_expression<tensor>("X", 3, 2);
  expression_holder<tensor_to_scalar_expression> const e =
      make_expression<Node>(trace(X));
  return [X, e](double v) {
    auto const data = std::make_shared<tensor_data<double, 3, 2>>();
    for (std::size_t i = 0; i < 9; ++i)
      data->raw_data()[i] = i == 0 ? v : 0.0;
    tensor_to_scalar_evaluator<double> ev;
    ev.set(X, data);
    return ev.apply(e);
  };
}

// The entry's domain and poles agree with the values: a pole is ±inf and
// nothing else is; a stated domain has a value at every number it admits
// and none at any other, apart from poles.
template <typename Entry>
void expect_domain_and_poles(std::function<double(double)> const &value,
                             std::string const &what) {
  for (double const v : function_table_grid) {
    double const y = value(v);
    EXPECT_EQ(Entry::poles::at(v), std::isinf(y)) << what << " at " << v;
    if constexpr (Entry::domain_stated) {
      bool const admitted = Entry::domain::admit(scalar_number{v});
      EXPECT_EQ(admitted, !std::isnan(y) && !std::isinf(y))
          << what << " at " << v;
    }
  }
}

} // namespace

// Every function node of the scalar and tensor-to-scalar domains has an
// entry, every entry is such a node, and a tensor-to-scalar function is one
// of the scalar functions.
TEST(FunctionTable, EveryFunctionNodeHasAnEntry) {
  for_each_node(scalar_node_types{}, []<typename Node>() {
    if constexpr (function_node_of<Node, scalar_expression>) {
      EXPECT_TRUE((has_table_entry<scalar_function_table, Node>))
          << typeid(Node).name();
    }
  });
  for_each_node(tensor_to_scalar_node_types{}, []<typename Node>() {
    if constexpr (function_node_of<Node, tensor_to_scalar_expression>) {
      EXPECT_TRUE((has_table_entry<tensor_to_scalar_function_table, Node>))
          << typeid(Node).name();
    }
  });

  auto const check = []<typename Traits, typename Entry>() {
    using node = typename Entry::node;
    using fn = typename Entry::function;
    static_assert(function_node_of<node, typename Traits::expression_type>);
    if constexpr (detail::has_function<Traits, fn>)
      static_assert(std::same_as<detail::function_node<Traits, fn>, node>);
  };
  for_each_entry(scalar_function_table{}, [&]<typename Entry>() {
    check.template operator()<domain_traits<scalar_expression>, Entry>();
  });
  for_each_entry(tensor_to_scalar_function_table{}, [&]<typename Entry>() {
    check.template
    operator()<domain_traits<tensor_to_scalar_expression>, Entry>();
    bool in_scalar = false;
    for_each_entry(scalar_function_table{}, [&]<typename Scalar>() {
      in_scalar =
          in_scalar ||
          std::same_as<typename Scalar::function, typename Entry::function>;
    });
    EXPECT_TRUE(in_scalar) << Entry::function::name;
  });
}

// The domain and the poles of each entry are those of the evaluated node, in
// both domains.
TEST(FunctionTable, DomainsAndPolesMatchTheNumbers) {
  for_each_entry(scalar_function_table{}, []<typename Entry>() {
    expect_domain_and_poles<Entry>(scalar_node_value<typename Entry::node>(),
                                   "scalar " +
                                       std::string(Entry::function::name));
  });
  for_each_entry(tensor_to_scalar_function_table{}, []<typename Entry>() {
    expect_domain_and_poles<Entry>(t2s_node_value<typename Entry::node>(),
                                   "tensor-to-scalar " +
                                       std::string(Entry::function::name));
  });
}

// The range facts of f(c) for a number c hold for its value, where it has
// one.
TEST(FunctionTable, RangesHoldWhereTheFunctionIsDefined) {
  for_each_entry(scalar_function_table{}, []<typename Entry>() {
    auto const value = scalar_node_value<typename Entry::node>();
    for (double const v : function_table_grid) {
      double const y = value(v);
      if (std::isnan(y))
        continue;
      auto const argument = propagate_assumptions(make_scalar_constant(v));
      for (auto const &fact : Entry::range::of(argument).data())
        EXPECT_TRUE(number_has(fact, y)) << Entry::function::name << " at " << v
                                         << ": fact " << fact.index();
    }
  });
}

// f(-u) = sign·f(u) for an odd or even function.
TEST(FunctionTable, ParityMatchesTheNumbers) {
  for_each_entry(scalar_function_table{}, []<typename Entry>() {
    using parity = typename Entry::parity;
    if constexpr (detail::has_parity<parity>) {
      auto const value = scalar_node_value<typename Entry::node>();
      for (double const v : function_table_grid) {
        double const y = value(v);
        double const mirrored = value(-v);
        EXPECT_EQ(std::isnan(y), std::isnan(mirrored))
            << Entry::function::name << " at " << v;
        if (!std::isnan(y)) {
          EXPECT_EQ(mirrored, parity::sign * y)
              << Entry::function::name << " at " << v;
        }
      }
    }
  });
}

} // namespace numsim::tenscas

#endif // FUNCTIONTABLETEST_H
