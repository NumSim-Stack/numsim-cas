#ifndef FUNCTIONTABLEAGREEMENTTEST_H
#define FUNCTIONTABLEAGREEMENTTEST_H

// Temporary: the old lists and the function table agree for every function.
// Removed with the old lists.

#include "FunctionTableTest.h"

#include <set>
#include <vector>

namespace numsim::cas {

namespace {

template <typename Table, typename Node>
concept has_old_entry =
    requires { typename detail::argument_facts<Table, Node>; };

template <typename Fn, typename Entry> struct old_parity {
  static constexpr int sign = 0;
};
template <typename Fn, int Sign>
struct old_parity<Fn, detail::parity<Fn, Sign>> {
  static constexpr int sign = Sign;
};

template <typename Fn, typename... Entries>
constexpr int old_parity_sign(detail::rule_list<Entries...>) {
  return (old_parity<Fn, Entries>::sign + ... + 0);
}

template <typename Table, typename OldTable> void expect_same_domains() {
  for_each_entry(Table{}, []<typename Entry>() {
    using node = typename Entry::node;
    if constexpr (has_old_entry<OldTable, node>) {
      EXPECT_TRUE(Entry::domain_stated) << Entry::function::name;
      if constexpr (Entry::domain_stated) {
        EXPECT_TRUE((std::same_as<detail::argument_facts<OldTable, node>,
                                  typename Entry::domain>))
            << Entry::function::name;
      }
    }
  });
}

// The facts of m by their index.
std::set<std::size_t> as_set(numeric_assumption_manager const &m) {
  std::set<std::size_t> r;
  for (auto const &f : m.data())
    r.insert(f.index());
  return r;
}

// Arguments with each combination of sign facts the ranges read.
std::vector<expression_holder<scalar_expression>> range_arguments() {
  std::vector<std::vector<numeric_assumption>> const facts{
      {},
      {positive{}},
      {negative{}},
      {nonnegative{}},
      {nonpositive{}},
      {nonzero{}},
      {nonpositive{}, nonzero{}},
      {nonnegative{}, nonzero{}},
      {integer{}},
      {real_tag{}},
      {real_tag{}, positive{}},
      {real_tag{}, nonpositive{}},
  };
  std::vector<expression_holder<scalar_expression>> args;
  int i = 0;
  for (auto const &fs : facts) {
    auto [u] = make_scalar_variable("u" + std::to_string(i++));
    for (auto const &f : fs)
      std::visit(
          [&u](auto const &tag) {
            if constexpr (requires { u.assumption(tag); })
              u.assumption(tag);
          },
          f);
    args.push_back(u);
  }
  auto [y] = make_scalar_variable("y");
  args.push_back(exp(y));
  args.push_back(-exp(y));
  return args;
}

} // namespace

TEST(FunctionTableAgreement, DomainsAgreeWithTheOldLists) {
  expect_same_domains<scalar_function_table, scalar_function_domains>();
  expect_same_domains<tensor_to_scalar_function_table,
                      tensor_to_scalar_function_domains>();
  // A scalar node the old list left out is the one whose domain is unstated.
  for_each_entry(scalar_function_table{}, []<typename Entry>() {
    EXPECT_EQ(Entry::domain_stated,
              (has_old_entry<scalar_function_domains, typename Entry::node>))
        << Entry::function::name;
  });
}

TEST(FunctionTableAgreement, ParityAgreesWithTheRuleLists) {
  auto const check = []<typename Fn>() {
    using parity = typename detail::function_properties<Fn>::parity;
    constexpr int old =
        old_parity_sign<Fn>(typename detail::function_rules<Fn>::type{});
    if constexpr (detail::has_parity<parity>) {
      EXPECT_EQ(old, parity::sign) << Fn::name;
    } else {
      EXPECT_EQ(old, 0) << Fn::name;
    }
  };
  [&]<typename... Fns>(detail::rule_list<Fns...>) {
    (
        [&] {
          if constexpr (requires {
                          typename detail::function_properties<Fns>::parity;
                        }) {
            check.template operator()<Fns>();
          }
        }(),
        ...);
  }(detail::all_functions{});
}

// Both scalar fact visitors give the table's range for every function and
// every argument.
TEST(FunctionTableAgreement, RangesAgreeWithTheVisitors) {
  auto const args = range_arguments();
  for_each_entry(scalar_function_table{}, [&]<typename Entry>() {
    using node = typename Entry::node;
    for (auto const &u : args) {
      auto const expected = as_set(Entry::range::of(propagate_assumptions(u)));
      expression_holder<scalar_expression> const eager =
          make_expression<node>(u);
      EXPECT_EQ(as_set(propagate_assumptions(eager)), expected)
          << "eager " << Entry::function::name << "(" << to_string(u) << ")";
      expression_holder<scalar_expression> const lazy =
          make_expression<node>(u);
      infer_assumptions(lazy);
      EXPECT_EQ(as_set(lazy.data()->assumptions()), expected)
          << "lazy " << Entry::function::name << "(" << to_string(u) << ")";
    }
  });
}

} // namespace numsim::cas

#endif // FUNCTIONTABLEAGREEMENTTEST_H
