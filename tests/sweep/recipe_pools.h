#ifndef SWEEP_RECIPE_POOLS_H
#define SWEEP_RECIPE_POOLS_H

#include "recipe_generator.h"

#include <numsim_tenscas/numsim_tenscas.h>

#include <string>
#include <type_traits>

namespace numsim::tenscas::sweep {

struct recipe_pool {
  leaf_pool leaves;
  operation_pool operations;

  recipe_pool &operator+=(recipe_pool const &other) {
    leaves.insert(leaves.end(), other.leaves.begin(), other.leaves.end());
    operations.insert(operations.end(), other.operations.begin(),
                      other.operations.end());
    return *this;
  }
};

namespace sorts {
// A constant that only appears as the exponent of a power.
inline const std::string exponent = "exponent";
} // namespace sorts

// The operation tag of a function of the domain table.
template <class Function> std::string operation_tag() {
  if constexpr (std::is_same_v<Function, detail::fn_negative>)
    return "neg";
  else
    return std::string{Function::name};
}

// Calls visit.operator()<Function>() for every function of a domain table.
template <class... Entries, class Visitor>
void for_each_function(detail::function_table<Entries...>,
                       Visitor const &visit) {
  (visit.template operator()<typename Entries::function>(), ...);
}

// One row per function of the table, so that a new function is swept.
template <class Table>
void add_functions(recipe_pool &p, std::string const &sort) {
  for_each_function(Table{}, [&]<class Function>() {
    p.operations.push_back({operation_tag<Function>(), sort, {sort}});
  });
}

// What a domain contributes to the sweep: its sort and its rows. pool() holds
// the rows of the domains it is built on as well.
template <class Expression> struct sweep_domain;

template <> struct sweep_domain<scalar_expression> {
  static std::string const &sort() { return sorts::scalar; }

  static recipe_pool pool() {
    using namespace sorts;
    recipe_pool p;
    // Free, positive (p) and negative (n) symbols; exact and double numbers.
    p.leaves = {{"x", scalar, 2},   {"y", scalar, 2},   {"p", scalar},
                {"n", scalar},      {"2", scalar},      {"-1", scalar},
                {"3", scalar},      {"1/2", scalar},    {"2.0", scalar},
                {"-0.5", scalar},   {"1/3", scalar},    {"-2", scalar},
                {"0", scalar},      {"0.0", scalar},    {"k2", exponent},
                {"k3", exponent},   {"k-1", exponent},  {"k-2", exponent},
                {"k4", exponent},   {"k1/2", exponent}, {"k-1/2", exponent},
                {"k1/3", exponent}, {"k3/2", exponent}, {"1e200", scalar},
                {"1e-200", scalar}, {"1e300", scalar},  {"1e-300", scalar}};
    p.operations = {{"add", scalar, {scalar, scalar}, 2, true},
                    {"sub", scalar, {scalar, scalar}, 2},
                    {"mul", scalar, {scalar, scalar}, 4, true},
                    {"div", scalar, {scalar, scalar}, 2},
                    {"pow", scalar, {scalar, scalar}, 2},
                    {"pow", scalar, {scalar, exponent}, 4}};
    add_functions<scalar_function_table>(p, scalar);
    return p;
  }
};

template <> struct sweep_domain<tensor_to_scalar_expression> {
  static std::string const &sort() { return sorts::t2s; }

  static recipe_pool pool() {
    using namespace sorts;
    recipe_pool p = sweep_domain<scalar_expression>::pool();
    p.leaves.insert(p.leaves.end(), {{"A", tensor}, {"B", tensor}});
    for (auto const *f : {"trace", "det", "norm"})
      p.operations.push_back({f, t2s, {tensor}, 3});
    add_functions<tensor_to_scalar_function_table>(p, t2s);
    for (auto const &[l, r] :
         {std::pair{t2s, t2s}, {scalar, t2s}, {t2s, scalar}}) {
      p.operations.push_back({"add", t2s, {l, r}, 1, true});
      p.operations.push_back({"sub", t2s, {l, r}});
      p.operations.push_back({"mul", t2s, {l, r}, 2, true});
      p.operations.push_back({"div", t2s, {l, r}});
    }
    p.operations.push_back({"pow", t2s, {t2s, exponent}, 3});
    return p;
  }
};

template <> struct sweep_domain<tensor_expression> {
  static std::string const &sort() { return sorts::tensor; }

  static recipe_pool pool() {
    using namespace sorts;
    recipe_pool p = sweep_domain<tensor_to_scalar_expression>::pool();
    p.operations.insert(p.operations.end(),
                        {{"add", tensor, {tensor, tensor}, 2, true},
                         {"sub", tensor, {tensor, tensor}, 2},
                         {"mul", tensor, {tensor, tensor}, 2},
                         {"mul", tensor, {scalar, tensor}, 2, true},
                         {"mul", tensor, {tensor, scalar}, 1, true},
                         {"mul", tensor, {t2s, tensor}, 1, true},
                         {"mul", tensor, {tensor, t2s}, 1, true}});
    for (auto const *f :
         {"neg", "trans", "sym", "skew", "dev", "vol", "inv", "cof"})
      p.operations.push_back({f, tensor, {tensor}});
    // The isotropic functions, whose derivatives are spectral guards.
    for (auto const *f : {"log", "sqrt", "exp"})
      p.operations.push_back({f, tensor, {tensor}});
    return p;
  }
};

} // namespace numsim::tenscas::sweep

#endif // SWEEP_RECIPE_POOLS_H
