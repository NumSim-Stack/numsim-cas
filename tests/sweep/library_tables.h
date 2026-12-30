#ifndef SWEEP_LIBRARY_TABLES_H
#define SWEEP_LIBRARY_TABLES_H

#include "library_builder.h"
#include "recipe_pools.h"

namespace numsim::tenscas::sweep {

// The leaves of all three domains as library expressions.
inline library_leaves make_library_leaves() {
  auto const c = [](auto v) { return make_scalar_constant(v); };
  library_leaves l;
  l.scalar_symbol("x");
  l.scalar_symbol("y");
  l.scalar_symbol("p", [](scalar_holder &s) { s.assumption(positive{}); });
  l.scalar_symbol("n", [](scalar_holder &s) { s.assumption(negative{}); });
  l.tensor_symbol("A");
  l.tensor_symbol("B");
  for (int v : {2, -1, 3, -2, 0}) {
    l.constant(std::to_string(v), c(v));
    l.constant("k" + std::to_string(v), c(v));
  }
  l.constant("k4", c(4));
  l.constant("2.0", c(2.0));
  l.constant("-0.5", c(-0.5));
  l.constant("0.0", c(0.0));
  // Out of the double range in a product or a quotient.
  for (auto const &[id, v] :
       {std::pair{"1e200", 1e200}, std::pair{"1e-200", 1e-200},
        std::pair{"1e300", 1e300}, std::pair{"1e-300", 1e-300}})
    l.constant(id, c(v));
  // Their exact counterparts, which only a rebuild uses.
  for (int k : {200, 300}) {
    auto const large = pow(c(10), c(k));
    l.constant("10^" + std::to_string(k), large);
    l.constant("10^-" + std::to_string(k), c(1) / large);
  }
  l.constant("1/2", c(1) / c(2));
  l.constant("1/3", c(1) / c(3));
  l.constant("k1/2", c(1) / c(2));
  l.constant("k-1/2", c(-1) / c(2));
  l.constant("k1/3", c(1) / c(3));
  l.constant("k3/2", c(3) / c(2));
  return l;
}

// The public operators and functions behind every operation tag.
inline library_operations make_library_operations() {
  using S = scalar_holder;
  using T = t2s_holder;
  using X = tensor_holder;
  library_operations t;
  auto const add = [](auto const &a, auto const &b) { return a + b; };
  auto const sub = [](auto const &a, auto const &b) { return a - b; };
  auto const mul = [](auto const &a, auto const &b) { return a * b; };
  auto const div = [](auto const &a, auto const &b) { return a / b; };
  auto const power = [](auto const &a, auto const &b) { return pow(a, b); };
  auto const neg = [](auto const &a) { return -a; };
  // The public function of every entry of a domain table.
  auto const functions =
      [&]<class Holder, class Table>(std::type_identity<Holder>, Table table) {
        for_each_function(table, [&]<class Function>() {
          t.define<Holder>(operation_tag<Function>(),
                           [](Holder const &a) { return Function::call(a); });
        });
      };
  // One row per operand pairing of a number-valued operation.
  auto const numeric = [&]<class L, class R>(std::type_identity<L>,
                                             std::type_identity<R>) {
    t.define<L, R>("add", add);
    t.define<L, R>("sub", sub);
    t.define<L, R>("mul", mul);
    t.define<L, R>("div", div);
  };
  numeric(std::type_identity<S>{}, std::type_identity<S>{});
  numeric(std::type_identity<T>{}, std::type_identity<T>{});
  numeric(std::type_identity<S>{}, std::type_identity<T>{});
  numeric(std::type_identity<T>{}, std::type_identity<S>{});
  t.define<S, S>("pow", power);
  t.define<T, S>("pow", power);

  functions(std::type_identity<S>{}, scalar_function_table{});
  functions(std::type_identity<T>{}, tensor_to_scalar_function_table{});
  t.define<X>("trace", [](X const &a) { return trace(a); });
  t.define<X>("det", [](X const &a) { return det(a); });
  t.define<X>("norm", [](X const &a) { return norm(a); });

  t.define<X, X>("add", add);
  t.define<X, X>("sub", sub);
  t.define<X, X>("mul", mul);
  t.define<S, X>("mul", mul);
  t.define<X, S>("mul", mul);
  t.define<T, X>("mul", mul);
  t.define<X, T>("mul", mul);
  t.define<X>("neg", neg);
  t.define<X>("trans", [](X const &a) { return trans(a); });
  t.define<X>("sym", [](X const &a) { return sym(a); });
  t.define<X>("skew", [](X const &a) { return skew(a); });
  t.define<X>("dev", [](X const &a) { return dev(a); });
  t.define<X>("vol", [](X const &a) { return vol(a); });
  t.define<X>("inv", [](X const &a) { return inv(a); });
  t.define<X>("log", [](X const &a) { return log(a); });
  t.define<X>("sqrt", [](X const &a) { return sqrt(a); });
  t.define<X>("exp", [](X const &a) { return exp(a); });
  t.define<X>("cof", [](X const &a) { return cof(a); });
  return t;
}

} // namespace numsim::tenscas::sweep

#endif // SWEEP_LIBRARY_TABLES_H
