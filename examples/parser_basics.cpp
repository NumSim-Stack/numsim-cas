// Parser basics — parse a scalar expression, declare variable bindings
// through the symbol_table the parser populated, and evaluate.
//
// Include-hygiene: this file uses only the PUBLIC parser headers
// (`<numsim_tenscas/parser/*.h>`). It deliberately does NOT include any
// PEGTL header. If it builds, the public-headers-don't-leak-PEGTL
// constraint holds — internal grammar template instantiations stay
// inside `NumSim_TensCAS_Parser`'s translation units.

#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>

#include <iostream>

int main() {
  namespace tenscas = numsim::tenscas;

  std::cout << "=== Parser Basics ===\n\n";

  // Parse a quadratic; implicitly declares a, b, c, x as scalars.
  tenscas::parser::symbol_table syms;
  auto e = tenscas::parser::parse_scalar("a*x^2 + b*x + c", syms);
  std::cout << "parsed: " << tenscas::to_string(e) << "\n";
  // The printer reorders terms by hash (canonical form), so the
  // printed expression won't match the input order character for
  // character — it's the same expression, terms permuted.
  std::cout << "(printer canonicalizes term order; same expression)\n\n";

  // Evaluate (a=1, b=-3, c=2) at several x; the roots of x^2 - 3x + 2
  // are 1 and 2.
  tenscas::scalar_evaluator<double> ev;
  ev.set(syms.get_or_declare_scalar("a"), 1.0);
  ev.set(syms.get_or_declare_scalar("b"), -3.0);
  ev.set(syms.get_or_declare_scalar("c"), 2.0);

  std::cout << "f(x) = x^2 - 3x + 2 sampled:\n";
  for (double x : {0.0, 1.0, 1.5, 2.0, 3.0}) {
    ev.set(syms.get_or_declare_scalar("x"), x);
    std::cout << "  f(" << x << ") = " << ev.apply(e) << "\n";
  }

  return 0;
}
