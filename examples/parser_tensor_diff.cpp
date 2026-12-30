// Parser ↔ rest-of-library — parse a tensor-to-scalar expression,
// differentiate it w.r.t. the parser-declared tensor variable, print
// the result.
//
// Shows that parser output is a normal `expression_holder` that the
// existing symbolic algebra (diff, simplification, printing) accepts
// transparently — there's nothing parser-specific downstream.

#include <numsim_tenscas/numsim_tenscas.h>
// The umbrella header above doesn't currently pull in the
// tensor-to-scalar diff routing; include it explicitly so
// `tenscas::diff(t2s_expr, tensor_holder)` resolves.
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h>

#include <iostream>

int main() {
  namespace tenscas = numsim::tenscas;

  std::cout << "=== Parser: Tensor Differentiation ===\n\n";

  // f(A) = trace(A) — d/dA = rank-2 identity tensor I.
  {
    tenscas::parser::symbol_table syms;
    auto f = tenscas::parser::parse_t2s("trace(A{rank=2, dim=3})", syms);
    auto A = tenscas::parser::parse_tensor("A", syms);
    auto df = tenscas::diff(f, A);
    std::cout << "f(A)   = " << tenscas::to_string(f) << "\n";
    std::cout << "df/dA  = " << tenscas::to_string(df)
              << "  (rank-2 identity)\n\n";
  }

  // g(A) = trace(A) * trace(A) = (tr A)^2 — d/dA = 2 * trace(A) * I.
  {
    tenscas::parser::symbol_table syms;
    auto g =
        tenscas::parser::parse_t2s("trace(A{rank=2, dim=3}) * trace(A)", syms);
    auto A = tenscas::parser::parse_tensor("A", syms);
    auto dg = tenscas::diff(g, A);
    std::cout << "g(A)   = " << tenscas::to_string(g) << "\n";
    std::cout << "dg/dA  = " << tenscas::to_string(dg) << "\n\n";
  }

  // h(A) = norm(A) — d/dA = A / norm(A) mathematically. The printer
  // reveals the chain rule's literal form: a `pow(norm(A), -1)`
  // scalar times an `A : I{4}` contraction (A inner-product'd with
  // the rank-4 identity). Downstream simplification could fold
  // `A : I{4}` back to `A`, but the diff visitor doesn't perform
  // that fold inline.
  {
    tenscas::parser::symbol_table syms;
    auto h = tenscas::parser::parse_t2s("norm(A{rank=2, dim=3})", syms);
    auto A = tenscas::parser::parse_tensor("A", syms);
    auto dh = tenscas::diff(h, A);
    std::cout << "h(A)   = " << tenscas::to_string(h) << "\n";
    std::cout << "dh/dA  = " << tenscas::to_string(dh) << "\n";
    std::cout << "  (≡ A / norm(A); the I{4} contraction is the "
                 "chain rule's literal form)\n";
  }

  return 0;
}
