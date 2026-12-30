# TensCAS Documentation

**TensCAS** is a C++23 computer algebra system (CAS) for symbolic
computation in continuum mechanics. It provides three expression domains for
building, simplifying, differentiating, and evaluating symbolic expressions
involving scalars and tensors. It is a compiled library, `NumSim_TensCAS` (static by
default), with an optional parser library, `NumSim_TensCAS_Parser`; see
[Library layout](core.md#library-layout).

## Architecture Overview

```mermaid
graph TB
    subgraph Core["Core Layer"]
        EX[expression / expression_holder]
        VB[visitor_base / visitable_impl]
        OPS[Operators via tag_invoke CPO]
        DIFF[diff CPO]
        DT[domain_traits]
        NB["Node bases: unary_op, binary_op,<br/>n_ary_tree, n_ary_vector"]
    end

    subgraph Scalar["Scalar Domain (21 nodes)"]
        SE[scalar_expression]
        SN["Variables, constants,<br/>arithmetic, functions"]
        SS[Simplifiers: add, sub, mul, pow]
        SV["Visitors: printer, evaluator,<br/>differentiator, substitution"]
    end

    subgraph Tensor["Tensor Domain (19 nodes)"]
        TE[tensor_expression]
        TN["Variables, products,<br/>projections, inverse"]
        TS[Simplifiers: add, sub, mul]
        TV["Visitors: printer, evaluator,<br/>differentiator, substitution"]
    end

    subgraph T2S["Tensor-to-Scalar Domain (13 nodes)"]
        T2SE[tensor_to_scalar_expression]
        T2SN["trace, det, norm, dot,<br/>inner product to scalar"]
        T2SS[Simplifiers: add, sub, mul, pow]
        T2SV["Visitors: printer, evaluator,<br/>differentiator, substitution"]
    end

    Core --> Scalar
    Core --> Tensor
    Core --> T2S
    Tensor -->|"tensor_scalar_mul"| Scalar
    Tensor -->|"tensor_to_scalar_with_tensor_mul"| T2S
    T2S -->|"tensor operand"| Tensor
    T2S -->|"scalar_wrapper"| Scalar
```

## Quick Start

```cpp
#include <numsim_tenscas/numsim_tenscas.h>
#include <numsim_tenscas/tensor/tensor_diff.h>
#include <numsim_tenscas/tensor/tensor_std.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_diff.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_std.h>

using namespace numsim::tenscas;

// Create scalar variables
auto x = make_expression<scalar>("x");
auto y = make_expression<scalar>("y");

// Build scalar expression and evaluate
auto f = x * x + 2 * y;
scalar_evaluator<double> ev;
ev.set(x, 3.0);
ev.set(y, 5.0);
double result = ev.apply(f);  // 19.0

// Create tensor variables (dim=3, rank=2)
auto X = make_expression<tensor>("X", 3, 2);
auto Y = make_expression<tensor>("Y", 3, 2);

// Differentiate trace(X) with respect to X
auto tr = trace(X);
auto dtr = diff(tr, X);  // identity_tensor (rank-2 Kronecker delta)

// Differentiate determinant
auto d = det(X);
auto dd = diff(d, X);    // det(X) * inv(trans(X))
```

## Documentation

| Document | Description |
|----------|-------------|
| [Core Layer](core.md) | Expression system, visitor pattern, operators, node bases, domain traits, errors |
| [Scalar Domain](scalar.md) | 21 node types, operators, simplifiers, visitors, evaluation |
| [Tensor Domain](tensor.md) | 19 node types, index/sequence system, tensor functions, visitors |
| [Tensor-to-Scalar Domain](tensor-to-scalar.md) | 13 node types, trace/det/norm functions, simplifiers |
| [Definedness of rewrites](definedness.md) | Which facts a rewrite needs so that it does not add points to the domain |
| [Canonical spellings](canonical-spellings.md) | Which node is the one spelling of a value that several nodes can build |
| [Compatibility](compatibility.md) | What a release may change (semantic versioning), and what is promised for the parser, threads, definedness and numbers |
| [Public API](public-api.md) | Generated list of nodes, facts, parser functions, entry points and errors; machine-readable in `public_api.json` |
| [Cross-Domain Interactions](cross-domain.md) | Cross-domain nodes, expression lifecycle, build system |
| [Differentiation](differentiation.md) | Symbolic differentiation rules with mathematical notation |
| [String Parser](parser.md) | PEGTL-based parser: grammar, type system, error catalogue, build flag |
