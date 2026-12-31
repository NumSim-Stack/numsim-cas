# Cross-Domain Interactions

The three expression domains (scalar, tensor, tensor-to-scalar) are not fully
isolated -- they interact through cross-domain nodes, operator promotions, and
recursive visitor traversals. This document covers these interactions, the
expression lifecycle, and the build system.

## Cross-Domain Expression Types

```mermaid
graph LR
    subgraph Scalar
        S[scalar_expression]
    end

    subgraph Tensor
        T[tensor_expression]
        TSM[tensor_scalar_mul]
        T2STM[tensor_to_scalar_with_tensor_mul]
    end

    subgraph T2S["Tensor-to-Scalar"]
        T2S_E[tensor_to_scalar_expression]
        SW[tensor_to_scalar_scalar_wrapper]
    end

    S -->|"LHS"| TSM
    T -->|"RHS"| TSM
    T2S_E -->|"LHS"| T2STM
    T -->|"RHS"| T2STM
    S -->|"child"| SW
```

### `tensor_scalar_mul` (Scalar x Tensor -> Tensor)

**File:** `tensor/operators/scalar/tensor_scalar_mul.h`

A `binary_op` with `scalar_expression` as LHS and `tensor_expression` as RHS.
Result is a tensor expression.

```cpp
auto c = make_expression<scalar_constant>(2.0);
auto X = make_expression<tensor>("X", 3, 2);
auto scaled = c * X;  // tensor_scalar_mul node
```

**Hash behavior:** When the scalar LHS is a constant, the hash is set to the
RHS hash only (the constant coefficient does not affect ordering). This enables
simplifications like `2*X + 3*X = 5*X` by hash-matching the tensor parts.

### `tensor_to_scalar_with_tensor_mul` (T2S x Tensor -> Tensor)

**File:** `tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h`

A `binary_op` with `tensor_expression` as LHS and `tensor_to_scalar_expression`
as RHS (stored in a cross-domain binary_op). Result is a tensor expression.

```cpp
auto X = make_expression<tensor>("X", 3, 2);
auto f = det(X);  // tensor_to_scalar_expression
// f * X is a tensor_to_scalar_with_tensor_mul node
```

This node arises primarily during differentiation when the product rule
creates terms like `f * dA/dX` where `f` is a T2S expression.

### `tensor_to_scalar_scalar_wrapper` (Scalar -> T2S)

**File:** `tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h`

A `unary_op` wrapping a `scalar_expression` as a T2S expression. Enables
scalar constants and variables to participate in T2S arithmetic.

```cpp
auto x = make_expression<scalar>("x");
auto tr = trace(X);
auto sum = tr + x;  // x is promoted to T2S via scalar_wrapper
```

## Cross-Domain Differentiation

Differentiation is the primary mechanism driving cross-domain interactions.

```mermaid
flowchart TD
    A["diff(tensor_expr, tensor_arg)"] --> B[tensor_differentiation visitor]
    C["diff(t2s_expr, tensor_arg)"] --> D[tensor_to_scalar_differentiation visitor]

    B -->|"tensor_to_scalar_with_tensor_mul node"| D
    D -->|"tensor child"| B

    B --> E["Result: tensor_expression<br/>(rank = rank_expr + rank_arg)"]
    D --> F["Result: tensor_expression<br/>(rank = rank_arg)"]
```

### How Cross-Domain Recursion Works

1. **Tensor diff encounters T2S child:**
   When differentiating `tensor_to_scalar_with_tensor_mul` (f * A), the tensor
   differentiator calls `diff(f, X)` which invokes the T2S differentiator.

2. **T2S diff encounters tensor child:**
   When differentiating `trace(A)`, the T2S differentiator calls `diff(A, X)`
   which invokes the tensor differentiator.

### Circular Include Resolution

The `.h` headers forward-declare the cross-domain `tag_invoke` overloads. Actual
definitions live in `.cpp` files that include both domain headers:

```
tensor_differentiation.h              tensor_to_scalar_differentiation.h
  (forward-declares t2s diff)           (forward-declares tensor diff)
         |                                       |
         v                                       v
tensor_differentiation.cpp            tensor_to_scalar_differentiation.cpp
  #include tensor_diff.h               #include tensor_diff.h
  #include t2s_diff.h                  #include t2s_diff.h
```

### Cross-Domain Differentiation Examples

**Determinant of tensor** (T2S -> tensor):

$$\frac{\partial \det(\mathbf{A})}{\partial \mathbf{X}} = \det(\mathbf{A}) \cdot \mathbf{A}^{-\top} : \frac{\partial \mathbf{A}}{\partial \mathbf{X}}$$

**Scalar-tensor product** (tensor with T2S coefficient):

$$\frac{\partial (f \cdot \mathbf{A})}{\partial \mathbf{X}} = f \cdot \frac{\partial \mathbf{A}}{\partial \mathbf{X}} + \mathbf{A} \otimes \frac{\partial f}{\partial \mathbf{X}}$$

## Cross-Domain Visitors

### Evaluators

Each domain's evaluator contains internal evaluators for dependent domains:

| Evaluator | Internal Evaluators |
|-----------|-------------------|
| `scalar_evaluator<V>` | (none -- leaf domain) |
| `tensor_evaluator<V>` | `scalar_evaluator<V>` |
| `tensor_to_scalar_evaluator<V>` | `tensor_evaluator<V>`, `scalar_evaluator<V>` |

Symbol bindings propagate through the chain. When setting a tensor value on a
T2S evaluator, it is forwarded to the internal tensor evaluator.

### Substitution

Each domain's substitution visitor is templated on `TargetBase`, enabling
cross-domain replacement:

```cpp
// Replace scalar variable inside a tensor expression
auto result = substitute(tensor_expr, old_scalar, new_scalar);

// Replace tensor variable inside a T2S expression
auto result = substitute(t2s_expr, old_tensor, new_tensor);
```

### Printers

Each domain's printer can recurse into dependent domains:
- `tensor_printer` handles `tensor_scalar_mul` by printing the scalar child.
- `tensor_to_scalar_printer` prints tensor children within `tensor_trace`,
  `tensor_det`, etc.

## Expression Lifecycle

```mermaid
flowchart LR
    A[Construction] --> B[Simplification]
    B --> C[Differentiation]
    C --> B
    B --> D[Substitution]
    D --> B
    B --> E[Evaluation]

    A -.- A1["make_expression&lt;Node&gt;(args)"]
    B -.- B1["Automatic via operators<br/>+ simplifier visitors"]
    C -.- C1["diff(expr, arg)<br/>via tag_invoke CPO"]
    D -.- D1["substitute(expr, old, new)<br/>via tag_invoke CPO"]
    E -.- E1["evaluator.apply(expr)<br/>via visitor pattern"]
```

### 1. Construction

Expressions are built using `make_expression<Node>(args...)` or operator
overloads. Each node is allocated on the heap and wrapped in an
`expression_holder` (shared pointer).

### 2. Simplification

Happens **automatically** during construction. When operators (`+`, `-`, `*`, `/`)
are called, they dispatch to simplifier visitors that apply algebraic rules
before creating the result node. Key rules:

- Constant folding: `2 + 3 = 5`
- Identity elimination: `x + 0 = x`, `x * 1 = x`
- Like-term collection: `x + x = 2*x`
- Power combination: `x * x = pow(x, 2)`
- Nested flattening: `(a + b) + c` merges into single `add` node

### 3. Differentiation

Invoked via the `diff(expr, arg)` CPO. Returns a new expression tree
representing the symbolic derivative. The result undergoes simplification
through the same operator pipeline.

### 4. Substitution

Replaces sub-expressions: `substitute(expr, old, new)`. Rebuilds the expression
tree with all occurrences of `old` replaced by `new`.

An occurrence need not be a whole node. Matching is done by strategies
(`core/match_strategy.h`, `core/structural_match.h`), tried in order:

| Strategy | Matches | Result |
|---|---|---|
| `exact_node_match` | the node is `old` | `new` |
| `sub_multiset_match` on sums | the terms of `old` are among the node's terms, each with the same coefficient ratio `k` (the constant counts as a term) | `k*new + rest` |
| `sub_multiset_match` on products | the bases of `old` are among the node's factors; `k` is the largest whole number of copies that fits | `pow(new, k) * rest` |
| `power_match` | `pow(b, e)` against `pow(b, m)` | `pow(new, k) * pow(b, e - k*m)` |

So `substitute(x*y*n, x*y, n)` gives `pow(n,2)`, `substitute(x+y+n, x+y, n)`
gives `2*n` and `substitute(pow(x,4), pow(x,2), y)` gives `pow(y,2)`. Only exact
numbers (integers, rationals) divide out. A power match is refused where it
would change the domain: `pow(x,3)` against `pow(x,3/2)` needs `x` known
nonnegative, and a negative `k` needs `m > 0`. The tensor domain has no n-ary
product, so there a power matches only as a whole multiple.

A pattern's numeric coefficient divides out of a product node's coefficient:
`substitute(3*x, 2*x, t)` is `(3/2)*t` and `substitute(x*y, 2*x, t)` is
`(1/2)*t*y`. A lone factor is not a product, so `substitute(x, 2*x, t)` stays
`x`. A negated product counts as coefficient `-1`: `-(x*y)` matches in
`x*y*z`, giving `-t*z`. When nothing has to be divided, the node's coefficient
is kept as it is, so `0.5*x*y*z` against `x*y` gives `0.5*t*z`.

A site matched with `k != 1` is not distributed again on the way back:
`substitute(substitute(2*x+2*y+z, x+y, t), t, x+y)` is `2*(x+y)+z`. It has the
same value as the input but not the same structure.

`substitute(expr, old, new, exact_match)` replaces whole nodes only.
`substitute(expr, old, new, strategy)` takes any `match_strategy` of the
target domain. Every entry point checks the replacement against the facts
of `old` that rest on assertions, since a fold may have used them and erased
the operation that did. A refused call names the missing fact; give the
replacement that fact (for example, make it a symbol asserted positive) to
satisfy it.

- A symbol `old` needs its asserted facts: for a symmetric `S`,
  `substitute(skew(S), S, G)` throws for a general `G` and gives `0` for
  `sym(X)`.
- A compound `old` needs the facts inferred for it that a copy without the
  assertions lacks: every symbol with asserted facts below it, in any domain,
  is replaced by a fresh symbol without them, and the facts of that copy
  follow from the structure of the pattern as stored. For positive `p` and `q`, `sqrt(pow(p*q,2))`
  is `p*q`, so `substitute(sqrt(pow(p*q,2)), p*q, t)` throws for an
  unconstrained `t` and gives `t` for a positive one. `pow(x,2)+p` needs
  `positive`, which only `p` gives. The same holds for tensor space and
  algebra facts (`S+T` for symmetric `S`, `T`) and tensor-to-scalar facts
  (`det(C)` for positive definite `C`).
- Facts that follow from the structure of the pattern as stored, after its own
  folds, are never required: `norm(dev(S))` for a symmetric `S` takes an
  unconstrained replacement, as `norm` is nonnegative anyway. A fold can make a
  fact rest on an assertion: for a symmetric `S`, `trans(S*X)*(S*X)` is stored
  as `trans(X)*pow(S,2)*X`, so its symmetry is required. This leaves a known gap: `abs(pow(x,2))`
  folds to `pow(x,2)`, and `substitute(abs(pow(x,2)), pow(x,2), t)` gives
  `t`, where `abs(t)` would hold for a negative `t`.

`substitute_counted(expr, old, new)`, and its
`exact_match` and strategy forms, return a `substitution_result{expr, count}`;
`count == 0` means `old` did not occur.

### 5. Evaluation

Converts symbolic expressions to numeric values. Requires binding variables
to numeric values via `evaluator.set(symbol, value)`, then calling
`evaluator.apply(expr)`.

## Build System

### CMake Configuration

The project uses CMake with C++23 standard.

```cmake
cmake_minimum_required(VERSION 3.14)
project(numsim_tenscas)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
```

### Source Discovery

Uses `GLOB_RECURSE` to auto-discover all `.cpp` files under `src/`:

```cmake
file(GLOB_RECURSE SOURCES "src/*.cpp")
```

New `.cpp` files are automatically included after running `cmake -B build`.

### Dependencies

- **tmech** -- tensor mechanics library for numeric evaluation. Fetched
  automatically if not found via `FetchContent`.
- **GTest** -- Google Test framework for unit tests (optional, controlled by
  `BUILD_TESTS`).

### Building

```bash
cmake -B build
cmake --build build
```

### Testing

```bash
cmake --build build
cd build && ctest
```

Tests are organized in header files under `tests/`:

| Test File | Coverage |
|-----------|----------|
| `ScalarExpressionTest.h` | Scalar algebra, printing, simplification |
| `TensorExpressionTest.h` | Tensor algebra, printing |
| `TensorToScalarExpressionTest.h` | T2S algebra, printing |
| `ScalarEvaluatorTest.h` | Scalar numeric evaluation |
| `TensorEvaluatorTest.h` | Tensor numeric evaluation |
| `TensorToScalarEvaluatorTest.h` | T2S numeric evaluation |
| `ScalarDifferentiationTest.h` | Scalar differentiation rules |
| `TensorDifferentiationTest.h` | Tensor differentiation rules |
| `TensorToScalarDifferentiationTest.h` | T2S differentiation rules |
| `TensorSubstitutionTest.h` | Expression substitution |
| `CoreBugFixTest.h` | Regression tests for core bugs |

### Project Structure

```
NumSim-TensCAS/
├── include/numsim_tenscas/
│   ├── core/                    # Domain-agnostic abstractions
│   │   ├── expression.h
│   │   ├── expression_holder.h
│   │   ├── visitor_base.h
│   │   ├── binary_ops.h
│   │   ├── operators.h
│   │   ├── tag_invoke.h
│   │   ├── diff.h
│   │   ├── substitute.h
│   │   ├── domain_traits.h
│   │   ├── tenscas_error.h
│   │   ├── evaluator_base.h
│   │   ├── unary_op.h
│   │   ├── binary_op.h
│   │   ├── n_ary_tree.h
│   │   ├── n_ary_vector.h
│   │   └── simplifier/         # Generic simplifier algorithms
│   ├── scalar/
│   │   ├── scalar_node_list.h
│   │   ├── scalar_expression.h
│   │   ├── scalar_operators.h
│   │   ├── scalar_domain_traits.h
│   │   ├── scalar_*.h           # Node headers
│   │   ├── visitors/            # Printer, evaluator, diff, substitution
│   │   └── simplifier/          # Add, sub, mul, pow simplifiers
│   ├── tensor/
│   │   ├── tensor_node_list.h
│   │   ├── tensor_expression.h
│   │   ├── tensor_operators.h
│   │   ├── tensor_functions.h
│   │   ├── sequence.h
│   │   ├── tensor_*.h           # Node headers
│   │   ├── operators/           # Cross-domain node headers
│   │   ├── visitors/            # Printer, evaluator, diff, substitution
│   │   ├── simplifier/          # Add, sub, mul simplifiers
│   │   └── data/                # Numeric tensor data wrappers
│   ├── tensor_to_scalar/
│   │   ├── tensor_to_scalar_node_list.h
│   │   ├── tensor_to_scalar_expression.h
│   │   ├── tensor_to_scalar_operators.h
│   │   ├── tensor_to_scalar_functions.h
│   │   ├── tensor_to_scalar_*.h # Node headers
│   │   ├── visitors/            # Printer, evaluator, diff, substitution
│   │   └── simplifier/          # Add, sub, mul, pow simplifiers
│   ├── printer_base.h
│   ├── basic_functions.h
│   └── numsim_tenscas.h             # Main aggregate header
├── src/numsim_tenscas/              # .cpp implementations
│   ├── scalar/
│   ├── tensor/
│   └── tensor_to_scalar/
├── tests/                       # GTest test suites
├── docs/                        # This documentation
└── CMakeLists.txt
```
