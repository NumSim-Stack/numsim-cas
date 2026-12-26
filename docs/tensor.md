# Tensor Domain

The tensor domain represents symbolic tensor expressions -- multi-dimensional
quantities with rank and spatial dimension. It supports tensor algebra
operations, index manipulation, and symbolic differentiation for continuum
mechanics applications.

## Node Hierarchy

```mermaid
classDiagram
    class tensor_expression {
        <<abstract>>
        +dim() size_t
        +rank() size_t
        #m_dim : size_t
        #m_rank : size_t
    }

    class tensor["tensor (symbol)"]
    class tensor_zero
    class identity_tensor
    class tensor_projector

    class tensor_add["tensor_add (n_ary_tree)"]
    class tensor_mul["tensor_mul (n_ary_vector)"]
    class tensor_negative["tensor_negative (unary_op)"]
    class tensor_scalar_mul["tensor_scalar_mul (binary_op)"]
    class tensor_pow["tensor_pow (binary_op)"]
    class tensor_power_diff

    class inner_product_wrapper["inner_product_wrapper"]
    class outer_product_wrapper["outer_product_wrapper"]
    class permute_indices_wrapper["permute_indices_wrapper"]
    class simple_outer_product["simple_outer_product (n_ary_vector)"]

    class tensor_symmetry
    class tensor_deviatoric
    class tensor_volumetric
    class tensor_inv

    class tensor_to_scalar_with_tensor_mul["tensor_to_scalar_with_tensor_mul<br/>(cross-domain)"]

    tensor_expression <|-- tensor
    tensor_expression <|-- tensor_zero
    tensor_expression <|-- identity_tensor
    tensor_expression <|-- tensor_projector
    tensor_expression <|-- tensor_add
    tensor_expression <|-- tensor_mul
    tensor_expression <|-- tensor_negative
    tensor_expression <|-- tensor_scalar_mul
    tensor_expression <|-- tensor_pow
    tensor_expression <|-- tensor_power_diff
    tensor_expression <|-- inner_product_wrapper
    tensor_expression <|-- outer_product_wrapper
    tensor_expression <|-- permute_indices_wrapper
    tensor_expression <|-- simple_outer_product
    tensor_expression <|-- tensor_symmetry
    tensor_expression <|-- tensor_deviatoric
    tensor_expression <|-- tensor_volumetric
    tensor_expression <|-- tensor_inv
    tensor_expression <|-- tensor_to_scalar_with_tensor_mul
```

## Node Types (19)

| # | Node | Base Class | Purpose |
|---|------|-----------|---------|
| 1 | `tensor` | `symbol_base` | Named tensor variable with dim and rank |
| 2 | `tensor_add` | `n_ary_tree` | N-ary tensor addition |
| 3 | `tensor_mul` | `n_ary_vector` | Contracted tensor product (ordered) |
| 4 | `tensor_pow` | `binary_op` | Tensor power A^n (scalar exponent) |
| 5 | `tensor_power_diff` | special | Derivative helper for tensor power |
| 6 | `tensor_negative` | `unary_op` | Unary negation |
| 7 | `inner_product_wrapper` | binary-like | Inner product with index specification |
| 8 | `permute_indices_wrapper` | unary-like | Index permutation / transpose |
| 9 | `outer_product_wrapper` | binary-like | Outer product with index specification |
| 10 | `simple_outer_product` | `n_ary_vector` | N-ary outer product |
| 11 | `tensor_symmetry` | unary-like | Symmetric part: sym(A) |
| 12 | `tensor_deviatoric` | unary-like | Deviatoric part: dev(A) = sym(A) - vol(A); a non-symmetric A is symmetrised |
| 13 | `tensor_volumetric` | unary-like | Volumetric part: vol(A) |
| 14 | `tensor_inv` | unary-like | Matrix inverse (rank 2) |
| 15 | `tensor_zero` | leaf | Zero tensor (any rank) |
| 16 | `tensor_projector` | leaf | Projection tensor |
| 17 | `identity_tensor` | leaf | Identity tensor (any rank) |
| 18 | `tensor_scalar_mul` | `binary_op` | Scalar * tensor (cross-domain) |
| 19 | `tensor_to_scalar_with_tensor_mul` | `binary_op` | T2S * tensor (cross-domain) |

### `tensor_expression` Base

All tensor nodes inherit from `tensor_expression` which extends `expression`
with:
- `dim()` -- spatial dimension (e.g., 2 or 3).
- `rank()` -- tensor rank (0 = scalar, 1 = vector, 2 = matrix, 4 = fourth-order).

### Key Structural Notes

- `tensor_add` uses `n_ary_tree` (hash map, unordered, deduplicated).
- `tensor_mul` uses `n_ary_vector` (vector, ordered, preserves contraction order).
- `tensor_scalar_mul` is a `binary_op<..., scalar_expression, tensor_expression>`
  with LHS in the scalar domain and RHS in the tensor domain.
- `tensor_to_scalar_with_tensor_mul` is a cross-domain node with a
  `tensor_to_scalar_expression` operand.

## Sequence & Index System

### `sequence` (`tensor/sequence.h`)

Manages index tuples for tensor contractions and permutations.

**Convention:** User-facing constructors accept **1-based** indices (mathematical
notation). Internally, indices are stored **0-based**.

```cpp
sequence s{1, 2, 3};   // User writes 1-based
s[0];                   // Returns 0 (0-based internally)
```

### Key Operations

| Function | Purpose |
|----------|---------|
| `concat(a, b)` | Concatenate two sequences |
| `split(s, n)` | Split into left (n) and right parts |
| `permute(in, perm)` | Apply permutation: `out[i] = in[perm[i]]` |
| `invert_perm(perm)` | Compute inverse permutation |
| `hash_combine(seed, seq)` | Hash a sequence for expression hashing |

### Output

Printed as 1-based for readability: `{1, 2, 3}`.

## Tensor Functions

### Inner Product (`tensor/tensor_functions.h`)

Contracts specified indices between two tensors:

```cpp
// Contract indices {1,2} of A with {1,2} of B
auto result = inner_product(A, sequence{1, 2}, B, sequence{1, 2});
```

Creates an `inner_product_wrapper` node storing both operands and their index
sequences. A single-index contraction of two rank-2 tensors is a matrix
product and is built as one, with an operand transposed where its other slot
is contracted, so every spelling of it compares equal:

| Contraction | Built as |
|---|---|
| `inner_product(A, {2}, B, {1})` | `A*B` |
| `inner_product(A, {1}, B, {1})` | `trans(A)*B` |
| `inner_product(A, {2}, B, {2})` | `A*trans(B)` |
| `inner_product(A, {1}, B, {2})` | `trans(A)*trans(B)` |

The construction-time forms of a contraction (identity, reversed projector,
matrix product) are entries of `detail_ip::contraction_forms`, tried in order.

### Outer Products

```cpp
// Standard outer product (auto-assigned indices)
auto AB = otimes(A, B);

// With explicit indices
auto AB2 = otimes(A, sequence{1, 3}, B, sequence{2, 4});

// Upper-right contraction: indices {1,3} x {2,4}
auto ABu = otimesu(A, B);

// Lower-left contraction: indices {1,4} x {2,3}
auto ABl = otimesl(A, B);
```

### Index Permutation

```cpp
// Permute indices according to given order
auto perm = permute_indices(A, sequence{2, 1});  // transpose
```

### Transpose

```cpp
auto AT = trans(A);  // equivalent to permute_indices(A, {2, 1})
```

### Matrix Functions

```cpp
auto Ainv = inv(A);   // Matrix inverse (rank 2 only)
auto Acof = cof(A);   // Cofactor det(A) A^{-T}, defined at a singular A (rank 2)
auto Adev = dev(A);   // Deviatoric part
auto Avol = vol(A);   // Volumetric part
auto Asym = sym(A);   // Symmetric part
```

### Power

```cpp
auto A2 = pow(A, 2);     // A^2 (integer exponent)
auto An = pow(A, n);     // A^n (scalar expression exponent)
```

## Identity Tensor

The `identity_tensor` node represents the rank-`2R` identity at any even
rank. It is the canonical constant tensor produced by differentiation and
by `pow(A, 0)`.

| Rank | Component formula | Print form | Typical source |
|-----:|-------------------|------------|----------------|
| 2    | `I_{ij} = δ_{ij}` (Kronecker delta) | `I` | `pow(A, 0)`, `diff(trace(A), A)`, `dev/vol/sym/skew` simplifiers |
| 4    | `I_{ijkl} = δ_{ik} · δ_{jl}` (**minor** identity) | `I{4}` | `diff(A, A)` for rank-2 `A` |
| 2R   | `I_{i₁…i_R, j₁…j_R} = ∏_k δ_{i_k j_k}` (general minor identity) | `I{2R}` | `diff(A, A)` for rank-`R` `A` |

Odd ranks are rejected at evaluation time — the minor-identity product has
no consistent definition for an odd number of indices.

### Why `tmech::eye<T, D, R>` is not enough at rank ≥ 4

`tmech::eye<T, D, 4>` is the *outer-product* identity:

```
eye<T,D,4>_{ijkl} = δ_{ij} · δ_{kl}        // outer-product pairing
```

For tensor self-differentiation we need the *minor* identity:

```
∂A_{ij} / ∂A_{kl} = δ_{ik} · δ_{jl}        // minor-identity pairing
```

The two are different fourth-order tensors. The evaluator (in
`tensor_data_unary_wrapper.h::evaluate_imp`) therefore builds the rank-4
identity as `tmech::otimesu(I2, I2)` rather than `tmech::eye<T, D, 4>`.
For general rank-2R it walks the flat index space and tests
`indices[k] == indices[R + k]` for all `k ∈ [0, R)`.

### Construction-time simplifier rules

Construction-time folds that fire on `identity_tensor` (all at rank 2
unless noted):

- `dev(I) → 0`
- `vol(I) → I`
- `sym(I) → I`
- `skew(I) → 0`
- `inv(I) → I` (at any rank — self-inverse for the minor identity)
- `trace(I) → dim`
- `det(I) → 1`
- `tensor_mul`: `X · I → X` and `I · X → X` (rank-2; higher-rank
  `identity_tensor` falls through to the default since `tensor_mul` is the
  rank-2 contraction)

### History

A separate `kronecker_delta` node previously existed for the rank-2 case
(printing as `"I"`). It was removed in favour of this unified node so
that all identity-tensor logic lives in one place and so the
differentiation result type is consistent across paths (`diff(A, A)` and
`diff(trace(A), A)` both produce `identity_tensor` now). See #188 for the
refactor.

## Operators

Implemented via `tag_invoke` in `tensor/tensor_operators.h`.

### Tensor + Tensor

Dispatches via `tensor_detail::simplifier::add_base`. Simplifications include
merging nested additions, combining like terms (`X + X = 2*X`), and handling
negation.

### Tensor - Tensor

Dispatches via `tensor_detail::simplifier::sub_base`. Key rule: `X - X = 0`.

### Tensor * Tensor

Dispatches via `tensor_detail::simplifier::mul_base`. Creates contracted products
using `inner_product` on the rightmost index of the left operand and leftmost
index of the right operand.

The scalar factors of a product are one coefficient: the signs, scalars and
tensor-to-scalar factors of the operands move out (`B*(n*B) = n*pow(B,2)`,
`(-A)*(g*B) = -((A*B)*g)`), and a tensor-to-scalar factor gives its sign,
number and wrapped scalar to the scalar coefficient
(`A*(2*y*tr(B)) = 2*y*(A*tr(B))`). The factors of a product operand join one
at a time (`A*(B*C) = (A*B)*C`) where they re-associate. `X*(Q*Y) = (X*Q)*Y`
holds when `Q` has rank >= 2, so the prefixes `Y1*...*Yj` of the operand
decide: the factors after the last prefix of rank < 2 join, and that prefix
with the factor after it stays one factor. `P*(T*b*C) = ((P*T)*b)*C` for a
rank-3 `T` and a vector `b`, and `P*((b*F)*C) = (P*(b*F))*C`; `T*b*c*D` and
`A*(b*C)` stay one factor, as `T*b*c` and `b` have rank 1. `X*X` is
`pow(X,2)` for a rank-2 `X` only, and a factor merges with the last one when
both are powers of one base and the last has rank 2
(`(B*A)*pow(A,2) = B*pow(A,3)`).
Equal scaled operands keep their square, so they still have two forms:
`(2*A)*(2*A)` is `pow(2*A,2)`, while `2*(A*(2*A))` is `4*pow(A,2)`.

### Tensor * Scalar / Scalar * Tensor

Creates `tensor_scalar_mul` nodes. Division by scalar converts to multiplication
by `pow(scalar, -1)`.

## Simplifiers

Located in `tensor/simplifier/`.

### Add Simplifier (`tensor_simplifier_add.h`)

| LHS Type | Visitor | Key Rule |
|----------|---------|----------|
| `tensor_add` | `n_ary_add` | Merge nested additions |
| `tensor` | `symbol_add` | `X + X = 2*X` |
| `tensor_scalar_mul` | `tensor_scalar_mul_add` | Combine coefficients |
| `tensor_negative` | `add_negative` | `(-A) + B` simplification |
| `tensor_zero` | (direct) | `0 + A = A` |
| (other) | `add_default<void>` | Create new add node |

### Mul Simplifier (`tensor_simplifier_mul.h`)

| LHS Type | Visitor | Key Rule |
|----------|---------|----------|
| `tensor_pow` | `tensor_pow_mul` | Combine powers |
| `identity_tensor` | `identity_tensor_mul` | Identity contraction (rank-2 only) |
| `tensor` | `symbol_mul` | `X * X = pow(X, 2)` |
| `tensor_mul` | `n_ary_mul` | Merge products |
| (other) | `mul_default<void>` | Default product |

### Sub Simplifier (`tensor_simplifier_sub.h`)

Converts subtraction to addition of negation. Key rules: `A - A = 0`,
`0 - A = -A`, `(-A) - B = -(A + B)`.

## Visitors

### Printer (`tensor/visitors/tensor_printer.h`)

Converts tensor expressions to readable strings. Special formatting:

- Single contraction: `A*B`
- Double contraction: `A:B`
- Fourth-order contraction: `A::B`
- Functions: `trans(A)`, `dev(A)`, `vol(A)`, `sym(A)`, `inv(A)`, `pow(A, n)`

### Evaluator (`tensor/visitors/tensor_evaluator.h`)

Template visitor `tensor_evaluator<ValueType>` evaluates expressions to numeric
tensor data using the `tmech` library.

```cpp
tensor_evaluator<double> ev;
auto X = make_expression<tensor>("X", 3, 2);
ev.set(X, tensor_data_ptr);     // Bind tensor value
ev.set_scalar(c, 2.0);          // Bind scalar value
auto result = ev.apply(X + X);  // Numeric tensor data
```

Contains an internal `scalar_evaluator<ValueType>` for evaluating scalar
sub-expressions (e.g., coefficients in `tensor_scalar_mul`).

`inv(A)` and `pow(A, -n)` have no value at a singular rank-2 `A` (zero
determinant). There the evaluator does not call tmech; its `undefined_policy`
(see `docs/scalar.md`) decides every entry: NaN with the default
`propagate_undefined`, an `evaluation_error` with `throw_on_undefined`. Debug and
Release builds agree. A rank-4 inverse asks the policy the same way where the
matrix tmech inverts is singular in floating point: the 6×6 Voigt matrix (3×3
in 2D) for a `MinorMajor` operand, the 9×9 matrix (4×4 in 2D) for every other
one. Singular means that the LU factorization tmech runs meets a pivot that is
zero or so small that its reciprocal overflows. On the 9×9 path an operand
that is exactly minor-symmetric (entry-wise equal under a minor index swap,
which makes two rows or two columns of the matrix equal) is singular by
construction and always goes to the policy, also where rounding leaves a
nonzero pivot; a Minor-only operand thus has no inverse yet (#727). An operand
that is singular only up to rounding, such as `S⊗S`, is not detected: it gives
large finite entries.

`log(A)` and `sqrt(A)` have no value where an eigenvalue of `A` is negative;
there the policy decides every entry as well (`on_domain_error`, named `log` or
`sqrt`). At a zero eigenvalue `log` has a pole: the policy's `on_pole` decides
`log(0)`, `-inf` by default, and `throw_on_undefined` throws.
The divided differences `[f; λ_i, ...]` of their spectral tangent ask the
policy the same way: `on_domain_error` where a point is negative, else
`on_pole` where a point is a zero eigenvalue of `log`. `sqrt` has no pole at 0:
a single `[sqrt; 0, 0]` node is `inf` under every policy, and `sqrt(A)` keeps
its value at a zero eigenvalue.
The derivatives of `log(A)` and `sqrt(A)` (and `isotropic_tangent`) are
wrapped in a `tensor_spectral_guard(T, A, kind)`, which asks the policy once
for the derivative as a whole: where an eigenvalue of `A` is negative every
entry is `on_domain_error`, else where one is a zero eigenvalue (a pole of
`log`, the edge of the domain of `sqrt`, where `sqrt'` is unbounded, as
`d/dx sqrt(x)` at 0 is) every entry is `on_pole`, given NaN, so NaN by
default; elsewhere the value is `T`.
A NaN eigenvalue gives NaN in every entry without asking the policy, also
beside a negative one, as a NaN operand does for `log(x)`.
No entry keeps a finite value from the other eigenvalues. Its derivative is the
guarded derivative of `T`, so higher derivatives are guarded too. The guard
prints as `T` and has no other spelling: only differentiation and
`spectral_guard(T, A, kind)` build it, and `exp(A)` gets none. It is not in
the definedness table, as `log(A)` and `sqrt(A)` are not.

### Differentiator (`tensor/visitors/tensor_differentiation.h`)

Implements symbolic differentiation of tensor expressions with respect to tensor
variables. Returns `expression_holder<tensor_expression>` with rank
`rank(expr) + rank(arg)`. See [Differentiation](differentiation.md) for rules.

### Substitution (`tensor/visitors/tensor_substitution.h`)

Template visitor `tensor_substitution<TargetBase>` supports replacing:
- Tensor sub-expressions (`TargetBase = tensor_expression`)
- Scalar sub-expressions (`TargetBase = scalar_expression`)

Cross-domain: when substituting scalars, recurses into scalar and T2S children.

## Code Examples

### Creating Tensor Variables

```cpp
using namespace numsim::cas;

// Single variable
auto X = make_expression<tensor>("X", 3, 2);  // dim=3, rank=2

// Multiple variables at once
auto [A, B, C] = make_tensor_variable(
    std::tuple{"A", 3, 2},
    std::tuple{"B", 3, 2},
    std::tuple{"C", 3, 2});
```

### Tensor Algebra

```cpp
auto sum = X + Y;           // tensor_add
auto prod = X * Y;          // contracted product (tensor_mul)
auto neg = -X;              // tensor_negative
auto scaled = 2 * X;        // tensor_scalar_mul
auto sqr = pow(X, 2);       // tensor_pow
auto inv_X = inv(X);        // tensor_inv
```

### Index Operations

```cpp
// Double contraction (A : B)
auto dc = inner_product(A, sequence{1, 2}, B, sequence{1, 2});

// Transpose
auto AT = trans(A);

// Deviatoric part
auto devA = dev(A);
```

### Differentiation

```cpp
#include <numsim_cas/tensor/tensor_diff.h>

auto dX = diff(X, X);       // identity_tensor (rank 4)
auto dY = diff(Y, X);       // tensor_zero (rank 4)
auto dSum = diff(X + Y, X); // identity_tensor
auto dInv = diff(inv(X), X);// -inv(X) * dX * inv(X)
```

## Assumptions

Tensor Symbols can carry user-asserted facts in two storage layers:

1. **Structural classification** (`m_tensor_space`) — perm × trace variant
   covering Sym, Skew, Vol, Dev, Minor, Major, MinorMajor.
2. **Algebraic properties** (`m_tensor_algebra_assumptions`) — set of
   tags: `orthogonal`, `positive_definite`, `positive_semidefinite`.

The two are orthogonal: a tensor can be both PD (algebra) and Sym
(structural); PD additionally implies Sym via cross-mechanism propagation.

Symbol facts may only be added or refined. Removing an algebra assumption,
clearing a symbol's managers or space, or assigning a manager that loses facts
throws `invalid_assumption_error`. Compatible space assertions accumulate;
reasserting Symmetric does not erase Volumetric. Use a new symbol to change the
model's assumptions. See [the shared assumption contract](assumptions.md).

### Asserting facts

The fluent variadic API:

```cpp
auto [A] = make_tensor_variable("A", 3, 2);
A.assumption(Symmetric{});                              // structural
A.assumption(positive_definite{});                      // algebraic + Sym chain
A.assumption(Symmetric{}, positive_definite{});         // multi-fact
A.assumption(Symmetric{}).assumption(orthogonal{});     // chainable
auto [S] = make_tensor_variable(std::tuple{"S", 3, 2}, Symmetric{});
```

Facts go on a symbol before it is used in an expression; afterwards a new
fact throws (see [assumptions.md](assumptions.md)).

The legacy named helpers remain:

```cpp
assume_symmetric(A);            assume_skew(A);
assume_volumetric(A);           assume_deviatoric(A);
assume_minor(A);                assume_major(A);
assume_minor_major(A);
assume_orthogonal(A);
assume_positive_definite(A);    assume_positive_semidefinite(A);
```

All 10 helpers and the variadic method throw `invalid_assumption_error`
on non-Symbols (compounds, closed-form constants, wrappers).

### Implication chains (cross-mechanism)

- `positive_definite` ⇒ `positive_semidefinite` (algebra set, same store)
- `positive_definite` ⇒ Sym (cross-store: writes
  `{Symmetric, AnyTraceTag}` into `m_tensor_space` unless a more-specific
  sym subspace — Vol, Dev, Minor, MinorMajor — is already set)
- `positive_semidefinite` ⇒ Sym (same cross-store rule)
- `orthogonal` does NOT imply Sym (a rotation matrix isn't symmetric).

### Querying facts

```cpp
is_symmetric(A);       is_skew(A);
is_volumetric(A);      is_deviatoric(A);
is_minor(A);           is_major(A);     is_minor_major(A);
is_orthogonal(A);
is_positive_definite(A);   is_positive_semidefinite(A);
```

`is_symmetric` consults PD/PSD (cross-mechanism), then the structural
variant; the other helpers query their primary storage only. See
`docs/sympy-assumption-redesign.md` for the per-helper read-order table.

### Closed-form constants

Tensor constants pre-annotate their structural classification at
construction:

- `tensor_zero` — helper short-circuit: `is_symmetric` AND `is_skew` both
  return true (0 = 0ᵀ and 0 = −0ᵀ). The only expression where Sym ∧ Skew
  can both hold simultaneously. tensor_zero is structurally absent from
  the AST — every collapse rule replaces it at top level, so the
  short-circuit only matters for direct user queries.
- `identity_tensor` — rank-2 carries `{Symmetric, AnyTraceTag}`;
  rank-4 carries `{MinorMajor, AnyTraceTag}` (the minor-identity δ_ik·δ_jl
  is fully symmetric).
- `tensor_projector` — pre-annotates its space at construction so
  `is_volumetric(P_vol(d))`, `is_deviatoric(P_dev(d))`, etc. answer
  correctly. On both `identity_tensor` and `tensor_projector` the
  classification is intrinsic to the type: `clear_space()` is a no-op and a
  `set_space()` that changes the space throws `invalid_assumption_error`.

### Compound propagation

Space tags propagate through compounds at construction time:

- `A + B` — n-ary join: result inherits the common space if all children
  carry it (otherwise unset)
- `α · A` — `tensor_scalar_mul` preserves the tensor's space
- `−A` — `tensor_negative` preserves the space
- `trans(A)` — folds to `A` when Sym is set, to `−A` when Skew is set
- `inv(A)` — propagates the input's structural space tag (Sym, Vol, Dev,
  Minor, MinorMajor, ...) unchanged at rank-2; additionally propagates
  PD and PSD via the algebra-assumption manager with cross-mechanism
  Sym implication. Folds to `trans(A)` when the input is `orthogonal`.

## File Reference

| File | Purpose |
|------|---------|
| `tensor/tensor_node_list.h` | Node list macro (19 types) |
| `tensor/tensor_expression.h` | Base expression with dim/rank |
| `tensor/tensor.h` | Symbol node |
| `tensor/tensor_zero.h` | Zero tensor |
| `tensor/identity_tensor.h` | Identity tensor |
| `tensor/tensor_negative.h` | Negation node |
| `tensor/tensor_functions.h` | inner_product, otimes, trans, inv, dev, etc. |
| `tensor/sequence.h` | Index sequence management |
| `tensor/tensor_operators.h` | Operator tag_invoke overloads |
| `tensor/tensor_std.h` | pow, to_string, aggregate header |
| `tensor/tensor_diff.h` | Differentiation CPO tag_invoke |
| `tensor/visitors/tensor_printer.h` | String output visitor |
| `tensor/visitors/tensor_evaluator.h` | Numeric evaluation visitor |
| `tensor/visitors/tensor_differentiation.h` | Symbolic differentiation visitor |
| `tensor/visitors/tensor_substitution.h` | Expression substitution visitor |
| `tensor/simplifier/tensor_simplifier_add.h` | Add simplifier |
| `tensor/simplifier/tensor_simplifier_mul.h` | Mul simplifier |
| `tensor/simplifier/tensor_simplifier_sub.h` | Sub simplifier |
| `tensor/operators/scalar/tensor_scalar_mul.h` | Scalar-tensor multiplication node |
| `tensor/operators/tensor_to_scalar/tensor_to_scalar_with_tensor_mul.h` | T2S-tensor multiplication node |
