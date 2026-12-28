# Tensor-to-Scalar Domain

The tensor-to-scalar (T2S) domain represents scalar-valued functions of tensor
arguments -- quantities like trace, determinant, norm, and inner products that
map tensors to scalars. This domain bridges the tensor and scalar worlds,
enabling expressions such as `det(A) * inv(A)`.

## Node Hierarchy

```mermaid
classDiagram
    class tensor_to_scalar_expression {
        <<abstract>>
    }

    class tensor_trace["tensor_trace (unary)"]
    class tensor_dot["tensor_dot (unary)"]
    class tensor_det["tensor_det (unary)"]
    class tensor_norm["tensor_norm (unary)"]

    class tensor_to_scalar_negative["tensor_to_scalar_negative (unary_op)"]
    class tensor_to_scalar_add["tensor_to_scalar_add (n_ary_tree)"]
    class tensor_to_scalar_mul["tensor_to_scalar_mul (n_ary_tree)"]
    class tensor_to_scalar_pow["tensor_to_scalar_pow (binary_op)"]
    class tensor_to_scalar_log["tensor_to_scalar_log (unary)"]

    class tensor_inner_product_to_scalar["tensor_inner_product_to_scalar (binary_op)"]
    class tensor_to_scalar_zero
    class tensor_to_scalar_one
    class tensor_to_scalar_scalar_wrapper["tensor_to_scalar_scalar_wrapper (unary_op)"]

    tensor_to_scalar_expression <|-- tensor_trace
    tensor_to_scalar_expression <|-- tensor_dot
    tensor_to_scalar_expression <|-- tensor_det
    tensor_to_scalar_expression <|-- tensor_norm
    tensor_to_scalar_expression <|-- tensor_to_scalar_negative
    tensor_to_scalar_expression <|-- tensor_to_scalar_add
    tensor_to_scalar_expression <|-- tensor_to_scalar_mul
    tensor_to_scalar_expression <|-- tensor_to_scalar_pow
    tensor_to_scalar_expression <|-- tensor_to_scalar_log
    tensor_to_scalar_expression <|-- tensor_inner_product_to_scalar
    tensor_to_scalar_expression <|-- tensor_to_scalar_zero
    tensor_to_scalar_expression <|-- tensor_to_scalar_one
    tensor_to_scalar_expression <|-- tensor_to_scalar_scalar_wrapper
```

## Node Types (13)

| # | Node | Base Class | Purpose |
|---|------|-----------|---------|
| 1 | `tensor_trace` | unary (tensor operand) | Trace: tr(A) |
| 2 | `tensor_dot` | unary (tensor operand) | Frobenius dot product: A:A |
| 3 | `tensor_det` | unary (tensor operand) | Determinant: det(A) |
| 4 | `tensor_norm` | unary (tensor operand) | Frobenius norm: \|\|A\|\| |
| 5 | `tensor_to_scalar_negative` | `unary_op` | Unary negation |
| 6 | `tensor_to_scalar_add` | `n_ary_tree` | N-ary T2S addition |
| 7 | `tensor_to_scalar_mul` | `n_ary_tree` | N-ary T2S multiplication |
| 8 | `tensor_to_scalar_pow` | `binary_op` | Power: base^exponent (both T2S) |
| 9 | `tensor_inner_product_to_scalar` | `binary_op` (tensor, tensor) | Full contraction producing scalar |
| 10 | `tensor_to_scalar_zero` | leaf | Constant 0 |
| 11 | `tensor_to_scalar_one` | leaf | Constant 1 |
| 12 | `tensor_to_scalar_log` | unary (T2S operand) | Natural logarithm of T2S expression |
| 13 | `tensor_to_scalar_scalar_wrapper` | `unary_op` (scalar operand) | Wraps a scalar_expression as T2S |

### Tensor-Valued Operands

Nodes 1-4 (`tensor_trace`, `tensor_dot`, `tensor_det`, `tensor_norm`) accept
tensor operands and produce scalar results. They inherit from a unary operation
base with `tensor_expression` as the child type.

### `tensor_inner_product_to_scalar`

A `binary_op` with both operands being `tensor_expression`. Stores index
sequences for both sides (`m_lhs_indices`, `m_rhs_indices`), allowing arbitrary
full contractions:

```cpp
// A : B (double contraction)
inner_product_to_scalar(A, sequence{1, 2}, B, sequence{1, 2});
```

### `tensor_to_scalar_scalar_wrapper`

Wraps a `scalar_expression` to make it usable in T2S arithmetic:

```cpp
// 2.0 as a T2S expression (wrapping the scalar constant 2)
auto two_t2s = make_expression<tensor_to_scalar_scalar_wrapper>(scalar_2);
```

This enables mixed arithmetic like `trace(A) + 2` where the scalar `2` is
promoted to the T2S domain.

### N-ary Nodes

`tensor_to_scalar_add` and `tensor_to_scalar_mul` use `n_ary_tree` with hash
map storage and a separate coefficient, following the same pattern as the scalar
domain.

## Functions

### `tensor_to_scalar/tensor_to_scalar_functions.h`

| Function | Creates | Description |
|----------|---------|-------------|
| `trace(A)` | `tensor_trace` | Trace of a rank-2 tensor |
| `dot(A)` | `tensor_dot` | Frobenius self-dot product (A:A) |
| `norm(A)` | `tensor_norm` | Frobenius norm (sqrt(A:A)) |
| `det(A)` | `tensor_det` | Determinant (rank 2) |
| `inner_product_to_scalar(A, seqA, B, seqB)` | `tensor_inner_product_to_scalar` | Full contraction to scalar |

`det(A)` is 0 when `A` is a rank-2 tensor in odd dimensions with a provably
skew factor (`is_provably_singular`, `tensor/skew_classification.h`), for
example `skew(B)`, `trans(B) - B`, a single-index inner product with a skew
factor, or a symbol assumed `Skew`. The fold reads the facts present when
`det` is built. A symbol takes no new fact once it is an operand, so a `det`
built earlier never misses a later assumption. `inv` rejects the same
operands, and the derivative of `det` gives 0 for them.

### Additional Functions

| Function | Creates | Description |
|----------|---------|-------------|
| `log(t2s_expr)` | `tensor_to_scalar_log` | Natural logarithm of T2S expression |
| `pow(t2s_expr, t2s_exp)` | `tensor_to_scalar_pow` | Power with T2S base and exponent |

## Operators

Implemented via `tag_invoke` in `tensor_to_scalar/tensor_to_scalar_operators.h`.

### T2S + T2S

- Built by `sum_form` (`core/simplifier/sum_form.h`).

### T2S - T2S

- Built by `sum_form`: the subtracted operand is flipped term by term.

### T2S * T2S

- Built by `product_form` (`core/simplifier/simplifier_product.h`).

### T2S / T2S

- `0 / expr = 0`
- General: `lhs / rhs = lhs * pow(rhs, -1)`.

### Negation

- Creates `tensor_to_scalar_negative` node.

### Promotion

The `promote_expr_fn` CPO promotes scalar expressions to the T2S domain by
wrapping them in `tensor_to_scalar_scalar_wrapper`.

## Simplifiers

Located in `tensor_to_scalar/simplifier/`. Follow the same domain-traits generic
algorithm pattern as the scalar domain.

### Sums (`core/simplifier/sum_form.h`)

Sums have no dispatcher: `sum_form` collects the operands of `+` and `-` into
one node, as in the scalar domain, and joins like terms and numbers. The
wrapped scalars are the rule `wrapped_scalar_sum` of `function_rules<fn_sum>`.
The operands of `+` and `-` are taken to be in normal form: a sum node built
by hand, outside `sum_form`, is adopted as it is and not normalised.

### Products (`core/simplifier/simplifier_product.h`)

`a * b` is built by `product_form`, as in the scalar domain: it flattens both
operands into one node and merges the factors of each base. The wrapped
scalars are the rule `wrapped_scalar_product` of `function_rules<fn_product>`:
they are kept out of the factors as they come and joined when the product is
rebuilt. A factor that merges with nothing is appended to an unshared product
in place.

Every product has one form, as in the scalar domain: a negated operand
is taken outside (`a*(-b) = -(a*b)`), the wrapped scalars are one factor
(`w(x)*(w(y)*tr(A)) = w(x*y)*tr(A)`), a wrapped scalar gives its number to the
coefficient (`w(2*x)*tr(A) = 2*w(x)*tr(A)`), a negative coefficient is a
negation of the product with a positive one (`(-1)*tr(A) = -tr(A)`), and a
product of wrapped scalars alone is one wrapped scalar. A number times one
sum is the flat sum, and the number goes into a wrapped scalar term
(`2*(tr(A)+w(x+y))` is `2*tr(A)+w(2*x+2*y)`); a sum factor gives its sign and
its numeric content, read in a wrapped term too. A product whose
number comes out zero is that zero, as in the scalar domain: `0.0*x*tr(A)` is
`0.0` ([definedness](definedness.md)). <!-- needs zero-fold PR --> <!-- verify after zero-fold -->
The powers of a number and of a wrapped scalar stay apart
(`pow(-2,tr(A))*pow(-2,det(A))` is two factors: their merge would have a value
where they have none). A factor of such a base that is repeated `n` times is
`pow(f,n)` in every grouping.

A power of a product is built as in the scalar domain (`pow_of_product`): for
an integer exponent, or a finite one over factors known positive, it is the
product of the factor powers (`pow(tr(A)*det(A),2) = pow(tr(A),2)*pow(det(A),2)`,
`x/(tr(A)/2) = 2*x/tr(A)`). The power of the coefficient folds as C computes
it, so `pow(1e-200*tr(A),2)` is `0.0*pow(tr(A),2)`, as the written product is.

A power of numbers and wrapped scalars is one wrapped scalar as well
(`pow(w(x), w(y)) = w(pow(x,y))`), so a scalar divisor is a factor of the
wrapped scalar and a numeric one joins the coefficient (`tr(A)/x =
w(pow(x,-1))*tr(A)`, `(2*tr(A))/2 = tr(A)`). The printer lays the reciprocal
factors of the wrapped scalar out as a denominator, `tr(A)/x`, and the LaTeX
printer puts them into the denominator of the fraction.

A sum has one form, built by `+` or by `-`: its coefficient is a number,
its wrapped scalars are one wrapped scalar term, and the number of a wrapped
scalar sum joins the coefficient (`w(x+1) + tr(A) = 1 + w(x) + tr(A)`). A sum
of wrapped scalars alone is one wrapped scalar (`1 + w(x) = w(1+x)`).

### Pow Simplifier

| LHS Type | Key Simplification |
|----------|-------------------|
| `tensor_to_scalar_pow` | `pow(pow(x,a),b) = pow(x,a*b)` |
| `tensor_to_scalar_mul` | Distribute power over product |
| (other) | `1^x=1`, `x^0=1`, `x^1=x` |

## Domain Traits

The `domain_traits<tensor_to_scalar_expression>` specialization
(`tensor_to_scalar/tensor_to_scalar_domain_traits.h`) differs from the scalar
domain in key ways:

```cpp
template <> struct domain_traits<tensor_to_scalar_expression> {
    using constant_type = tensor_to_scalar_scalar_wrapper;
    // ... other type aliases ...

    static expr_holder_t zero();  // tensor_to_scalar_zero
    static expr_holder_t one();   // tensor_to_scalar_one

    static std::optional<scalar_number> try_numeric(expr_holder_t const &);
    static expr_holder_t make_constant(scalar_number const &);
};
```

The T2S `constant_type` is `tensor_to_scalar_scalar_wrapper` which wraps a
scalar expression. Unlike the scalar domain's constant (which has `.value()`),
this type does **not** support direct arithmetic. Generic algorithms use
`if constexpr` to guard scalar-specific code paths.

## Visitors

### Printer (`tensor_to_scalar/visitors/tensor_to_scalar_printer.h`)

Converts T2S expressions to readable strings:

- Unary functions: `tr(A)`, `det(A)`, `norm(A)`, `dot(A)`
- Double contraction: `A:B`
- Fourth-order contraction: `A::B`
- General inner product: `dot(A, {1,2}, B, {1,2})`
- Terms and factors in the printed term order (`docs/core.md`).

```cpp
auto X = make_expression<tensor>("X", 3, 2);
std::cout << trace(X);        // "tr(X)"
std::cout << trace(X) + det(X); // "tr(X)+det(X)"
```

### Evaluator (`tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h`)

Template visitor `tensor_to_scalar_evaluator<ValueType>` evaluates T2S
expressions to numeric scalars using `tmech` library wrappers.

```cpp
tensor_to_scalar_evaluator<double> ev;
auto A = make_expression<tensor>("A", 2, 2);
ev.set(A, tensor_data_ptr);
double tr_val = ev.apply(trace(A));
double det_val = ev.apply(det(A));
```

Contains internal `tensor_evaluator<ValueType>` and `scalar_evaluator<ValueType>`
for evaluating tensor and scalar sub-expressions respectively.

Evaluation operations via tmech wrappers:

| Operation | Wrapper |
|-----------|---------|
| Trace | `tensor_data_to_scalar_wrapper<trace_op>` |
| Determinant | `tensor_data_to_scalar_wrapper<det_op>` |
| Norm | `tensor_data_to_scalar_wrapper<norm_op>` |
| Dot (self) | `tensor_data_to_scalar_wrapper<dcontract_self_op>` |
| Inner product | `tensor_data_dcontract_wrapper` |

### Differentiator (`tensor_to_scalar/visitors/tensor_to_scalar_differentiation.h`)

Differentiates T2S expressions with respect to tensor variables. Returns
`expression_holder<tensor_expression>` (cross-domain). All implementations in
`.cpp` file due to cross-domain includes. See [Differentiation](differentiation.md).

### Substitution (`tensor_to_scalar/visitors/tensor_to_scalar_substitution.h`)

Template visitor `tensor_to_scalar_substitution<TargetBase>` supports replacing:
- T2S sub-expressions (`TargetBase = tensor_to_scalar_expression`)
- Tensor sub-expressions (`TargetBase = tensor_expression`)
- Scalar sub-expressions (`TargetBase = scalar_expression`)

## Code Examples

### Basic T2S Expressions

```cpp
using namespace numsim::cas;

auto X = make_expression<tensor>("X", 3, 2);
auto Y = make_expression<tensor>("Y", 3, 2);

// Scalar-valued tensor functions
auto tr = trace(X);          // tr(X)
auto d = det(X);             // det(X)
auto n = norm(X);            // ||X||
auto dp = dot(X);            // X:X
```

### T2S Arithmetic

```cpp
auto sum = trace(X) + trace(Y);    // tr(X) + tr(Y)
auto prod = trace(X) * det(X);     // tr(X) * det(X)
auto neg = -trace(X);              // -tr(X)
auto p = pow(trace(X), det(X));    // pow(tr(X), det(X))
auto ln = log(det(X));             // log(det(X))
```

### Inner Product to Scalar

```cpp
// Full double contraction A:B
auto dc = inner_product_to_scalar(A, sequence{1, 2}, B, sequence{1, 2});
```

### Differentiation

```cpp
#include <numsim_cas/tensor_to_scalar/tensor_to_scalar_diff.h>

auto tr = trace(X);
auto d = diff(tr, X);        // identity_tensor (rank-2)

auto d2 = diff(det(X), X);   // det(X) * inv(trans(X))

auto d3 = diff(dot(X), X);   // 2*X

auto d4 = diff(log(trace(X)), X);  // (1/tr(X)) * delta
```

### Evaluation

```cpp
tensor_to_scalar_evaluator<double> ev;
auto A = make_expression<tensor>("A", 2, 2);
ev.set(A, make_tensor_data<2, 2>({1, 2, 3, 4}));

double tr = ev.apply(trace(A));   // 5.0
double det = ev.apply(det(A));    // -2.0
```

## Assumptions

The t2s domain doesn't define its own assumption types — facts flow through
from the underlying scalar/tensor operands:

- `tensor_to_scalar_scalar_wrapper` — bridges a scalar Symbol into the
  t2s domain. Forwards `is_symbol()` to the inner scalar so a wrapped
  Symbol stays a Symbol from the assumption-system's perspective.
- The variadic `assumption()` API on `expression_holder<tensor_to_scalar_expression>`
  unwraps to the inner scalar holder and dispatches to its `apply_assumption`
  overload — supported scalar tags work transparently. Wrapping uses `x`,
  so its facts are declared first; through the wrapper a held fact is a
  no-op and a new one throws:

  ```cpp
  auto [x] = make_scalar_variable("x", positive{}, integer{});
  auto wrapped = make_expression<tensor_to_scalar_scalar_wrapper>(x);
  wrapped.assumption(positive{});              // no-op: x holds it
  wrapped.assumption(even{});                  // throws: x is in use
  ```

  See `docs/sympy-assumption-redesign.md` step 5 for the dispatch design.

The inner symbol follows the [monotone assumption contract](assumptions.md):
its facts can grow but cannot be withdrawn. The wrapper's own cache contains
derived information; editing that cache does not remove the inner symbol's
assertions.

`positivity::read(expr)` returns the sign facts of `expr`, inferred on first
query from its operands (`infer_assumptions(expr)`) and cached on the node
with the assumption epoch. Direct reads of `expr.get().assumptions()` see what
construction or an earlier query stored; call `infer_assumptions(expr)` first.

### Closed-form constants

`tensor_to_scalar_zero` and `tensor_to_scalar_one` self-annotate their
numeric assumptions at construction (same pattern as `scalar_constant`):

- `tensor_to_scalar_zero` → `{integer, rational, real_tag, nonnegative, nonpositive}`
  (zero is the additive identity — NOT nonzero, NOT positive)
- `tensor_to_scalar_one` → `{integer, rational, real_tag, positive, nonnegative, nonzero}`

### Querying facts: known limitation

The `is_*` query helpers (`is_positive`, `is_integer`, …) are scalar-only.
To query a t2s wrapper's underlying scalar facts, unwrap via
`wrapper.expr()`:

```cpp
auto inner = wrapped.get<tensor_to_scalar_scalar_wrapper>().expr();
EXPECT_TRUE(is_positive(inner));
```

A future t2s `is_*` forwarder (parallel to step-5's `apply_assumption`
forwarder) would close this gap; tracked as open decision #4 in the
SymPy redesign doc.

## File Reference

| File | Purpose |
|------|---------|
| `tensor_to_scalar/tensor_to_scalar_node_list.h` | Node list macro (13 types) |
| `tensor_to_scalar/tensor_to_scalar_expression.h` | Base expression class |
| `tensor_to_scalar/tensor_to_scalar_functions.h` | trace, det, norm, dot functions |
| `tensor_to_scalar/tensor_to_scalar_operators.h` | Operator tag_invoke overloads |
| `tensor_to_scalar/tensor_to_scalar_domain_traits.h` | Domain traits specialization |
| `tensor_to_scalar/tensor_to_scalar_std.h` | pow, log, to_string, aggregate header |
| `tensor_to_scalar/tensor_to_scalar_diff.h` | Differentiation CPO tag_invoke |
| `tensor_to_scalar/tensor_trace.h` | Trace node |
| `tensor_to_scalar/tensor_dot.h` | Dot product node |
| `tensor_to_scalar/tensor_det.h` | Determinant node |
| `tensor_to_scalar/tensor_norm.h` | Norm node |
| `tensor_to_scalar/tensor_inner_product_to_scalar.h` | Inner product to scalar node |
| `tensor_to_scalar/tensor_to_scalar_scalar_wrapper.h` | Scalar wrapper node |
| `tensor_to_scalar/visitors/tensor_to_scalar_printer.h` | String output visitor |
| `tensor_to_scalar/visitors/tensor_to_scalar_evaluator.h` | Numeric evaluation visitor |
| `tensor_to_scalar/visitors/tensor_to_scalar_differentiation.h` | Differentiation visitor |
| `tensor_to_scalar/visitors/tensor_to_scalar_substitution.h` | Substitution visitor |
| `tensor_to_scalar/simplifier/` | Add, sub, mul, pow simplifiers |
