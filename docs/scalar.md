# Scalar Domain

The scalar domain represents symbolic scalar expressions -- real-valued quantities
built from variables, constants, arithmetic operations, and mathematical
functions. It is the simplest of the three domains and serves as the coefficient
type for tensor expressions.

## Node Hierarchy

```mermaid
classDiagram
    class scalar_expression {
        <<abstract>>
    }

    class scalar["scalar (symbol)"]
    class scalar_zero
    class scalar_one
    class scalar_constant

    class scalar_add["scalar_add (n_ary_tree)"]
    class scalar_mul["scalar_mul (n_ary_tree)"]
    class scalar_negative["scalar_negative (unary_op)"]
    class scalar_pow["scalar_pow (binary_op)"]
    class scalar_rational["scalar_rational"]

    class scalar_sin["scalar_sin"]
    class scalar_cos["scalar_cos"]
    class scalar_tan["scalar_tan"]
    class scalar_asin["scalar_asin"]
    class scalar_acos["scalar_acos"]
    class scalar_atan["scalar_atan"]
    class scalar_sqrt["scalar_sqrt"]
    class scalar_log["scalar_log"]
    class scalar_exp["scalar_exp"]
    class scalar_sign["scalar_sign"]
    class scalar_abs["scalar_abs"]
    class scalar_function["scalar_function"]

    scalar_expression <|-- scalar
    scalar_expression <|-- scalar_zero
    scalar_expression <|-- scalar_one
    scalar_expression <|-- scalar_constant
    scalar_expression <|-- scalar_add
    scalar_expression <|-- scalar_mul
    scalar_expression <|-- scalar_negative
    scalar_expression <|-- scalar_pow
    scalar_expression <|-- scalar_rational
    scalar_expression <|-- scalar_sin
    scalar_expression <|-- scalar_cos
    scalar_expression <|-- scalar_tan
    scalar_expression <|-- scalar_asin
    scalar_expression <|-- scalar_acos
    scalar_expression <|-- scalar_atan
    scalar_expression <|-- scalar_sqrt
    scalar_expression <|-- scalar_log
    scalar_expression <|-- scalar_exp
    scalar_expression <|-- scalar_sign
    scalar_expression <|-- scalar_abs
    scalar_expression <|-- scalar_function
```

## Node Types (21)

| # | Node | Base Class | Purpose |
|---|------|-----------|---------|
| 1 | `scalar` | `symbol_base` | Named variable (e.g., "x", "y") |
| 2 | `scalar_zero` | leaf | Constant 0 (singleton) |
| 3 | `scalar_one` | leaf | Constant 1 (singleton) |
| 4 | `scalar_constant` | leaf | Numeric constant (wraps `scalar_number` variant) |
| 5 | `scalar_add` | `n_ary_tree` | N-ary sum with coefficient |
| 6 | `scalar_mul` | `n_ary_tree` | N-ary product with coefficient |
| 7 | `scalar_negative` | `unary_op` | Unary negation |
| 8 | `scalar_function` | unary wrapper | Named function wrapper |
| 9 | `scalar_sin` | leaf-like | Sine |
| 10 | `scalar_cos` | leaf-like | Cosine |
| 11 | `scalar_tan` | leaf-like | Tangent |
| 12 | `scalar_asin` | leaf-like | Arcsine |
| 13 | `scalar_acos` | leaf-like | Arccosine |
| 14 | `scalar_atan` | leaf-like | Arctangent |
| 15 | `scalar_pow` | `binary_op` | Power: base^exponent |
| 16 | `scalar_sqrt` | leaf-like | Square root |
| 17 | `scalar_log` | leaf-like | Natural logarithm |
| 18 | `scalar_exp` | leaf-like | Exponential |
| 19 | `scalar_sign` | leaf-like | Sign function |
| 20 | `scalar_abs` | leaf-like | Absolute value |
| 21 | `scalar_rational` | binary-like | Division (lhs / rhs) |

### Constants and `scalar_number`

`scalar_constant` wraps a `scalar_number`, which is a variant type supporting
`double`, `std::complex<double>`, and rational values. Access via `.value()`.

The singletons `scalar_zero` and `scalar_one` are returned by
`get_scalar_zero()` and `get_scalar_one()`.

### N-ary Nodes

`scalar_add` and `scalar_mul` inherit `n_ary_tree`, storing children in a
hash map with a separate coefficient. The hash does **not** include the
coefficient, only the sorted child hashes.

## Operators

Operators are implemented via the `tag_invoke` CPO pattern in
`scalar/scalar_operators.h`.

### Addition (`tag_invoke(add_fn, ...)`)

- Folds two numbers and drops a zero (`fold_numbers_add`).
- Builds the sum normal form (`detail::add_terms`).

### Subtraction (`tag_invoke(sub_fn, ...)`)

- Folds two numbers and drops a zero (`fold_numbers_sub`).
- Builds the sum normal form (`detail::sub_terms`).

### Multiplication (`tag_invoke(mul_fn, ...)`)

- Builds the product normal form (`detail::multiply`).

### Division (`tag_invoke(div_fn, ...)`)

- Special case: `0 / expr = 0`.
- General: `lhs / rhs = lhs * pow(rhs, -1)` (reduces to mul + pow).

### Negation (`tag_invoke(neg_fn, ...)`)

- Creates `scalar_negative` node.

## Simplifiers

Simplifiers are visitor-based classes that analyze the left-hand operand type
and dispatch to specialized rules. They live in `scalar/simplifier/`.

### Sums (`core/simplifier/sum_form.h`)

Sums have no dispatcher: `sum_form` collects the operands of `+` and `-` into
one add node, flattening a sum operand and flipping the terms of a subtracted
one. A term joins the like term the node already has (`x + 2*x` is `3*x`,
`2*x - 2*x` drops), numbers go through `number_policy::join_sum` into the
coefficient, and the rules of `function_rules<fn_sum>` run on the terms
(`pow(sin(x),2) + pow(cos(x),2)` is `1` wherever the two stand in the
operands). A sum that no other handle holds is edited in place.
`normal_form_traits` names what a domain supplies: how a term splits into a
coefficient and a core, how a scaled term is built, and whether a cancelled
term is kept.

### Products (`core/simplifier/simplifier_product.h`)

Products have no dispatcher: `product_form` collects a numeric coefficient and
one factor per base, so `x * x` is `pow(x,2)`, `pow(x,a) * pow(x,b)` is
`pow(x,a+b)` and `exp(a) * exp(b)` is `exp(a+b)`. `scalar_simplifier_mul.h`
only splits `pow(a*b, n)` where it meets a factor of base `a`.

### Comparisons (`scalar/scalar_std.h`)

`lt`, `gt`, `le`, `ge`, `eq` and `ne` fold where the numbers, identity or the
signs of the operands decide them. A comparison with zero has the zero on the
right: `cmp(0, e)` is the mirrored `cmp(e, 0)`, so `(0 >= x)` is `(x <= 0)`.
An operand `c*e` compared with zero is `e` compared with zero, the comparison
mirrored for `c < 0`: `heaviside(2*x)` is `heaviside(x)`, and
`heaviside(-x)`, `(0 >= x)` and `(x <= 0)` are one form, 1 at `x = 0`. `c`
comes out as it does from `sign(c*e)`: a coefficient, a negation or the
content of a sum. A factor whose double is not finite or is 0 keeps its form:
`inf*x`, `nan*x`, `10^400*x` and `x/10^400` have no sign at `x = 0` or
evaluate as `0*x`.

### Pow Simplifier (`scalar_simplifier_pow.h`)

Uses CRTP template `pow_default<Derived>`:

| LHS Type | Visitor | Key Simplification |
|----------|---------|-------------------|
| `scalar_pow` | `pow_pow` | `pow(pow(x,a),b) = pow(x,a*b)` |
| `scalar_mul` | `pow_of_product` (core) | `pow(a*b, n)` distribution |
| (other) | `pow_default<void>` | Default: `1^x=1`, `x^0=1`, `x^1=x` |

## Domain Traits

The `domain_traits<scalar_expression>` specialization
(`scalar/scalar_domain_traits.h`) provides:

```cpp
template <> struct domain_traits<scalar_expression> {
    // Type aliases for all core node types
    using add_type      = scalar_add;
    using mul_type      = scalar_mul;
    using constant_type = scalar_constant;
    // ... etc.

    static expr_holder_t zero();   // get_scalar_zero()
    static expr_holder_t one();    // get_scalar_one()

    // Extract numeric value from expression (constant, zero, one, negative)
    static std::optional<scalar_number> try_numeric(expr_holder_t const &);

    // Create constant from numeric value
    static expr_holder_t make_constant(scalar_number const &);
};
```

The scalar domain's `constant_type` has a `.value()` method returning
`scalar_number`, enabling direct arithmetic in generic algorithms. This is
guarded with `if constexpr (requires(constant_type const& c) { c.value(); })`.

## Visitors

### Printer (`scalar/visitors/scalar_printer.h`)

Converts expressions to human-readable string form with precedence-aware
parenthesization.

```cpp
auto x = make_expression<scalar>("x");
auto expr = 2 * x + 1;
std::cout << expr;  // "1+2*x"
```

### Evaluator (`scalar/visitors/scalar_evaluator.h`)

Template visitor `scalar_evaluator<ValueType>` numerically evaluates expressions.
Inherits `evaluator_base<ValueType>` for symbol-to-value mapping.

```cpp
scalar_evaluator<double> ev;
auto x = make_expression<scalar>("x");
ev.set(x, 3.0);

double r = ev.apply(sin(x));     // std::sin(3.0)
double r2 = ev.apply(x * x);    // 9.0
```

Handles all 21 node types: delegates to `std::sin`, `std::cos`, `std::pow`,
etc. for transcendental functions.

#### Undefined operands in piecewise nodes

`sign`, `abs`, the comparisons, `max`, `min` and `if_then_else` compare values.
When an operand they depend on is undefined (NaN), an `undefined_policy`
(`core/undefined_policy.h`) decides the value of the node:

| Policy | Result |
|--------|--------|
| `propagate_undefined` (default) | NaN, so the undefined value reaches the result |
| `throw_on_undefined` | throws `evaluation_error` naming the node |

```cpp
throw_on_undefined<double> strict;
scalar_evaluator<double> ev(strict);   // must outlive ev; a temporary is rejected
ev.set(x, std::numeric_limits<double>::quiet_NaN());
ev.apply(max(x, y));                   // throws from max; NaN with the default policy
```

`if_then_else` stays lazy: an undefined arm that the condition does not select
does not matter. `tensor_evaluator`, `tensor_to_scalar_evaluator` and
`scalar_program` take the same policy; all of them compare through one
`piecewise_kernel` (`core/piecewise_kernel.h`) and agree on undefined points.
The fast pass of `scalar_program` computes both arms, so it also asks the
policy about an arm that no point selects: a policy that records its calls
sees them from the program but not from the evaluator, and under a throwing
policy a block with such a point is evaluated point by point.
`scalar_program` computes both arms of `if_then_else`; where the policy
throws, it evaluates that block again point by point with the selected arms
only, so it throws exactly where the evaluator does.

The same policy decides the inverse of a singular tensor in `tensor_evaluator`
(`undefined_policy::on_singular`, which defaults to `on_unordered`), and a
function outside its real domain (`undefined_policy::on_domain_error`, which
also defaults to `on_unordered`): `log` and `sqrt` of a negative operand,
`asin` and `acos` beyond ±1, `acosh` below 1, `atanh` beyond ±1, and `pow` of
a negative base with a non-integer exponent, in the scalar, tensor-to-scalar and tensor (`log(A)`, `sqrt(A)` with
a negative eigenvalue; every entry) evaluators and in `scalar_program`. There
the value is NaN although no operand is; `propagate_undefined` keeps that NaN,
`throw_on_undefined` throws `evaluation_error` naming the function. A NaN
operand gives NaN through these functions without asking the policy, also
where C gives a number: `pow(1, NaN)` and `pow(NaN, 0)` are NaN, and so is
every entry of the tensor `pow(A, n)` at `n = 0` for an `A` with a NaN entry.
`pow(inf, 0)` stays 1. Generated code keeps C's 1 there
(`docs/definedness.md`). A
pole, `log(±0)`, `atanh(±1)` or `pow(±0, b)` with `b < 0`, is not a domain
error: it goes to `undefined_policy::on_pole(node, value)` with the IEEE value
(±inf), which the default returns and `throw_on_undefined` turns into an
`evaluation_error` (#758). The evaluators read the poles and the domains from
the function table (`core/simplifier/function_domains.h`) through
`piecewise_kernel::checked_apply<Fn>`.
`ev.apply(max(sqrt(x), y))` at `x = -1` thus throws from `sqrt` under
`throw_on_undefined`, before `max` sees an undefined operand.

A custom policy that overrides only `on_unordered` is asked at domain errors
as well, and its value flows into the nodes above: with `on_unordered`
returning 0, `max(sqrt(x), y)` at `x = -1`, `y = 2` is `max(0, 2) = 2`, where
it was 0 (`max` saw NaN and asked the policy). To keep the former values,
override `on_domain_error` to return NaN.

### Differentiator (`scalar/visitors/scalar_differentiation.h`)

Implements symbolic differentiation rules:

| Expression | Derivative |
|-----------|-----------|
| `x` (w.r.t. `x`) | `1` |
| `y` (w.r.t. `x`) | `0` |
| Constants | `0` |
| `f + g` | `f' + g'` |
| `f * g` | `f' * g + f * g'` |
| `f^g` | `f^(g-1) * (g*f' + g'*log(f)*f)` |
| `sin(f)` | `cos(f) * f'` |
| `cos(f)` | `-sin(f) * f'` |
| `exp(f)` | `exp(f) * f'` |
| `log(f)` | `f'/f` |
| `sqrt(f)` | `f'/(2*sqrt(f))` |
| `asinh(f)` | `f'/hypot1(f)` |
| `hypot1(f)` | `f * f'/hypot1(f)` |

`hypot1(f) = sqrt(f^2 + 1)` is a node evaluated with `std::hypot(f, 1)`, so
`asinh'` stays finite where `f^2` overflows. `hypot1(f)` and `sqrt(f^2 + 1)`
are two expressions for one value; neither is rewritten into the other. Only
`pow(hypot1(f), 2k)` with an integer `k >= 1` folds, to `pow(1 + f^2, k)`;
negative powers stay, because `pow(1 + f^2, -1)` underflows where
`pow(hypot1(f), -2)` does not.

### Substitution (`scalar/visitors/scalar_substitution.h`)

Replaces occurrences of one expression with another:

```cpp
auto result = substitute(expr, old_expr, new_expr);
```

Inherits `scalar_rebuild_visitor` which reconstructs the expression tree,
replacing matches.

## Code Examples

### Creating Variables and Expressions

```cpp
using namespace numsim::tenscas;

auto x = make_expression<scalar>("x");
auto y = make_expression<scalar>("y");
auto c = make_expression<scalar_constant>(3.14);

auto expr = x * x + 2 * x * y + y * y;  // (x + y)^2 expanded
```

### Simplification (Automatic)

Simplification happens during construction via operator overloads:

```cpp
auto x = make_expression<scalar>("x");
auto zero = x - x;     // simplified to scalar_zero
auto same = x + x;     // simplified to 2*x
auto sqr = x * x;      // simplified to pow(x, 2)
```

### Differentiation

```cpp
auto x = make_expression<scalar>("x");
auto f = sin(x * x);
auto df = diff(f, x);  // 2*x*cos(pow(x,2))
```

### Evaluation

```cpp
scalar_evaluator<double> ev;
auto x = make_expression<scalar>("x");
ev.set(x, M_PI / 4);
double val = ev.apply(sin(x));  // ~0.7071
```

## Assumptions

Symbolic facts about a scalar Symbol's value (sign, integrality, etc.) drive
construction-time simplification and the assumption propagator. The model
follows SymPy: only **Symbols** carry user-asserted facts; compounds derive
facts from structure + leaves, and constants self-classify from their value.

A symbol's facts only grow: contradictory assertions and withdrawal through
`remove_assumption`, manager `erase`/`clear`, or fact-losing assignment throw
`invalid_assumption_error`. Use a new symbol for different assumptions. See
[the shared assumption contract](assumptions.md).

### Asserting facts

The fluent API on `expression_holder<scalar_expression>`:

```cpp
auto [x, y] = make_scalar_variable("x", "y");
x.assumption(positive{});                        // single fact
x.assumption(positive{}, integer{});             // multi-fact + chain
x.assumption(positive{}).assumption(integer{});  // chainable
auto [p] = make_scalar_variable("p", positive{}); // facts at creation
```

Facts go on a symbol before it is used in an expression; afterwards a new
fact throws (see [assumptions.md](assumptions.md)).

The variadic `assumption()` method:
- Returns `*this` for chaining (0-fact form is a no-op).
- Throws `invalid_assumption_error` on non-Symbols (compounds, constants,
  wrappers).
- Constrained by the `assumption_fact_for<scalar_expression, T>` concept
  so invalid tags produce a clean diagnostic.

`assumption()` has one write path, `detail::assert_scalar_fact`: it
checks that the target is a symbol, rejects contradictions, and commits the
fact together with its implication chain (`positive` → `nonnegative` +
`nonzero` + `real_tag`). The epoch advances once per assertion that adds a
fact; a held or implied fact is a no-op. A symbol's facts carry no inference
stamp; only constants and compounds are stamped.

### Supported fact tags

| Tag | Implies | Notes |
|---|---|---|
| `positive` | `nonnegative`, `nonzero`, `real_tag` | |
| `negative` | `nonpositive`, `nonzero`, `real_tag` | |
| `nonzero` | – | |
| `nonnegative` | `real_tag` | |
| `nonpositive` | `real_tag` | |
| `integer` | `rational`, `real_tag` | |
| `even` | `integer`, `rational`, `real_tag` | |
| `odd` | `nonzero`, `integer`, `rational`, `real_tag` | |
| `prime` | `integer`, `positive`, `nonnegative`, `nonzero`, `rational`, `real_tag` | |
| `rational` | `real_tag` | |
| `real_tag` | – | |

The table is `detail::scalar_fact_closure`, one specialization per tag; its
`name` member is the fact's name (`"positive"`, `"real"` for `real_tag`).
`irrational` and `complex_tag` are part of the `numeric_assumption` variant
but have no entry, so the `assumption_fact_for` concept rejects them at
compile time.

An assertion contradicts a symbol when its closure, together with the
symbol's facts, completes one of the combinations no value satisfies
(`detail::exclusive_facts`): `positive`/`negative`, `positive`/`nonpositive`,
`negative`/`nonnegative`, `nonnegative`/`nonpositive`/`nonzero`,
`even`/`odd`, `rational`/`irrational`. So `prime` contradicts `nonpositive`
through its `positive`, and `odd` contradicts a symbol known to be zero
through its `nonzero`.

### Querying facts

```cpp
is_positive(x);   is_negative(x);   is_nonzero(x);
is_nonnegative(x); is_nonpositive(x);
is_integer(x);    is_even(x);
is_rational(x);   is_real(x);
```

Each helper calls `infer_assumptions(expr)` before reading the fact set, so no
explicit call is needed before a query:

```cpp
bool positive_result = is_positive(expr);   // infers, then reads
```

A direct read of the stored set does not infer. Call `infer_assumptions(expr)`
first if you need the facts of a compound expression:

```cpp
infer_assumptions(expr);
auto const &facts = expr.data()->assumptions();
```

`infer_assumptions(expr)` returns `void`. It takes a `const &` but writes to the
node's stored facts. It derives them from the expression and its operands,
without evaluating or simplifying anything. A symbol has nothing to infer: its
facts are the ones asserted on it.

A missing fact, and a helper that returns `false`, mean that the property is not
known, not that it is disproved.

The result is cached on the node. A later call does nothing until a fact is
newly asserted on some symbol, anywhere in the program; then the next call
infers again. Facts already proved stay, because a symbol used in an expression
takes no new facts and loses none. A direct read between the assertion and the
next call shows the older set.

### Closed-form constants

`scalar_constant` auto-derives numeric facts from its value at construction:

- `scalar_constant(5)` → `{positive, nonnegative, nonzero, integer, rational, real_tag}`
- `scalar_constant(-5.0)` → `{negative, nonpositive, nonzero, real_tag}` (NOT integer)
- `scalar_constant(0)` / `scalar_constant(0.0)` / `scalar_constant(rational_t{0,1})`
  → all carry `{integer, rational, real_tag, nonnegative, nonpositive}` —
  zero is integer regardless of spelling
- `scalar_constant(std::complex<double>{1, 1})` → empty set (complex values
  are not orderable and not real in general)

User code cannot call `assumption()` on a constant — the `require_symbol` guard
throws. Constants are classified by their value, not by user assertion.

## File Reference

| File | Purpose |
|------|---------|
| `scalar/scalar_node_list.h` | Node list macro (21 types) |
| `scalar/scalar_expression.h` | Base expression + neg tag_invoke |
| `scalar/scalar_operators.h` | Operator tag_invoke overloads |
| `scalar/scalar_domain_traits.h` | Domain traits specialization |
| `scalar/scalar_visitor_typedef.h` | Generated visitor typedefs |
| `scalar/scalar_std.h` | Math functions (sin, cos, pow, etc.) |
| `scalar/scalar_constant.h` | Constant node with `scalar_number` |
| `scalar/scalar_add.h` | N-ary addition node |
| `scalar/scalar_mul.h` | N-ary multiplication node |
| `scalar/scalar_power.h` | Binary power node |
| `scalar/scalar_negative.h` | Unary negation node |
| `core/simplifier/sum_form.h` | Normal form of sums |
| `scalar/simplifier/scalar_simplifier_mul.h` | Splitting a power of a product |
| `scalar/simplifier/scalar_simplifier_pow.h` | Pow simplifier visitors |
| `scalar/visitors/scalar_printer.h` | String output visitor |
| `scalar/visitors/scalar_evaluator.h` | Numeric evaluation visitor |
| `scalar/visitors/scalar_differentiation.h` | Symbolic differentiation visitor |
| `scalar/visitors/scalar_substitution.h` | Expression substitution visitor |
