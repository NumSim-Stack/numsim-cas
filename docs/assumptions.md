# Monotone symbol assumptions

A symbol's facts may be added or refined, but cannot be withdrawn. Use a new
symbol when the model requires different assumptions. This keeps both derived
facts and construction-time simplifications valid for the lifetime of an
expression (#533).

```cpp
auto [x] = make_scalar_variable("x");
x.assumption(positive{});
x.assumption(integer{});                   // accepted: stronger information
auto folded = abs(x);                      // x
remove_assumption(x, positive{});          // throws invalid_assumption_error
x.data()->assumptions().clear();           // throws; x keeps all its facts
```

## Facts before use

A symbol takes new facts only until it is first stored as an operand of
another node, for example in `abs(x)`, `x + 1` or a t2s scalar wrapper. After
that, any fact that adds information throws `invalid_assumption_error`,
refinements included (`integer{}` on a `positive{}` symbol, `VolumetricTag{}`
after `Symmetric{}`). A fact the symbol already holds, or one its facts imply,
is still accepted as a no-op. So every expression is built under the final
facts of its symbols: a fact write affects nothing already built, because
nothing can be built before it.

The factories take the facts in the same call:

```cpp
auto [x, y] = make_scalar_variable("x", "y", positive{});
auto [A] = make_tensor_variable(std::tuple{"A", 3, 2}, Symmetric{});
x.assumption(integer{});                   // accepted: x is not used yet
auto e = abs(x) * y;                       // x and y are now in use
y.assumption(integer{});                   // throws invalid_assumption_error
```

The facts after the names hold for every variable of the call. A
`deep_copy` makes new symbols, which start unused.

The named and fluent assertion helpers reject contradictions. Raw manager
`insert` and tensor `set_space` are low-level assertions: use the helpers for
numeric implication chains and cross-store contradiction checks.

## Shared write policy

Numeric and tensor-algebra managers share one implementation. The symbol base
registers their ownership; a copied manager is a detached snapshot and can be
edited freely. Assignment onto a symbol requires a superset of its current
facts. Moving from its manager takes a snapshot, leaving the source intact.
`erase`, `clear`, and `reset_derived` on symbol managers throw before mutation,
even when the requested fact is absent.

Tensor spaces follow the same monotone contract. Compatible constraints are
combined: Symmetric followed by Volumetric stays Volumetric when Symmetric is
asserted again; Minor followed by Major becomes MinorMajor. A constraint that
cannot be combined without losing existing information is rejected.
`clear_space()` on a symbol throws. A constant's space (identity, projectors,
zero, Levi-Civita) is fixed: clearing it is a no-op and a `set_space` that
changes it throws. A compound's space is derived, so `set_space` on a compound
throws.

A t2s scalar wrapper forwards user assertions to its inner scalar symbol. Its
own numeric manager holds derived information and does not own those assertions.

## Inference and the epoch

The process-wide epoch advances only when a new fact is asserted on a symbol,
including tensor-space assertions. A scalar assertion commits its fact and
the facts it implies together, so it advances the epoch once. Repeated
assertions, detached snapshot edits, construction, and queries do not advance
it. Symbols carry no inference stamp: their facts are asserted, not derived.

An older derived fact remains true as symbol facts grow. Scalar queries retain
previous proofs and re-run inference after the epoch advances to discover
additional consequences. A structural mutation of a compound's children or
coefficient must still clear its old derived facts: that mutation changes the
expression being proved.

Inference requires evidence for domain claims. For example, `sqrt(x)` is
known real and nonnegative only when `x` is known nonnegative; merely lacking
a negative assumption does not prove that condition. This matters because
earlier derived facts are retained as symbols gain assertions.

N-ary maps, factor lists, and coefficients are exposed as read-only views.
Use `emplace_term`, `erase_term`, `clear_terms`, or `set_terms` to edit a tree;
use `push_back` or `erase_factor` to edit a factor vector; use `set_coeff`
for either coefficient. These methods invalidate proofs and caches at the
time of the edit, including when a caller retained an earlier read-only view.
`set_terms` copies incoming map entries, including from an rvalue map, so
references to the caller's map cannot become writable aliases into the tree.

Every edit method of the five node shapes (n-ary tree, factor vector, unary,
binary, ternary) refuses the edit with `invalid_expression_error` once the node
has been used as an operand of another node, even of one since destroyed: the
seal never reopens. A parent caches the hash of each operand, its facts about
it and its position in an ordered map, so an operand's structure cannot change.
Moving from a used node copies its operands instead of taking them. Copy the
node with `make_expression<Node>(node)` and edit the copy. The rule covers
structure only: raw fact managers on a compound are not gated by it. A
successful edit drops both hashes and the derived facts, the tensor space and
algebra facts included; the next query derives them from the new operands.

Numeric and tensor-algebra fact sets use atomic bitmasks; inference unions facts
before publishing its completion epoch. This supports concurrent inference on
an unchanged tree. It does not make concurrent symbol annotation or structural
mutation supported, nor change the separate lazy-hash threading contract.

Tensor-to-scalar facts are inferred like scalar ones: `infer_assumptions(t2s)`
derives a node's sign facts from its operands with the shared sign rules
(`core/sign_rules.h`), the function table's ranges and the tensor facts of
`det`, `trace`, `norm` and `dot`. `positivity::read` and the simplifier's sign
queries call it. Products, negations, powers and determinants store their
inferred facts when built, for direct reads of the fact set; no operator
writes facts of its own, so they do not depend on the build path (operators,
rebuild, differentiation or substitution).

Tensor facts are inferred too: `tensor_facts(e)`, `space()` and the `is_*`
queries of a compound derive its space and algebra facts (orthogonal, PD, PSD,
rotations) from its type and its operands' facts, once per node, without
advancing the epoch. No operator or constructor writes tensor facts, so one
form has one set of facts however it is built, and a node returned shared by
an operation is never changed.

The first fact query on a node and its hash are computed lazily. The fact
cache is published atomically, but deriving facts reads and fills the lazy
hashes of operands, which are not synchronised. So the first queries on a
tree shared between threads are not safe: query its facts once before the
threads start, or give each thread its own copy of the expression.

## Current completeness limits

Construction-time folds read the final facts of the symbols they are built
from, because a used symbol takes no new facts; they are never revisited.
Substitution changes the expression and must separately check that replacements
satisfy the old symbol's assumptions (#461/#446) or, for a compound pattern, its
inferred facts that rest on assertions (#646). Facts that follow from structure
alone are not checked (see `cross-domain.md`).
