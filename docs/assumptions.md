# Monotone symbol assumptions

A symbol's facts may be added or refined, but cannot be withdrawn. Use a new
symbol when the model requires different assumptions. This keeps both derived
facts and construction-time simplifications valid for the lifetime of an
expression (#533).

```cpp
auto [x] = make_scalar_variable("x");
x.assumption(positive{});
auto folded = abs(x);                      // x
x.assumption(integer{});                   // accepted: stronger information
remove_assumption(x, positive{});          // throws invalid_assumption_error
x.data()->assumptions().clear();           // throws; x keeps all its facts
```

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
`clear_space()` on a symbol throws. Compounds and constants may still discard
stored information; identity/projector space clearing remains a no-op.

A t2s scalar wrapper forwards user assertions to its inner scalar symbol. Its
own numeric manager holds derived information and does not own those assertions.

## Inference and the epoch

The process-wide epoch advances only when a new fact is asserted on a symbol,
including tensor-space assertions. Repeated assertions, detached snapshot
edits, construction, and queries do not advance it.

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

Numeric and tensor-algebra fact sets use atomic bitmasks; inference unions facts
before publishing its completion epoch. This supports concurrent inference on
an unchanged tree. It does not make concurrent symbol annotation or structural
mutation supported, nor change the separate lazy-hash threading contract.

`positivity::read` snapshots eager t2s facts and re-reads scalar wrappers and
determinants. A determinant built before its tensor was annotated therefore
learns later PD/PSD facts without rebuilding the determinant.

## Current completeness limits

Tensor compound annotations and general t2s sign propagation remain eager.
Their established facts stay valid, but they may miss facts asserted after
construction. Full lazy inference for those domains is a follow-up. Earlier
construction-time folds are not revisited to discover new simplifications.
Substitution changes the expression and must separately check that replacements
satisfy the old symbol's assumptions (#461/#446).
