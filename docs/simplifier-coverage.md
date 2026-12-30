# Simplifier Coverage

> Audit of the simplifier layer across the three expression domains, captured
> for issue [#95](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/95). The
> goal is to surface drift, missing rules, and architectural asymmetries so
> they can be tracked rather than rediscovered.
>
> **Scope**: visitor-driven simplification in
> `include/numsim_tenscas/{core,scalar,tensor,tensor_to_scalar}/simplifier/` only.
> Construction-time simplifications (e.g. `inv(inv(A)) → A` in `tensor_functions.h`,
> `sin(asin(x)) → x` in `scalar_function_rules.h`, `trace(0) → 0` in
> `tensor_to_scalar_functions.cpp`, the `is_trans_of` annotations in
> `tensor_operators.h`) are not in this matrix — they deserve a parallel audit
> as a follow-up. Differentiation, evaluation, printing, and substitution
> visitors are also out of scope.
>
> Scalar unary-function folds are named rules in
> [`scalar/simplifier/scalar_function_rules.h`](../include/numsim_tenscas/scalar/simplifier/scalar_function_rules.h);
> the node-expanding mixed inverse-trig rules run only in the opt-in
> [`scalar_function_simplifier`](../include/numsim_tenscas/scalar/simplifier/scalar_function_simplifier.h) pass.

## Layering

```
core/simplifier/      ← generic dispatchers (templated on Traits)
scalar/simplifier/    ← scalar wrappers (inherit core)
tensor/simplifier/    ← tensor wrappers (hand-written; tensor mul_type is void)
tensor_to_scalar/simplifier/  ← t2s wrappers (inherit core + unwrap pattern)
```

The generic dispatchers parameterise over `domain_traits<Domain>`
([`include/numsim_tenscas/core/domain_traits.h`](../include/numsim_tenscas/core/domain_traits.h)),
which exposes per-domain type aliases (`add_type`, `mul_type`, `negative_type`,
…) and numeric hooks (`try_numeric`, `zero`, `one`, `make_constant`). Specialisations
live in `scalar/scalar_domain_traits.h` and `tensor/tensor_domain_traits.h`.

## Generic dispatcher inventory

### Add, Sub — no dispatcher

The generic addition and subtraction dispatchers are removed: the sums and
differences of every domain are built by `sum_form`
([`sum_form.h`](../include/numsim_tenscas/core/simplifier/sum_form.h)). A domain
whose scaled term is not its n-ary product specializes `normal_form_traits`,
and the rules on two terms of a sum are the list `function_rules<fn_sum>`.

### Mul — no dispatcher

The generic multiplication dispatcher is removed: the products of the scalar
and the tensor-to-scalar domain are built by `product_form`
([`simplifier_product.h`](../include/numsim_tenscas/core/simplifier/simplifier_product.h)),
which flattens both operands into one node, merges the factors of each base
and applies the rules of `function_rules<fn_product>`. A sum factor gives its
sign and its numeric content to the number of the product, and a number other
than 0 times one sum is the flat sum (`signed_product`, see
[canonical spellings](canonical-spellings.md)).
[`simplifier_mul.h`](../include/numsim_tenscas/core/simplifier/simplifier_mul.h)
keeps the split of a power of a product. Tensor products are handled per
domain.

### Pow — 2 dispatchers ([`simplifier_pow.h`](../include/numsim_tenscas/core/simplifier/simplifier_pow.h))

| Dispatcher | LHS | Key overloads (rhs type) | Source |
|---|---|---|---|
| `pow_dispatch` | base | `Expr` (fallback) | `:15` |
| `pow_pow_dispatch` | pow | `Expr`, `negative_type` | `:67` |

A power of a product has no dispatcher: `pow_of_product` in [`simplifier_product.h`](../include/numsim_tenscas/core/simplifier/simplifier_product.h) builds it for both domains, through `distribute_pow` (the product of the factor powers for an integer exponent, or for a finite one over positive factors; the power of the coefficient folds as C computes it).

## Per-domain wrappers

### Scalar — full coverage, 1 domain-specific rule

| Family | Wrapper classes | Notes |
|---|---|---|
| Add, Sub | none | Sums are built by `sum_form` ([`sum_form.h`](../include/numsim_tenscas/core/simplifier/sum_form.h)); `sin²(x) + cos²(x) → 1` is the rule `pythagorean_sum` of `function_rules<fn_sum>`. |
| Mul | none | Products are built by `product_form` ([`simplifier_product.h`](../include/numsim_tenscas/core/simplifier/simplifier_product.h)), which includes `exp(a)·exp(b) → exp(a+b)` and `pow(x,a)·pow(x,b) → pow(x,a+b)`. |
| Pow | `pow_default<Derived>`, `pow_pow` | Inherits generic; subclasses specialise. A power of a product is `pow_of_product`. |

### Tensor — hand-written; no pow simplifier

| Family | Wrapper classes | Notes |
|---|---|---|
| Add, Sub | none | Sums are built by `sum_form`. **Domain-specific**: `tensor_traits::mul_type` is `void`, so [`tensor_sum_form.h`](../include/numsim_tenscas/tensor/simplifier/tensor_sum_form.h) specializes `normal_form_traits` for the scaled term `c*T` with a scalar expression `c`; `P:A + Q:A` of two projectors is the rule `projector_pair_sum` of `function_rules<fn_sum>`. |
| Mul | `mul_default<Derived>`, `tensor_pow_mul`, `identity_tensor_mul`, `symbol_mul`, `n_ary_mul` | Hand-written. `identity_tensor_mul` handles index contraction; `symbol_mul`: `x·x → pow(x,2)`. |
| Pow | **— absent —** | No `tensor_simplifier_pow.h` file. Rules like `pow(pow(A,m), n) → pow(A, m·n)` and `pow(inv(A), n)` have no construction-time handling. → tracked separately. |

Additional domain-specific simplifiers (not in the dispatcher hierarchy):

- [`tensor_inner_product_simplifier.h`](../include/numsim_tenscas/tensor/simplifier/tensor_inner_product_simplifier.h) — `inner_product` reductions for Kronecker delta, identity tensor, outer product, scalar mul.
- [`tensor_projector_simplifier.h`](../include/numsim_tenscas/tensor/simplifier/tensor_projector_simplifier.h) — projector algebra: `P:P → P`, `P_i:P_j → 0`, `P_vol:A + P_dev:A → P_sym:A`, etc.
- [`tensor_with_scalar_simplifier_mul.h`](../include/numsim_tenscas/tensor/simplifier/tensor_with_scalar_simplifier_mul.h) — `mul_base` for scalar × tensor coefficient merging.

### Tensor-to-scalar — generic coverage + unwrap/rewrap pattern

| Family | Wrapper classes | Notes |
|---|---|---|
| Add, Sub | none | Sums are built by `sum_form` ([`sum_form.h`](../include/numsim_tenscas/core/simplifier/sum_form.h)). **Domain-specific**: the rule `wrapped_scalar_sum` of `function_rules<fn_sum>` joins the wrapped scalars of a sum in the scalar domain and rewraps them. |
| Mul | none | Products are built by `product_form`. **Domain-specific**: the rule `wrapped_scalar_product` of `function_rules<fn_product>` joins the wrapped scalars of a product in the scalar domain and rewraps them, and a product whose number is zero is that zero ([definedness](definedness.md)). |
| Pow | `pow_default_visitor`, `pow_pow_visitor` | Virtual overrides in `.cpp` for `pow()` ADL resolution. A power of a product is `pow_of_product`, as in the scalar domain. |

## Asymmetry findings

Ranked by impact. Each gap that is not a deliberate architectural choice gets
a tracking issue.

### Material gaps (filed)

1. **No tensor pow simplifier.** Entire `tensor/simplifier/tensor_simplifier_pow.h`
   is missing. Tensor `pow` expressions are constructed via
   [`tensor/functions/tensor_pow.h`](../include/numsim_tenscas/tensor/functions/tensor_pow.h)
   and the `pow()` free function but receive no simplifier-driven rewrites
   (`pow(pow(A, m), n) → pow(A, m·n)`, `pow(inv(A), n) → inv(pow(A, n))`, etc.).
   Tracked as [#96](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/96).

2. **No `n_ary_mul_mul_dispatch`** (closed). `product_form` is that
   mechanism for the scalar and the tensor-to-scalar domain:
   `(c₁·x·y) · (c₂·x·z)` is `c₁·c₂·pow(x,2)·y·z` in both. Tracked as
   [#97](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/97) and
   [#104](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/104).

3. **The Pythagorean identity is scalar-only.** `sin²(x) + cos²(x) → 1`
   is the rule `pythagorean_sum` in [`function_rules.h`](../include/numsim_tenscas/core/simplifier/function_rules.h).
   **Deliberate** — tensor and t2s domains have no trig functions, so the rule
   has no analog.

4. **T2s `unwrap/rewrap` pattern is t2s-only.** The sum rule `wrapped_scalar_sum`
   unwraps the scalar-result wrappers, runs the scalar-domain op, and rewraps.
   **Deliberate** — scalar/tensor domains don't have an analogous cross-domain
   wrapper to unwrap.

## Cross-references

- PR [#90](https://github.com/NumSim-Stack/NumSim-TensCAS/pull/90) — context for the audit.
- Issue [#91](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/91) — sub-side semantic defect (fixed in this branch).
- Issue [#92](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/92) — deterministic regression for `merge_or_insert` loop.
- Issue [#17](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/17) — mul-side merge tracker.
- Issue [#71](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/71) — tensor inv simplifier rules (scalar-factor extraction half).
- Issue [#75](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/75) — specific scalar-tensor mul case.
- Issue [#96](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/96) — missing tensor pow simplifier (filed from this audit).
- Issue [#97](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/97) — missing `n_ary_mul_mul_dispatch` (filed from this audit).
- Issue [#99](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/99) — centralise the trivial-result collapse pattern (filed from PR #98 review).
