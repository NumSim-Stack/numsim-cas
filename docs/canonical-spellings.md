# Canonical spellings

Some values can be built from more than one node: a node added for accuracy
or speed overlaps with a composition of other nodes. Each such pair has one
entry here. The entry names the canonical spelling and says how the other
spelling reaches it. There are two ways:

- a **factory rewrite**: the factory of the other spelling builds the
  canonical node;
- a **view**: the rules read a node as another spelling without changing it,
  as `power_group` reads `sqrt(b)` as the power `(b, 1/2)`.

All spellings of one value then compare `==`, hash alike and print alike. A
rewrite may not widen the domain (see [definedness](definedness.md)); the one
named exception is a fold whose value does not depend on an operand, such as
`0*e -> 0`. A new
node that overlaps with existing ones adds its entry here, and its entry in the
sweep pools, before it is merged.

| Value | Canonical spelling | Other spellings | How | Since |
|---|---|---|---|---|
| `x^(1/2)` | `sqrt(x)` | `pow(x,1/2)` | factory rewrite of `pow`, plus a view in the power rules | #641 |
| `det(A) A^(-T)` | `cof(A)` | `det(A)*inv(trans(A))`, `det(A)*trans(inv(A))` | none: the spellings differ at a singular `A` | #670 |
| `c (a + b)` for a number `c` | `c*a + c*b` | `c*(a+b)` | factory rewrite of the product, plus the content of a sum factor | #709 |
| `P(a + b)` for a projection `P` of `sym`, `skew`, `vol`, `dev` | `P(a) + P(b)` | `P(a+b)` | factory rewrite of the contraction `P:X` | #913 |

## `sqrt(x)` and `pow(x,1/2)`

**Choice.** `sqrt(x)` is the node. In the scalar and the tensor-to-scalar
domains, `sqrt(e)` and `pow(e,1/2)` (the exact exponent `1/2`) are built alike:
the power is simplified, and a `pow(e,1/2)` that stays is the node `sqrt(e)`.
The power rules read `sqrt(b)` as the power `(b, 1/2)` through
`detail::power_view` (`core/simplifier/simplifier_pow.h`):

- `power_group` and `product_form` (products of powers of one base);
- `pow(sqrt(x),n)`, which composes as `pow(pow(x,1/2),n)` does;
- the extraction of powers out of `pow(product, n)`;
- the numeric power folds.

**Evidence.**

- *Values.* Both spellings have the same value at every point but one: at
  `x = -0`, IEEE `sqrt` gives `-0` and `pow(-0,1/2)` gives `+0`. A power of
  `-0` with a non-integer exponent is `+0` or `+inf`, so
  `pow(sqrt(x),3) = pow(x,3/2)` and `1/sqrt(x) = pow(x,-1/2)` hold at `-0` only
  if `sqrt(-0)` is `+0`. So the evaluators give the sqrt node the value `+0`
  at `-0` (`piecewise_kernel::principal_sqrt`). The whole family `x^(k/2)` then
  has the values of `pow`, whichever spelling built it. The one value that
  moves is that of a sqrt at `-0`: `sqrt(-0)` is `+0`, and `1/sqrt(-0)` is
  `+inf`, not `-inf`.
- At `+inf` both give `+inf`. At `-inf` and at `x < 0` both are outside the
  domain: the policy's `on_domain_error` decides, now named `sqrt` for both.
  NaN propagates in both.
- `std::sqrt` is correctly rounded and fast. `std::pow(x,0.5)` is neither
  guaranteed nor fast, so code generated from a sqrt node keeps `std::sqrt`.
- *Derivative.* `d sqrt(u) = u'/(2 sqrt(u))` is the derivative of `pow(u,1/2)`.
  It is now spelled `(1/2)*pow(u,-1/2)*u'` and printed `(1/2)/sqrt(u)`.
- *Printer.* `sqrt(x)` prints as `sqrt(x)`, and a denominator `pow(x,-1/2)`
  prints as `/sqrt(x)` (`\sqrt{x}` in LaTeX), so a print reads back as the same
  node. The pole `pow(0,-1/2)` stays in the numerator: `sqrt(0)` is `0`, so
  `/sqrt(0)` would read back as `/0`.
- *Numbers that are not real.* `sqrt(c)` of a negative number is not real, as
  `pow(c,1/2)` is, and stays a node; a zero drops it like any operand:
  `0*sqrt(-2)` and `0*pow(-2,1/2)` are `0` ([definedness](definedness.md)).
- *Merges and the product normal form.* `power_group` reads `sqrt(b)` as
  `b^(1/2)`, so `sqrt(x)*pow(x,1/2)` and `sqrt(2)*pow(2,1/2)` merge. Where a
  merged power of a base that may be negative is an integer, the normal form
  keeps the root: it is `pow(sqrt(x),2k)`. `pow(pow(x,a),n)` with a non-integer
  `a > 0` and an integer `a*n` is built in the same form (with `a < 0` it stays
  nested, as its reciprocal `pow(pow(x,a),-n)` must), so
  `pow(pow(sqrt(x),3),2)`, `pow(sqrt(x),3)*pow(sqrt(x),3)` and `pow(sqrt(x),6)`
  are one node.

**Folds of `pow(sqrt(x),n)`.** `pow(sqrt(x),n)` is `pow(x,n/2)` where
`pow(pow(x,1/2),n)` composes:

| `n`, `x` unassumed | Result | Why |
|---|---|---|
| odd, also negative | `pow(x,n/2)` | both sides are undefined for `x < 0` and at `-inf` |
| even | `pow(sqrt(x),n)` | `pow(x,n/2)` would be defined for `x < 0` |
| any, `x >= 0` | `pow(x,n/2)` | |

**Not covered.** The double exponent `0.5` is another number kind, so
`pow(x,0.5)` stays a power. A double radicand takes the function rules of
`sqrt`, which fold a double inside the domain: `pow(2.0,1/2)` and `sqrt(2.0)`
are both `1.4142135623730951`.

## `cof(A)` and `det(A)*inv(trans(A))`

**Choice.** `cof(A)`, a rank-2 node, is the cofactor matrix. The derivative of
`det(A)` is `cof(A)` in both differentiation visitors.

**Evidence.**

- *Values.* `cof(A)` is a polynomial in the entries of `A` (`tmech::cof`), so
  it has a value at every `A`. `det(A)*inv(trans(A))` has the same value only
  where `A` is invertible; at a singular `A` the inverse has the policy's value
  (NaN by default). A factory rewrite of the product to `cof(A)` would widen
  the domain, so there is none, and the two spellings stay distinct nodes. The
  rewrite the other way would narrow `cof(A)`, so there is none either.
- *Derivative.* `d cof(A)` is the derivative of its Cayley-Hamilton form
  (`trans(A)*trans(A) - tr(A) trans(A) + I2 I` in 3D, `tr(A) I - trans(A)` in
  2D), defined at every `A`.
- *Printer.* `cof(A)` prints as `cof(A)` (`\operatorname{cof}(A)` in LaTeX)
  and parses back to the node.
- *Sweep.* `cof` is in the tensor pool, with a shadow entry of its own.

## `c*a + c*b` and `c*(a+b)`

**Choice.** A sum is stored flat. A number `c` other than 0 times one sum and
nothing else is the sum of `c*t` over its terms, in all three domains:
`signed_product` (`core/simplifier/simplifier_product.h`) builds it through
`detail::distributed` (`core/simplifier/sum_form.h`) for the scalar and the
tensor-to-scalar product, and the scalar times tensor operator through
`tensor_detail::simplifier::distributed` for a tensor sum. In the
tensor-to-scalar domain the number goes into a wrapped scalar term:
`2*(tr(A)+w(x+y))` is `2*tr(A)+w(2*x+2*y)`. The two halves of one form:

- *Term position.* `2*(x+y)`, `0.5*(A-B)`, `inf*(x+y)` and `1.0*(x+y)` are flat
  (`1.0*x+1.0*y`; a double 1 stays a coefficient). A symbol or another factor
  is not distributed (`x*(y+z)` and `2*x*(y+z)` stay), and a zero is the zero
  rule of a product ([definedness](definedness.md)).
- *Factor position.* A sum next to other factors, as the base of an integer
  power, or as the argument of `abs`, `sign`, `inv`, `norm` or `det`, gives
  its sign and its numeric content: the largest exact number of
  which every coefficient is an integer multiple, read without building a node
  (`normal_form_traits::content`). `(2*x+4*y)*z` is `2*z*(x+2*y)`, and
  `inv(2*A-2*B)` is `(1/2)*inv(A-B)`.

**Evidence.**

- *Values.* `c*(a+b)` and `c*a+c*b` are equal for exact numbers. With a double
  each term is one more rounding, which the number policy accepts; a term whose
  coefficient underflows to `0.0` is dropped
  (`1e-200*(1e-200*log(x)+y)` is `1e-200*y`), as C computes it.
- *Doubles have no content.* `(0.5*(x+y))*z` is `z*(0.5*x+0.5*y)` and
  `0.5*((x+y)*z)` is `0.5*z*(x+y)`, as in SymPy and SymEngine; with exact
  numbers the two are one form (class "#772 policy, double fold").
- *Size.* The terms of `c*S` are those of `S`, each with one coefficient more;
  building it is linear in the terms (`Complexity.ScaledSumIsLinear`).
- *Printer.* `2*(x+y)` prints as `2*x+2*y`; generated code has one more
  multiplication per term.


## `P(a) + P(b)` and `P(a+b)` for a projection `P`

**Choice.** A projection of a sum is the sum of the projected terms, for each
of `sym`, `skew`, `vol` and `dev`: `sym(2*A+B)` is `2*sym(A)+sym(B)`. The
contraction form `detail_ip::try_distribute_projector`
(`tensor/tensor_functions.h`) builds it for the contraction `P:X` of a
projector on rank-2 tensors with a sum `X` of any rank, so the derivative of a
projection, `P:dX`, is distributed too. Each term is built by the builder of
its projection, and the terms are joined as `operator+` joins them, in the
order of the sum, as `trans(A+B)` is. Substitution rebuilds a projection
through its builder.

- A sum in a subspace keeps its rule: for `S = A+trans(A)`, `sym(S)` is `S` and
  `skew(S)` is the zero tensor.
- A sum with a term in a subspace that one of the projections annihilates (a
  term known symmetric, skew, volumetric or deviatoric, or a multiple of `I`)
  is projected as a whole, by every projection alike: `skew(A-log(B))` stays,
  since `skew(A)` would drop `log(B)` and widen the domain. Its projections
  still join to it, `sym(K)+skew(K)` is `K`, through the sum as a key.
- Out of range: the projected terms keep their coefficients, so
  `sym(inf*A+B)` is `inf*sym(A)+sym(B)`. No rule joins two projected terms of
  one sum today; where one would join them to an inf or NaN from finite
  numbers (a `trans` member, #771), the projection of the sum stays, as a
  factor that overflows stays in a product.

**Evidence.**

- *Normal form.* The projections of a sum `K` join as those of a single tensor
  do: `sym(K)+skew(K)` is `K` and `vol(K)+dev(K)` is `sym(K)`, also for the
  derivatives, where `K` is the derivative of a product:
  `diff(sym(A*A),A)+diff(skew(A*A),A)` is `diff(A*A,A)`.
- *Values.* The projections are linear maps, so both spellings are equal; a
  double is rounded per term (`tests/ProjectionOfASumTest.h`).
- *Size.* A projection of a sum of `n` terms has `n` projected terms, built in
  linear time (`Complexity.ProjectionOfASumIsLinear`); generated code has one
  projection per term.
