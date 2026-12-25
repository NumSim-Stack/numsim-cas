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
rewrite may not widen the domain (see [definedness](definedness.md)). A new
node that overlaps with existing ones adds its entry here, and its entry in the
sweep pools, before it is merged.

| Value | Canonical spelling | Other spellings | How | Since |
|---|---|---|---|---|
| `x^(1/2)` | `sqrt(x)` | `pow(x,1/2)` | factory rewrite of `pow`, plus a view in the power rules | #641 |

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
  `pow(c,1/2)` is: `0*sqrt(-2)` keeps the root (`core/holds_nonfinite.h`), as
  `0*pow(-2,1/2)` does ([definedness](definedness.md)).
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
`pow(x,0.5)` stays a power. A double radicand keeps the function rules of
`sqrt`, which do not fold a double argument, while `pow` folds a double base:
`sqrt(2.0)` stays a node and `pow(2.0,1/2)` is the double `1.4142135623730951`.
