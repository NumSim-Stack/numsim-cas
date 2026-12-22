# Definedness of rewrites

Every simplification rewrites an expression into another one with the same
value. This page states what a rewrite may do to the set of points where the
expression is defined, and how a rule says so in code.

## Policy

**No rewrite makes an expression defined on more points than it was.**

A rewrite whose result is defined on more points than its input fires only when
the facts known about its operand show that the input is defined there too.
Without those facts the expression keeps its form. The rule is the same in the
scalar, the tensor-to-scalar and the tensor domain.

| Rewrite | Fact needed | Without the fact |
|---|---|---|
| `exp(log(x)) -> x` | `x > 0` | `exp(log(x))` |
| `sin(asin(x)) -> x`, `cos(acos(x)) -> x` | `-1 <= x <= 1` | kept |
| `pow(pow(x,a),n) -> pow(x,a*n)` with `a < 0` and `n < 0` | `x != 0` | kept |
| `x^a * x^b -> x^(a+b)` with a number `a < 0` and `a+b >= 0` or symbolic (so `x/x -> 1`) | `x != 0` | `x^(a+b+1) / x` |
| `inv(inv(A)) -> A` | `A` invertible | `inv(inv(A))` |
| `sign(e) -> 1` or `-1`, a comparison decided by the signs of its operands (`heaviside(e) -> 1`) | `e` defined everywhere | kept |
| `log(exp(x)) -> x`, `tan(atan(x)) -> x` | none | |

Facts come from the assumptions of a symbol (`positive`, `nonzero`, ...), from
the sign tags of a tensor-to-scalar expression (`det` of a positive definite
tensor is positive), from tensor annotations (positive definite or orthogonal
tensors are invertible, and so is an inverse), and from numbers themselves:
`sin(asin(1/2))` folds, `sin(asin(2))` does not. No domain stores a bound
`|x| <= 1` for a symbol yet, so `sin(asin(x))` and `cos(acos(x))` fold for
numbers only.

A product keeps the pole of a base that may be zero as one factor `base^-1`:
`x^3 * x^-2` is stored as `pow(x,2)/x`, `x/x` stays `x/x`, and
`x^y * x^2 * x^-1` is `pow(x,2+y)/x`. A group whose numbers sum to a negative
value needs no extra factor (`x * x^-3` is `pow(x,-2)`). Every order of the
same factors gives this one form.

## The statements behind it

Real powers are taken as evaluated: `x^a` is defined for `x > 0`; for `x = 0`
with `a >= 0`; and for `x < 0` with an integer `a`.

1. `(x^a)^n = x^(a*n)` at every point where the left side is defined (`a != 0`,
   `n` a nonzero integer). The right side is defined on more points exactly
   when `x < 0`, `a` is not an integer and `a*n` is one; or when `x = 0`,
   `a < 0` and `n < 0`.
2. `x^a * x^b = x^(a+b)` where the left side is defined. The right side is
   defined on more negative `x` exactly when `a` and `b` are both non-integers
   and `a+b` is an integer, and at `x = 0` exactly when `a+b >= 0` and
   `min(a,b) < 0`.
3. `log(exp x) = x` everywhere, with equal domains; `exp(log x) = x` only for
   `x > 0`; `sin(asin x) = x` and `cos(acos x) = x` only on `[-1,1]`;
   `tan(atan x) = x` everywhere; `sqrt(x^2) = |x|`; `log(x^n) = n log x` for
   `x > 0`, and for an even `n != 0` the left side is defined for `x < 0` where
   the right side is not.

So each rewrite in the table is an equality on the domain of its left side: it
cannot give a wrong finite value, it can only add points. The negative-`x` cases
of statements 1 and 2 are refused by the power rules (a root of a base of
unknown sign stays a root); the cases at `x = 0` and the function pairs are
refused by the facts above.

## In code

`core/simplifier/rule_facts.h` holds the pieces:

- A **fact** is a type (`fact_positive`, `fact_nonzero`, `fact_unit_interval`,
  `fact_defined`, `fact_invertible`). `admits(v)` is its meaning for a number; `known<Traits>(e)`
  asks the domain traits (`Traits::positive`, `Traits::nonzero`,
  `Traits::invertible`).
- `needs<Facts...>` is the list of facts a rule requires of the operand it
  guards. `needs<>` marks a rewrite that keeps the domain.
- A **rule** has a member type `facts` and a static `match(e)` that looks at
  structure only and returns the guarded operand and the result.
  `apply_rule<Rule, Traits>(e)` returns the result if the rule matches and its
  facts hold. A rule cannot be applied without declaring its facts.
- `inverse_pair_rule<Traits, Inner, Facts...>` is `f(g(x)) -> x` for a node type
  `g`; the scalar and tensor-to-scalar pairs and `inv(inv(A))` are instances.
- `compose_negative_powers` and `merge_negative_power` carry the facts of the
  two power rewrites; `pow_exponents_compose` and `power_group` ask them.

A new widening rewrite adds a rule with its facts; a new kind of precondition
adds a fact type and one traits query.

## Not covered yet

- A symbolic exponent counts as nonnegative when powers of one base merge:
  `x^y * x^z -> x^(y+z)` and `x^y * x^(-y) -> 1` do not ask for a fact,
  although they add `x = 0` where `y` or `z` is negative.
- Sums and products still drop an operand that is undefined somewhere:
  `e - e -> 0` and `0 * e -> 0`.
- The evaluators decide what a piecewise node returns for an undefined
  operand; this page is about construction only.
