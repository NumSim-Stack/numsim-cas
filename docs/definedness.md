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
| `pow(pow(x,a),n) -> pow(x,a*n)` with `a < 0` and `n <= 0` (a symbolic `n` counts unless it is known positive) | `x != 0` | kept |
| `x^a * x^b -> x^(a+b)` with a number `a < 0` and `a+b >= 0` or symbolic (so `x/x -> 1`) | `x != 0` | `x^(a+b+1) / x` |
| `inv(inv(A)) -> A` | `A` invertible | `inv(inv(A))` |
| `pow(pow(A,a),n) -> pow(A,a*n)` with `a < 0` and `n < 0` | `A` invertible | kept |
| `pow(A,a) * pow(A,b) -> pow(A,a+b)` with a negative exponent and `a+b >= 0` (so `A * pow(A,-1) -> I`) | `A` invertible | the product |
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

## Numbers that are not finite

Numbers fold as real numbers. A fold whose result is not finite, or that turns
exact values into a double, is not done, and the operation stays as written,
as `1/0` does: `pow(10,400)`, `2^62*4` and `1e300*1e300` are kept. A kept fold
of exact numbers is the real number it stands for, so `0*pow(10,400)` and
`pow(10,400)-pow(10,400)` are 0. A constant that is `inf` or `nan`, a kept fold
with a double in it whose real value is not finite in a double (so
`1e-300*pow(10,400)`, which is 1e100, is finite), and an exact power that is not
real, such as `pow(-1,-1/2)`, are kept as built: no fold computes with them,
an `inf` or `nan` constant has no fact, and `0*e`, `e-e`, `e+(-e)`, `e/e` and
the merge of like terms do not drop or cancel an operand that holds one, in any
operand of any domain. Numbers that do not fold have one form whatever their
order and grouping, in a sum or a product of any domain: all the numbers of
the node join again (`join_sum`, `join_product`), two of them at a time in
order until no two fold, with the sign of a product outside and a number that
occurs n times in a product as `pow(v,n)`. So `(2*2)*(-1e308)` and
`2*(2*(-1e308))` are both `-(4*1e308)`, and the same `inf`, or a second `nan`,
adds once to a sum. The form is one for the numbers a node holds; two
groupings whose folds leave different numbers, such as `(2*1e300)*(3*1e300)`
and `(2*3)*(1e300*1e300)`, still give two forms. A zero product kept for an
operand that holds `inf`, `nan` or a power that is not real keeps only such
operands next to an exact 0, so `0.0*pow(-0.5,1/2)*x` is
`0*pow(-0.5,1/2)`. `core/simplifier/simplifier_numbers.h` states the folds
(`is_finite`, `folded`) and `core/holds_nonfinite.h` the check.

An exact power that no exact number holds is kept as one power node: a double
never stands in for it. The powers of its base merge into it whatever builds
them, so `pow(10,81/2)`, `pow(10,1/2)*pow(10,40)`, `pow(pow(10,81),1/2)` and
`pow(pow(10,1/2),81)` are one form, and so are `pow(10,41)` and
`pow(10,20)*pow(10,21)`. A number of the product stays the coefficient and is
not taken into the power, so `10*pow(10,40)` and `pow(10,41)` are two forms
for now, as are a power and a kept product of numbers (`pow(2,62)*2` and
`pow(2,63)`) and bases written as different numbers (`pow(4,81/2)` and
`pow(2,81)`); one canonical base for these is #737.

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

- A **fact** is a type (`fact_positive`, `fact_negative`, `fact_nonnegative`,
  `fact_nonzero`, `fact_unit_interval`, `fact_defined`, `fact_invertible`).
  `admits(v)` is its meaning for a number; `known<Traits>(e)` asks the domain
  traits (`Traits::positive`, `Traits::nonzero`, `Traits::invertible`, ...).
- `needs<Facts...>` is the list of facts a rule requires of each operand it
  guards. `needs<>` marks a rewrite that keeps the domain.
- A **rule** is a type with a member type `facts` and a static `match(...)`
  that decides whether the rewrite is one that may add points (the power
  rules look at the signs of the exponents for this). `match` returns the
  guarded operands (one or two) and, for a rule that builds its own result,
  the result.
- `apply_rule<Rule, Traits>(...)` returns the result if the rule matches and
  its facts hold for every guarded operand. `rule_permits<Rule, Traits>(...)`
  is the same question for a rule whose caller builds the result. These two
  are the only ways a rule is applied, so none runs without its facts.

Every guarded rewrite is one of these rule types:

| Rule | Where |
|---|---|
| `inverse_pair_rule<Traits, Inner, Needs>`: `sin_of_asin`, `cos_of_acos`, `tan_of_atan`, `exp_of_log`, `log_of_exp` | `scalar_function_rules.h`, `tensor_to_scalar_function_rules.h` |
| `sign_of_positive`, `sign_of_negative` | `scalar_function_rules.h` |
| `comparison_fold<Op>` (guards both operands) | `scalar_std.h` |
| `compose_negative_powers<Traits>`, `merge_negative_power<Traits>` | `core/simplifier/simplifier_pow.h` |
| `inv_of_inv`, `compose_negative_powers`, `merge_negative_power` of `tensor_rules` | `tensor/simplifier/tensor_function_rules.h` |

Where each scalar function is defined is stated once, in
`scalar/scalar_function_domains.h`: a table of the facts the argument of each
function node needs. The inverse pairs take their facts from it, and
`defined_everywhere(e)`, which answers `fact_defined`, walks an expression with
it. A function without an entry, such as `tan`, is not known to be defined.
`tensor_to_scalar/tensor_to_scalar_function_domains.h` is the same table for
the tensor-to-scalar `exp` and `log`.

A new widening rewrite adds a rule with its facts; a new kind of precondition
adds a fact type and one traits query.

## Derivatives

A derivative is the derivative of the function's real extension, so its domain can be wider than the function's: `log'(x) = 1/x` is the derivative of `log|x|` and is finite for `x < 0`, and `atanh'(x) = -1/(x^2-1)` is the derivative of `(1/2)*log|(1+x)/(1-x)|` and is finite for `|x| > 1`. Where the extension is not real, as for `acosh` below `-1`, the derivative evaluates a function outside its domain, and the evaluator's `undefined_policy` decides (NaN by default). Evaluate the function itself to see whether a point is in its domain.

## Not covered yet

- A symbolic exponent counts as nonnegative when powers of one base merge:
  `x^y * x^z -> x^(y+z)` and `x^y * x^(-y) -> 1` do not ask for a fact,
  although they add `x = 0` where `y` or `z` is negative.
- Some folds still drop an operand that is undefined somewhere: `e - e -> 0`,
  `0 * e -> 0`, `pow(e, 0) -> 1`, `pow(1, e) -> 1` (scalar and
  tensor-to-scalar), the tensor `pow(A, 0) -> I`, `if_then_else(c, a, a) -> a`, and `exp(a) * exp(-a) -> 1`.
- The scalar evaluator computes `pow(0, -1)` as `inf` and `pow(inf, -1)` as
  `0`, so the kept `pow(pow(x,-1),-1)` evaluates to `0` at `x = 0`.
- The evaluators give ±inf at poles (`log(0)`, `atanh(±1)`, `pow(0, a)` with
  `a < 0`) without asking the `undefined_policy` (#758).
- The evaluators decide what a piecewise node returns for an undefined
  operand and what a function returns outside its domain (the
  `undefined_policy`); this page is about construction only.
