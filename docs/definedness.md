# Definedness of rewrites

Every simplification rewrites an expression into another one with the same
value. This page states what a rewrite may do to the set of points where the
expression is defined, and how a rule says so in code.

## Policy

**No rewrite makes an expression defined on more points than it was, with one
named exception: a fold whose value does not depend on an operand drops that
operand** (next section).

Every other rewrite whose result is defined on more points than its input fires
only when the facts known about its operand show that the input is defined
there too. Without those facts the expression keeps its form. The rule is the
same in the scalar, the tensor-to-scalar and the tensor domain.

| Rewrite | Fact needed | Without the fact |
|---|---|---|
| `exp(log(x)) -> x` | `x > 0` | `exp(log(x))` |
| `sin(asin(x)) -> x`, `cos(acos(x)) -> x` | `-1 <= x <= 1` | kept |
| `pow(pow(x,a),n) -> pow(x,a*n)` with `a < 0` and `n < 0` (a symbolic `n` counts unless it is known positive) | `x != 0` | kept |
| `x^a * x^b -> x^(a+b)` with a number `a < 0` and `a+b >= 0` or symbolic (so `x/x -> 1`) | `x != 0` | `x^(a+b+1) / x` |
| `x^a * x^b -> x^(a+b)` with two exponents that are not known integers (so `x^y * x^y -> pow(x,2*y)`) | `x >= 0` | kept apart (`pow(pow(x,y),2)`) |
| `x^a * x^b -> x^(a+b)` with a symbolic `a` that may be negative and no number below zero (so `x^y * x^-y -> 1`) | `x != 0`, and `x >= 0` unless the exponents are known integers | the product (`x^y * x^-y`) |
| `inv(inv(A)) -> A` | `A` invertible | `inv(inv(A))` |
| `pow(pow(A,a),n) -> pow(A,a*n)` with `a < 0` and `n < 0` | `A` invertible | kept |
| `pow(A,a) * pow(A,b) -> pow(A,a+b)` with a negative exponent and `a+b >= 0` (so `A * pow(A,-1) -> I`) | `A` invertible | the product |
| `log(exp(x)) -> x`, `tan(atan(x)) -> x` | none | |

## What assumptions change

The folds of the named exception need no assumption to drop an operand. The
others do, and a declared fact gives the simpler form:
`x.assumption(positive{})` makes `x/x` and `x^y * x^-y` equal to `1` and
`exp(log(x))` equal to `x`; `nonzero{}` is enough for `x/x`; an invertible
tensor makes `A * pow(A,-1)` the identity (`A * inv(A)` stays written). A sign, known from such a fact or from
the form of an expression, decides `sign(e)` and the comparisons.

## Facts

Facts come from the assumptions of a symbol (`positive`, `nonzero`, ...), from
the sign tags of a tensor-to-scalar expression (`det` of a positive definite
tensor is positive), from tensor annotations (positive definite or orthogonal
tensors are invertible, and so is an inverse), and from numbers themselves:
`sin(asin(1/2))` folds, `sin(asin(2))` does not. No domain stores a bound
`|x| <= 1` for a symbol yet, so `sin(asin(x))` and `cos(acos(x))` fold for
numbers only.

`x/x`, `log(x)/log(x)` and `x^y * x^-y` are not part of the exception: they
drop a pole, not an operand beside a zero, and keep their form unless a fact
allows the merge (the rows above).

A product keeps the pole of a base that may be zero as one factor `base^-1`:
`x^3 * x^-2` is stored as `pow(x,2)/x`, `x/x` stays `x/x`, and
`x^y * x^2 * x^-1` is `pow(x,2+y)/x`. A group whose numbers sum to a negative
value needs no extra factor (`x * x^-3` is `pow(x,-2)`). Every order of the
same factors gives this one form.

Equal powers of one base merge only where that is an identity over the reals:
the base is known nonnegative (a nonnegative number, or a symbol assumed
`positive` or `nonnegative`), or at most one of the exponents is not a known
integer. Otherwise they stay apart: `x^y * x^y` is `pow(pow(x,y),2)` and
`x^y * x^z` keeps both factors, since for `x < 0` the merged power would have
a value where the product has none. Integer exponents may merge
(`x^n * x^n` is `pow(x,2*n)` for an `integer` `n`), and so may one exponent
that is not a known integer with integer ones (`nz^y * nz^2` is
`pow(nz,2+y)` for a `nonzero` `nz`); the pole rule below still applies.

A symbolic exponent that may be negative also stays apart from the other
powers of a base that may be zero, unless a number below zero already keeps
the pole: `x^y * x^-y`, `x^y * x^2` and `x^n * x^m` keep their factors.
For the pole, equal exponents are negative at the same points
(`x^n * x^n` merges), and exponents known to be nonnegative merge
(`x^q * x^2` is `pow(x,2+q)` for `q >= 0`). A nonzero base whose sign is
unknown merges no two exponents that are not known integers (`nz^y * nz^-y`
stays), and a positive base merges all of them (`p^y * p^-y` is `1` and
`p^y * p^y` is `pow(p,2*y)` for a `positive` `p`).

The usual simplified forms need these facts. Declare quantities that are
positive, such as lengths, stretches, moduli or temperatures, with
`x.assumption(positive{})` (or `nonnegative{}`), and their powers merge.

## The named exception: a fold that does not read an operand drops it

A fold whose value is the same for every value of an operand gives that value
and drops the operand, whether the operand is defined everywhere or not. The
result then has a value at points where the input had none: `0*log(x)` is `0`,
also for `x <= 0`. This is the one way a rewrite may add points, and it is the
same in the three domains. `tests/ZeroFoldTest.h` pins it.

| Fold | Result |
|---|---|
| `0*e`, `e*0`, `0*x*log(x)*y`, `(0*y)*log(x)`, `-(0*log(x))` | `0` |
| `0.0*e` | `0.0` |
| `0/e`, `0/x`, `0/0`, `0/0.0`, `0*pow(0,-1)` | `0` |
| `0*sqrt(-2)`, `0*asin(2)`, `0*log(0)`, `0*pow(3,100000)` | `0` |
| `e - e`, `2*e - e - e`, `1/x - 1/x` | `0` |
| `x + 0*e` | `x` |
| `sin(e)^2 + cos(e)^2` | `1` |
| `exp(e)*exp(-e)`, `cosh(e)/cosh(e)` (the base is never zero) | `1` |
| `pow(e,0)`, `pow(e,0.0)` | `1`, `1.0` |
| `pow(1,e)` | `1` |
| `if_then_else(c,a,a)` | `a` |
| `sign(e)` for an `e` whose facts give its sign | `1` or `-1` |
| a comparison decided by identity or by the signs of its operands: `gt(e,e)`, `ge(sqrt(x),0)` | `0` or `1` |
| `0*T`, `0.0*T`, `s*Z`, `Z*g`, `Z/s` for the zero tensor `Z`, a scalar `s` and a tensor-to-scalar `g` | `Z` |
| `Z*T`, `T*Z`, `(A-A)*inv(A)`, `inner_product`, `otimes`, `otimesu`, `otimesl` with a zero operand | `Z` of the result's shape |
| `T - T`, `inv(A) - inv(A)` | `Z` |
| `B + 0*inv(A)` | `B` |
| `tr(0*inv(A))`, `norm(Z*inv(A))`, `det(0*inv(A))` | `0` |
| `pow(T,0)` | `I` |
| `skew(S)` for a symmetric `S`, `vol(D)` for a deviatoric `D` and the other projections that annihilate their operand's space, so `skew(log(S))` and `skew(inv(S))` | `Z` |
| `det(A)` for a provably singular `A`, `det(u⊗v)` | `0` |

The zero keeps its kind in the scalar and the tensor-to-scalar domain (`0*e`
is the exact `0`, `0.0*e` is `0.0`); the zero tensor has no number kind.
A zero is never a term of a sum or a factor of a product: no built expression
holds a product whose number is zero or a zero tensor beside a factor, except
the NaN tensor below.

Numbers are not operands in this sense. The numbers of a product join before
its zero folds, so zero times a number that is `inf` or `nan` is `nan` in
every grouping: `0*inf`, `0*(inf*x)`, `(0*x)*inf` are `nan`, and
`inf*zero_tensor(3,2)`, `0*(inf*A)`, `zero_tensor(3,2)*(inf*A)` and
`skew(inf*S)` are the NaN tensor `nan*zero_tensor(3,2)`. An `inf` inside an
operand is not a number of the product, nor is a NaN: `0*(x+inf)`,
`0*sin(inf*x)` and `0*pow(x,nan)` are `0`. Division by zero is no number
either (`1/0` stays a power), so `0/0` and
`zero_tensor(3,2)/0` are the zero. A sign, a comparison or a quotient `e/e`
is not folded off the facts of an operand that holds an `inf` or `nan`
number: `sign(exp(inf*x))` stays, as it is 0 for a negative `x`. A number
form without a finite real value is an operand like any other:
`sign(atanh(2.0))` is `1`. `abs`, `sign`, `heaviside` and the comparisons
of `inf` or `nan` give what the evaluator's default policy gives (`abs(-inf)`
is `inf`, `sign(-inf)` is `-1`, `inf > 2` is `1`, and `abs(nan)`, `sign(nan)`,
`heaviside(nan)` and `nan > x` are `nan`), so `0*norm(inf*A)` and
`0*sign(nan)` are `nan`. A custom `undefined_policy` no longer sees these
nodes. `norm`,
`dot` and `dot_product` of the NaN tensor are `nan`, as `trace` and `det` of
it are: `norm(nan*A)` is `nan`, and so is `norm(x*A)` with `nan` substituted
for `x`.

Not folded: `exp(Z)`, `log(Z)` and `sqrt(Z)` of the zero tensor stay as
written, and `inv` of an expression that folds to the zero tensor throws, as
`inv(A-A)` does.

## Numbers that are not finite

A fold of two numbers with a double among them is the IEEE-754 double result;
`inf` and NaN are numbers, and there is one NaN. So `1e300*1e300` is `inf`,
`1e-300*1e-300` is `0.0`, `inf-inf` and `0*inf` are `nan`, and `-nan` is `nan`,
which is equal to itself. A NaN takes a sum or a product it is in with it:
`nan*x`, `nan+x` and `0.0*inf*x` are `nan` in every grouping, a tensor keeps
only its shape (`nan*A` is `nan*zero_tensor(3,2)`), and the derivative of
`nan` is `nan`. An exact number next to a double is rounded to the
nearest double first: `1e-300*10^400` is `inf`. Outside the range of a double
the folds promise no accurate value, only one form for one construction, and
the form of three or more such numbers can depend on their grouping as it
does in C (`1e300*1e300*1e-300*1e-300` is `0.0`, `1.0`, `inf` or `nan`).
Division by zero is not such a fold: `1.0/0.0` stays the product
`1.0*pow(0.0,-1)`, printed `1.0/0.0`. A zero power is 1 for every base, so
`pow(inf,0)` and `pow(nan,0)` are the exact 1, and `pow(inf,0.0)` and
`pow(nan,0.0)` the double `1.0`.

The identity of a product and of an exponent is the exact 1, in every
domain; a double 1.0 is a number like any other, and a fold with a double
among its numbers gives a double. So `1.0*x`, `pow(x,1.0)` and `pow(1.0,x)`
stay as written, `x/1.0` and `0.5*x+0.5*x` are `1.0*x`, `x+1.0*x` is `2.0*x`,
and `(0.5*2.0)*3` and `0.5*(2.0*3)` are both `3.0`. `1.0*x == x` is false. A
sum drops a zero of any kind: `x+0.0` is `x`. Write `1`, not `1.0`, where no
double is meant.

A function of a double is the double the evaluator gives, where the function
has a real value and no pole: `sin(1.0)` is `0.8414709848078965`, `log(1.0)`
is `0.0`, `sqrt(4.0)` is `2.0`, and `asin(1.0)` and `acos(0.0)` are
`1.5707963267948966`. Outside its real domain or at a pole it stays as written
(`sqrt(-2.0)`, `asin(1.0000000000000002)`, `acosh(0.5)`, `log(0.0)`,
`atanh(1.0)`), as the evaluator gives no value there. A numeric function at
`inf` is the C result (`sin(inf)` is `nan`, `exp(-inf)` is `0.0`, `atan(inf)`
is `1.5707963267948966`), and a function of `nan` is `nan`. `sign` of a
nonzero double, `inf` included, is the exact `1` or `-1`, and `abs(-inf)` is
`inf`; `sign(nan)` and `abs(nan)` are `nan`.

A power of two numbers with a double among them is the double the evaluator
gives it where it has a real value and no pole (`function_properties<fn_pow>`
in `core/simplifier/function_domains.h`): `pow(2,0.5)` is
`1.4142135623730951`, `pow(2,1e30)` is `inf`, `pow(-2.0,3)` is `-8.0`, and a
NaN operand gives `nan`; the exact exponent 1/2 is the node `sqrt`, a function
of a double as above. A negative base with a finite non-integer exponent
(`pow(-8,1/3.0)`, `pow(-inf,0.5)`) and a zero base with a negative exponent
(`pow(0.0,-0.5)`) stay powers. A zero power is the 1 of the exponent's kind:
`pow(e,0)` is the exact 1 for every base, `pow(2.0,0)` included, and
`pow(e,0.0)` is `1.0` (`1.0*I` for a tensor).

Exact numbers (integers and rationals) are unbounded, so a fold of exact
numbers is exact: `2^62*4` is `18446744073709551616`, `pow(10,400)` is the
integer it stands for, and `0*pow(10,400)` and `pow(10,400)-pow(10,400)` are
0. Only an exact power whose numerator or denominator would need more than
65536 bits stays a power node, such as `pow(3,100000)`.

A constant that is `inf` or `nan` and an exact power that is not real, such as
`pow(-1,-1/2)`, have no fact, so a fold to `inf` or `nan`
makes an expression less defined than its real value, not more. `e/inf` is
`pow(inf,-1)*e` and the fold `pow(inf,-1)` is `0.0`, so `x/inf`, `log(x)/inf`
and `A/inf` are the zero (`0.0`, or the zero tensor).
A fold that orders numbers gives `nan` for a NaN operand in either position:
`max(1,nan)`, `min(nan,1)` and `if_then_else(nan,a,b)` are `nan`.
`pow(1,nan)` is `nan` too; `pow(1,x)` for a symbol `x` is 1.
Like terms join whatever numbers they hold
(`2*asin(inf)+3*asin(inf)` is `5*asin(inf)`); where their coefficients cancel,
the term goes: `asin(inf)-asin(inf)` is `0`.
`core/simplifier/simplifier_numbers.h` states the folds and
`core/holds_nonfinite.h` the check.

A non-integer exact power is one power node with an exponent between 0 and 1,
and its whole powers are a number in the coefficient. The powers of its base
merge into it whatever builds them, so `pow(10,81/2)`, `pow(10,1/2)*pow(10,40)`
and `pow(pow(10,1/2),81)` are one form, and an integer power is the number it
stands for, so `pow(2,62)*2` and `pow(2,63)`, and `pow(1/10,41)` and
`pow(10,-41)`, are one number each. An integer base is read as its smallest
integer root `b`, with `b^k` the base for the largest `k`, so `pow(b^k,q)` is
`pow(b,k*q)`: `sqrt(4)` is `2`, `pow(4,1/3)` is `pow(2,2/3)`, `sqrt(8)` is
`2*sqrt(2)`, `pow(4,81/2)` is `pow(2,81)`, and `pow(pow(10,81),1/2)`, the root
of the number `10^81`, is `pow(10,81/2)`. Only exact roots are taken, with no
factoring (`sqrt(12)` stays). The roots of every integer an exact power folds
to are taken: `pow(b,n)` is a number while `n*floor(log2 b)` is at most 65536,
so such an integer has at most 131072 bits, and a larger one stays as written.
A larger integer is a written number or a product of numbers, which multiply
past the size bound of exact powers (#772). A rational base stays as written:
`pow(4/9,1/2)` is not `2/3`. Bases that share a factor without being powers
of one base still give two forms: `sqrt(3)*sqrt(12)` is not `6`, and
`sqrt(2)*sqrt(6)` is not `2*sqrt(3)` (#737).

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
refused by the facts above, except in the folds of the named exception.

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
| `compose_negative_powers<Traits>`, `merge_negative_power<Traits>`, `merge_signed_power<Traits>`, `cancel_negative_power<Traits>` | `core/simplifier/simplifier_pow.h` |
| `inv_of_inv`, `compose_negative_powers`, `merge_negative_power`, `cancel_negative_power` of `tensor_rules` | `tensor/simplifier/tensor_function_rules.h` |

What each unary function is, is stated once, in
`core/simplifier/function_domains.h`: for every function, the facts its
argument needs (its domain), the numbers where it has a pole, the facts of its
value (its range) and its parity. `scalar/scalar_function_domains.h` and
`tensor_to_scalar/tensor_to_scalar_function_domains.h` list the function nodes
of each domain against it, so a tensor-to-scalar function has the properties
of its scalar counterpart. The inverse pairs take their facts from the table,
the parity folds their sign and the scalar fact inference its range facts.
The folds of the named exception ask no fact of the dropped operand, except
that the sign, comparison and `e/e` folds need it to hold no `inf` or `nan`
number (`fact_defined`): the product form
(`product_form::rebuild` in `core/simplifier/simplifier_product.h`) gives the
zero once the numbers of the product have joined, and the tensor products ask
for a zero operand after the scalar factors of their operands have moved out.

`keeps_power_apart` in `core/simplifier/simplifier_pow.h` marks a power whose
exponent does not add to another such exponent of the same base (the rule
above). Over a base that may be zero no
number below zero is read back out of an exponent.

A new widening rewrite adds a rule with its facts; a new kind of precondition
adds a fact type and one traits query.

## Derivatives

A derivative is the derivative of the function's real extension, so its domain can be wider than the function's: `log'(x) = 1/x` is the derivative of `log|x|` and is finite for `x < 0`, and `atanh'(x) = -1/(x^2-1)` is the derivative of `(1/2)*log|(1+x)/(1-x)|` and is finite for `|x| > 1`. Where the extension is not real, as for `acosh` below `-1`, the derivative evaluates a function outside its domain, and the evaluator's `undefined_policy` decides (NaN by default). Evaluate the function itself to see whether a point is in its domain.

The chain rule's product with a zero derivative is 0, as every product with
a zero is: `diff(log(y), x)` and `diff(pow(y,-1), x)` are 0, and
`diff(pow(-0.5, 0.0*tan(x)), x)` is 0.

## Evaluation

The evaluators give NaN for any function of a NaN operand, so a point where an
operand has no value has no value: `pow(1, NaN)` and `pow(NaN, 0)` are NaN,
and so is the tensor `pow(A, n)` at `n = 0` for an `A` with a NaN entry.
`pow(inf, 0)` and `pow(1, inf)` stay 1. Generated code computes `pow` as C
does and keeps 1 for `pow(1, NaN)` and `pow(NaN, 0)`.

## Not covered yet

- The scalar evaluator computes `pow(0, -1)` as `inf` and `pow(inf, -1)` as
  `0`, so the kept `pow(pow(x,-1),-1)` evaluates to `0` at `x = 0`.
- At poles (`log(0)`, `atanh(±1)`, `pow(0, a)` with `a < 0`) the evaluators
  give ±inf under the default `undefined_policy`; `throw_on_undefined` throws
  (`on_pole`, #758).
- The evaluators decide what a piecewise node returns for an undefined
  operand and what a function returns outside its domain (the
  `undefined_policy`); this page is about construction only.
