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
| `x^a * x^b -> x^(a+b)` with two exponents that are not known integers (so `x^y * x^y -> pow(x,2*y)`) | `x >= 0` | kept apart (`pow(pow(x,y),2)`) |
| `x^a * x^b -> x^(a+b)` with a symbolic `a` that may be negative and no number below zero (so `x^y * x^-y -> 1`) | `x != 0`, and `x >= 0` unless the exponents are known integers | the product (`x^y * x^-y`) |
| `inv(inv(A)) -> A` | `A` invertible | `inv(inv(A))` |
| `pow(pow(A,a),n) -> pow(A,a*n)` with `a < 0` and `n < 0` | `A` invertible | kept |
| `pow(A,a) * pow(A,b) -> pow(A,a+b)` with a negative exponent and `a+b >= 0` (so `A * pow(A,-1) -> I`) | `A` invertible | the product |
| `sign(e) -> 1` or `-1`, a comparison decided by the signs of its operands (`heaviside(e) -> 1`) | `e` defined everywhere | kept |
| `skew(S) -> 0` for a symmetric `S`, `vol(D) -> 0` for a deviatoric `D` and the other projections that annihilate their operand's space; `det(A) -> 0` for a provably singular `A` and `det(u⊗v) -> 0` | operand defined everywhere, except through a scalar coefficient (below) | kept (`skew(log(S))`) |
| `skew(inv(X)) -> 0` for a symmetric `X` | `X` defined everywhere, invertible or not (accepted exception, below) | kept (`skew(inv(log(C)))`) |
| `0*e -> 0`, `0/e -> 0`, a product whose number is a zero of any kind, the zero tensor times `e` and `0*T` | each operand defined everywhere | the zero with the operands that are not (below) |
| `log(exp(x)) -> x`, `tan(atan(x)) -> x` | none | |

`skew(inv(X)) -> 0` is an exception the project owner accepted: it folds for
every defined `X` whose space facts make it symmetric, invertible or not,
although at a singular `X` the input has no value. In practice `X` is a
positive-definite deformation tensor, singular only for wrong input. A
non-symmetric `X` keeps the form, and so does an `X` without a value at some
point, such as `log(C)` of a `C` not known positive definite. The exception is
for `skew` of an inverse only.

Facts come from the assumptions of a symbol (`positive`, `nonzero`, ...), from
the sign tags of a tensor-to-scalar expression (`det` of a positive definite
tensor is positive), from tensor annotations (positive definite or orthogonal
tensors are invertible, and so is an inverse), and from numbers themselves:
`sin(asin(1/2))` folds, `sin(asin(2))` does not. No domain stores a bound
`|x| <= 1` for a symbol yet, so `sin(asin(x))` and `cos(acos(x))` fold for
numbers only.

A product whose number is zero keeps the factors that are not defined
everywhere and drops the others and the sign, in the scalar and the
tensor-to-scalar domain alike: `0*log(x)`, `0*x*log(x)`, `-(0*log(x))` and
`(0*y)*log(x)` are `0*log(x)`, `0/x` and `0/0` stay, and `0*log(p)` is 0 for a
`positive` `p`. A power of a symbol with a numeric exponent is kept as what
gives its domain: its pole `base^-1` and its root `base^(k-floor(k))`, so
`0*pow(x,4/3)` is `0*pow(x,1/3)`, `0*pow(x,-2)` is `0/x` and `0*pow(x,3)/x`
is `0/x`. The kept zero has the value 0 where its factors have one and NaN
elsewhere, and is not equal to 0 (`0*log(x) == 0` is false). The zero tensor
keeps such a scalar or tensor-to-scalar the same way (`log(x)*0{2}`), and
`0*inv(A)` stays for an `A` not known invertible. A tensor product with a
zero has one form in every grouping: the scalar and tensor-to-scalar factors
and the tensor operands it keeps, `log(x)*zero_tensor(3,2)` with no operand
left, else the number zero times them, so `(A-A)*inv(A)`, `A*(0*inv(A))` and
`0*(A*inv(A))` are `0*inv(A)`, and `(log(x)*zero_tensor(3,2))*inv(A)` is
`0*log(x)*inv(A)`. Where the zero tensor has another shape than the product,
in `otimes`, an inner product or a product of a zero of rank 4, the product
keeps it as an operand: `otimes(zero_tensor(3,2), inv(A))` stays. Such a
product is the zero of its shape: a factor, sign or number beside it that may
be dropped goes, so `otimes(x*zero_tensor(3,2), inv(A))` and
`otimes(zero_tensor(3,2), -inv(A))` are `otimes(zero_tensor(3,2), inv(A))`.
A rank-2 factor of the other operand that may be dropped goes as in `A*B`:
`otimes(zero_tensor(3,2), B*inv(A))` is `otimes(zero_tensor(3,2), inv(A))`.
Like the zero tensor, a kept zero tensor has no number kind, as a double 0 is
kind-neutral (#772): `0.0*inv(A)` is `0*inv(A)`, while the scalar
`0.0*log(x)` keeps `0.0`.

A sum keeps a cancelled pair that may have no value as the zero times the
term, which keeps only what carries the domain: `log(x) - log(x)` is
`0*log(x)`, `x*asin(inf) - asin(inf)*x` is `0*asin(inf)`, and a sum factor
beside a zero keeps the carriers of its terms (`0*(x+y*log(z))` is
`0*log(z)`). `sin(e)^2 + cos(e)^2` is `1+0*e`, and `exp(a)*exp(b)` is always
`exp(a+b)`, so `exp(log(x))*exp(-log(x))` is `exp(0*log(x))`. A constant
with a value drops beside a zero (`0*log(2)` and `0*tan(3)` are 0): the
walk evaluates a function of numbers alone through the evaluator's table,
and a value at the edge of a domain, which its double may round across,
stays undecided (`0*atanh(1)` stays). Only functions of written numbers
are decided this way. A constant without a value keeps its kept zero:
`0*sqrt(-2)`, `0*asin(2)` and `0*log(-1)` stay, and `sqrt(-2)-sqrt(-2)` is
`0*sqrt(-2)`. A kept zero is nonnegative and nonpositive. The sum drops a kept zero
whose factors are all factors of another term of the sum, which has no value
where the zero has none: `(x*asin(inf) - asin(inf)*x) + x*asin(inf)` is
`x*asin(inf)`. A tensor solve reads a kept zero that its probe `X = 0`
makes as no constant term: `log(x)*X = 0` gives the zero tensor, as
`y*log(x) = 0` gives 0. A kept zero `0*T` the equation holds stays, as in
the scalar solve: `X + 0*inv(A) = 0` gives `0*inv(A)`, as `y + 0*log(x) = 0`
gives `0*log(x)`; a written `s*zero_tensor` goes, as before. A kept zero
with `X` as written is not linear in `X`: `X + 0*inv(A + X) = 0` is refused,
as `y + 0*log(x + y) = 0` is.

A power of a base that is not zero has a value at `pow(n,1+y)` where it has
one at `pow(n,y)`, so a zero keeps `0*pow(n,y)` for a negative `n`; for a
base that may be zero the exponent stays whole (`0*pow(x,1+y)`).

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
nonzero double is the exact `1` or `-1`.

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
`pow(-1,-1/2)`, have no fact and are not defined, so a fold to `inf` or `nan`
makes an expression less defined than its real value, not more. `e/inf` is
`pow(inf,-1)*e` and the fold `pow(inf,-1)` is `0.0`, so `x/inf` and `A/inf`
are `0.0` and `log(x)/inf` is `0.0*log(x)`.
A fold that orders numbers gives `nan` for a NaN operand in either position:
`max(1,nan)`, `min(nan,1)` and `if_then_else(nan,a,b)` are `nan`, and
`sign(nan*x)` keeps its argument. `pow(1,nan)` is `nan` too; `pow(1,x)` for
any other exponent is 1.
`0*e` and `e/e` do not drop or cancel a symbolic operand that holds one, in
any operand of any domain. Like terms join whatever numbers they hold
(`2*asin(inf)+3*asin(inf)` is `5*asin(inf)`); where their coefficients cancel,
the zero stays beside such an operand as in `0*e`: `asin(inf)-asin(inf)` is
`0*asin(inf)`.
`core/simplifier/simplifier_numbers.h` states the folds and
`core/holds_nonfinite.h` the check.

A non-integer exact power is one power node with an exponent between 0 and 1,
and its whole powers are a number in the coefficient. The powers of its base
merge into it whatever builds them, so `pow(10,81/2)`, `pow(10,1/2)*pow(10,40)`,
`pow(pow(10,81),1/2)` and `pow(pow(10,1/2),81)` are one form, and an integer
power is the number it stands for, so `pow(2,62)*2` and `pow(2,63)`, and
`pow(1/10,41)` and `pow(10,-41)`, are one number each (#737). Bases written as
different numbers still give two forms when the power is not a number
(`pow(4,81/2)` and `pow(2,81)`); one canonical base for these is #737.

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
| `compose_negative_powers<Traits>`, `merge_negative_power<Traits>`, `merge_signed_power<Traits>` | `core/simplifier/simplifier_pow.h` |
| `inv_of_inv`, `compose_negative_powers`, `merge_negative_power`, `drops_operand`, `skew_of_symmetric_inverse` of `tensor_rules` | `tensor/simplifier/tensor_function_rules.h` |

What each unary function is, is stated once, in
`core/simplifier/function_domains.h`: for every function, the facts its
argument needs (its domain), the numbers where it has a pole, the facts of its
value (its range) and its parity. `scalar/scalar_function_domains.h` and
`tensor_to_scalar/tensor_to_scalar_function_domains.h` list the function nodes
of each domain against it, so a tensor-to-scalar function has the properties
of its scalar counterpart. The inverse pairs take their facts from the table,
the parity folds their sign, the scalar fact inference its range facts, and
`defined_everywhere(e)`, which answers `fact_defined`, walks an expression with
it. A function whose domain no fact states, such as `tan`, `acosh` or `atanh`,
is not known to be defined. A piecewise node is defined where its condition and
both branches are. The tensor `exp(A)` is defined where `A` is, and `log(A)`
and `sqrt(A)` where `A` is and positive definite. Eigenprojections, eigenvectors
and spectral guards are not followed: `E_i(A)` has no unique value where
eigenvalues of `A` coincide.

`keeps_power_apart` in `core/simplifier/simplifier_pow.h` marks a power whose
exponent does not add to another such exponent of the same base (the rule
above). Over a base that may be zero no
number below zero is read back out of an exponent.

A new widening rewrite adds a rule with its facts; a new kind of precondition
adds a fact type and one traits query.

## Derivatives

A derivative is the derivative of the function's real extension, so its domain can be wider than the function's: `log'(x) = 1/x` is the derivative of `log|x|` and is finite for `x < 0`, and `atanh'(x) = -1/(x^2-1)` is the derivative of `(1/2)*log|(1+x)/(1-x)|` and is finite for `|x| > 1`. Where the extension is not real, as for `acosh` below `-1`, the derivative evaluates a function outside its domain, and the evaluator's `undefined_policy` decides (NaN by default). Evaluate the function itself to see whether a point is in its domain.

For the same reason the chain rule's product with a zero derivative is 0 and
keeps no operand: `diff(log(y), x)` and `diff(pow(y,-1), x)` are 0, and so is
the derivative of a kept zero such as `0*log(x)`, also inside a power:
`diff(pow(-0.5, 0.0*tan(x)), x)` is `0.0`. The derivative of a kept zero
tensor is the zero tensor: `diff(0*inv(A), A)`, `diff(log(x)*zero_tensor(3,2),
x)` and `diff(otimes(zero_tensor(3,2), inv(A)), A)`.

## Evaluation

The evaluators give NaN for any function of a NaN operand, so a point where an
operand has no value has no value: `pow(1, NaN)` and `pow(NaN, 0)` are NaN,
and so is the tensor `pow(A, n)` at `n = 0` for an `A` with a NaN entry.
`pow(inf, 0)` and `pow(1, inf)` stay 1. Generated code computes `pow` as C
does and keeps 1 for `pow(1, NaN)` and `pow(NaN, 0)`.

## Not covered yet

- Some folds still drop an operand that is undefined somewhere:
  `pow(e, 0) -> 1`, `pow(1, e) -> 1` (scalar and
  tensor-to-scalar), the tensor `pow(A, 0) -> I`, `if_then_else(c, a, a) -> a`.
- The scalar evaluator computes `pow(0, -1)` as `inf` and `pow(inf, -1)` as
  `0`, so the kept `pow(pow(x,-1),-1)` evaluates to `0` at `x = 0`.
- At poles (`log(0)`, `atanh(±1)`, `pow(0, a)` with `a < 0`) the evaluators
  give ±inf under the default `undefined_policy`; `throw_on_undefined` throws
  (`on_pole`, #758).
- The evaluators decide what a piecewise node returns for an undefined
  operand and what a function returns outside its domain (the
  `undefined_policy`); this page is about construction only.
