# Compatibility

What a release of TensCAS may change, from 2.0.0 on, and what the library
promises about the parser, threads, definedness and numbers. The last section
lists the known limits of 2.0.0.

## Versions

Releases follow [semantic versioning](https://semver.org),
`MAJOR.MINOR.PATCH`.

| Change | Allowed in |
|--------|------------|
| Removing or renaming public API | major |
| Adding API, nodes, facts or parser functions | minor |
| A different stored normal form, printed form or `==` result | minor, listed in the changelog |
| Fixing a wrong value, a crash or a widened domain (other than the [named exception](#definedness)) | patch, even if a form changes with it |
| Build and documentation fixes | patch |
| The text of an error message | patch |

**Public API** means what [public-api.md](public-api.md) and `public_api.json`
list. Other names in the headers, including simplifier helpers in public
namespaces, can change in a minor release.

**Forms.** Values are what the library keeps. Which of several equal forms is
stored is not: a new simplification can change the printed text and make two
expressions compare equal that did not before. Do not store printed text as a
key, or depend on `==` between different spellings, across minor versions.

**Parsing printed text.** A print from one release is not promised to parse
in a later one, and not every print parses even in the same release: the
parser reads no tensor product and no tensor power yet (#649).

**Errors.** The error types are API; the text of their messages is not. Every
exception the library throws derives from `tenscas_error` (parser errors from
`parse_error`, which is a `tenscas_error`); only an allocation failure
(`std::bad_alloc`) is passed on as it is. An error that a
library function raises while the parser builds an expression reaches the
caller as that error, not as a `parse_error`, and without a position (#282). The
exception is `depth_limit_error` (see [Printing and parsing](#printing-and-parsing)),
which the parser reports as a `syntax_error` with a position.

**Hash values**, and the order of terms that follows from them, are stable only
within one release.

**Binary compatibility** is not promised between releases: rebuild consumers
with each new version.

## Parser

Since 2.0.0 the parser reads `inf` and `nan` as numbers (#864), so the print
of a non-finite number reads back as that number. The text `inf` or `nan` no
longer reads as a scalar symbol of that name.

## Threads

This describes what is safe, read from the code. These claims were checked
locally with ThreadSanitizer, not in CI (#380).

**Expressions are not thread-safe.** A node caches its hashes and facts on first
use, and the hash caches are not synchronised, so even reading, comparing,
printing, differentiating or evaluating one tree from two threads is a data
race. Give each thread its own expressions.

- **Own trees.** Threads that share no node need no synchronisation.
- **Scalar copies.** `deep_copy` gives a scalar tree that shares only the
  library's constant zero and one. Make the copies before the threads start.
  Tensor and tensor-to-scalar expressions have no `deep_copy` (#580): build one
  tree per thread.
- **Shared leaves.** Threads may build their own trees around the same symbols
  and constants. First, on one thread, call `hash_value()` and `value_hash()`
  on each shared node, and assert all of its facts. Do not change its facts
  afterwards, and give each thread its own `expression_holder`.
- **Evaluators** hold values and caches: one per thread. A custom
  `undefined_policy` used by several threads must be safe to call from them.
- **`scalar_program`** does not change after construction: `evaluate()` may run
  concurrently.
- **Parser.** Parses may run concurrently if each has its own `symbol_table`.
- **Process-wide settings.** `set_max_expression_depth` applies to all threads.

## Definedness

**No simplification makes an expression defined on more points than it was,
with one named exception: a fold whose result does not depend on an operand
drops that operand.** Every other rewrite that would add points fires only when
the known facts show that the input is defined there.
[definedness.md](definedness.md) states the rules.

**The named exception.** These folds fire for every symbolic operand, also one
without a value at some or all points, so the result can have a value where the
input has none: `0*(1/x)` is `0` and gives 0 at `x = 0`.

- `0*e`, `0/e`, `0/0`, and the zero tensor times or divided by anything are
  zero: `0*log(x)` and `0*sqrt(-2)` are `0`, `(A-A)*inv(A)` is
  `zero_tensor(3,2)`.
- A cancelled term is gone: `log(x) - log(x)` is `0`, and
  `exp(log(x))*exp(-log(x))` is `1`.
- `pow(e, 0)`, `pow(1, e)` and `if_then_else(c, a, a)` are `1`, `1` and `a`.
- `sign(e)` and a comparison fold where the signs or identity decide them:
  `sign(exp(log(x)))` is `1`.
- A projection that annihilates its operand's space is zero, such as
  `skew(S)` for a symmetric `S`, and so is `det` of a provably singular
  tensor.

`x/x` and `x^y*x^-y` are not part of it: they stay unless the assumptions show
the base nonzero (and nonnegative for exponents that are not integers).
Numbers are not affected either: `0*inf` and `0*nan` are `nan`, and
`pow(inf,0)` and `pow(nan,0)` are 1.

**Substitution.** `substitute` throws `invalid_expression_error` for a
replacement that does not carry the facts a fold may have used. For a symbol
these are its assumptions; for a compound pattern that holds an assumed
symbol, the facts that follow for the pattern. With `p` and `q` positive,
`sqrt(pow(p*q,2))` is `p*q`; replacing `p*q` by a `t` with no assumptions
throws, as the true value is `abs(t)`, and a positive replacement is
accepted. A pattern without an assumed symbol is
replaced as written, also where a fold used a fact that follows from its form
alone (`pow(x,2) >= 0`).

A derivative is that of the function's real extension, so it may be defined
where the function is not; this is intended.

Evaluation is not covered by this rule: it follows IEEE arithmetic (see
[Known limits](#known-limits-of-200)).

## Forms in 2.0.0

Forms are not promised across minor versions (see [Versions](#versions)).
These are the main rules of 2.0.0.

- **Powers of one base** merge only where that is an identity over the
  reals: the base is known nonnegative, or all exponents but one are known
  integers. For an `x` of unknown sign, `x^y*x^y` is `pow(pow(x,y),2)`.
  Declare positive quantities, such as lengths, stretches, moduli or
  temperatures, with `x.assumption(positive{})` to get the merged forms:
  `p^y*p^y` is `pow(p,2*y)`.
- **Sums** are flat. A number times one sum is the sum of the scaled terms,
  in every domain: `2*(x+y)` is `2*x+2*y`, and `3*(2*A-2*B)` is `6*A-6*B`. A
  symbol times a sum stays a product. A term that cancels is gone:
  `(2*x+2*log(y))*z - 2*(x+log(y))*z` is `0`.

## Numbers

- **Exact numbers** (integers and rationals) are unbounded, so their folds
  are exact: `2^62*4` is `18446744073709551616`. Only an exact power that
  would need more than 65536 bits stays a power, such as `pow(3,100000)`.
- **Doubles** fold when the expression is built, as C computes them: an
  overflow is `inf`, an underflow `0.0`, and `inf-inf` and `0*inf` are
  `nan`. A fold with a double among its numbers gives a double:
  `0.5*2.0*3` is `3.0`. Division by zero is not folded: `1.0/0.0` stays. A
  zero numerator is the exception: `0/0` is `0`.
- **One and zero.** The exact 1 is the identity of a product and of an
  exponent. A double `1.0` is a number like any other: `1.0*x` stays,
  `x+1.0*x` is `2.0*x` and `1.0*3` is `3.0`. A sum drops a zero of any
  kind, so a double zero does not change the kind of the rest: `x+0.0` is
  `x` and `1+0.0` is the exact `1`. The zero tensor has no number kind:
  `0.0*inv(A)` is `zero_tensor(3,2)`, while the scalar `0.0*log(x)` is `0.0`.
- **`inf` and `nan`** are numbers, and there is one NaN, equal to itself. A
  NaN takes a sum or a product with it: `nan*x` and `nan+x` are `nan`, and a
  tensor keeps only its shape (`nan*A` is `nan*zero_tensor(3,2)`). A
  function of `nan` is `nan`, and so is `pow(1,nan)`.
- **Zero powers.** A zero power of a number is 1 of the exponent's kind:
  `pow(inf,0)` and `pow(nan,0)` are the exact 1, `pow(inf,0.0)` is `1.0`.
- **`sign`** of a nonzero double, `inf` included, is the exact `1` or `-1`.
  `abs`, `sign`, `heaviside` and the comparisons of `inf` or `nan` numbers give
  what the evaluator's default policy gives, past a custom `undefined_policy`
  too, so `sign(nan)` and `nan > x` are `nan`.
- **Out of range.** Outside the range of a double there is no promise of an
  accurate value, only of no crash, no hang, no widened domain (other than
  the [named exception](#definedness)) and one form for one construction.
  Three or more such numbers can give a result that depends on their grouping,
  as in C: `1e300*1e300*1e-300*1e-300` is `0.0`, `1.0`, `inf` or `nan`.
  Doubles with a wider exponent range are planned (#842).
- **Grouping.** Double results may differ between groupings in rounding and
  in number kind, so two bracketings of one sum or product need not compare
  equal. Exact numbers have one result.

## Known limits of 2.0.0

What you may run into with 2.0.0, with a workaround where there is one. The
numbers with each limit are the issues and pull requests that track it or give
its background.

### Values

- **Evaluation through an infinite value.** The evaluators follow IEEE
  arithmetic, so an expression with no real value can evaluate to a finite
  number: `2.0/log(0)` gives `-0.0` and `atan(pow(0,-2))` gives `pi/2`.
  Workaround: evaluate with the `throw_on_undefined` policy, which throws at
  poles (#684).
- **Numbers out of range** (see [Numbers](#numbers)). `1e200*A*(1e200*inv(B))`
  is `inf*A*inv(B)`, which gives NaN where `A` has a zero entry, and a large
  exact coefficient taken out of a power can evaluate to `inf*0`. Workaround:
  scale the problem so that its numbers stay well inside the double range
  (#842).
- **Doubles and grouping** (see [Numbers](#numbers)). Workaround: write exact
  numbers (`1/2`, not `0.5`) where forms are compared, and compare values with
  a tolerance (#772).
- **Substitution.** A compound pattern without an assumed symbol is replaced
  as written, without a check against the folds (see
  [Definedness](#definedness)), and `substitute` replaces one pattern per call.
  Workaround: give the replacement the facts of the
  pattern (declare it `positive` if the pattern is), and call `substitute`
  once per pair (#646, #567).
- **`inv` of a rank-4 tensor tagged only `Minor`** inverts the full 9×9
  matrix, which is singular for an exactly minor-symmetric tensor: the result
  is NaN or rounding noise. Workaround: invert the reduced 6×6 matrix
  yourself (#727).
- **`solve` with double coefficients** may refuse an equation because
  `b^2-4ac` rounds. Workaround: exact coefficients (#772).

### Equal values that do not compare equal

`==` compares forms. These equal values can have two forms; compare them by
evaluation, or write one spelling.

- Products of `sign` or `abs` with a pole at 0 or with a non-integer power of
  the same base (#682, #683). A base declared positive or nonzero helps.
- Powers of one base with symbolic exponents, and products that hold
  doubles, can depend on the order of the factors (#619). A positive base
  and exact numbers give one form.
- A root of an exact rational base is not folded: `pow(4/9,1/2)` is not
  `2/3`, and `pow(1/4,1/2)` is not `1/2` (#737); nor is a root of an integer
  of more than 131072 bits. Write the number. An integer base is read as its
  smallest root, so `sqrt(4)` is `2` and `pow(4,81/2)` is `pow(2,81)`, but
  bases that only share a factor are not joined: `sqrt(3)*sqrt(12)` is not
  `6` (#737).
- `hypot1(b)` and `sqrt(b^2+1)` (#764); `sym(A)-skew(A)` and `trans(A)`
  (#771); `I:X` and `tr(X)` (#564); `tr(skew(X))`, `tr(dev(X))` and
  `sym(X):skew(Y)`, which are not folded to 0 (#561); in the tensor-to-scalar
  domain, `pow(e,1/2)` and `sqrt(e)` of a kept number (#776).

### Facts and derivatives

- Facts are right but not complete: definiteness under a tensor-to-scalar
  factor (#751), `inv((-n)*Q)` (#622), isotropic tensor functions (#496),
  products of orthogonal tensors (#393), sums and powers of positive definite
  tensors (#395). A fold that needs such a fact does not happen; the result
  stays right but less simple. Workaround: replace the expression by a symbol
  and assert the fact on it.
- The derivative of `tr(f(A))` for an isotropic `f` is right but larger than
  needed: the full tangent contracted with `I` (#562).

### Printing and parsing

- A print is not promised to read back (see [Versions](#versions)). The
  parser reads no tensor product, tensor power, `pow` of a scalar base with a
  tensor-to-scalar exponent, `I`, `I{4}`, `eps{3}`, `eig_k(A)`, indexed `dot`, spectral
  tangents or `zero_tensor(d,0)` (#649, #775, #540). Workaround: build these
  expressions in C++.
- No symbol may be named `inf` or `nan` (#864, #881).
- Nesting is limited to 256 levels; `set_max_expression_depth` raises the
  limit. The parser counts a bracketed binary minus as two levels, so
  `x-(x-(x-...))` is refused at about 128 brackets (#775). A missing operand
  (`x + `) is reported as "unexpected trailing input" (#466).

### API, threads and cost

- Expressions are not shared between threads, and `deep_copy` exists for
  scalar expressions only (#580); see [Threads](#threads). The thread claims
  were checked with ThreadSanitizer locally, not in CI (#380).
- The evaluators handle tensors up to dimension 3 (#270) and rank 8 (#383),
  and throw `evaluation_error` beyond. Some derivatives are not implemented
  yet and throw `not_implemented_error` (#287).
- Printing writes every copy of a shared subtree, so the text can grow
  exponentially with nesting; differentiation and evaluation do not (#820,
  #472). Sort keys cost size times depth (#691), and some appends are
  quadratic in the number of terms (#689). Workaround: do not print large
  shared expressions.
