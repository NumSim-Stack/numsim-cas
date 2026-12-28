# Compatibility

What a release of numsim-cas may change, from 2.0.0 on, and what the library
promises about the parser, threads, definedness and numbers.

## Versions

Releases follow [semantic versioning](https://semver.org),
`MAJOR.MINOR.PATCH`.

| Change | Allowed in |
|--------|------------|
| Removing or renaming public API | major |
| Adding API, nodes, facts or parser functions | minor |
| A different stored normal form, printed form or `==` result | minor, listed in the changelog |
| Fixing a wrong value, a crash or a widened domain | patch, even if a form changes with it |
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

**Error messages.** The error types are API; the text of their messages is
not.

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

**No simplification makes an expression defined on more points than it was.** A
rewrite that would do so fires only when the known facts show that the input is
defined there. [definedness.md](definedness.md) states the rules.

Not yet true everywhere:

- drop-folds such as `e - e -> 0`, `0*e -> 0` and `pow(e, 0) -> 1` drop an
  operand that may be undefined (#629);
- equal symbolic powers of a base that may be negative merge (#813);
- some tensor `log` and `sqrt` rules (#807).

A derivative is that of the function's real extension, so it may be defined
where the function is not; this is intended.

## Numbers

- Exact numbers (integers and rationals) are unbounded, so their folds are
  exact. An exact power that would need more than 65536 bits stays a power.
- A double 0 or 1 used as an identity of `+` or `*` does not change the number
  kind of the other operand: `0.0+3` is the exact `3`.
- Doubles fold at construction. A fold whose result is not finite is not done.
- Double results that differ only by rounding between groupings are accepted:
  two bracketings of one sum or product need not compare equal.

Not yet true everywhere: some numbers still have more than one kept form
depending on grouping (#741, #759), and the sign of a double folds to an exact
number (#602).
