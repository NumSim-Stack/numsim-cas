# String Parser

The string parser converts source-code expressions into the same
`expression_holder<...>` ASTs that the rest of the library builds via
C++ factories and operator overloads. Implemented with
[taocpp/PEGTL](https://github.com/taocpp/PEGTL); lives behind the
`NUMSIM_TENSCAS_BUILD_PARSER=ON` CMake option (default OFF), so consumers
that don't need it pay no compile cost.

Tracked under [#214](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/214).

## Quick Start

```cpp
#include <numsim_tenscas/parser/parser.h>
#include <numsim_tenscas/parser/symbol_table.h>
#include <numsim_tenscas/scalar/visitors/scalar_evaluator.h>

namespace tenscas = numsim::tenscas;

tenscas::parser::symbol_table syms;
auto e = tenscas::parser::parse_scalar("a*x^2 + b*x + c", syms);

tenscas::scalar_evaluator<double> ev;
ev.set(syms.get_or_declare_scalar("a"), 1.0);
ev.set(syms.get_or_declare_scalar("b"), -3.0);
ev.set(syms.get_or_declare_scalar("c"), 2.0);
ev.set(syms.get_or_declare_scalar("x"), 1.0);

double y = ev.apply(e);  // 0 — a root of (x-1)(x-2)
```

Four worked examples live under `examples/`:
[`parser_basics.cpp`](../examples/parser_basics.cpp),
[`parser_symbol_table.cpp`](../examples/parser_symbol_table.cpp),
[`parser_error_handling.cpp`](../examples/parser_error_handling.cpp),
[`parser_tensor_diff.cpp`](../examples/parser_tensor_diff.cpp).

## Pipeline

```mermaid
graph LR
    SRC[Source string]
    GR[PEGTL grammar<br/>src/.../grammar.h]
    AC[Actions<br/>src/.../actions.h]
    REG[Function registry<br/>src/.../function_registry.h]
    SYM[symbol_table]
    AST[parsed_expression<br/>variant&lt;scalar, tensor, t2s&gt;]

    SRC --> GR
    GR -->|each rule match| AC
    AC -->|function calls| REG
    AC <-->|declare/lookup| SYM
    AC -->|value stack| AST
```

Source is fed to the PEGTL grammar. Each rule match fires an action
that pushes onto a value stack; binary-op tails pop two values and
push the combined result. Function-call rules look the name up in
the registry, type-check the argument kinds, and call the dispatch
lambda. The final stack value is returned as the
`parsed_expression` variant.

## Grammar (EBNF)

Operator precedence runs lowest to highest:

| Level | Operators | Associativity | Example |
|-------|-----------|---------------|---------|
| 1 | `==` `!=`            | left          | `a == b` |
| 2 | `<` `<=` `>` `>=`    | left          | `a < b < c` (C-style) |
| 3 | `+` `-` (binary)     | left          | `a - b - c = (a-b) - c` |
| 4 | `*` `/`              | left          | `a / b / c = (a/b) / c` |
| 5 | `-` (unary)          | right         | `--x = -(-x)` |
| 6 | `^` (power)          | right         | `2^3^2 = 2^(3^2) = 512` |

```ebnf
expression       = eq_term ;
eq_term          = cmp_term  , { ('==' | '!=') , cmp_term  } ;
cmp_term         = add_term  , { ('<' | '<=' | '>' | '>=') , add_term  } ;
add_term         = mul_term  , { ('+' | '-') , mul_term  } ;
mul_term         = unary     , { ('*' | '/') , unary     } ;
unary            = '-' , unary | power ;
power            = primary , [ '^' , power ] ;                  (* right-recursive *)
primary          = number | function_call | tensor_decl
                 | identifier | '(' , expression , ')' ;

number           = digits , [ '.' , [ digits ] ] , [ exponent ] ;
exponent         = ('e' | 'E') , [ '+' | '-' ] , digits ;
digits           = digit , { digit } ;
identifier       = (alpha | '_') , { alnum | '_' } ;

function_call    = identifier , '(' , [ arg_list ] , ')' ;
arg_list         = arg_item , { ',' , arg_item } ;
arg_item         = index_list_literal | expression ;
index_list_literal = '[' , integer , { ',' , integer } , ']' ;  (* 1-based *)

tensor_decl      = identifier , '{' , tensor_kv_list , '}' ;
tensor_kv_list   = tensor_kv , { ',' , tensor_kv } ;
tensor_kv        = ('rank' | 'dim') , '=' , integer ;
```

Whitespace (`[ \t\n\r]+`) is freely skipped between tokens but never
inside identifiers or numbers. Comparison operators evaluate to scalar
indicators (`1.0` / `0.0`), so `a < b < c` parses C-style as
`(a < b) < c`, **not** as math-style `(a < b) AND (b < c)`. Number
parsing uses `std::from_chars` and is locale-independent — `1.5` is
always one-and-a-half, regardless of `LC_NUMERIC`. An exponent may follow
an integer or decimal mantissa (`1e5`, `2.5E3`, `3.e-2`); its digits are
required, so `2e` and `2e+` are rejected. Literals containing a decimal
point or exponent are parsed as doubles. `inf` and `nan` are numbers, not
identifiers: `inf`, `-inf` and `nan` read as the double constants, so the print
of a non-finite number reads back (`2*inf*x` is `inf*x`, `x+nan` is `nan`), and
the text `inf` or `nan` never declares a scalar symbol.

## Type System

Identifiers are typed lazily by the parser:

- **Bare identifier in scalar position** → implicit scalar declaration on first use. Repeated references resolve to the same holder.
- **`Name{rank=R, dim=D}`** → tensor declaration. After the first use, bare `Name` references resolve to the same tensor holder via the symbol table.
- **Identical re-declaration** (`A{rank=2, dim=3}` after a prior `A{rank=2, dim=3}`) is a no-op.
- **Mismatched re-declaration** (different `rank` or `dim`) raises `redeclaration_error`.
- **Reserved names**: `inf` and `nan` are number constants. Declaring either one, as `inf{rank=2, dim=3}` or through `symbol_table`, raises `syntax_error`.
- **Cross-type collision** (`x` as scalar then `x{rank=2, dim=3}` as tensor, or vice versa) raises `type_collision_error`.

### Mixed-domain operator coercion

The supported pairs are hand-listed in the parser's
`op::add` / `op::sub` / `op::mul` / `op::div` / `op::pow` tables (see `src/numsim_tenscas/parser/actions.h`).
The parser is intentionally narrower than the full library coercion
surface — combinations needed for non-trivial mechanics expressions
are in, the rest throw `type_mismatch_error`.

`+` and `-` take same-domain operands, and a scalar may be combined
with a t2s on either side (`trace(C) - 3`, `1 - det(C)`). A scalar next
to a tensor, or a t2s next to a tensor, is refused:

| Operator | Left   | Right  | Result |
|----------|--------|--------|--------|
| `+` `-`  | scalar | scalar | scalar |
| `+` `-`  | tensor | tensor | tensor |
| `+` `-`  | t2s    | t2s    | t2s    |
| `+` `-`  | t2s    | scalar | t2s    |
| `+` `-`  | scalar | t2s    | t2s    |

Every accepted pair gives the expression the C++ operators build for the
same operands. Unary `-` works on all three domains.

`*` allows scalar-coefficient flow into either tensor side and
same-domain on t2s:

| Operator | Left   | Right  | Result |
|----------|--------|--------|--------|
| `*`      | scalar | scalar | scalar |
| `*`      | scalar | tensor | tensor |
| `*`      | tensor | scalar | tensor |
| `*`      | scalar | t2s    | t2s    |
| `*`      | t2s    | scalar | t2s    |
| `*`      | t2s    | t2s    | t2s    |

`/` is narrower — scalar denominators, plus a t2s denominator under a
scalar or t2s numerator:

| Operator | Left   | Right  | Result |
|----------|--------|--------|--------|
| `/`      | scalar | scalar | scalar |
| `/`      | tensor | scalar | tensor |
| `/`      | t2s    | scalar | t2s    |
| `/`      | scalar | t2s    | t2s    |
| `/`      | t2s    | t2s    | t2s    |

`^` takes a scalar or t2s base; a scalar base takes only a scalar
exponent. Tensor bases and tensor exponents are refused:

| Operator | Base   | Exponent | Result |
|----------|--------|----------|--------|
| `^`      | scalar | scalar   | scalar |
| `^`      | t2s    | scalar   | t2s    |
| `^`      | t2s    | t2s      | t2s    |

Notable exclusions: `tensor * tensor` (use `inner_product` /
`dot_product` explicitly), `tensor * t2s` / `t2s * tensor` (no
auto-coercion in either direction), `tensor / t2s`, `scalar / tensor` and
`tensor ^ scalar`. The library has operators for some of these pairs; the
parser refuses them deliberately and accepts only the pairs in the tables
above.

## Function Registry

Functions are dispatched through a static table in
`function_registry.h`. Current entries:

| Group | Functions | Signature |
|-------|-----------|-----------|
| Scalar unary | `sin` `cos` `tan` `asin` `acos` `atan` `sinh` `cosh` `tanh` `asinh` `hypot1` `acosh` `atanh` `exp` `log` `log10` `sqrt` `abs` `sign` `macauley_plus` `macauley_minus` `heaviside` | scalar → scalar |
| T2s unary | `log` `exp` `sqrt` `sinh` `cosh` `tanh` `asinh` `acosh` `atanh` `hypot1` | t2s → t2s |
| Scalar binary | `pow` `lt` `le` `gt` `ge` `eq` `ne` `max` `min` `smoothed_macauley` | (scalar, scalar) → scalar |
| Power of t2s | `pow` | (t2s, scalar) or (t2s, t2s) → t2s; `a^b` accepts the same pairs |
| Scalar ternary | `if_then_else` | (scalar, scalar, scalar) → scalar |
| Tensor → tensor | `trans` `inv` `sym` `dev` `vol` `skew` | tensor → tensor |
| Tensor → tensor (binary) | `otimes` (alias: `outer_product`) | (tensor, tensor) → tensor |
| Tensor → t2s | `trace` (alias: `tr`, the printed form) `det` `norm` `dot` | tensor → t2s |
| Tensor constants | `zero_tensor(dim, rank)` `identity_tensor(dim, rank)` | (scalar, scalar) → tensor |
| Tensor constants | `levi_civita(dim)` | (scalar) → tensor (rank == dim) |
| Index permutation | `permute_indices(A, [i…])` | (tensor, `[i…]`) → tensor |
| Contraction → tensor | `inner_product` | (tensor, `[i…]`, tensor, `[i…]`) → tensor |
| Contraction → t2s | `dot_product` | (tensor, `[i…]`, tensor, `[i…]`) → t2s |

Indices inside `[…]` are **1-based** in the source language and
converted to 0-based `sequence` internally. For `permute_indices`,
the index list must form a valid permutation (no duplicates, each
index in `[1, rank]`); violations raise `invalid_expression_error`
at construction. For `inner_product` / `dot_product`, out-of-range
index validation is deferred to the underlying library at evaluation
time.

`zero_tensor`, `identity_tensor`, and `levi_civita` require positive
integer literals as their `dim` / `rank` arguments. A non-integer
literal, non-constant expression, or non-positive value raises
`type_mismatch_error` from the dispatch.

The printer writes the zero tensor as `zero_tensor(dim,rank)`, so it reads
back as the same node. `parse_t2s` reads a scalar text as a tensor-to-scalar
expression through the scalar wrapper: a tensor-to-scalar expression that
folds to a number (`det(A)*0` prints `0`) reads back.

**Round-trip caveat (deferred to β-2d).** Five of the scalar functions —
`log10`, `macauley_plus`, `macauley_minus`, `heaviside`,
`smoothed_macauley` — have no dedicated AST node. The factory lowers them to compound
expressions at parse time (`macauley_plus(x)` → `max(x, 0)`,
`heaviside(x)` → `ge(x, 0)`, etc.). Re-parse of the printed form
gives a semantically identical (hash-equal) expression but loses
the source name. The `*LowersTo*` tests in `tests/ParserTest.h`
lock these lowerings.

Still to land (currently throws `unknown_function_error` or
`type_mismatch_error`):

- 4-arg index-list form of `outer_product`
  (`otimes(A, [i…], B, [j…])`) — needs bracket-list grammar
- Tensor branches of `if_then_else` (scalar cond, tensor then,
  tensor else) — the registry binds the 3-scalar overload only;
  tensor-piecewise is tracked in
  [#210](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/210)

## Ten Example Expressions

All ten parse against the current registry:

| # | Input | Domain | Notes |
|---|-------|--------|-------|
| 1 | `42` | scalar | integer literal |
| 2 | `3.14` | scalar | decimal literal (locale-independent; exponent notation such as `1.5e3` is also supported) |
| 3 | `sin(x)^2 + cos(x)^2` | scalar | implicit scalar `x`; differentiates to 0 |
| 4 | `a*x^2 + b*x + c` | scalar | four implicit scalars |
| 5 | `2 ^ 3 ^ 2` | scalar | right-assoc → 512, not 64 |
| 6 | `pow(x, 3) - 2*pow(x, 2) + x` | scalar | function-call form of `^`, mixed with scalar `*` |
| 7 | `lt(x, 0) * x + ge(x, 0) * x` | scalar | comparisons produce `0.0` / `1.0` indicators |
| 8 | `trace(A{rank=2, dim=3})` | t2s | declares `A`; `diff(., A) = I` |
| 9 | `2 * trace(A{rank=2, dim=3}) + det(A)` | t2s | scalar coefficients into t2s, declared `A` reused bare |
| 10 | `inner_product(A{rank=4, dim=3}, [3, 4], B{rank=2, dim=3}, [1, 2])` | tensor | full contraction with 1-based index sequences |

### Eventually-supported

These still raise `unknown_function_error` or `type_mismatch_error`:

- `outer_product(A, [3, 4], B, [1, 2])` — 4-arg index-list form
  needs bracket-list grammar; the 2-arg form parses
- `if_then_else(gt(x, 0), A, B)` where `A`/`B` are tensors — only the
  scalar overload is registered. The `tensor_if_then_else` and
  `tensor_to_scalar_if_then_else` C++ nodes exist on `main`; the gap
  is registry-side. The current registry binds one entry per name,
  so adding the tensor overload requires extending dispatch to key on
  `(name, arg_kinds)` or registering separate names. Tracked under
  [#229](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/229)'s
  remaining checkboxes.

## Error Catalogue

All parser errors inherit from `numsim::tenscas::parser::parse_error`
which itself inherits from `tenscas_error`. Each carries `position()`,
`line()`, `column()`, and renders `what()` with a snippet plus caret.
`message()` is the text alone, without header, position and snippet, for
callers that highlight the source themselves.

| Subclass | When fired | Extra fields |
|----------|-----------|--------------|
| `lexical_error` | malformed literal: `[0, …]` (1-based index), bracket-list overflow, decimal literal out of range | — |
| `syntax_error` | unexpected token, missing `)` / `}` / `]`, premature EOF, zero rank/dim in tensor decl, `inf` / `nan` as a declared name, duplicate `rank=` / `dim=` keyword, PEGTL `must<>` failure, nesting deeper than `max_expression_depth()` node levels, where one written level can cost more than one (see [the depth limit](core.md#expression-depth-limit-coreexpression_depthh)) | — |
| `unknown_function_error` | identifier in call position not in the registry | `name()` |
| `arity_error` | function called with wrong number of arguments | `function()`, `expected_arity()` (smallest), `expected_arities()` (all registered), `actual_arity()` |
| `type_mismatch_error` | wrong domain for an operator or function argument (e.g. `sin(A{…})`) | — |
| `redeclaration_error` | tensor re-declared with mismatched `(rank, dim)` | — |
| `type_collision_error` | identifier used as both scalar and tensor in either order | — |
| `unknown_symbol_error` | **currently unreachable from the parser** — every bare identifier in scalar position is implicitly declared. Class exists for potential future strict-mode use; constructed directly by tests. | `name()` |

### Example diagnostic output

```text
parse error at 1:1: function 'sin' expects 1 argument, got 2
  sin(x, y)
  ^
```

```text
parse error at 1:7: tensor declaration 'A': rank must be >= 1, got 0
  trace(A{rank=0, dim=3})
        ^
```

## Build

```cmake
option(NUMSIM_TENSCAS_BUILD_PARSER "Build the PEGTL string parser" OFF)
```

When ON, the build fetches PEGTL 3.2.8 via FetchContent, compiles
the `NumSim_TensCAS_Parser` library, and exposes it as the
`NumSim_TensCAS::Parser` target, under the same name in the build tree and
in the installed package. Link against both `NumSim_TensCAS` and
`NumSim_TensCAS::Parser` (or just the latter — `NumSim_TensCAS` is
transitively re-exported).

The public parser headers (`<numsim_tenscas/parser/*.h>`) **do not**
transitively include PEGTL. Consumers that include only those
headers pay no PEGTL template compile cost; the grammar
instantiations are contained inside the parser library's
translation units. The example programs under `examples/` act as
a lock-in for that constraint.

## Symbol Table Semantics

`symbol_table` is the parser's identifier→holder map.

- **Reentrant** on **distinct** instances — multiple parses can run
  concurrently if each has its own table.
- **Not** thread-safe across one shared table.
- **Non-transactional on parse failure**: declarations that landed
  before a throw stay in the table. For interactive surfaces (REPL,
  retry-on-error), discard the table or hold an external snapshot.
  Tracked as [#222](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/222).

## Known Follow-Ups

- [#217](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/217) — derive registry `arg_kinds` from dispatch lambda signature (single source of truth)
- [#221](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/221) — umbrella header `numsim_tenscas/numsim_tenscas.h` doesn't pull in tensor / t2s diff routes
- [#222](https://github.com/NumSim-Stack/NumSim-TensCAS/issues/222) — transactional symbol_table for interactive parsing
