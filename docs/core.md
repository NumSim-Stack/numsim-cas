# Core Layer

The core layer provides domain-agnostic abstractions used by all three expression
domains: the expression base class, the visitor pattern infrastructure, operator
CPOs, node base classes, differentiation, domain traits, and error types.

## Class Hierarchy

```mermaid
classDiagram
    class expression {
        +hash_value() size_t
        +id() size_t
        +equals_same_type(expression) bool
        +update_hash_value()* void
        #m_hash_value : size_t
        #m_assumption
    }

    class symbol_base~ExprBase~ {
        +name() string
        +is_symbol() bool
        #m_name : string
    }

    class unary_op~ThisBase, ExprBase~ {
        +expr() expression_holder
        #m_expr : expression_holder
    }

    class binary_op~ThisBase, BaseLHS, BaseRHS~ {
        +expr_lhs() expression_holder
        +expr_rhs() expression_holder
        #m_lhs : expression_holder
        #m_rhs : expression_holder
    }

    class n_ary_tree~Base~ {
        +push_back(expr) void
        +size() size_t
        +hash_map() umap
        +coeff() expression_holder
        #m_symbol_map : umap
        #m_coeff : expression_holder
    }

    class n_ary_vector~Base~ {
        +push_back(expr) void
        +size() size_t
        +data() vector
        +coeff() expression_holder
        #m_data : vector
        #m_coeff : expression_holder
    }

    class expression_holder~ExprBase~ {
        +get~T~() T&
        +is_valid() bool
        +operator*() ExprBase&
        +operator->() ExprBase*
        -m_data : shared_ptr
    }

    expression <|-- symbol_base
    expression <|-- unary_op
    expression <|-- binary_op
    expression <|-- n_ary_tree
    expression <|-- n_ary_vector
    expression_holder o-- expression
```

## Library layout

The library is compiled, not header-only. Headers are in `include/numsim_tenscas/`
and sources in `src/numsim_tenscas/`; a consumer includes the headers and links the
library.

| Target | Sources | Built |
|--------|---------|-------|
| `NumSim_TensCAS` | `core/`, `scalar/`, `tensor/`, `tensor_to_scalar/` and the files next to them | always |
| `NumSim_TensCAS_Parser` | `parser/` | with `NUMSIM_TENSCAS_BUILD_PARSER=ON` |

How much of a domain is in headers differs:

- **Scalar**: many factories (`sin`, `exp`, ...) are templates in
  `scalar_std.h` that accept any scalar holder, so they are compiled in the
  consumer's code.
- **Tensor-to-scalar**: factories such as `trace`, `det`, `norm` and `dot` take
  fixed argument types and are defined in
  `tensor_to_scalar_functions.cpp`.
- **Tensor**: a mix of templates in headers and functions in `.cpp` files.

Evaluators and most visitors are templates or header code, so a change to
either the headers or the library needs a rebuild of the consumer.

## Expression System

### `expression` (`core/expression.h`)

Abstract base class for all expression nodes. Provides:

- **Hash caching** -- lazy evaluation via mutable `m_hash_value`. The pure virtual
  `update_hash_value()` is called on first access and the result is cached.
- **Type identification** -- `id()` returns the fixed id of the node type (see
  "Node ids and hashes" below).
- **Deep equality** -- `equals_same_type()` compares two nodes of the same concrete
  type. Used as a fallback when hashes collide.
- **Nesting depth** -- `depth()` is 0 for a symbol or number and one more than
  the deepest operand otherwise. It is set when the node is built (see
  "Expression Depth Limit" below).

### Expression Depth Limit (`core/expression_depth.h`)

Differentiation, substitution, printing, evaluation, comparison and fact
queries recurse once per nesting level, so a deep enough tree would overflow
the thread's stack. Building a node deeper than the limit therefore throws
`depth_limit_error` at once, whichever operation builds it.

- The default, `default_max_expression_depth`, is 256 levels. Every library
  operation on a tree of that depth runs on a 512 KB thread stack (the
  default for secondary threads on macOS; 1 MB on Windows, 8 MB on Linux).
- `max_expression_depth()` reads the limit, `set_max_expression_depth(n)`
  changes it for all threads and for nodes built afterwards; existing trees
  are kept. Set it before building, for example at program start. `n` must be
  in `[1, 2^32 - 2]`, else `invalid_expression_error`.
- The limit counts node levels, not written brackets: one written level can
  cost more than one node level. `sin(a) + x` nests a sum over the sine, two
  levels; `T - T` builds `-T` first, and `T / T` builds an inverse, one level
  deeper than `T`. So on a tensor `T` at the limit, `T - T`, `T / T` and `-T`
  throw.
- The limit applies to results too: a derivative can be a few levels deeper
  than its input, so differentiating a tree at the limit can throw
  `depth_limit_error`. Raise the limit a little for such trees.
- Raise it only together with the stack of the threads that use the deeper
  trees: the stack each operation needs grows linearly with the depth, by up
  to about 2 KB per level.
- The parser rejects input nested deeper than the same limit with a
  `syntax_error` carrying the same message and the position of the rule that
  passed it. Its pre-scan counts brackets, unary minus and `^` runs; input
  whose nodes nest deeper than its brackets is stopped when the node is built.
- The parser also stops before it runs out of stack: when less than 64 KB of
  the thread's stack is left as it descends a level, it throws a
  `depth_limit_error` ("expression nesting too deep for the thread's stack")
  instead of overflowing. The input is valid; only the stack is too small. A written level costs up to about 3 KB of stack in a
  gcc or clang Debug build and 0.3 to 0.7 KB in Release, so a Debug parse at
  the default limit needs about 0.8 MB and stops earlier on a smaller stack.

```cpp
numsim::tenscas::set_max_expression_depth(1000); // threads with >= 4 MB stacks
```

### `expression_holder<ExprBase>` (`core/expression_holder.h`)

Type-safe RAII wrapper around `std::shared_ptr<ExprBase>`. All expressions are
held and passed through holders.

Key features:

- **Access** -- `operator*`, `operator->`, and `get<T>()` for downcasting.
- **Validity** -- `is_valid()` checks for null.
- **Compound assignment** -- `operator+=`, `operator*=` and `std::move(s) + t`
  edit the left node in place only when no other handle holds it, it was
  never an operand, and the append is one of these:
  - a term other than a sum or a negation into a scalar sum;
  - a number into a scalar or tensor-to-scalar sum;
  - a factor into a scalar product, when the factor merges with nothing (it is
    not a number, negation, product, power, exponential, `sign` or `abs`, and
    not already a factor) and the product holds no power, `sign` or `abs`.

  Every other append builds a new node, so a loop of them stays quadratic:
  negated terms, factors into products that hold a power, tensor-to-scalar
  products, tensor sums and tensor products. `s = s + t` keeps a second
  handle during the call and so copies too. Other handles never see an
  in-place edit, but a `weak_ptr` or raw node pointer taken before it does.
  If the multiplication throws, a scalar `*=` leaves its left operand
  unchanged; `+=` and the other domains' `*=` may leave it empty.
- **Ordering** -- `operator<` compares by hash first, then by type id, then by
  deep comparison, with address-based tiebreaker for total ordering. It keys
  the stored order of sums and products; printing uses the order of "Printed
  Term Order" below.
- **Negation** -- `operator-()` calls the domain's `neg_fn` CPO.

### Creating Expressions

All concrete nodes are created via the factory function:

```cpp
template <typename Node, typename... Args>
expression_holder<Base> make_expression(Args&&... args);
```

## Visitor Pattern

### Architecture (`core/visitor_base.h`)

The library uses a **virtual visitor pattern** (not `std::variant`) for
expression traversal. Three visitor variants exist:

| Variant | Class | Return | Mutates? |
|---------|-------|--------|----------|
| Returning | `visitor_return<ReturnT, Types...>` | `ReturnT` | No |
| Mutating | `visitor<Types...>` | `void` | Yes |
| Const | `visitor_const<Types...>` | `void` | No |

Each visitor defines a virtual `operator()(T&)` for every node type `T` in the
domain's node list.

### Visitable Mixin

```cpp
template <typename Base, typename... Types>
class visitable : public Base {
    virtual ReturnT accept(visitor_return<ReturnT, Types...>&) = 0;
    virtual void    accept(visitor<Types...>&) = 0;
    virtual void    accept(visitor_const<Types...>&) const = 0;
};
```

### CRTP Implementation

Concrete nodes inherit `visitable_impl<Base, Derived, Types...>` which provides:

- `accept()` implementations that cast `*this` to `Derived` and dispatch.
- `get_id()` static method returning the compile-time type index.
- `equals_same_type()` default implementation using `dynamic_cast`.

### Node List Macros

Each domain defines a macro listing all its node types. The macro is used to
generate visitor typedefs and dispatch tables:

```cpp
// Example: scalar domain; each entry is a node type and its fixed id
#define NUMSIM_TENSCAS_SCALAR_NODES(APPLY, FIRST, NEXT) \
  APPLY(FIRST, scalar, 0)                           \
  APPLY(NEXT, scalar_zero, 1)                       \
  APPLY(NEXT, scalar_one, 2)                        \
  /* ... */                                         \
  APPLY(NEXT, scalar_hypot1, 35)

// The type-only form used by the visitor typedefs: FIRST(T), NEXT(T)
#define NUMSIM_TENSCAS_SCALAR_NODE_LIST(FIRST, NEXT) \
  NUMSIM_TENSCAS_SCALAR_NODES(NUMSIM_TENSCAS_NODE_TYPE, FIRST, NEXT)
```

Generated typedefs:

| Typedef | Purpose |
|---------|---------|
| `scalar_visitor_return_expr_t` | Returning visitor (returns `expression_holder`) |
| `scalar_visitor_t` | Mutating visitor |
| `scalar_visitor_const_t` | Const visitor |
| `scalar_visitable_t` | Visitable mixin base |
| `scalar_node_base_t<T>` | Node base for concrete type `T` |

### Node ids and hashes

Every node type has a fixed id, given with the type in its domain's node list
(`NUMSIM_TENSCAS_*_NODES`) and declared as `node_id<T>` (`type_list.h`). The id
enters the node's hash, so it is not the position of the type in the list:
inserting a node type changes no other id and no hash. A new node type takes the
next free id of its domain; existing ids are never renumbered or reused. A
`static_assert` rejects two equal ids in one domain, and another rejects a node
whose domain list does not contain it.

Hashes are `std::uint64_t` (`hash_t`, `core/hash_functions.h`) on every
platform, and names are hashed byte-wise as `unsigned char`, so a hash, and the
stored order of sums and products that it keys, is the same on every target,
also for non-ASCII names. A NaN hashes as `quiet_NaN()`, since its sign and
payload differ between targets. `PortableHashTest.h` pins hash values.

## Operators via tag_invoke CPO

### Tag-Invoke Infrastructure (`core/tag_invoke.h`)

The library uses the **Customization Point Object** (CPO) pattern for extensible
operations. The core infrastructure provides:

- `tag_invoke()` -- ADL anchor function.
- `tag_invocable<Tag, Args...>` -- concept checking if a tag_invoke overload exists.
- `tag_invoke_result_t<Tag, Args...>` -- result type alias.

### Binary Operations (`core/binary_ops.h`)

Four stateless function objects, each delegating to `tag_invoke`:

| CPO | Global Instance | Operation |
|-----|-----------------|-----------|
| `add_fn` | `binary_add` | Addition |
| `sub_fn` | `binary_sub` | Subtraction |
| `mul_fn` | `binary_mul` | Multiplication |
| `div_fn` | `binary_div` | Division |

### User-Facing Operators (`core/operators.h`)

Overloads for `+`, `-`, `*`, `/` that support mixed expression/arithmetic
operands. The `cas_binary_op<L, R>` concept requires at least one operand to be
an `expression_holder`. Arithmetic types are promoted to constants via
`to_holder_like<H>()`.

```cpp
// Works with mixed types:
auto expr = x + 2;        // scalar + int
auto expr2 = 3.0 * X;     // double * tensor
```

## Printed Term Order

The terms of a sum and the factors of a commutative product are stored in hash
order, the key of `n_ary_tree`. The printers do not use that order: they sort
the operands of every `scalar_add`, `scalar_mul`, `tensor_add`,
`tensor_to_scalar_add` and `tensor_to_scalar_mul` through a `print_order`
(`term_order.h`) before printing. Ordered products (`tensor_mul`, outer
products) keep their operand order. Evaluators and `scalar_program` read the
stored order and are not affected.

The default, `structural_term_order`, compares two operands `a` and `b` by the
first rule that tells them apart:

1. **Numbers first**, and two numbers by value; an exact number before an equal
   double (`2` before `2.0`).
2. **Degree**, smallest first. A term's sign and numeric coefficient are set
   aside (`-3*x*y` has the degree of `x*y`); so is the scalar factor of `s*A`,
   the tensor-to-scalar factor of `tr(B)*A`, and the scalar parts of a
   tensor-to-scalar product (`x*tr(A)` sorts as `tr(A)`). Numbers and constant
   atoms have degree 0: tensor-to-scalar wrappers of scalars and the constant
   tensors `0`, `I`, `eps` and the projectors. A sum has the largest degree of its terms, a
   product the sum of its factors', `pow(b, k)` with a number `k` the degree of
   `b` times `k`, and any other node degree 1.
3. **Node id**, smallest first: the fixed id of the node type (see "Node ids and
   hashes"), for example `scalar` 0, `scalar_mul` 5, `scalar_sin` 8,
   `scalar_pow` 14 in the scalar domain.
4. **Name** of a symbol or named expression, or the function of an isotropic
   tensor function (`exp`, `log`, `sqrt`), byte-wise as `unsigned char`, so
   `A` < `B` < `a` < `b` and a UTF-8 name such as `α` sorts after all ASCII
   names.
5. **Payload**: the value of a constant, then dimension, rank, the rank and
   space a projector acts on, index and the index sequences of the node.
6. **Operands**, from the first: the operands of a commutative node in this
   order, its coefficient first; other nodes in argument order. A shorter list
   of otherwise equal operands comes first.
7. The factors that rule 2 set aside, one by one in this order; none before
   some.
8. The sign: positive before negative.
9. The printed text, byte-wise, for operands that are not equal but tie on all
   rules above. It guards against a node field the rules do not read.

The factors of a product compare first by their base (`b` for `pow(b, k)`,
else the factor itself) and then as a whole, so `pow(x,2)*y*z` and
`x*pow(y,3)*z`; the denominator of a printed fraction keeps that order.
Equal operands keep their stored order. The order reads no
hash, so the output is the same on every platform and for every node list, and
renaming a symbol moves only the terms whose comparison reaches rule 4 or rule 9
(the printed text) for that symbol:

```cpp
auto [a, z, mu, lambda] = make_scalar_variable("a", "z", "mu", "lambda");
to_string(mu * lambda * a * z);             // a*lambda*mu*z
auto [x, y] = make_scalar_variable("x", "y");
to_string(x*y + pow(x,2) + sin(x) + 3);     // 3+sin(x)+x*y+pow(x,2)
to_string(x/y + y + x);                     // x/y+x+y: x/y has degree 0
```

`hash_term_order` gives the layout from before this order: the stored hash
order, a scalar power next to its base, scalar parts first in the
tensor-to-scalar domain. It depends on names and on the hash, so it is meant for
callers that compare against output written with it. To choose an order, pass
it to a printer or to the entry points:

```cpp
hash_term_order const old;
to_string(e, old);                          // also print(os, e, old)
to_latex(e, latex_config::default_config(), old);
```

A new order derives from `print_order` and implements `less` for the three
domains, and `less_factor` where factors sort differently from terms; both
have to be strict weak orders. Operands that compare equal keep their stored
order. An order whose comparison is costly may also override `sort_terms` and
`sort_factors`, as `structural_term_order` does to compute the key of each
operand once per sort; they must sort as `less` and `less_factor` do.

## Number Text (`core/scalar_number.h`)

- `number_string(value, format = {})` returns the text of a `scalar_number`
  without a stream, so no locale or format flag changes the digits. A double,
  and each part of a complex number, takes the shortest spelling that reads
  back to the same value; `number_format{.mark_whole_double = false}` leaves
  the `.0` of a whole double out. The text and LaTeX printers keep it.
- `write_number(os, value, format)` inserts that text once, and so does
  `operator<<`: of the stream's state only the field width applies, to the
  number as a whole. The expression printers take the width without padding.

## Node Base Classes

### `symbol_base<ExprBase>` (`core/symbol_base.h`)

Named leaf node (variable). Stores a `std::string` name. Move-only semantics.
Hash is computed from the name string.

### `unary_op<ThisBase, ExprBase>` (`core/unary_op.h`)

Template base for single-operand nodes. Stores one child via `m_expr`.
Hash combines the node id with the child's hash.

### `binary_op<ThisBase, BaseLHS, BaseRHS>` (`core/binary_op.h`)

Template base for two-operand nodes. Stores `m_lhs` and `m_rhs` as
`expression_holder` instances. Supports heterogeneous operand types (e.g.,
`scalar_expression` LHS and `tensor_expression` RHS for `tensor_scalar_mul`).

### `n_ary_tree<Base>` (`core/n_ary_tree.h`)

Variable-arity node using **hash map** storage for deduplication. Used for
commutative operations (add, mul) where child order doesn't matter.

- Children stored in `umap<expr_holder_t>` keyed by expression hash.
- Separate `m_coeff` field for the coefficient.
- `push_back()` asserts no duplicate children.
- Hash is computed from **sorted child hashes** (excludes coefficient).
- `may_hold<Node>()` is false only if no child is a `Node`; simplifiers use it
  to skip searches (a product without powers needs no same-base search).

### `n_ary_vector<Base>` (`core/n_ary_vector.h`)

Variable-arity node using **vector** storage, preserving insertion order. Used
for ordered products (e.g., `tensor_mul`) where operand order matters.

- Children stored in `std::vector<expr_holder_t>`.
- Separate `m_coeff` field.
- Same sorted-hash computation as `n_ary_tree`.

## Differentiation CPO

### `diff_fn` (`core/diff.h`)

Tag-invoke CPO for symbolic differentiation. Two overload levels:

```cpp
// Typed call (explicit domain types)
diff(type_identity<ExprBase>, type_identity<ArgBase>, expr, arg);

// Ergonomic call (deduces types)
auto result = diff(expr, arg);
```

Each domain provides a `tag_invoke` overload that constructs the appropriate
differentiation visitor. See [Differentiation](differentiation.md) for rules.

## Domain Traits

### `domain_traits<Domain>` (`core/domain_traits.h`)

Primary template (empty) designed for specialization by each domain. Provides
a uniform interface for generic algorithms (simplifiers):

```cpp
template <> struct domain_traits<scalar_expression> {
    using expression_type = scalar_expression;
    using expr_holder_t   = expression_holder<scalar_expression>;
    using add_type        = scalar_add;
    using mul_type        = scalar_mul;
    using negative_type   = scalar_negative;
    using zero_type       = scalar_zero;
    using one_type        = scalar_one;
    using constant_type   = scalar_constant;
    using pow_type        = scalar_pow;
    using symbol_type     = scalar;

    static expr_holder_t zero();
    static expr_holder_t one();
    static std::optional<scalar_number> try_numeric(expr_holder_t const &);
    static expr_holder_t make_constant(scalar_number const &);
};
```

Generic simplifier algorithms (in `core/simplifier/`) use these traits with
`if constexpr` guards for domain-specific behavior. For example, the scalar
domain's `constant_type` has `.value()` for direct arithmetic, while the
tensor-to-scalar domain wraps scalar expressions.

## Error Hierarchy

### `tenscas_error.h` (`core/tenscas_error.h`)

Every exception the library itself throws derives from `tenscas_error`; CI rejects
a `throw std::` in `include/` and `src/`. Allocation failures (`std::bad_alloc`)
are not wrapped.

```mermaid
classDiagram
    class runtime_error
    class tenscas_error
    class evaluation_error
    class not_implemented_error
    class invalid_expression_error
    class internal_error
    class depth_limit_error

    runtime_error <|-- tenscas_error
    tenscas_error <|-- evaluation_error
    tenscas_error <|-- not_implemented_error
    tenscas_error <|-- invalid_expression_error
    tenscas_error <|-- internal_error
    tenscas_error <|-- depth_limit_error
```

| Exception | Usage |
|-----------|-------|
| `tenscas_error` | Base CAS exception |
| `evaluation_error` | Evaluation failures (missing symbol bindings) |
| `not_implemented_error` | Unimplemented features (e.g., higher-rank inverse) |
| `invalid_expression_error` | Invalid expression access (null holder) |
| `internal_error` | Internal library errors (e.g., duplicate n_ary_tree child) |
| `depth_limit_error` | A node would nest deeper than `max_expression_depth()`, or a parse would run out of thread stack |

## File Reference

| File | Purpose |
|------|---------|
| `core/expression.h` | Abstract expression base class |
| `core/expression_holder.h` | Smart pointer wrapper |
| `core/visitor_base.h` | Visitor pattern infrastructure |
| `core/tag_invoke.h` | CPO framework |
| `core/binary_ops.h` | Binary operation CPOs |
| `core/operators.h` | User-facing `+`, `-`, `*`, `/` |
| `core/symbol_base.h` | Named symbol base |
| `core/unary_op.h` | Unary operation base |
| `core/binary_op.h` | Binary operation base |
| `core/n_ary_tree.h` | N-ary hash map node |
| `core/n_ary_vector.h` | N-ary vector node |
| `core/diff.h` | Differentiation CPO |
| `core/domain_traits.h` | Domain traits primary template |
| `core/tenscas_error.h` | Exception hierarchy |
| `core/expression_depth.h` | Nesting depth limit of new nodes |
| `core/evaluator_base.h` | Evaluator base (symbol map + dispatch) |
| `core/substitute.h` | Substitution CPO |
