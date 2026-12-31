# TensCAS

A C++23 computer algebra system for symbolic tensor calculus, automatic differentiation, and numerical evaluation.

## Features

- **Three expression domains**: scalar, rank-N tensor, and tensor-to-scalar
- **Automatic simplification**: identity laws, constant folding, like-term merging, power rules
- **Symbolic differentiation**: Leibniz rule, chain rule, product/quotient rules
- **Numerical evaluation**: template-based evaluator with [tmech](https://github.com/petlenz/tmech) tensor backend
- **Projection tensor algebra**: `sym`, `dev`, `vol`, `skew` decompositions with idempotence, orthogonality, and subspace rules
- **Tensor space assumptions**: `assumption(Symmetric{})`, `assumption(DeviatoricTag{})`, etc. with propagation through derived expressions

## Quick Start

```cpp
#include <numsim_tenscas/numsim_tenscas.h>
#include <iostream>

using namespace numsim::tenscas;
using std::pow;
using std::sin;

int main() {
    // Symbolic variables and constants
    auto [x, y] = make_scalar_variable("x", "y");
    auto _2 = make_scalar_constant(2);

    // Expressions simplify automatically
    auto f = pow(x, _2) + _2 * x * y;
    std::cout << "f     = " << to_string(f) << "\n";

    // Symbolic differentiation
    auto df = diff(f, x);
    std::cout << "df/dx = " << to_string(df) << "\n";

    // Numerical evaluation
    scalar_evaluator<double> ev;
    ev.set(x, 3.0);
    ev.set(y, 2.0);
    std::cout << "f(3,2) = " << ev.apply(f) << "\n";
}
```

## Tensor Example

```cpp
#include <numsim_tenscas/numsim_tenscas.h>

using namespace numsim::tenscas;

int main() {
    // Rank-2 tensors in 3D
    auto [A, B] = make_tensor_variable(
        std::tuple{"A", 3, 2}, std::tuple{"B", 3, 2});
    auto [x] = make_scalar_variable("x");

    // Arithmetic and projections
    auto expr = x * A + B;
    std::cout << to_string(sym(expr)) << "\n";   // symmetric part
    std::cout << to_string(dev(A)) << "\n";       // deviatoric part

    // Projector algebra simplifies at construction time
    std::cout << to_string(dev(dev(A))) << "\n";        // dev(A)
    std::cout << to_string(vol(dev(A))) << "\n";        // 0
    std::cout << to_string(vol(A) + dev(A)) << "\n";    // sym(A)
    std::cout << to_string(sym(A) + skew(A)) << "\n";   // A

    // Tensor space assumptions: declare them when creating the symbol,
    // before it is used in an expression
    auto [S] = make_tensor_variable(std::tuple{"S", 3, 2}, Symmetric{});
    std::cout << to_string(sym(S)) << "\n";  // S (simplified)
    std::cout << to_string(skew(S)) << "\n"; // 0

    // Inner products and contractions
    using seq = sequence;
    auto C = inner_product(A, seq{2}, B, seq{1});  // matrix multiply
    std::cout << to_string(trace(A)) << "\n";
    std::cout << to_string(det(A)) << "\n";
}
```

## Building

Requires a C++23 compiler (GCC 14+, Clang 18+) and CMake 3.25+.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `NUMSIM_TENSCAS_BUILD_TESTS` | `ON` if top-level, else `OFF` | Build test suite |
| `NUMSIM_TENSCAS_BUILD_PARSER` | `OFF` | Build the string parser library `NumSim_TensCAS_Parser` (fetches [PEGTL](https://github.com/taocpp/PEGTL) if not installed); see [docs/parser.md](docs/parser.md) |
| `NUMSIM_TENSCAS_INSTALL_LIBRARY` | `ON` if top-level, else `OFF` | Add the install rules and the CMake package |
| `NUMSIM_TENSCAS_ENABLE_PACKAGE_SMOKE_TEST` | `OFF` | Register the installed-package smoke test with CTest (needs a tmech that `find_package(tmech)` finds) |
| `NUMSIM_TENSCAS_BUILD_EXAMPLES` | `OFF` | Build example programs |
| `NUMSIM_TENSCAS_BUILD_BENCHMARK` | `OFF` | Build benchmarks |
| `NUMSIM_TENSCAS_SANITIZERS` | `OFF` | Enable ASAN + UBSAN |

### Dependencies

- [numsim-cmake](https://github.com/NumSim-Stack/numsim-cmake) -- shared CMake modules; a
  sibling checkout `../numsim-cmake` is used when present, otherwise the pinned tag is fetched
- [tmech](https://github.com/petlenz/tmech) -- the pinned commit, fetched automatically (an
  installed tmech or a sibling checkout is never used for the build)
- [GoogleTest](https://github.com/google/googletest) -- fetched automatically for tests (an installed
  copy, 1.11 or newer, with `-DNUMSIM_USE_INSTALLED_GTEST=ON`)
- [Boost.Multiprecision](https://github.com/boostorg/multiprecision) -- header-only, for exact
  numbers past int64; an installed Boost 1.79 or newer when found, otherwise the pinned
  `boost-1.93.0` tag of the standalone repository and of Boost.Config (the one Boost library
  it requires) are fetched. Only the library's sources use
  it, so the installed package and its consumers need no Boost

Without `CMAKE_BUILD_TYPE` a top-level build is `Release`.

### Using the library

With FetchContent:

```cmake
include(FetchContent)
FetchContent_Declare(NumSim_TensCAS
  GIT_REPOSITORY https://github.com/NumSim-Stack/NumSim-TensCAS.git
  GIT_TAG v1.0.0)
FetchContent_MakeAvailable(NumSim_TensCAS)
target_link_libraries(app PRIVATE NumSim_TensCAS::NumSim_TensCAS)
```

With an installed package:

```cmake
find_package(NumSim_TensCAS 1.0 REQUIRED)
target_link_libraries(app PRIVATE NumSim_TensCAS::NumSim_TensCAS)
```

With the string parser (`NUMSIM_TENSCAS_BUILD_PARSER=ON`), also link
`NumSim_TensCAS::Parser`.

Configuring needs network access for the dependencies that are fetched, also
from a release archive. C++23 is required (GCC 14, Clang 18 or MSVC).

### Consuming an installed package

The build uses tmech v1.3.0. An installed `find_package(NumSim_TensCAS)` resolves
tmech via `find_dependency(tmech 1.3)` from the consumer's environment, so it
needs **tmech 1.3.0 or a newer 1.x release**, the first with the shared spectral
APIs (`decompose_ascending`, `isotropic_scalar_derivative`, and
`confluent_divided_difference`). An older tmech is rejected at configure time;
it would also lack the rank-4 inverse fix (#283/#248).
See [the spectral runtime migration notes](docs/spectral-runtime.md).
The installed package exports `NumSim_TensCAS::NumSim_TensCAS` and, if built with the
parser, `NumSim_TensCAS::Parser`. Its consumers need no PEGTL.

### Version

`<numsim_tenscas/version.h>` (also included by `numsim_tenscas.h`) is generated by CMake
from the project version. It defines `NUMSIM_TENSCAS_VERSION_MAJOR`, `_MINOR`,
`_PATCH` and `NUMSIM_TENSCAS_VERSION_STRING`, and the `constexpr` functions
`numsim::tenscas::version()`, `version_major()`, `version_minor()` and
`version_patch()`.

What a release may change, and how far expressions can be shared between
threads, is stated in [docs/compatibility.md](docs/compatibility.md).

## Architecture

```
scalar_expression ── scalar nodes, simplifiers, visitors
tensor_expression ── tensor nodes, simplifiers, visitors, projector algebra
tensor_to_scalar  ── cross-domain nodes (trace, det, norm, dot)
core/             ── shared infrastructure (n_ary_tree, domain_traits, visitors)
```

Each domain follows the same pattern: expression base class, node types, a virtual visitor for dispatch, and construction-time simplifiers that produce canonical forms.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow, code style, and DCO requirements.

Changes are tracked in [CHANGELOG.md](CHANGELOG.md).

## License

TensCAS is available under a dual-license model:

- **Open Source:** GNU General Public License v3.0 (GPL-3.0-only) — see [LICENSE](LICENSE).
- **Commercial:** A separate commercial license is available for proprietary/closed-source use — see [COMMERCIAL.md](COMMERCIAL.md).

Copyright assertion and SPDX identifier live in [NOTICE](NOTICE). The LICENSE file itself is the verbatim GPL-3.0 text for compatibility with license-compliance tooling.

If you want to use TensCAS in a closed-source product, you must obtain a commercial license.
