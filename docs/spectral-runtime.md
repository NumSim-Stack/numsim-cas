# Shared spectral numerical runtime

CAS retains the symbolic `log(A)`, `exp(A)`, `sqrt(A)`, eigenvalue, eigenvector,
eigenprojection and divided-difference expressions and their differentiation
rules. The evaluator's numerical work is supplied by tmech:

- `eigen_decomposition(sym(A)).decompose_ascending()` returns ascending
  eigenvalues with the corresponding eigenvectors, for dimensions 2 and 3.
- `isotropic_scalar_derivative` supplies values and scalar derivatives.
- `confluent_divided_difference` supplies the repeated-point limits used by
  symbolic spectral derivatives of arbitrary order.

## Dependency upgrade behavior

The adapter preserves the shared version's eigensolver and ascending-pair
ordering. The dependency upgrade also includes upstream numerical bug fixes;
it is not a promise of identical answers to the previous CAS pin:

- The previous pinned eigensolver could return eigenvalues `{1, 1}` for the
  two-dimensional input `2I` because its diagonal branch omitted rescaling.
  The shared runtime correctly returns `{2, 2}`. Consequently CAS `log(2I)`
  now evaluates to `log(2) I`, rather than the old incorrect zero value;
  `exp` and `sqrt` values are corrected too.
- Upstream eigensolver changes improve reconstruction for nearly repeated
  spectra in both dimensions. Individual eigenvector signs, bases in repeated
  eigenspaces, and rounding may change.

CAS and generated-code consumers should use the same pinned numerical runtime.
The regression suite checks the corrected `2I` values independently and checks
CAS/shared-runtime equivalence. There is no bitwise cross-version guarantee for
old and new eigensolvers.

The CAS enum is mapped explicitly to tmech's numerical enum. Empty or nonfinite
divided-difference points produce CAS `evaluation_error`; the adapter translates
the shared runtime's invalid-argument error without clamping the input. CAS still owns the
single-entry, thread-local decomposition cache, keyed by the original input's
raw components. Hash matches also require bitwise component equality; different
inputs cannot share a decomposition through a hash collision. The wrappers keep
evaluating the symmetric part, and cache replacement does not alter symbolic
expression identity, printing or differentiation.

The numerical routines were transferred to tmech under BSD-3-Clause with the
explicit authorization of copyright owner Peter Lenz and attribution there.
This does not relicense the remaining CAS symbolic implementation, adapters or
cache: the repository's existing GPL-3.0-only / commercial licensing remains.

During coordinated development, configure with
`-DFETCHCONTENT_SOURCE_DIR_TMECH=/path/to/tmech`. The production dependency pin
is tmech v1.3.0 (`a5aef9c1b94eeb5560989a87519a4f860fc4fbe3`), which provides these APIs. A local override does
not validate fetching the final pinned dependency or replace public CI.

Existing regression tests cover diagonal and non-diagonal values, coincident
log tangents, and second/third symbolic derivatives against finite differences.
Additional integration tests cover 2D/3D shared-runtime equivalence, nearly
repeated spectra, all three function dispatches, fifth-order confluent limits,
exp/sqrt tangents against finite differences and in-place cache invalidation.
