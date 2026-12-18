# Prioritized open issues

[Live GitHub Project](https://github.com/orgs/NumSim-Stack/projects/2)

As of 2026-12-18, this backlog ranks all 115 open issues in `NumSim-Stack/numsim-cas`. Rank 1 is the next issue to resolve.

Priority bands: **P0** = correctness or active merge blockers; **P1** = concrete reliability and propagation gaps; **P2** = features and quality improvements; **P3** = broad epics, roadmaps, and long-horizon work. Within a band, dependencies and user-visible impact guide the order. Re-rank after merges and new findings. Issues #590, #533, #490, and #491 are grouped first because PR #586 is currently addressing them; keep them open until that PR merges. The remaining order is an initial triage proposal, not a severity label on the issues.

| Rank | Priority | Issue | Title |
| ---: | :---: | ---: | --- |
| 1 | P0 | [#590](https://github.com/NumSim-Stack/numsim-cas/issues/590) | N-ary mutable references can bypass proof and hash invalidation |
| 2 | P0 | [#533](https://github.com/NumSim-Stack/numsim-cas/issues/533) | Assumption model: a symbol's facts only grow |
| 3 | P0 | [#490](https://github.com/NumSim-Stack/numsim-cas/issues/490) | Contradictory assumptions are accepted silently: x positive AND negative makes abs(x)→x and sign(x)→1 both fire |
| 4 | P0 | [#491](https://github.com/NumSim-Stack/numsim-cas/issues/491) | Inferred assumptions are cached forever: adding or erasing a leaf assumption after the first query leaves compounds stale (stale-true lets abs fold unsoundly) |
| 5 | P0 | [#558](https://github.com/NumSim-Stack/numsim-cas/issues/558) | Equality ignores the index, kind or name of several nodes |
| 6 | P0 | [#460](https://github.com/NumSim-Stack/numsim-cas/issues/460) | scalar_number equality is intransitive across representations (lossy promotion to double) |
| 7 | P0 | [#446](https://github.com/NumSim-Stack/numsim-cas/issues/446) | Substitution ignores the assumptions that justified an earlier fold — skew(S) folded to 0 stays 0 after S is replaced by a general tensor |
| 8 | P0 | [#563](https://github.com/NumSim-Stack/numsim-cas/issues/563) | Constant folding silently produces inf and NaN constants |
| 9 | P0 | [#548](https://github.com/NumSim-Stack/numsim-cas/issues/548) | Debug assertion in mark_positive for pow(pow(tr(I)/10, 10)/-tr(F), tr(F)) |
| 10 | P0 | [#488](https://github.com/NumSim-Stack/numsim-cas/issues/488) | solve(): quadratic returns NaN 'solutions' for a negative discriminant, uses the cancellation-prone root formula, and cannot distinguish 'no solution' from 'unsupported' |
| 11 | P0 | [#487](https://github.com/NumSim-Stack/numsim-cas/issues/487) | asinh(x) evaluates to -inf for large negative x (cancellation in log(x + sqrt(x²+1))); derivative NaN |
| 12 | P0 | [#572](https://github.com/NumSim-Stack/numsim-cas/issues/572) | Merging exponents of one base depends on factor order once some pairs are blocked |
| 13 | P0 | [#373](https://github.com/NumSim-Stack/numsim-cas/issues/373) | tensor_mul coeff() semantics inconsistent: evaluator says Hadamard, diff/rebuild say contraction (no producer today) |
| 14 | P0 | [#476](https://github.com/NumSim-Stack/numsim-cas/issues/476) | permute_indices_wrapper ctor does not validate index count against rank (factory does) |
| 15 | P0 | [#455](https://github.com/NumSim-Stack/numsim-cas/issues/455) | tensor_space tags do not record which rank they classify — no mechanical guard against wrong-rank annotations (#351, #445) |
| 16 | P1 | [#514](https://github.com/NumSim-Stack/numsim-cas/issues/514) | Multiplying into a product does not merge f with pow(f,k) and can throw duplicate child insertion |
| 17 | P1 | [#570](https://github.com/NumSim-Stack/numsim-cas/issues/570) | Rank-2 matrix products have several structural forms (tensor_mul vs inner_product) |
| 18 | P1 | [#551](https://github.com/NumSim-Stack/numsim-cas/issues/551) | Tensor-to-scalar: (-1)*X is not -X, and the sign of a product depends on operand order |
| 19 | P1 | [#550](https://github.com/NumSim-Stack/numsim-cas/issues/550) | Double results of 0 and 1 become exact singletons on some paths but not others |
| 20 | P1 | [#540](https://github.com/NumSim-Stack/numsim-cas/issues/540) | Printed tensor-to-scalar expressions that do not parse back to the same expression |
| 21 | P1 | [#573](https://github.com/NumSim-Stack/numsim-cas/issues/573) | Elementary-function rules fold only exact 0, not a double 0.0 |
| 22 | P1 | [#562](https://github.com/NumSim-Stack/numsim-cas/issues/562) | Derivative of tr(f(A)) for an isotropic f is the full tangent contracted with I |
| 23 | P1 | [#541](https://github.com/NumSim-Stack/numsim-cas/issues/541) | Tensor like terms: negated coefficients hash differently; cancelling powers give pow(C,0) |
| 24 | P1 | [#517](https://github.com/NumSim-Stack/numsim-cas/issues/517) | Subtracting a negative constant from a sum does not fold into the coefficient |
| 25 | P1 | [#500](https://github.com/NumSim-Stack/numsim-cas/issues/500) | Printers truncate doubles to 6 significant digits; no precision control (breaks value-preserving round trips) |
| 26 | P1 | [#415](https://github.com/NumSim-Stack/numsim-cas/issues/415) | Hash cache: keep lazy compute-on-request, make invalidation automatic inside n_ary_tree mutators |
| 27 | P1 | [#483](https://github.com/NumSim-Stack/numsim-cas/issues/483) | Error policy: user-reachable asserts, std:: exceptions outside cas_error, and blurred error classes |
| 28 | P1 | [#377](https://github.com/NumSim-Stack/numsim-cas/issues/377) | Test/CI hygiene: suite runs twice under ctest, single-threaded CI, push+PR double runs, clang-format 18.1.8 vs 18.1.3, drifted test lists, bare gtest target |
| 29 | P1 | [#362](https://github.com/NumSim-Stack/numsim-cas/issues/362) | Umbrella header misses substitute/limit/contains_expression/isotropic-function headers (recurrence of #221) |
| 30 | P1 | [#554](https://github.com/NumSim-Stack/numsim-cas/issues/554) | Canonical-form failure classes not yet covered by an issue (order-independence sweep on main) |
| 31 | P1 | [#468](https://github.com/NumSim-Stack/numsim-cas/issues/468) | Sums are not canonical: like-term matching cannot pair a term with its scaled or negated form (282/1728 associativity triples differ) |
| 32 | P1 | [#414](https://github.com/NumSim-Stack/numsim-cas/issues/414) | Negative-of-add children are opaque: x-(y+z) and e+(-(A+B)) insert -(sum) wholesale, missing distribution and cancellation |
| 33 | P1 | [#413](https://github.com/NumSim-Stack/numsim-cas/issues/413) | t2s symbolic scalar_wrapper values have two canonical homes (add coefficient vs child) |
| 34 | P1 | [#495](https://github.com/NumSim-Stack/numsim-cas/issues/495) | Invariant folds miss t2s-scaled tensors: det(J^(-1/3) F) never simplifies to 1 (isochoric split) |
| 35 | P1 | [#496](https://github.com/NumSim-Stack/numsim-cas/issues/496) | Isotropic functions do not propagate definiteness: sqrt(PD), exp(sym) not tagged PD |
| 36 | P1 | [#493](https://github.com/NumSim-Stack/numsim-cas/issues/493) | Derivatives w.r.t. symmetric tensors: fold P_sym contractions to sym()/dev() and tag results Symmetric / MinorMajor |
| 37 | P1 | [#395](https://github.com/NumSim-Stack/numsim-cas/issues/395) | Derive PD/PSD algebra: PD sums, even powers of symmetric, powers of PD |
| 38 | P1 | [#393](https://github.com/NumSim-Stack/numsim-cas/issues/393) | Derive orthogonal (and chirality) for products of orthogonal tensors |
| 39 | P1 | [#588](https://github.com/NumSim-Stack/numsim-cas/issues/588) | Lazily re-derive tensor compound facts after leaf refinement |
| 40 | P1 | [#587](https://github.com/NumSim-Stack/numsim-cas/issues/587) | Add lazy assumption inference for tensor-to-scalar compounds |
| 41 | P1 | [#589](https://github.com/NumSim-Stack/numsim-cas/issues/589) | Remove intrinsic inference stamps from deprecated scalar assume helpers |
| 42 | P1 | [#475](https://github.com/NumSim-Stack/numsim-cas/issues/475) | pow(sqrt(x), n) with odd n is sound for all real x but blocked by the #462 gate |
| 43 | P1 | [#444](https://github.com/NumSim-Stack/numsim-cas/issues/444) | Limit residuals after #357: t2s pow guard, t2s nonnegativity, product-sign zero side, growth_rate hygiene |
| 44 | P1 | [#396](https://github.com/NumSim-Stack/numsim-cas/issues/396) | [tracking] Derive provable tensor space/definiteness annotations for structural composites |
| 45 | P1 | [#546](https://github.com/NumSim-Stack/numsim-cas/issues/546) | Tensor-to-scalar: a leaf minus a sum containing it is not collected |
| 46 | P1 | [#547](https://github.com/NumSim-Stack/numsim-cas/issues/547) | Tensor-to-scalar: the numeric factor of a wrapped scalar product is not the coefficient |
| 47 | P1 | [#549](https://github.com/NumSim-Stack/numsim-cas/issues/549) | A power of a product is not combined with a factor of its base |
| 48 | P1 | [#552](https://github.com/NumSim-Stack/numsim-cas/issues/552) | (2*x)/2 is not folded |
| 49 | P1 | [#564](https://github.com/NumSim-Stack/numsim-cas/issues/564) | Contracting the identity on both of its indices is not folded to a trace |
| 50 | P1 | [#571](https://github.com/NumSim-Stack/numsim-cas/issues/571) | to_string does not accept a const tensor expression holder |
| 51 | P1 | [#537](https://github.com/NumSim-Stack/numsim-cas/issues/537) | Parser: powers of tensor-to-scalar expressions (trace(C)^2, pow(det(C), -1/3)) |
| 52 | P2 | [#577](https://github.com/NumSim-Stack/numsim-cas/issues/577) | Fuzz verification: allow higher-rank intermediates while keeping generated ranks capped at 8 |
| 53 | P2 | [#580](https://github.com/NumSim-Stack/numsim-cas/issues/580) | deep_copy for tensor and tensor_to_scalar expressions |
| 54 | P2 | [#567](https://github.com/NumSim-Stack/numsim-cas/issues/567) | Simultaneous substitution of several symbols, and operands() for tensor and t2s |
| 55 | P2 | [#565](https://github.com/NumSim-Stack/numsim-cas/issues/565) | Parser: bind a name to an existing scalar, tensor or tensor-to-scalar expression |
| 56 | P2 | [#569](https://github.com/NumSim-Stack/numsim-cas/issues/569) | Parser: optional source spans for parsed nodes, and a public nesting-depth check |
| 57 | P2 | [#466](https://github.com/NumSim-Stack/numsim-cas/issues/466) | Parser: add grammar commit points so 'x + ' reports the missing operand instead of trailing input |
| 58 | P2 | [#501](https://github.com/NumSim-Stack/numsim-cas/issues/501) | Public simplify() entry point: re-run folds and opt-in passes on a finished expression |
| 59 | P2 | [#497](https://github.com/NumSim-Stack/numsim-cas/issues/497) | t2s comparisons, max/min and Macaulay bracket are missing — J2 return mapping not expressible |
| 60 | P2 | [#494](https://github.com/NumSim-Stack/numsim-cas/issues/494) | Kinematics folds: A:I{4} → A and one spelling of F⁻ᵀ (inv(trans) vs trans(inv)) |
| 61 | P2 | [#416](https://github.com/NumSim-Stack/numsim-cas/issues/416) | Annotate polar-decomposition factors: R orthogonal/chirality, U,V symmetric+PD/PSD |
| 62 | P2 | [#394](https://github.com/NumSim-Stack/numsim-cas/issues/394) | Derive skew/sym for M -/+ trans(M) with product M (commutators) |
| 63 | P2 | [#307](https://github.com/NumSim-Stack/numsim-cas/issues/307) | T2S add/sub operators should propagate positive/negative through compositions |
| 64 | P2 | [#306](https://github.com/NumSim-Stack/numsim-cas/issues/306) | Sign-aware mul/pow rules: neg·neg → pos, pow(neg, even-int) → pos |
| 65 | P2 | [#287](https://github.com/NumSim-Stack/numsim-cas/issues/287) | Scalar-arg diff: deferred cases (non-constant tensor_pow exponent, rank-4 tensor_inv) |
| 66 | P2 | [#282](https://github.com/NumSim-Stack/numsim-cas/issues/282) | Position-threading for inside-dispatch parser errors (permute_indices, inner_product, dot_product, constant factories) |
| 67 | P2 | [#280](https://github.com/NumSim-Stack/numsim-cas/issues/280) | Parser CI matrix is single-row (Ubuntu/GCC-14 only); extend to clang + MSVC before 1.0 |
| 68 | P2 | [#270](https://github.com/NumSim-Stack/numsim-cas/issues/270) | Lift evaluator MaxDim=3 ceiling (blocks dim=4+ numerical tests) |
| 69 | P2 | [#513](https://github.com/NumSim-Stack/numsim-cas/issues/513) | Exact big-integer rationals, so solve need not refuse overflowing equations |
| 70 | P2 | [#498](https://github.com/NumSim-Stack/numsim-cas/issues/498) | Expression introspection API: free_symbols, metrics, for_each_node, printable assumptions |
| 71 | P2 | [#499](https://github.com/NumSim-Stack/numsim-cas/issues/499) | Named intermediates for tensor and t2s expressions (only scalar_named_expression exists) |
| 72 | P2 | [#579](https://github.com/NumSim-Stack/numsim-cas/issues/579) | Add real-exponent isotropic powers for symmetric tensors |
| 73 | P2 | [#568](https://github.com/NumSim-Stack/numsim-cas/issues/568) | Probabilistic identity test: is an expression zero for all values of its symbols |
| 74 | P2 | [#561](https://github.com/NumSim-Stack/numsim-cas/issues/561) | Traces and contractions that vanish structurally are not folded to zero |
| 75 | P2 | [#566](https://github.com/NumSim-Stack/numsim-cas/issues/566) | parse_error: expose the message body without position and snippet |
| 76 | P2 | [#485](https://github.com/NumSim-Stack/numsim-cas/issues/485) | Test oracle is the printed string (706 vs 354 numeric): it pins the hash function, not the mathematics |
| 77 | P2 | [#484](https://github.com/NumSim-Stack/numsim-cas/issues/484) | Adding a node costs 13–21 files and rebuild-visitor omissions are silent — generate a node×visitor coverage test |
| 78 | P2 | [#472](https://github.com/NumSim-Stack/numsim-cas/issues/472) | substitute/rebuild/differentiation re-traverse shared nodes and flatten sharing — needs a node→holder cache |
| 79 | P2 | [#450](https://github.com/NumSim-Stack/numsim-cas/issues/450) | Fuzz differentiation generators omit if_then_else, max/min, comparisons, eigen, isotropic functions and most math functions |
| 80 | P2 | [#419](https://github.com/NumSim-Stack/numsim-cas/issues/419) | Rule-contract follow-ups to #417: hyperbolic folds, double-angle contraction, min/max/if_then_else |
| 81 | P2 | [#440](https://github.com/NumSim-Stack/numsim-cas/issues/440) | Limits: add a sign-neutral finite direction so boundedness is not lost to unknown |
| 82 | P2 | [#585](https://github.com/NumSim-Stack/numsim-cas/issues/585) | docs: Clarify when explicit infer_assumptions(expr) calls are needed |
| 83 | P2 | [#486](https://github.com/NumSim-Stack/numsim-cas/issues/486) | API surface: header-only claim is false, three contraction vocabularies, three assumption spellings, dead space tags |
| 84 | P2 | [#482](https://github.com/NumSim-Stack/numsim-cas/issues/482) | Canonical form depends on annotation time: folds run at construction, assumptions are written afterwards |
| 85 | P2 | [#279](https://github.com/NumSim-Stack/numsim-cas/issues/279) | Split tests/ParserTest.h before β-2b/c add more grammar tests |
| 86 | P2 | [#277](https://github.com/NumSim-Stack/numsim-cas/issues/277) | Aliasing policy: promote inline registry comment to an ADR under docs/ |
| 87 | P2 | [#276](https://github.com/NumSim-Stack/numsim-cas/issues/276) | Expose rank-4 tensor_inv contraction-index pair (for tmech::inv<seq,seq> emit) |
| 88 | P2 | [#267](https://github.com/NumSim-Stack/numsim-cas/issues/267) | scalar_make_constant: TODO std::complex support |
| 89 | P2 | [#253](https://github.com/NumSim-Stack/numsim-cas/issues/253) | deep_copy() / clone() for expression_holder — fork annotations independently |
| 90 | P2 | [#232](https://github.com/NumSim-Stack/numsim-cas/issues/232) | Parser pattern-matches against AST node types with no compile-time link |
| 91 | P2 | [#226](https://github.com/NumSim-Stack/numsim-cas/issues/226) | Spectral decomposition: eigenvalues/eigenvectors of symbolic tensors |
| 92 | P2 | [#225](https://github.com/NumSim-Stack/numsim-cas/issues/225) | Symbolic integration (indefinite + definite) for scalar and t2s expressions |
| 93 | P2 | [#224](https://github.com/NumSim-Stack/numsim-cas/issues/224) | Revisit n_ary max/min when L∞-norm-style use cases land |
| 94 | P2 | [#217](https://github.com/NumSim-Stack/numsim-cas/issues/217) | Parser: derive registry arg_kinds from dispatch lambda signature |
| 95 | P2 | [#126](https://github.com/NumSim-Stack/numsim-cas/issues/126) | Future enhancement: dedicated AST nodes for log10, sinh, cosh, tanh, asinh, acosh, atanh |
| 96 | P2 | [#113](https://github.com/NumSim-Stack/numsim-cas/issues/113) | Execute smoke-test audit sweep per #101 |
| 97 | P2 | [#110](https://github.com/NumSim-Stack/numsim-cas/issues/110) | Add microbenchmark for tensor_evaluator (prerequisite for #94 optimization) |
| 98 | P2 | [#104](https://github.com/NumSim-Stack/numsim-cas/issues/104) | Consolidate scalar and t2s mul × mul merge into a generic n_ary_mul_mul_dispatch |
| 99 | P2 | [#95](https://github.com/NumSim-Stack/numsim-cas/issues/95) | Unify simplifier dispatchers across add/sub/mul/pow and across domains |
| 100 | P2 | [#94](https://github.com/NumSim-Stack/numsim-cas/issues/94) | tensor_evaluator rebuilds t2s_eval per tensor_to_scalar_with_tensor_mul visit |
| 101 | P2 | [#59](https://github.com/NumSim-Stack/numsim-cas/issues/59) | implement assumptions in symbols and new expression_function |
| 102 | P3 | [#385](https://github.com/NumSim-Stack/numsim-cas/issues/385) | [epic] Public API documentation: doc comments + generated reference + discoverable feature surface |
| 103 | P3 | [#384](https://github.com/NumSim-Stack/numsim-cas/issues/384) | [epic] Serialization contract: parse(serialize(e)) preserves value and annotations |
| 104 | P3 | [#383](https://github.com/NumSim-Stack/numsim-cas/issues/383) | [epic] Evaluation generality: honest ceilings, checked at construction, then lifted where physics needs them |
| 105 | P3 | [#382](https://github.com/NumSim-Stack/numsim-cas/issues/382) | [epic] Performance visibility: benchmark harness + evaluation cost model |
| 106 | P3 | [#381](https://github.com/NumSim-Stack/numsim-cas/issues/381) | [epic] Complete the assumption algebra so simplification guards can be sound instead of inert |
| 107 | P3 | [#380](https://github.com/NumSim-Stack/numsim-cas/issues/380) | [epic] Thread-safety contract for expressions |
| 108 | P3 | [#379](https://github.com/NumSim-Stack/numsim-cas/issues/379) | [epic] Canonical form + hash-consing: make expression identity structural, not conventional |
| 109 | P3 | [#278](https://github.com/NumSim-Stack/numsim-cas/issues/278) | 1.0-β2d: decide round-trip stance (semantic vs syntactic) for composition-only scalar functions |
| 110 | P3 | [#251](https://github.com/NumSim-Stack/numsim-cas/issues/251) | 1.0 roadmap: foundation polish (arithmetic, calculus, writing, parsing, evaluation, annotations) |
| 111 | P3 | [#231](https://github.com/NumSim-Stack/numsim-cas/issues/231) | Umbrella: parser features intentionally deferred from v1 |
| 112 | P3 | [#227](https://github.com/NumSim-Stack/numsim-cas/issues/227) | Isotropic tensor functions (exp, log, sqrt, pow of a tensor) |
| 113 | P3 | [#164](https://github.com/NumSim-Stack/numsim-cas/issues/164) | Tag v0.1.0 release (Phase 2, consolidates Phase 1 + 2 work) |
| 114 | P3 | [#139](https://github.com/NumSim-Stack/numsim-cas/issues/139) | [umbrella] Constitutive modeling primitives needed for downstream code generation |
| 115 | P3 | [#54](https://github.com/NumSim-Stack/numsim-cas/issues/54) | Tensor functions |
