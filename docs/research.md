# Technical Foundations and Design Rationale

This document summarizes the reference host capabilities, empirical dataset characteristics, key architectural design decisions, Rust 2024 toolchain and crate evaluations, and academic literature underlying `SLPebble`.

## 1. Reference Host Profile and Environment Policy

The reference development and verification environment uses pure-Rust host execution complemented by reproducible Docker containers for optional native solvers and CUDA PTX verification:

| Subsystem | Observed Specification | Operational Consequence |
| :--- | :--- | :--- |
| Operating System | Fedora Linux 45 (Workstation Edition), kernel `7.3.9-300.fc45.x86_64` | Standard `x86_64-unknown-linux-gnu` build target. |
| CPU | 13th Gen Intel Core i7-1355U (10 cores, 12 threads) | Supports `avx2`, `avx_vnni`, `bmi1`, `bmi2`, `adx`, `fma`, `popcnt`, `abm`, `aes`, `pclmulqdq`; 128-bit arithmetic lowers to `mulx`/`adcx`/`adox`. |
| Memory and Storage | 15 GiB RAM (13 GiB available), 927 GiB NVMe | Suits L3-resident $F_2(P)$ frontier tables per worker while capping concurrent heavy CP-SAT workers. |
| Rust Toolchain | `rustc 1.100.1` (`20ddd0171`), LLVM `23.1.5`, `cargo 1.100.1`, `clippy`, `rustfmt` | Full Rust 2024 edition support above workspace MSRV `1.89`. |
| C/C++ Build Tools | `gcc`/`g++ 16.2.1`, GNU `make 4.4.1`, `pkg-config 2.5.1`, `libprotoc 3.19.6` | Compiles bundled C SQLite and zstd via `cc`; `cmake`, `clang`, `ninja`, and `lld` are absent on the host. |
| GPU and CUDA | Intel Raptor Lake-P Iris Xe iGPU only; no NVIDIA GPU or `nvcc` | CUDA PTX compilation and driver bindings stay gated behind `--features cuda`; CPU reciprocal and Bloom scanners compile natively. |
| System Libraries | `libzstd`, `libsqlite3.so.0`, `libz3.so.5.3`, `libglpk.so.40` | `libortools` is absent on the host; native OR-Tools CP-SAT stays gated behind `--features ortools`. |
| Containers | Docker `29.10.2`, Docker Compose `v5.8.1`, Podman `6.2.1` | Isolates Ubuntu 24.04 OR-Tools C++ / Python 3.12 (`docker/ortools.Dockerfile`) and CUDA PTX compilation (`docker/cuda-check.Dockerfile`). |
| Python | Python `3.15.2` with `venv` | Host submission verification uses only the Python standard library inside `.venv/` with zero global package installs. |

## 2. Dataset Structural Properties

Inspection of the three competition CSV inputs (placed outside version control in `../competition-data/`) establishes the structural constraints governing solver heuristics and data structures:

| Dataset | Rows | $\lvert S_0 \rvert$ (min/med/max) | $\lvert T \rvert$ (min/med/max) | $\sum \lvert T \setminus S_0 \rvert$ | $V / \max T$ (min/p10/p50/max) | Structural Observations |
| :--- | ---: | :--- | :--- | ---: | :--- | :--- |
| `practice_puzzles.csv` | 200 | 1 / 3 / 8 | 1 / 30 / 32 | 5,288 | 1.0000 / 1.0147 / 2.0055 / 5.0000 | 6 targets already in $S_0$; 0 duplicate $S_0$; 0 duplicate or unsorted $T$; $\max S_0 = 1{,}973$; $V \le 998{,}748{,}313{,}126{,}407{,}437$. |
| `puzzles.csv` | 1,000 | 1 / 3 / 8 | 1 / 30 / 32 | 26,898 | 1.0000 / 1.0250 / 2.2367 / 5.0000 | 4 targets already in $S_0$; 0 duplicate $S_0$; 0 duplicate or unsorted $T$; 16 rows with $\lvert T \rvert \le 4$; $\max S_0 = 1{,}998$; $V \le 999{,}983{,}866{,}824{,}517{,}514$. |
| `sample_submission.csv` | 1,000 | n/a | n/a | n/a | n/a | Covers `scored_0001..scored_1000` only; baseline `1,490,379` (min 3, med 1,596, max 2,873); max cell `34,477` B. |

Practice-set composition across `(family, design_tier)`:

- `tiny`: 16 puzzles (`16 easy`, $\lvert T \rvert \in [1, 4]$, 2 to 5 bits, $`\sum \lvert T \setminus S_0 \rvert = 36`$).
- `multiplicative`: 40 puzzles (`2 medium`, `38 hard`, $\lvert T \rvert \in [11, 32]$, 15 to 56 bits, $`\sum \lvert T \setminus S_0 \rvert = 1{,}161`$).
- `shared`: 51 puzzles (`5 medium`, `46 hard`, $\lvert T \rvert \in [7, 32]$, 20 to 60 bits, $`\sum \lvert T \setminus S_0 \rvert = 1{,}428`$).
- `independent`: 45 puzzles (`3 medium`, `42 hard`, $\lvert T \rvert \in [8, 32]$, 20 to 60 bits, $`\sum \lvert T \setminus S_0 \rvert = 1{,}307`$).
- `mixed`: 48 puzzles (`4 medium`, `44 hard`, $\lvert T \rvert \in [8, 32]$, 22 to 60 bits, $`\sum \lvert T \setminus S_0 \rvert = 1{,}356`$).

Two structural consequences shape the implementation:

1. Because $\lvert T \rvert \le 32$ and $R = 48$ holds across every puzzle, target-coverage masks fit directly in native `u64` words while `bitvec` handles dynamic DAG node bitsets.
2. Roughly $10\%$ of both datasets satisfy $V / \max T \le 1.025$, reaching $V = \max T$ (`1.000000`). Search and algebraic constructors guard against $t \cdot p > V$, divisive overshoots, and illegal ceiling affine steps ($u - r > V - t$) so tight-headroom targets waste zero search budget.

## 3. Key Design Decisions and Trade-Offs

| # | Area | Engineering Context | Design Choice Adopted |
| :--- | :--- | :--- | :--- |
| 1 | Public repository and data isolation | Repository is public under Apache-2.0 while competition rules bar redistributing datasets. | Track only solver/docs/scripts; strictly `.gitignore` CSVs, submissions, SQLite DBs, `.venv/`, and container targets; test with synthetic fixtures. |
| 2 | Practice baseline measurement | `sample_submission.csv` covers only scored instances, leaving `practice_puzzles.csv` without external baselines. | Compare practice ablations against Tier A `hard_lb`, Tier B calibrated floors, and a deterministic binary-decomposition constructor. |
| 3 | Acyclic crate graph | Exact Tier 2A pebbling ordering uses `slpebble-cpsat`, while `slpebble-cpsat` uses `slpebble-pebble`. | `slpebble-pebble` defines `CompressedDag` and the `ExactOrderOracle` trait; `slpebble-cpsat` implements it without dependency cycles. |
| 4 | Pure-Rust default solver + Docker OR-Tools | Host systems may lack `cmake` and `libortools`, blocking native `cpsat-rs` compilation. | Default to pure-Rust `microlp` and `pumpkin-solver`; gate `cpsat-rs` behind `--features ortools`; package OR-Tools C++ / Python 3.12 in `docker/ortools.Dockerfile`. |
| 5 | Feature-gated CUDA scanning | Hosts without NVIDIA hardware lack `nvidia-smi` and `nvcc`. | Gate `cudarc` and `nvcc` PTX compilation behind `--features cuda`, keep CPU `AffineScanner` native, and verify PTX builds via `docker/cuda-check.Dockerfile`. |
| 6 | Permissive arbitrary-precision LLL | `malachite` is licensed under `LGPL-3.0-only`, creating licensing friction under Apache-2.0. | Use `i128` fast paths with `num-bigint` (`MIT OR Apache-2.0`) fallback for exact integer de Weger LLL. |
| 7 | Pebbling-guarded CSE on multi-instance DAGs | Unguarded GVN/CSE on a Tier 2B rematerialized DAG merges split constants and reintroduces a spill above 48 registers. | Gate GVN/CSE merges and root-dominance replacements through `canonicalize_with_guard` whenever `multi_instance == true`. |
| 8 | Distinct-consumer tracking for self-operations | Instructions such as `["*", r, r, dst]` read operand `r` twice in a single read-before-write step. | Count `rem_uses[r]` as distinct unscheduled consumer nodes so `r` dies cleanly if the self-operation is its final user. |
| 9 | Gamma parameterization and tight $V$ pruning | `rand_distr::Gamma::new(shape, scale)` expects scale $1 / \beta$ rather than rate $\beta$, and tight puzzles hit $V = \max T$. | Sample with `Gamma::new(alpha, 1.0 / beta)` and enforce early pruning whenever backward multiplications or ceiling affine steps exceed $V$. |

## 4. Rust 2024, Compiler, and Crate Ecosystem

### Edition, `u128` Code Generation, LTO/PGO, and Safety Boundary

1. **Edition and `u128` ABI:** Since Rust 1.77 (and in the Rust 2024 edition, built with LLVM 23.1.5 on the reference host), `u128` and `i128` follow 16-byte System V alignment on `x86_64`, eliminating unaligned split loads across cache lines [1]. Widening multiplications `(a as u128) * (b as u128)` inside `checked_apply` and `Mont64` lower directly to single-cycle `mulx` pairs on `bmi2`/`adx` CPUs.
2. **LTO and PGO Trade-Offs:** `[profile.release]` configures `lto = "thin"` for fast incremental builds and cross-crate inlining across `slpebble-core`, `slpebble-num`, and `slpebble-mitm-cpu`, while `[profile.dist]` enables `lto = "fat"`, `codegen-units = 1`, and `panic = "abort"`. Optional Profile-Guided Optimization (`-C profile-generate` on `practice_puzzles.csv`, merged with `llvm-profdata`, followed by `-C profile-use`) supports campaign-tuned binaries without slowing CI [2].
3. **`unsafe` Soundness Boundary:** Workspace lints enforce `unsafe_code = "deny"`. All core, pebbling, number-theory, MITM, constructive, LNS, storage, orchestration, and standalone verification code contains zero `unsafe` blocks. Only low-level CUDA driver module/kernel launch calls under `--features cuda` in `crates/slpebble-mitm-gpu/src/cuda.rs` carry tightly scoped `#[allow(unsafe_code)]` annotations with explicit `SAFETY:` invariants.

### Workspace Dependency Matrix

| Crate | Version | License | MSRV | Role in SLPebble |
| :--- | :--- | :--- | :--- | :--- |
| `hashbrown` | `0.17.2` | MIT OR Apache-2.0 | 1.85.0 | Flat SwissTable maps for DAG GVN and L3-resident $F_2(P)$ frontiers (paired with `SplitMixU64Hasher` for integer keys). |
| `rayon` | `1.12.0` | MIT OR Apache-2.0 | 1.80 | Data-parallel batching across puzzles and fingerprints. |
| `crossbeam-channel` | `0.5.17` | MIT OR Apache-2.0 | 1.60 | Bounded MPMC queues isolating Fast-CPU, Heavy-CPU, GPU, and single WAL writer threads. |
| `smallvec` | `1.16.6` | MIT OR Apache-2.0 | none | Stack-inline storage for prime factorizations, divisors, and short MITM paths. |
| `bitvec` | `1.1.1` | MIT | 1.56 | Dynamic scheduled-node bitsets in Tier 1B and Tier 2A pebbling search. |
| `serde` / `serde_json` / `csv` | `1.0.230` / `1.0.157` / `1.4.0` | MIT OR Apache-2.0 / Unlicense OR MIT | 1.71 / 1.71 / 1.73 | RFC-4180 CSV ingestion/emission and compact JSON program cell parsing. |
| `clap` | `4.6.10` | MIT OR Apache-2.0 | 1.85 | Typed CLI argument parsing for `slpebble` and `slpebble-verify`. |
| `rusqlite` | `0.44.0` | MIT (SQLite: Public Domain) | 1.89.0 | Bundled SQLite with WAL mode and zero system header dependencies. |
| `rkyv` / `zstd` | `0.8.18` / `0.14.5` | MIT / BSD-3-Clause | 1.81 / 1.64 | Zero-copy snapshot serialization and zstd level-3 compression in `elite_archive`. |
| `egg` | `0.11.0` | MIT | none | Bounded equality saturation with custom `Option<u64>` legality lattice [3]. |
| `num-bigint` / `num-traits` / `num-integer` | `0.5.1` / `0.2.19` / `0.1.47` | MIT OR Apache-2.0 | 1.60 / 1.60 / 1.31 | Permissively licensed arbitrary-precision fallback for exact de Weger integer LLL. |
| `microlp` / `pumpkin-solver` | `0.9.0` / `0.5.0` | Apache-2.0 / MIT OR Apache-2.0 | 1.86 / none | Zero-native-dependency pure-Rust MILP and LCG CP-SAT backends [4]. |
| `cpsat-rs` | `0.2.0` | Apache-2.0 | 1.88 | Optional `--features ortools` FFI bindings to Google OR-Tools v9.15 CP-SAT via `ORTOOLS_PREFIX` [5]. |
| `cudarc` | `0.19.10` | MIT OR Apache-2.0 | none | Optional `--features cuda` driver bindings with `nvrtc` and `dynamic-loading` loading `nvcc`-compiled PTX [6]. |
| `rand` / `rand_distr` / `rand_xoshiro` | `0.10.5` / `0.6.0` / `0.8.2` | MIT OR Apache-2.0 | 1.85 | Deterministic RNG streams and Gamma sampling for non-stationary Thompson bandits. |
| `tracing` / `tracing-subscriber` | `0.1.45` / `0.3.24` | MIT | 1.71.0 | Structured operational diagnostics with `EnvFilter` log filtering. |
| `thiserror` / `anyhow` | `2.0.21` / `1.0.105` | MIT OR Apache-2.0 | 1.77 / 1.68 | Strongly typed domain errors in libraries and contextual error reporting in binaries. |
| `proptest` / `criterion` | `1.12.0` / `0.8.2` | MIT OR Apache-2.0 | 1.88 / 1.86 | Property-based differential testing and statistical micro-benchmarking. |

### Native Solver and CUDA Backend Isolation

1. **OR-Tools Interop:** Both `cpsat-rs` and Google's C++ CP-SAT library require native OR-Tools headers/shared libraries (`ORTOOLS_PREFIX=/opt/ortools`) and `protoc` at compile time. Packaging `or-tools_amd64_ubuntu-24.04_cpp_v9.15.6755.tar.gz`, Python 3.12 (`ortools`, `scipy`), and Rust `1.100.1` inside `docker/ortools.Dockerfile` preserves clean pure-Rust host defaults while providing full OR-Tools execution either natively via `--features ortools` (including `raw_proto_mut()` `enforcement_literal` attachment, `AddCumulative`, `AllDifferent`, `MaxEquality`, `BoolOr`, `stop_after_first_solution`, and `ModelInvalid` diagnostics) or over persistent NDJSON stdio (`scripts/solve_exact.py --worker` via `SubprocessBackend`).
2. **CUDA Interop:** Under `--features cuda`, `crates/slpebble-mitm-gpu/build.rs` compiles both `kernels/affine_scan.cu` and `kernels/deep_rebuild.cu` to PTX using `nvcc --ptx -O3 -arch=<arch>` (configured via `SLPEBBLE_CUDA_ARCH`, defaulting to `compute_75`) and embeds their paths via `SLPEBBLE_AFFINE_PTX` and `SLPEBBLE_DEEP_REBUILD_PTX`, loaded at runtime through `cudarc` `dynamic-loading` and `nvrtc` PTX APIs. Stage 1 uses a 2D launch grid with resident epoch-cached `f2_table`/`f2_bloom` and Dual-Bloom residual (`w_bloom_words`) filters, Stage 2 and `(2,2)` lateral split eliminate 64-bit hardware division via `__umul64hi` and `Reciprocal60`, and Horner chains keep `V_keep` in `__shared__` memory. `docker/cluster.Dockerfile` combines CUDA `12.8.1`, OR-Tools `v9.15.6755`, Python 3.12 (`ortools`, `scipy`), and Rust `1.100.1` for unified GPU+CP-SAT deployments while leaving host builds pure Rust.

## 5. Algorithmic Foundations and Literature Synthesis

1. **Bounded-Register SLP Synthesis and Black Pebbling:** Sethi and Ullman (1970) established optimal register-minimal ordering for expression trees [7], building on Ershov's numbering (1958) [8], while Cook and Sethi (1976) and Nordstrom (2013) surveyed PSPACE-completeness of general DAG black pebbling [9, 10]. Under read-before-write semantics, any fixed topological order defines an interval interference graph whose chromatic number equals its maximum clique size by perfection of interval graphs [11]. Zero-spike dominance collapses all ready transitions with at least one dying operand without raising peak pressure. When unavoidable register pressure exceeds 48, Briggs, Cooper, and Torczon (1992) rematerialization clones cheap long-lived constants across the bottleneck interval rather than spilling [12]; pairing delayed-placement general 2-op backtracking rematerialization with near-full register penalties ($`16 \cdot (\text{peak} - 48) + \sum_t \max(0, r_t - 46)`$ when $\text{peak} > 48$) enables controlled temporary excursions into 49 to 51 registers while guiding value-set annealing back to 48-register feasibility.
2. **Vector Addition-Subtraction Chains and Coprime Bases:** Yao (1976), Pippenger (1980), Olivos (1981), and Bos and Coster (1989) formalize multi-target addition and addition-subtraction chains where multiplication corresponds to vector addition, squaring to doubling, and exact division to dominated subtraction [13, 14, 15, 16]. Schonhage (1975) provides entropy bounds on chain lengths [17]. To avoid splitting co-occurring prime factors prematurely, Bach, Driscoll, and Shallit (1993) and Bernstein (2005) extract the coarsest pairwise-coprime basis over $T \cup S_0$ via GCD factor refinement [18, 19].
3. **64-Bit Primality, Factorization, and Lattice Reduction:** Sinclair (2011) proved that seven Miller-Rabin bases $\{2, 325, 9375, 28178, 450775, 9780504, 1795265022\}$ deterministically decide primality for all $n < 2^{64}$ [20]. Combining 64-bit Montgomery modular arithmetic (Montgomery, 1985) [21] with Brent's Pollard-Rho variant and batched GCDs (Brent, 1980) [22] factors arbitrary integers up to $10^{18}$ in microseconds. To uncover linear dependencies and hidden shared bases, Lenstra, Lenstra, and Lovasz (1982) LLL reduction [23] applied via Lagarias (1985) simultaneous Diophantine approximation [24] and de Weger (1987) exact integer arithmetic [25] avoids floating-point Gram-Schmidt instability.
4. **Division by Invariant Divisors, Blocked Bloom Filters, and Affine MITM:** Granlund and Montgomery (1994) and Warren (2012) eliminate slow integer division via precomputed magic multipliers and shifts [26, 27], while Lemire, Kaser, and Kurz (2019) refine direct remainder extraction [28]. Constraining numerators to $t \le 10^{18} < 2^{60}$ permits branchless 60-bit `(magic, shift)` multiplication with zero correction branches. Putze, Sanders, and Singler (2007) blocked Bloom filters pack all probes inside one 32-byte L2 cache sector, reducing DRAM misses during high-throughput scans [29].
5. **Exact Steiner-DAG Optimization, LNS, E-Graphs, and Non-Stationary Bandits:** Tarjan (1972) SCC decomposition restricts cycle-prevention constraints to cyclic subgraphs [30], while Chu and Liu (1965) and Edmonds (1967) provide optimal Minimum Spanning Arborescences for latent-hub routing [31, 32]. Large Neighborhood Search (Shaw, 1998; Pisinger and Ropke, 2010) [33, 34], Relaxation Induced Neighborhood Search (Danna, Rothberg, and Le Pape, 2005) [35], and equality saturation in `egg` (Willsey et al., 2021) [3] supply structural exploration complementary to exact CP-SAT hypergraph recombination. Non-stationary compute scheduling builds on discounted Gamma-Poisson Thompson Sampling (Russo et al., 2018; Raj and Kalyani, 2017; Trovo et al., 2020) [36, 37, 38] augmented with novelty reheating and delayed provenance credit splitting.
6. **Backward Beam-Dictionary Construction, Hub Pre-Seeding, and Two-Level Bandit Economics:** Dynamic 0/1-op dictionaries $D = V \cup E_1(V)$ bridge local 1-step expansions with Schonhage information-rate lower estimates $g + \log_2(u) / R$ ($R \in [6.5, 9.5]$ bits/op) [17]. Quotient-remainder splitting $r = q \cdot m \pm \text{rem}$ with ceiling guards $q \cdot m \le V$ [27], $O(\lvert D \rvert)$ two-pointer additive and multiplicative proximity sweeps over sorted `D`, and Brent Pollard-Rho balanced factor tails [22] compress unshared 60-bit target construction from radix/Horner bit-by-bit chains down to roughly `6.4 bits/op`, while utility-prioritized working-set windows preserve 48-register feasibility. Pre-seeding middle-layer hubs from `>= 10`-bit pairwise GCDs, smooth factor bases, and multi-anchor de Weger LLL hidden bases alongside randomized diverse lineages supplies low-overlap cones for min-cut crossover and exact recombination, while two-level per-bucket Thompson Sampling with wall-second cost normalization, separate staleness exploration versus novelty reheating, explicit lineage-budget separation, and baseline-protected `credit_only` delayed attribution prevents fast low-yield arms or stale baselines from distorting heterogeneous worker allocation.

## 6. Comparison with Prior Open-Source Tools

- **General primality and addition-chain libraries (`num-prime`, `addchain`):** Focus on unconstrained single-target exponent chains rather than bounded-ceiling ($V \le 10^{18}$) multi-target DAG reuse with divisive overshoots; `slpebble-num` and `slpebble-construct` therefore implement `V`-guarded variants tuned to 60-bit targets and 48 registers.
- **Unconstrained symbolic e-graphs (`egg`):** Standard arithmetic rewrite rules assume unbounded integers and rational division; wrapping every e-class in an `Option<u64>` lattice inside `LegalValAnalysis` rejects illegal subtractions ($a \le b$), non-exact divisions, and intermediate overflows above $V$.
- **Single-solver MIP/CP wrappers (`pumpkin-solver`, `cpsat-rs`):** Abstracting optimization models behind `ExactSolverBackend` keeps host builds dependency-free while enabling seamless switching between pure-Rust solvers, Python container subprocesses, and native OR-Tools C++ parallel search.

## References

1. Rust Project, *The Rust 2024 Edition Guide and x86_64 128-bit ABI Alignment Updates*, 2025-2026.
2. Rust Project, *rustc Book: Profile-Guided Optimization and Link-Time Optimization*, 2026.
3. M. Willsey et al., "egg: Fast and Extensible Equality Saturation," *POPL*, 2021.
4. ConSol Lab, TU Delft, *Pumpkin: A Lazy Clause Generation Constraint Programming Solver in Rust*, 2024-2026.
5. Google OR-Tools Team, *OR-Tools v9.15 C++ and CP-SAT Reference*, 2025.
6. C. Lowman et al., *cudarc: Minimal and Safe CUDA Bindings for Rust (v0.19)*, 2026.
7. R. Sethi and J. D. Ullman, "The Generation of Optimal Code for Arithmetic Expressions," *J. ACM* 17(4), 1970.
8. A. P. Ershov, "On Programming of Arithmetic Operations," *Commun. ACM* 1(8), 1958.
9. S. A. Cook and R. Sethi, "Storage Requirements for Deterministic Polynomial Time Recognizable Languages," *JCSS* 13(1), 1976.
10. J. Nordstrom, "Pebble Games, Proof Complexity, and Time-Space Tradeoffs," *Foundations and Trends in TCS* 8(1), 2013.
11. M. C. Golumbic, *Algorithmic Graph Theory and Perfect Graphs*, Academic Press, 1980.
12. P. Briggs, K. D. Cooper, and L. Torczon, "Rematerialization," *ACM PLDI*, 1992.
13. A. C.-C. Yao, "On the Evaluation of Powers," *SIAM J. Comput.* 5(1), 1976.
14. N. Pippenger, "On the Evaluation of Powers and Monomials," *SIAM J. Comput.* 9(2), 1980.
15. J. Olivos, "On Vectorial Addition Chains," *J. Algorithms* 2(1), 1981.
16. J. Bos and M. Coster, "Addition Chain Heuristics," *CRYPTO*, 1989.
17. A. Schonhage, "A Lower Bound for the Length of Addition Chains," *Theor. Comput. Sci.* 1(1), 1975.
18. E. Bach, J. Driscoll, and J. Shallit, "Factor Refinement," *J. Algorithms* 15(2), 1993.
19. D. J. Bernstein, "Factoring into Coprimes in Essentially Linear Time," *J. Algorithms* 54(1), 2005.
20. J. Sinclair, *Deterministic Bases for the Miller-Rabin Primality Test up to* $2^{64}$, 2011.
21. P. L. Montgomery, "Modular Multiplication Without Trial Division," *Math. Comp.* 44(170), 1985.
22. R. P. Brent, "An Improved Monte Carlo Factorization Algorithm," *BIT* 20(2), 1980.
23. A. K. Lenstra, H. W. Lenstra, and L. Lovasz, "Factoring Polynomials with Rational Coefficients," *Math. Ann.* 261, 1982.
24. J. C. Lagarias, "The Computational Complexity of Simultaneous Diophantine Approximation Problems," *SIAM J. Comput.* 14(1), 1985.
25. B. M. M. de Weger, "Solving Exponential Diophantine Equations Using Lattice Basis Reduction Algorithms," *J. Number Theory* 26(3), 1987.
26. T. Granlund and P. L. Montgomery, "Division by Invariant Integers Using Multiplication," *ACM PLDI*, 1994.
27. H. S. Warren Jr., *Hacker's Delight*, 2nd ed., Addison-Wesley, 2012.
28. D. Lemire, N. Kaser, and N. Kurz, "Faster Remainder by Direct Computation," *Software: Practice and Experience* 49(6), 2019.
29. F. Putze, P. Sanders, and J. Singler, "Cache-, Hash-, and Space-Efficient Bloom Filters," *ACM JEA* 14, 2007.
30. R. E. Tarjan, "Depth-First Search and Linear Graph Algorithms," *SIAM J. Comput.* 1(2), 1972.
31. Y. J. Chu and T. H. Liu, "On the Shortest Arborescence of a Directed Graph," *Scientia Sinica* 14, 1965.
32. J. Edmonds, "Optimum Branchings," *J. Res. NBS* 71B(4), 1967.
33. P. Shaw, "Using Constraint Programming and Local Search Methods to Solve Vehicle Routing Problems," *CP*, 1998.
34. D. Pisinger and S. Ropke, "Large Neighborhood Search," in *Handbook of Metaheuristics*, Springer, 2010.
35. E. Danna, E. Rothberg, and C. Le Pape, "Exploring Relaxation Induced Neighborhoods to Improve MIP Solutions," *Math. Program.* 102, 2005.
36. D. Russo, B. Van Roy, A. Kazerouni, I. Osband, and Z. Wen, "A Tutorial on Thompson Sampling," *Foundations and Trends in Machine Learning* 11(1), 2018.
37. V. Raj and S. Kalyani, "Taming Non-stationary Bandits: A Bayesian Approach," arXiv:1707.09727, 2017.
38. F. Trovo, S. Paladino, M. Restelli, and N. Gatti, "Sliding-Window Thompson Sampling for Non-Stationary Settings," *JAIR* 68, 2020.
39. W. Reade and M. Cruz, *Santa 2026 - The Elf Calculator*, Kaggle, 2026.
