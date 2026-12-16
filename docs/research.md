# Technical Research and Environment Validation

This document records pre-implementation validation of the local host, competition datasets, Rust 2024 toolchain, crate ecosystem, native solver and GPU feasibility, and algorithmic literature underlying `SLPebble`.

## 1. Local Host Capabilities and Environment Policy

All host inspections were executed directly prior to writing solver code.

| Subsystem | Observed Specification | Operational Consequence |
| :--- | :--- | :--- |
| Operating System | Fedora Linux 45 (Workstation Edition), kernel `7.3.9-300.fc45.x86_64` | Standard GNU/Linux build target. |
| CPU | 13th Gen Intel Core i7-1355U (10 cores, 12 threads) | Supports `avx2`, `avx_vnni`, `bmi1`, `bmi2`, `adx`, `fma`, `popcnt`, `abm`, `aes`, `pclmulqdq`. Local benchmarks benefit from `mulx`/`adcx`/`adox` `u128` instruction selection. |
| Memory and Storage | 15 GiB RAM (11 GiB available), 927 GiB free NVMe | Comfortable for 12 to 16 MB L3-resident $F_2(P)$ tables per worker; MILP/CP-SAT worker concurrency must remain bounded. |
| Rust Toolchain | `rustc 1.100.1` (`20ddd0171 2026-11-25`), LLVM `23.1.5`, `cargo 1.100.1`, `clippy`, `rustfmt`, `rust-docs` | Full Rust 2024 edition support; satisfies MSRV for all workspace crates. |
| C/C++ Build Tools | `gcc`/`g++ 16.2.1`, GNU `make 4.4.1`, `pkg-config 2.5.1`, `libprotoc 3.19.6` | Supports `cc`-based builds (`rusqlite` bundled SQLite, `zstd-sys`). `clang`, `cmake`, `ninja`, `lld`, and `mold` are absent on the host. |
| GPU and CUDA | Intel Raptor Lake-P Iris Xe integrated GPU only; no `nvidia-smi`, no `nvcc` | CUDA PTX compilation and `cudarc` driver bindings are isolated behind `--features cuda`; CPU-side reciprocal, Bloom, and reference affine scanners always compile and test natively. |
| System Libraries | `libzstd` (`pkg-config`), `libsqlite3.so.0` (runtime only), `libz3.so.5.3`, `libglpk.so.40` | `libortools` is absent on the host; native OR-Tools CP-SAT is isolated behind `--features ortools`. |
| Containers | Docker `29.10.2` (daemon active, `docker` group), Docker Compose `v5.8.1`, Podman `6.2.1` | Provides clean isolation for OR-Tools + Python 3.12 (Milestone 4 onward) and CUDA PTX compile checks (Milestone 6). |
| Python | Python `3.15.2` with `venv` (`pip 26.1.2`) | Host scripts run inside a `.gitignore`d project `.venv/` using stdlib only; no global host installs or alternate host Python installs are performed. |

## 2. Dataset Audit and Tight-Headroom Finding

Empirical inspection of the three competition CSVs in `/home/emanuellcs/Projects/GitHub/competition-data` (matching `competition-data.zip`) establishes hard structural bounds:

| Dataset | Rows | $\|S_0\|$ (min/med/max) | $\|T\|$ (min/med/max) | $\sum \|T \setminus S_0\|$ | $V / \max T$ (min/p10/p50/max) | Structural Notes |
| :--- | ---: | :--- | :--- | ---: | :--- | :--- |
| `practice_puzzles.csv` | 200 | 1 / 3 / 8 | 1 / 30 / 32 | 5,288 | 1.0000 / 1.0147 / 2.0055 / 5.0000 | 6 targets already in $S_0$; 0 duplicate $S_0$; 0 duplicate/unsorted $T$; $\max S_0 = 1{,}973$; $V \le 998{,}748{,}313{,}126{,}407{,}437$. |
| `puzzles.csv` | 1,000 | 1 / 3 / 8 | 1 / 30 / 32 | 26,898 | 1.0000 / 1.0250 / 2.2367 / 5.0000 | 4 targets already in $S_0$; 0 duplicate $S_0$; 0 duplicate/unsorted $T$; 16 rows with $\|T\| \le 4$; $\max S_0 = 1{,}998$; $V \le 999{,}983{,}866{,}824{,}517{,}514$. |
| `sample_submission.csv` | 1,000 | n/a | n/a | n/a | n/a | Covers `scored_0001..scored_1000` only; score `1,490,379` (min 3, med 1,596, max 2,873); max cell `34,477` bytes. |

Practice set breakdown across `(family, design_tier)`:
- `tiny`: 16 puzzles (16 `easy`, $|T| \in [1, 4]$, 2 to 5 bits, $\sum |T \setminus S_0| = 36$).
- `multiplicative`: 40 puzzles (2 `medium`, 38 `hard`, $|T| \in [11, 32]$, 15 to 56 bits, $\sum |T \setminus S_0| = 1{,}161$).
- `shared`: 51 puzzles (5 `medium`, 46 `hard`, $|T| \in [7, 32]$, 20 to 60 bits, $\sum |T \setminus S_0| = 1{,}428$).
- `independent`: 45 puzzles (3 `medium`, 42 `hard`, $|T| \in [8, 32]$, 20 to 60 bits, $\sum |T \setminus S_0| = 1{,}307$).
- `mixed`: 48 puzzles (4 `medium`, 44 `hard`, $|T| \in [8, 32]$, 22 to 60 bits, $\sum |T \setminus S_0| = 1{,}356$).

Two architectural findings follow directly from this audit:
1. Because $|T| \le 32$ and `registers == 48` on every puzzle, covered-target bitsets fit natively in `u64` (reserving `bitvec` for dynamic node bitsets and synthetic stress tests).
2. Approximately 10% of puzzles in both sets have $V / \max T \le 1.025$, reaching $V = \max T$ (`1.000000`). Search budgets on tight-headroom targets must aggressively skip backward multiplications ($t \cdot p > V$), divisive overshoots, and ceiling affine terms ($t + w_{\text{ceil}} > V$).

## 3. Specification Reconciliation

Comparison of the competition rules, prior design notes (`slpebble-plan-docs`), and workspace environment identified eleven points requiring explicit resolution:

| # | Area | Finding | Resolution Adopted |
| :--- | :--- | :--- | :--- |
| 1 | Crate and binary naming | Prior notes use `elf-*` identifiers (`elf-core`, `elf-verify`). | Standardize all crates and binaries under `slpebble-*` (`slpebble-core` through `slpebble-orchestrator`, CLI `slpebble`, standalone `slpebble-verify`). |
| 2 | Public repository and data security | `emanuellcs/slpebble` is public; Rule B(4)(b) prohibits redistributing competition data; Rule B(5)(a) mandates Apache-2.0 or CC BY 4.0 for winning code. | Keep repo public under Apache-2.0; `.gitignore` all CSVs, submissions, SQLite databases, and `.venv/`; test only with `example_0001` and synthetic fixtures. |
| 3 | Practice baseline | `sample_submission.csv` covers `scored_0001..scored_1000` only, not `practice_puzzles.csv`. | Compare practice runs against `lower_bound`, calibrated floor $\hat{L}^{\text{ach}}$, a deterministic binary-decomposition baseline, and prior milestones. |
| 4 | Rule wording differences | Rudolph Prize start is Nov 18, 2026 (Overview) vs. Nov 17, 2026 (Rules B); Evaluation says no public/private split vs. boilerplate Rules C(7)(a). | Evaluation section governs scoring (no split; sum across all $1{,}000$ scored puzzles). |
| 5 | Crate DAG acyclicity | Notes place Tier 2A CP-SAT in `slpebble-pebble` while `slpebble-cpsat` depends on `slpebble-pebble`. | Keep dependencies strictly acyclic: `slpebble-pebble` exposes a compressed-DAG struct and `ExactOrderOracle` trait implemented by `slpebble-cpsat`. |
| 6 | Native OR-Tools and `cmake` absence | Host lacks `libortools` and `cmake`, blocking both `cpsat-rs` and `highs-sys` locally. | Default to pure-Rust `microlp` + `pumpkin-solver`, add `docker/ortools.Dockerfile` (Ubuntu 24.04 + Python 3.12 `ortools`/`scipy` + OR-Tools v9.15 C++) in Milestone 4, and feature-gate `cpsat-rs` behind `--features ortools`. |
| 7 | CUDA absence on host | Host has no NVIDIA GPU or `nvcc`. | Feature-gate CUDA PTX and `cudarc` behind `--features cuda`, and verify PTX compilation + `--features cuda` lints via `docker/cuda-check.Dockerfile` in Milestone 6. |
| 8 | License compatibility | `malachite` 0.15.0 is `LGPL-3.0-only`, incompatible with Apache-2.0 distribution. | Replace `malachite` with `num-bigint` 0.5.1 (`MIT OR Apache-2.0`) for exact LLL fallback above `i128`. |
| 9 | Pebbling guard on CSE | Re-running unguarded GVN/CSE on a Tier 2B rematerialized DAG merges split constants and reintroduces a $> 48$-register spill. | Guard both GVN/CSE merges and root-dominance replacements via `canonicalize_with_guard` whenever operating on multi-instance DAGs. |
| 10 | Transcribed math typos | Prior transcript omitted negation slashes in Theorem 2 ($D_t \neq \emptyset$), Diamond 4C ($\neq \emptyset$), Ershov ($E(u) \neq E(w)$), and freshness ($m' \neq m$). | Implement mathematically sound inequalities and audit via property tests. |
| 11 | Distinct consumer counts and Gamma parameterization | Self-ops (`x * x`) consume one register twice in one step; `rand_distr::Gamma::new(shape, scale)` expects scale $1/\beta$, not rate $\beta$. | Track `rem_uses[u]` as distinct unscheduled consumer nodes; construct `Gamma::new(alpha, 1.0 / beta)` and validate against theoretical means. |

## 4. Rust 2024, Compiler, and Ecosystem Validation

### Rust 2024, LLVM 23, `u128` ABI, and Optimization Flags

1. **Edition and `u128` Code Generation:** Since Rust 1.77 / Rust 2024 (LLVM 18 through LLVM 23.1.5 installed on host), `u128`/`i128` on `x86_64` aligns to 16 bytes matching the System V C ABI (`__int128`), eliminating unaligned split loads and cross-cache-line straddling [1]. On Raptor Lake (`bmi2` + `adx`), 128-bit widening multiplications (`(a as u128) * (b as u128)`) lower cleanly to single-instruction `mulx` pairs.
2. **LTO and PGO Trade-Offs:** Workspace `[profile.release]` uses `lto = "thin"` for fast incremental link times and cross-crate inlining across `slpebble-core`, `slpebble-num`, and `slpebble-mitm-cpu`. `[profile.dist]` enables `lto = "fat"`, `codegen-units = 1`, and `panic = "abort"` for competition runs. Profile-Guided Optimization (PGO) via `-C profile-generate` on `practice_puzzles.csv` followed by `llvm-profdata merge` and `-C profile-use` provides a documented post-M7 tuning path for hot loops without complicating CI builds [2].
3. **`unsafe` Soundness Boundary:** Workspace `[workspace.lints.rust]` enforces `unsafe_code = "deny"`. Pure-Rust crates contain zero `unsafe` blocks; only CUDA device pointer/module boundaries inside `--features cuda` permit scoped `#[allow(unsafe_code)]` accompanied by explicit `SAFETY:` invariants.

### Verified Crate Matrix (`crates.io`, queried 2026-12-16)

All dependencies were verified against crates.io for stable versions, permissive licenses, and MSRV compatibility with `rustc 1.100.1` (`rust-version = "1.89"` baseline where supported):

| Crate | Version | License | MSRV | Architectural Role and Selection Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `hashbrown` | `0.17.2` | MIT OR Apache-2.0 | 1.85.0 | SwissTable flat maps for DAG GVN and L3-cached $F_2(P)$ frontiers. |
| `foldhash` | `0.2.0` | Zlib | 1.60 | Default low-overhead non-cryptographic hasher inside `hashbrown`. |
| `rapidhash` | `4.5.1` | MIT OR Apache-2.0 | 1.71.0 | Deterministic integer mixer for $F_2(P)$ lookup tables and Zobrist seeds. |
| `rayon` | `1.12.0` | MIT OR Apache-2.0 | 1.80 | Data-parallel batching and bounded worker pools. |
| `crossbeam-channel` | `0.5.17` | MIT OR Apache-2.0 | 1.60 | Bounded MPMC queues separating GPU, Heavy-CPU, Fast-CPU, and SQLite writer. |
| `smallvec` | `1.16.6` | MIT OR Apache-2.0 | none | Inline storage for factorizations, adjacency lists, and small divisor slices. |
| `bitvec` | `1.1.1` | MIT | 1.56 | Dynamic scheduled-node bitsets during Tier 1B/2A pebbling search. |
| `serde` / `serde_json` / `csv` | `1.0.230` / `1.0.157` / `1.4.0` | MIT OR Apache-2.0 / Unlicense OR MIT | 1.71 / 1.71 / 1.73 | RFC-4180 CSV I/O and JSON program parsing/serialization. |
| `clap` | `4.6.10` | MIT OR Apache-2.0 | 1.85 | `derive`-based CLI for `slpebble` and `slpebble-verify`. |
| `rusqlite` | `0.44.0` | MIT (SQLite: Public Domain) | 1.89.0 | `bundled` feature compiles SQLite via `gcc` with WAL support and zero host header deps. |
| `rkyv` / `zstd` | `0.8.18` / `0.14.5` | MIT / BSD-3-Clause | 1.81 / 1.64 | Zero-copy snapshot serialization and zstd compression for the Elite Archive. |
| `egg` | `0.11.0` | MIT | none | Bounded equality saturation with custom `Analysis` lattice enforcing legality [3]. |
| `num-bigint` / `num-traits` / `num-integer` | `0.5.1` / `0.2.19` / `0.1.47` | MIT OR Apache-2.0 | 1.60 / 1.60 / 1.31 | Permissively licensed arbitrary-precision fallback for exact de Weger integer LLL. |
| `microlp` / `pumpkin-solver` | `0.9.0` / `0.5.0` | Apache-2.0 / MIT OR Apache-2.0 | 1.86 / none | Pure-Rust MILP and Lazy Clause Generation (LCG) CP-SAT defaults with zero native build deps [4]. |
| `cpsat-rs` | `0.2.0` | Apache-2.0 | 1.88 | Feature-gated (`--features ortools`) FFI bindings to Google OR-Tools v9.15 CP-SAT via `ORTOOLS_PREFIX` [5]. |
| `cudarc` | `0.19.10` | MIT OR Apache-2.0 | none | Feature-gated (`--features cuda`) safe CUDA driver wrapper supporting CUDA 12.8/13.x PTX modules [6]. |
| `rand` / `rand_distr` / `rand_xoshiro` | `0.10.5` / `0.6.0` / `0.8.2` | MIT OR Apache-2.0 | 1.85 | Deterministic RNGs and Gamma sampling for Thompson bandit selection. |
| `tracing` / `tracing-subscriber` | `0.1.45` / `0.3.24` | MIT | 1.71.0 | Structured operational diagnostics across dispatcher workers. |
| `thiserror` / `anyhow` | `2.0.21` / `1.0.105` | MIT OR Apache-2.0 | 1.77 / 1.68 | Typed domain errors in library crates and contextual CLI error chains. |
| `proptest` / `criterion` | `1.12.0` / `0.8.2` | MIT OR Apache-2.0 | 1.88 / 1.86 | Property-based differential testing and statistical micro-benchmarking. |

### Native Solver and CUDA Integration Analysis

1. **OR-Tools Interop:** Both `cpsat-rs` (`0.2.0`, Apache-2.0) and `cp_sat` (`0.4.1`, Apache-2.0) require native Google OR-Tools C++ libraries (`ORTOOLS_PREFIX=/opt/ortools`) and `protoc` during build. Because `google/or-tools` release `v9.15` ships `or-tools_amd64_ubuntu-24.04_cpp_v9.15.6755.tar.gz`, Milestone 4 builds a clean `ubuntu:24.04` Docker image containing OR-Tools C++, Python 3.12 (`ortools`, `scipy`), and Rust `1.100.1`, while pure-Rust `microlp` and `pumpkin-solver` keep host builds completely self-contained. Isolating solvers behind an `ExactSolverBackend` trait also enables subprocess execution of `scripts/solve_exact.py` inside the OR-Tools container when native FFI linking is undesired.
2. **CUDA Interop:** `cudarc` (`0.19.10`) supports CUDA 11.4 through 13.4 with `dynamic-loading` and `nvrtc` or precompiled PTX via `nvcc` in `build.rs`. Precompiling `kernels/affine_scan.cu` to PTX via `nvcc` inside `docker/cuda-check.Dockerfile` (`nvidia/cuda:12.8.1-devel-ubuntu24.04`) gives direct control over `__umul64hi`, L2 cache hints, and warp-level primitives while keeping 98% of the workspace pure Rust.

## 5. Algorithmic Foundations and Literature Synthesis

1. **Bounded-Register SLP Synthesis and Black Pebbling:** Sethi and Ullman (1970) established optimal register-minimal ordering for expression trees [7], building on Ershov's numbering (1958) [8], while Cook and Sethi (1976) and Nordstrom (2013) surveyed PSPACE-completeness of general DAG black pebbling [9, 10]. Under Elf Calculator read-before-write semantics, every topological order induces an interval interference graph whose chromatic number equals maximum clique size by perfection of interval graphs [11]. Zero-spike dominance collapses all ready transitions with at least one dying operand without raising peak pressure. When true pebbling pressure exceeds 48, Briggs, Cooper, and Torczon (1992) rematerialization splits cheap long-lived constants (`1 = x/x`, `2 = 1+1`) across the bottleneck interval rather than spilling [12].
2. **Vector Addition-Subtraction Chains and Coprime Bases:** Yao (1976), Pippenger (1980), Olivos (1981), and Bos and Coster (1989) formalize multi-target addition and addition-subtraction chains where multiplication maps to vector addition, squaring to doubling, and exact division to dominated vector subtraction [13, 14, 15, 16]. Schonhage (1975) establishes entropy lower bounds on chain lengths [17]. To avoid splitting co-occurring prime factors prematurely, Bach, Driscoll, and Shallit (1993) and Bernstein (2005) compute the coarsest pairwise-coprime basis over $T \cup S_0$ via GCD factor refinement [18, 19].
3. **64-Bit Primality, Factorization, and Lattice Reduction:** Sinclair (2011) proved that seven Miller-Rabin bases $\{2, 325, 9375, 28178, 450775, 9780504, 1795265022\}$ deterministically decide primality for all $n < 2^{64}$ [20]. Pairing 64-bit Montgomery modular multiplication (Montgomery, 1985) [21] with Brent's cycle-finding Pollard-Rho variant using batched GCDs (Brent, 1980) [22] factors arbitrary $10^{18}$ integers in tens of microseconds. To uncover hidden linear dependencies and shared latent bases, Lenstra, Lenstra, and Lovasz (1982) LLL reduction [23] applied via Lagarias (1985) simultaneous Diophantine approximation [24] and de Weger (1987) exact integer arithmetic (`i128` fast path plus `BigInt` overflow fallback) [25] avoids floating-point Gram-Schmidt drift.
4. **Division by Invariant Divisors, Blocked Bloom Filters, and Affine MITM:** Granlund and Montgomery (1994) and Warren (2012) eliminate slow 64-bit integer division instructions using precomputed magic multipliers and shifts [26, 27], while Lemire, Kaser, and Kurz (2019) optimize direct remainder extraction [28]. Restricting numerators to $t \le 10^{18} < 2^{60}$ enables a branchless 60-bit `(magic: u64, shift: u8)` multiplier schedule with zero correction branches. Putze, Sanders, and Singler (2007) blocked Bloom filters restrict $k$ hash probes to a single 32-byte or 64-byte GPU L2 cache sector, limiting DRAM traffic on misses [29].
5. **Exact Steiner-DAG Optimization, LNS, E-Graphs, and Non-Stationary Bandits:** Tarjan (1972) SCC decomposition restricts cycle-prevention constraints to cyclic subgraphs [30], while Chu and Liu (1965) and Edmonds (1967) yield exact Minimum Spanning Arborescences for latent-hub routing [31, 32]. Large Neighborhood Search (Shaw, 1998; Pisinger and Ropke, 2010) [33, 34], Relaxation Induced Neighborhood Search (Danna, Rothberg, and Le Pape, 2005) [35], and equality saturation in `egg` (Willsey et al., 2021) [3] supply orthogonal structural exploration around exact CP-SAT hypergraph recombination. Finally, non-stationary compute scheduling across heterogeneous worker queues builds on discounted Gamma-Poisson Thompson Sampling (Russo et al., 2018; Raj and Kalyani, 2017; Trovo et al., 2020) [36, 37, 38] with lineage-novelty freshness resets and delayed provenance credit splitting.

## 6. Comparable Implementations and Pitfalls Avoided

- **`num-prime` and `addchain`:** Demonstrate clean table-driven small-prime wheels and Bos-Coster vector reduction, but target general integers rather than tight bounded-ceiling ($V \le 10^{18}$) multi-target DAG reuse with divisive overshoots; `slpebble-num` and `slpebble-construct` therefore implement specialized `V`-guarded variants.
- **`egg` (`v0.11.0`):** Standard `egg` rewrites assume unconstrained symbolic equality; wrapping every e-class in an `Option<u64>` `Analysis` lattice prevents illegal subtraction (`a <= b`), non-exact division, and `> value_limit` intermediate overshoots.
- **`pumpkin-solver` and `cpsat-rs`:** Isolating exact solving behind `ExactSolverBackend` prevents FFI lock-in while allowing clean swaps among pure-Rust LCG/MILP solvers, Python HiGHS/OR-Tools subprocesses, and native OR-Tools C++.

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
20. J. Sinclair, *Deterministic Bases for the Miller-Rabin Primality Test up to $2^{64}$*, 2011.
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
