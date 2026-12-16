# SLPebble Development Roadmap

`SLPebble` is delivered across eight sequential milestones (`M0` through `M7`). Every milestone lands on its own feature branch, passes all verification gates, opens a Pull Request against `main` via `gh pr create`, passes CI, and merges cleanly via `gh pr merge --merge --delete-branch` before the next milestone starts.

```mermaid
flowchart LR
    M0["M0: PR #1\nBootstrap and Docs"] --> M1["M1: PR #2\nCore, Tier 1A, Verify"]
    M1 --> M2["M2: PR #3\nNum and CPU MITM"]
    M2 --> M3["M3: PR #4\nLayer 1 Constructors"]
    M3 --> M4["M4: PR #5\nCP-SAT, Tier 2, Docker OR-Tools"]
    M4 --> M5["M5: PR #6\nMemetic LNS and E-Graph"]
    M5 --> M6["M6: PR #7\nGPU MITM and Docker CUDA"]
    M6 --> M7["M7: PR #8\nBandit and Soak Launch"]
```

## Milestone 0: Bootstrap, Research, Architecture, and Roadmap (`PR #1`)

- **Branch:** `milestone-00-research-and-roadmap`
- **Scope:** Root workspace `Cargo.toml` (edition 2024, MSRV `1.89`, `license = "Apache-2.0"`, `unsafe_code = "deny"`), `LICENSE`, `rustfmt.toml`, `requirements.txt`, `.gitignore`, `.github/workflows/ci.yml`, `.venv/`, 11 compiling crate skeletons under `crates/slpebble-*`, `README.md`, `docs/research.md`, `docs/architecture.md`, and `docs/roadmap.md`.
- **Prerequisites:** Host hardware/toolchain inspection, full analysis of `slpebble-plan-docs` and dataset statistics, crates.io verification.
- **Deliverables and Invariants:** Strictly acyclic crate dependencies; zero tracked competition CSVs, DBs, or `.venv/`; zero em dashes or decorative banners; pure ASCII across non-Markdown sources.
- **Acceptance Criteria and Verification:**
  ```bash
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  ```
- **Risks and Fallbacks:** Cargo workspace warnings on unused future dependencies are kept non-fatal; external crates enter individual crate manifests only when used in M1+.
- **QA Deliverables:** Updated `implementation_plan.md` artifact, CI workflow green on GitHub Actions.

## Milestone 1: Trusted Core, Tier 1A Pebbling, Storage, and Dual Verifiers (`PR #2`)

- **Branch:** `milestone-01-core-and-pebble`
- **Scope:** `crates/slpebble-core`, `crates/slpebble-pebble` (Tier 1A + coloring + `canonicalize_pebble_safe`), `crates/slpebble-store`, `crates/slpebble-verify`, `scripts/verify_submission.py`, and initial `slpebble` CLI (`lift-baseline`, `export`, `stats`).
- **Prerequisites:** Milestone 0 merged to `main`.
- **Deliverables and Invariants:**
  - Overflow-free `u128` `checked_apply` enforcing positivity, exact divisibility, and `<= value_limit`, plus tight-headroom diagnostics on `Puzzle`.
  - Arena `ValueDag` with multi-instance spill mode, `canonicalize()`, and `canonicalize_with_guard()` protecting both GVN/CSE merges and root-dominance replacements against $> 48$-register spills.
  - Program-to-DAG lifter (`lift_program_to_dag`), Tier 1A 6-rule dominance-collapsed pebbling using distinct-consumer `rem_uses`, and min-heap byte-aware register coloring.
  - SQLite WAL persistence with `rkyv` + `zstd` snapshots and atomic monotonic BKP promotion.
  - Independent `slpebble-verify` (zero `slpebble-*` dependencies) and stdlib-only `.venv/bin/python scripts/verify_submission.py`.
- **Acceptance Criteria and Verification:**
  - Ring 1 adversarial boundary tests (near-$10^{18}$ products, exact `value_limit` vs `+1`, transient overshoot, `a - a`, `a < b`, non-exact div, `x / x`, `x + x`, duplicate `starting_values`, pre-covered targets, RBW self-overwrites, 47 vs 48 live sink target, multi-instance CSE guard, 4,096 ops / 131,072 bytes, CSV quote escaping).
  - Ring 2 `proptest` DAG canonicalization + Tier 1A pebbling semantic equivalence.
  - Ring 3 `criterion` Tier 1A benchmark on a 300-node DAG (`< 50 us` target).
  - `example_0001` passes; all 1,000 `sample_submission.csv` programs lift, canonicalize, re-allocate $\le 48$ registers, export to `submissions/submission.csv`, pass both independent verifiers, and achieve score $\le 1{,}490{,}379$.
- **Risks and Fallbacks:** If GCC 16 flags `rusqlite` bundled SQLite warnings, keep crate-level build flags isolated; if `rkyv 0.8` requires `bytecheck` derive adjustments, align in `slpebble-store`.
- **QA Deliverables:** Exact lifted baseline score delta and Tier 1A micro-benchmark latency recorded in PR #2.

## Milestone 2: Number Theory and CPU Factorization-Augmented MITM (`PR #3`)

- **Branch:** `milestone-02-num-and-mitm-cpu`
- **Scope:** `crates/slpebble-num`, `crates/slpebble-mitm-cpu`.
- **Prerequisites:** Milestone 1 merged to `main`.
- **Deliverables and Invariants:**
  - 64-bit Montgomery multiplication, trial division to 97, deterministic 7-base Miller-Rabin (reducing bases modulo `n`), batched-GCD Brent Pollard-Rho, `isqrt`/`icbrt`, pruned divisor enumerator, Bernstein coprime basis, continued fractions, and pure-Rust exact de Weger integer LLL (`i128` fast path + `num-bigint` fallback).
  - Zero-allocation `FrontierScratch`, $F_1(P)$ and $F_2(P)$ builders with `parent_f1_idx` shared-root detection, 64-bucket `ScaleHistogram`, `BatchSynthesisResult`, Primitives A (Depth 1 to 4), B (factorizing $t$ and legal $B_1(t, P)$ with tight-`value_limit` early breaks), and D (multi-target bridge harvesting).
- **Acceptance Criteria and Verification:**
  - Unit tests covering Carmichael numbers, strong pseudoprimes, primes/semiprimes near $10^{18}$, `u64::MAX`, coprime basis invariants, and LLL Lovasz conditions.
  - Differential test showing 100% agreement between Primitives A+B and a brute-force Depth 1 to 4 oracle on synthetic puzzles, with every path verified by `slpebble-core`.
  - `criterion` benchmarks for 1,000 random 60-bit semiprimes (`< 50 ms` single-thread target) and $F_1 + F_2$ build at $|P| = 44$ (`< 15 ms` single-thread target).
- **Risks and Fallbacks:** Wide divisor lattices (`> 2,048` divisors) trigger balanced-first pruning around $\sqrt{N}$ to prevent latency spikes.
- **QA Deliverables:** Criterion factorizer and frontier build throughput tables in PR #3.

## Milestone 3: Algebraic Fingerprinter and Layer 1 Constructors (`PR #4`)

- **Branch:** `milestone-03-layer1-constructors`
- **Scope:** `crates/slpebble-construct`, plus `construct` and `bench-practice` CLI subcommands in `slpebble-orchestrator`.
- **Prerequisites:** Milestone 2 merged to `main`.
- **Deliverables and Invariants:**
  - 5-signal Algebraic Fingerprinter, `TargetAffinityGraph`, sub-cluster partitioner, and deterministic binary-decomposition reference constructor (providing a uniform baseline on `practice_puzzles.csv`).
  - Solver A (`tiny` IDA* optimality certifier), Solver B (`multiplicative` coprime basis contraction + super-atoms + joint factory + V-guarded VASC + impure wrappers), Solver C (`shared` 4-probe latent hubs + Chu-Liu/Edmonds MSA + pool-aware beam decoding), Solver D (`independent` anti-collision multi-scale dictionary with 5 to 8 scratch slots + entropy-preserving eviction + multi-budget sweep $K \in \{4, 10, 16, 22, 28\}$), and Solver E (`mixed` 3-phase co-synthesis).
  - Tight-headroom guards skipping illegal divisive overshoots whenever $2u > V$ or $z > V$.
- **Acceptance Criteria and Verification:**
  - Run `bench-practice` across all 200 `practice_puzzles.csv` puzzles emitting a 5-family x 3-tier scorecard (vs `lower_bound` and deterministic binary baseline).
  - Certify exact global optimality on all tractable `tiny` instances (16/16).
  - Construct all 1,000 `puzzles.csv` rows, export `submissions/submission.csv`, pass dual verification, and achieve major score reduction below `1,490,379`.
- **Risks and Fallbacks:** Any constructor failing 48-register pebbling on an edge case falls back safely to the verified baseline constructor before portfolio emission.
- **QA Deliverables:** Full 5-family practice scorecard and scored total reported in PR #4.

## Milestone 4: Exact Recombiner, Tier 2 Pebbling, and Docker OR-Tools (`PR #5`)

- **Branch:** `milestone-04-exact-recombiner-and-pebble-tier2`
- **Scope:** `crates/slpebble-pebble` (Tier 1B, Tier 2A `ExactOrderOracle`, Tier 2B rematerialization), `crates/slpebble-cpsat`, `docker/ortools.Dockerfile`, `docker/requirements-ortools.txt`, `docker/compose.yaml`, `docker/README.md`, `scripts/solve_exact.py`, and wiring into Solvers A and B.
- **Prerequisites:** Milestone 3 merged to `main`.
- **Deliverables and Invariants:**
  - Union Hypergraph builder with cross-candidate additive, exact multiplicative/divisive (`({v, d}, Div -> v/d)` and `({v, v/d}, Div -> d)`), and 1-node bridge mining, reachability, and root-dominance pruning.
  - `ExactSolverBackend` supporting pure-Rust `MicrolpBackend` + `PumpkinBackend`, containerized Python 3.12 `SubprocessBackend` (`ortools`/`scipy`), and `--features ortools` native `cpsat-rs`.
  - Aggregated operand-support constraints, Tarjan SCC rank constraints ($2 \le |C| \le 150$) and lazy external-support cuts ($|C| > 150$), lazy 48-register pebbling + Tier 2B rematerialization + bottleneck antichain/edge-signature cuts, RINS consensus fixing, and overlapping target-cluster scaling.
  - Reproducible `docker/ortools.Dockerfile` (`ubuntu:24.04`, Python 3.12 venv, OR-Tools v9.15 C++, Rust `1.100.1`).
- **Acceptance Criteria and Verification:**
  - Theorem 2 brute-force exact pebbling audit on small random DAGs ($N \le 14$); Tier 2B synthetic $> 48$-pebble split tests; dense floating-cycle stress tests (zero cycles leaked).
  - Host: `cargo test --workspace` and `clippy -D warnings` pass cleanly under default pure-Rust backends.
  - Docker: `cargo test -p slpebble-cpsat --features ortools --release` passes inside `docker/ortools.Dockerfile`; recombining M3 multi-seed portfolios beats best single seed on non-tiny practice puzzles (target $\ge 60\%$, exact rate logged per family); updated scored submission passes dual verification.
- **Risks and Fallbacks:** If a large hypergraph exceeds pure-Rust MILP memory/time bounds on host, `SubprocessBackend` or Dockerized OR-Tools runs inside `docker/ortools.Dockerfile` with bounded workers and explicit timeouts.
- **QA Deliverables:** Containerized OR-Tools test output, recombination win-rate ablation table, and dual-verified scored score in PR #5.

## Milestone 5: Memetic LNS Engine and Elite Diversity Archive (`PR #6`)

- **Branch:** `milestone-05-lns-and-memetic`
- **Scope:** `crates/slpebble-lns`.
- **Prerequisites:** Milestone 4 merged to `main`.
- **Deliverables and Invariants:**
  - `EliteArchive` (capacity 60 to 150, Jaccard novelty $< 0.75$ or strictly better per-target cone cost) and immutable `Arc<ArchiveSnapshot>` isolation.
  - All 5 LNS operators operating over full non-descendant context $I(K) = \mathcal{V} \setminus \text{Desc}(K)$: Joint Multi-Cone Cut, Hub Perturbation & Suffix Rebuild, Sliding-Window Target-Order Beam Search, Bounded Value-Guarded `egg` E-Graph Rewrites (`Option<u64>` lattice), and Dead-Weight Pruning / Register-Pressure Squeeze.
  - Simulated Annealing plateau walker with structural health potential $\Phi(G)$ and 3-wave closed-loop memetic runner enforcing `canonicalize_pebble_safe`.
- **Acceptance Criteria and Verification:**
  - `proptest` verifying legality and acyclicity across all 5 operators; explicit tests confirming `egg` rejects illegal negative, non-exact, and `> value_limit` rewrites and preserves multi-instance register splits.
  - Fixed-seed practice ablation demonstrating monotonic improvement across all 4 non-tiny families and positive LNS + recombiner synergy; updated scored submission dual-verified.
- **Risks and Fallbacks:** Cap `egg` e-node/iteration counts (`<= 2,000` nodes, `<= 5` iterations) to prevent exponential blowups on associative/distributive expansions.
- **QA Deliverables:** 5-family practice ablation table comparing M3, M4, and M5 in PR #6.

## Milestone 6: GPU Cofactor Engine and Docker CUDA Compile Check (`PR #7`)

- **Branch:** `milestone-06-mitm-gpu`
- **Scope:** `crates/slpebble-mitm-gpu`, `docker/cuda-check.Dockerfile`, updates to `docker/compose.yaml`, `docker/README.md`, and wiring `AffineScanner` into Solver D and Hub Perturbation.
- **Prerequisites:** Milestone 5 merged to `main`.
- **Deliverables and Invariants:**
  - Unconditionally compiled `Reciprocal60` (exact branchless 60-bit Granlund-Montgomery division), 32/64-byte sector-aligned `BlockedBloomFilter`, scale-stratified $F_3^{\text{hot}}(P)$, and exact CPU reference `AffineScanner` enforcing strict ceiling guard $u - r \le V - t$ and mandatory CPU `checked_apply` verification.
  - Feature-gated `--features cuda`: `kernels/affine_scan.cu` (Stage-1 Bloom sieve + Stage-2 warp-cooperative escalation), `build.rs` (`nvcc --ptx`), and `cudarc` persistent device pools.
  - Reproducible `docker/cuda-check.Dockerfile` (`nvidia/cuda:12.8.1-devel-ubuntu24.04` + Rust `1.100.1`).
- **Acceptance Criteria and Verification:**
  - Exhaustive `Reciprocal60` boundary tests; Bloom FPR $< 5 \times 10^{-4}$; 10,000 random `(t, u)` parity tests; 50 random pool differential tests against brute-force affine scan; `criterion` CPU affine scanner benchmark.
  - Docker: `docker build` of `cuda-check.Dockerfile` plus `cargo check -p slpebble-mitm-gpu --features cuda` and `cargo clippy -p slpebble-mitm-gpu --features cuda --all-targets -- -D warnings` pass cleanly inside the container, explicitly documenting that GPU runtime execution requires an NVIDIA GPU host.
- **Risks and Fallbacks:** On CPU-only hosts, bounded $F_3^{\text{hot}}$ slices execute via the deterministic CPU reference scanner behind `AffineScanner`.
- **QA Deliverables:** Reciprocal proof test results, CPU benchmark throughput, and Docker CUDA PTX build verification log in PR #7.

## Milestone 7: Lower Bounds, Calibration, and Adaptive Bandit Orchestrator (`PR #8`)

- **Branch:** `milestone-07-orchestrator-and-campaign`
- **Scope:** `crates/slpebble-orchestrator`, `README.md` CLI/campaign updates, `docs/results.md`, and final `walkthrough.md` artifact.
- **Prerequisites:** Milestone 6 merged to `main`.
- **Deliverables and Invariants:**
  - Tier A certified hard lower bounds and Tier B cluster-additive achievable floors.
  - Pure-Rust within-family regularized 10th-percentile quantile regression calibrator and operator-family prior matrix $A_{f,m}$ (zero reliance on practice-set marginal proportions).
  - Non-stationary discounted Gamma-Poisson Thompson Sampler (`Gamma::new(alpha, 1.0 / beta)`), lineage-novelty freshness reheating, precondition gating, 50/50 delayed provenance credit splitting, and global operator-version reset.
  - 3-queue heterogeneous dispatcher (GPU, Heavy-CPU, Fast-CPU), single SQLite WAL writer, structured `tracing` telemetry + JSON snapshot, graceful shutdown, and rolling dual-verified atomic `submission.csv` export.
- **Acceptance Criteria and Verification:**
  - Unit/property tests for lower-bound admissibility, Gamma parameterization, credit splitting, and preconditions.
  - Bounded ~10-minute full-fleet soak test across all 1,000 scored puzzles confirming zero crashes, healthy archive diversity, and monotonic score reduction.
  - Simulated `SIGKILL` crash-and-resume test verifying zero SQLite corruption and zero lost BKP/bandit state.
  - Final rolling `submissions/submission.csv` passes both `./target/release/slpebble-verify` and `.venv/bin/python scripts/verify_submission.py`.
- **Risks and Fallbacks:** Bound concurrent memory-heavy solver threads (`--heavy-workers`) to prevent 15 GiB host memory pressure during soak runs, while exposing tunable CLI flags (`--hours`, `--heavy-workers`, `--fast-workers`, `--gpu-workers`) for multi-day cloud/GPU campaigns.
- **QA Deliverables:** Complete `docs/results.md` scorecard across all milestones, soak-test telemetry summary, `SIGKILL` recovery verification, and final dual-verified submission report in PR #8.
