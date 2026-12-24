# SLPebble

`SLPebble` is a Rust solver for **[Santa 2026 - The Elf Calculator](https://www.kaggle.com/competitions/santa-2026)**, synthesizing minimal-length bounded-register arithmetic straight-line programs over $\{+, -, \times, \div\}$ by decoupling canonical Static Single Assignment (SSA) Value-DAG discovery from read-before-write 48-register management.

Key components of the solver architecture include:

- **Decoupled SSA Value-DAG and Pebbling:** Fixed-point dead-code elimination, Zobrist hashing, pebbling-guarded common subexpression elimination, read-before-write black pebbling with zero-spike dominance reduction, linear-time interval graph coloring, `OrderEval` near-full register penalties, and bounded-backtracking Tier 2B rematerialization with general 1/2-op live recipes and delayed placement.
- **Algebraic Fingerprinting and Constructive Portfolio:** A five-signal Target Affinity Graph routing sub-clusters across exact IDA* and CP-SAT optimal certification, coprime-basis Vector Addition-Subtraction Chains (VASC), latent-hub Minimum Spanning Arborescences, multi-scale dictionary synthesis, heterogeneous co-synthesis, and a Backward Beam-Dictionary constructor (`beam_dict.rs`) searching dynamic 0/1-op dictionaries $D = V \cup E_1(V)$ via quotient-remainder splits, nearest-product sweeps, and Pollard-Rho divisor tails, augmented with GCD/smooth/LLL middle-layer hub pre-seeding (`extract_preseed_hubs`) and randomized diverse lineage generation (`generate_diverse_lineage`).
- **Factorization-Augmented CPU and CUDA Meet-in-the-Middle:** Depth 1 to 4 bidirectional MITM, 7-base deterministic Miller-Rabin and batched Brent Pollard-Rho factorization up to $10^{18}$, shared intermediate bridge harvesting, a 2D-grid 60-bit Granlund-Montgomery affine scanner with epoch-cached L2-resident Dual-Bloom filtering, and `(2,2)` lateral split plus Horner chain deep-rebuild engines (`--features cuda`, selectable `SLPEBBLE_CUDA_ARCH`).
- **Memetic LNS, Value-Set Triples Annealing, Min-Cut Crossover, and Exact Recombination:** Five large neighborhood search operators executed over non-descendant context, value-guarded `egg` equality saturation, register-aware unordered `{a, b, c}` value-set triple simulated annealing (`triwalk.rs`) with $O(\text{triples})$ BFS reachability, Bonoron `reg_cost` penalties (temporary 49 to 51 register excursions with bottleneck repair), and pluggable deep-rebuild hooks, polynomial-time Dinic min-$s$-$t$-cut lineage cone crossover (`mc_split.rs`), a diversity-preserving Elite Archive, and an exact Union Hypergraph Steiner-DAG solver with Bonoron bitset dominator/slack/core pruning, Tarjan SCC decomposition, lazy external-support cycle cuts, RINS, an $O(m)$ `AddCumulative` pebbling order oracle (`ops <= 96`), a persistent NDJSON OR-Tools worker (`scripts/solve_exact.py --worker`), and lazy pebbling no-good cuts.
- **Non-Stationary Adaptive Orchestration:** Tier A certified hard lower bounds, within-family 10th-percentile quantile calibration, a two-level per-queue/per-bucket discounted Gamma-Poisson Thompson sampling dispatcher (`OPERATOR_VERSION = 2`, 13 arms) with wall-second cost normalization, staleness exploration plus separate novelty reheating, explicit new-lineage budget separation (`--lineage-frac`), baseline-protected delayed provenance credit splitting, WAL-mode SQLite persistence, and zero-trust dual verification.

## Headline Results

| Benchmark | Reference Baseline | SLPebble Score | Net Saved | Reduction | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Competition set (`1,000` scored puzzles) | `1,490,379` | `153,782` | `1,336,597` | `89.68%` | Min `2`, med `153`, max `340`, max cell `4,789` B, peak `48` regs |
| Practice ablation (`200` labeled puzzles) | `253,063` | `31,619` | `221,444` | `87.51%` | Pre-seeded construct `31,865` + `triwalk` polish; `16 / 16` `tiny` optimal |

Across the 1,000 competition puzzles, certified Tier A hard lower bounds sum to `28,905` (with `5,669` across the 200 practice puzzles and within-family 10th-percentile calibration at `149,836.6` over the `31,619`-op upgraded practice archive; `720 / 1,000` scored puzzles lie above their calibrated floor). Full stage-by-stage ablations, micro-benchmarks, calibration diagnostics, and campaign telemetry appear in [docs/results.md](docs/results.md).

## Problem Formulation

For each of $1{,}000$ independent puzzles (`scored_0001` through `scored_1000`), a puzzle specifies positive integer starting values $S_0$, sorted distinct positive targets $T$, an intermediate ceiling $V \le 10^{18}$, and $R = 48$ registers indexed $0 \dots 47$. Initial values occupy registers $0 \dots \lvert S_0 \rvert - 1$, and all remaining registers begin undefined.

Each instruction `["op", i, j, d]` reads defined source registers $i$ and $j$ before writing destination $d$ (allowing $d \in \{i, j\}$ and repeated operands $i = j$) and must satisfy:

```math
1 \le \text{res} \le V, \qquad a - b > 0 \text{ for subtraction}, \qquad b \mid a \text{ for division}.
```

No transient value outside $[1, V]$ is permitted at any step. Every target $t \in T$ must appear in at least one register at initialization or after some instruction; subsequent overwrites do not remove coverage. A valid submission is a two-column UTF-8 CSV (`id,program`) using RFC-4180 escaping with at most $4{,}096$ instructions and at most $131{,}072$ UTF-8 bytes per serialized JSON cell, scored by total length $\sum_{p=1}^{1000} \lvert \text{program}_p \rvert$ with zero partial credit if any single instruction is invalid.

## Workspace Architecture

The workspace organizes five architectural layers across ten library and binary crates alongside a strictly isolated verification binary (`slpebble-verify`) sharing no solver code:

```mermaid
flowchart TD
    core["slpebble-core<br/>Layer 0: SSA Value-DAG, u128 ops, replay verifier"]
    pebble["slpebble-pebble<br/>Layer 0: RBW pebbling, rematerialization, coloring"]
    num["slpebble-num<br/>Layer 1/2: MR-7, Pollard-Rho, coprime basis, LLL"]
    mitm_cpu["slpebble-mitm-cpu<br/>Layer 2: F1/F2 frontiers, MITM Primitives A/B/D"]
    mitm_gpu["slpebble-mitm-gpu<br/>Layer 2: Reciprocal60, Bloom, feature-gated CUDA"]
    cpsat["slpebble-cpsat<br/>Layer 3: Union hypergraph, feature-gated OR-Tools"]
    construct["slpebble-construct<br/>Layer 1: Fingerprinter, Beam-Dict, Solvers A through E"]
    lns["slpebble-lns<br/>Layer 3: 5 LNS ops, egg e-graph, SA, Elite Archive"]
    store["slpebble-store<br/>Layer 0/4: SQLite WAL, rkyv and zstd, CSV export"]
    orch["slpebble-orchestrator<br/>Layer 4: slpebble CLI, Thompson bandit, bounds"]
    verify["slpebble-verify<br/>Standalone: anyhow, clap, csv, serde, serde_json"]

    pebble --> core
    num --> core
    mitm_cpu --> core
    mitm_cpu --> num
    mitm_gpu --> core
    mitm_gpu --> mitm_cpu
    store --> core
    cpsat --> core
    cpsat --> pebble
    cpsat --> num
    cpsat --> store
    construct --> core
    construct --> pebble
    construct --> num
    construct --> mitm_cpu
    construct --> mitm_gpu
    construct --> cpsat
    lns --> core
    lns --> pebble
    lns --> mitm_cpu
    lns --> cpsat
    lns --> store
    orch --> core
    orch --> pebble
    orch --> num
    orch --> mitm_cpu
    orch --> mitm_gpu
    orch --> construct
    orch --> cpsat
    orch --> lns
    orch --> store
```

## Quick Start

### Host Rust Build

`SLPebble` uses Rust 2024 edition (`rustc >= 1.89`, verified with `1.100.1`). Default host builds are pure Rust (plus bundled C SQLite and zstd) and require no external `cmake`, `libortools`, or CUDA installations:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo build --release --workspace
```

### Local Python Verification Environment

Host Python verification ([scripts/verify_submission.py](scripts/verify_submission.py)) depends solely on the Python standard library and runs inside a repository-local virtual environment (`.venv/`, excluded by `.gitignore`) with no external packages or requirements file:

```bash
python3 -m venv .venv
.venv/bin/python --version
```

### Containerized Native Toolchains

Optional native OR-Tools CP-SAT integration (`--features ortools`) and CUDA PTX compilation checks (`--features cuda`) are packaged in reproducible Docker containers so host system packages remain untouched:

- **OR-Tools CP-SAT and Python 3.12:** [docker/ortools.Dockerfile](docker/ortools.Dockerfile) provides Ubuntu 24.04, OR-Tools v9.15.6755 C++, Python 3.12 (`ortools`, `scipy`), and Rust `1.100.1`.
- **CUDA PTX Compile Verification:** [docker/cuda-check.Dockerfile](docker/cuda-check.Dockerfile) validates `nvcc --ptx` code generation (`kernels/affine_scan.cu`, `kernels/deep_rebuild.cu`, configurable via `SLPEBBLE_CUDA_ARCH`, default `compute_75`) and `--features cuda` compilation against `nvidia/cuda:12.8.1-devel-ubuntu24.04`. Live CUDA kernel execution requires a host with an NVIDIA GPU and driver.
- **Combined CUDA and OR-Tools Cluster Image:** [docker/cluster.Dockerfile](docker/cluster.Dockerfile) combines `nvidia/cuda:12.8.1-devel-ubuntu24.04`, OR-Tools `v9.15.6755`, Python 3.12 (`ortools`, `scipy`), and Rust `1.100.1` for unified `--features ortools,cuda` builds on GPU hosts.

See [docker/README.md](docker/README.md) for container build, test, and execution commands.

### CLI Workflow Reference

All subcommands operate idempotently against a WAL-mode SQLite archive (such as `submissions/slpebble.db`), enforcing replay verification and monotonic Best-Known-Program (`bkp`) promotion:

- `lift-baseline --puzzles <puzzles.csv> [--practice <practice_puzzles.csv>] --sample <sample_submission.csv> --db <db> [--export <submission.csv>]`: Lifts seed submissions into canonical Value-DAGs, runs Tier 1A pebbling, and initializes SQLite storage.
- `bench-practice --practice <practice_puzzles.csv> [--db <db>] [--seed <u64>] [--beam-restarts <usize>]`: Evaluates deterministic binary decomposition baselines, Backward Beam-Dictionary construction, and Layer 1 Solvers A through E across all 200 labeled practice puzzles.
- `construct --puzzles <puzzles.csv> --db <db> [--seed <u64>] [--beam-restarts <usize>] [--export <submission.csv>]`: Executes Layer 1 constructors (including Backward Beam-Dictionary search) across scored puzzles, retains top-6 elites per puzzle, and prunes stale bloated elites whenever promotions improve the frontier.
- `lns --db <db> [--practice] [--time-limit 0.6] [--recombine-time 0.4] [--backend <microlp|pumpkin|subprocess|ortools>] [--workers 8] [--seed 2026] [--export <submission.csv>]`: Runs three-wave memetic LNS bursts (`JointConeCut`, `HubPerturb`, `WindowOrderBeam`, value-guarded `egg` rewrites, `PruneAndSqueeze`), integrated `triwalk` annealing, `mc_split` crossover, and archive harvesting.
- `triwalk --db <db> [--practice] [--time-limit 0.8] [--workers 8] [--max-elites 8] [--seed 2026] [--p-up-start 0.02] [--p-up-end 0.0005] [--no-mc-split] [--no-deep-rebuild] [--cuda] [--no-reg-aware] [--max-overflow 3] [--lambda-reg 0.03] [--min-ops 0] [--export <submission.csv>]`: Runs register-aware unordered value-set triple simulated annealing (`triwalk`, guided by `reg_cost` with temporary `49..=51` register excursions and bottleneck repair), optional Dinic min-$s$-$t$-cut crossover (`mc_split`), and `(2,2)` lateral split plus Horner chain deep rebuild (cooldown-gated on CPU plateaus, unconditional with `--cuda` on NVIDIA hosts) over stored elites, reporting `< 150`-op and `>= 150`-op 48-register schedule feasibility rates, excursions, repairs, and Tier 2B rescues.
- `recombine --db <db> [--practice] [--backend <...>] [--time-limit 1.5] [--workers 4] [--solver-workers 2] [--max-elites 6] [--export <submission.csv>]`: Solves exact Union Hypergraph Steiner-DAG recombination over stored elites and mined bridges.
- `calibrate --db <db> [--model-out <calibration.json>] [--workers 8]`: Computes Tier A certified hard lower bounds and fits Tier B within-family 10th-percentile quantile floors (`tau = 0.10`) over practice BKPs without cross-family pooling.
- `run --db <db> [--hours <f64> | --seconds <f64>] [--lineage-frac 0.20] [--export-interval-secs 120.0] [worker/backend/verifier flags]`: Runs the two-level per-queue/per-bucket Thompson Sampling campaign (`FastCpu`, `HeavyCpu`, `Gpu`, 13 arms, `OPERATOR_VERSION = 2`) with explicit `FastCpu` new-lineage budget separation, single-writer WAL persistence, read-only background timer exports, periodic JSON telemetry, cancellation flags, and verified rolling exports.
- `export --db <db> --output <submission.csv> [--practice]`: Exports the current BKP partition atomically (`sync_all` + rename) to an RFC-4180 CSV file.
- `stats --db <db>`: Prints aggregate counts, instruction totals, certified lower bounds, cell byte maxima, and peak register usage.

### Zero-Trust Dual Verification

Every generated `submission.csv` is gated independently by both the standalone Rust verifier and the pure-Python arbitrary-precision verifier (which accepts `<puzzles>` and `<submission>` as positional arguments):

```bash
./target/release/slpebble-verify \
  --puzzles ../competition-data/puzzles.csv \
  --submission submissions/submission.csv

.venv/bin/python scripts/verify_submission.py \
  ../competition-data/puzzles.csv \
  submissions/submission.csv
```

### Extended Multi-Core and GPU Campaigns

For extended runs on multi-core servers or NVIDIA GPU hosts:

1. Build `slpebble` with native OR-Tools and CUDA support (`cargo build --release -p slpebble-orchestrator -p slpebble-verify --features ortools,cuda`), or use the OR-Tools container with `--gpus all` where supported.
2. Compute bounds and quantile weights once (`./target/release/slpebble calibrate --db submissions/slpebble.db --model-out submissions/calibration.json --workers 8`).
3. Launch `slpebble run` with `RUST_LOG=info,egg=warn` (suppressing noisy e-graph per-iteration logs), sizing `--fast-workers`, `--heavy-workers * --solver-workers`, and `--gpu-workers` to physical cores and memory:

```bash
RUST_LOG=info,egg=warn ./target/release/slpebble run \
  --db submissions/slpebble.db \
  --hours 24.0 \
  --fast-workers 16 \
  --heavy-workers 4 \
  --solver-workers 4 \
  --gpu-workers 1 \
  --backend ortools \
  --cuda \
  --lineage-frac 0.20 \
  --max-elites 12 \
  --export-interval-secs 120.0 \
  --puzzles ../competition-data/puzzles.csv \
  --export submissions/submission.csv \
  --telemetry submissions/telemetry.json \
  --stop-file submissions/STOP \
  --verify-bin ./target/release/slpebble-verify \
  --verify-python .venv/bin/python \
  --verify-script scripts/verify_submission.py
```

Creating `submissions/STOP` triggers graceful in-flight queue drain, final dual-verified CSV export, WAL truncation checkpointing, and exit. Any interrupted run resumes directly from persisted `bkp`, `elite_archive`, `hypergraph_bridges`, and `bandit_stats` tables.

### Competition Data Policy

Competition datasets (`puzzles.csv`, `practice_puzzles.csv`, `sample_submission.csv`), generated submissions, SQLite databases, `.venv/`, and container build outputs are excluded by `.gitignore` and kept strictly outside version control (for example, `../competition-data/` and `submissions/`).

## Documentation

- [docs/architecture.md](docs/architecture.md): Five-layer system specification, mathematical formulations, concurrency model, and safety invariants.
- [docs/research.md](docs/research.md): Host environment profile, dataset structural analysis, design trade-offs, crate evaluation, and academic bibliography.
- [docs/results.md](docs/results.md): Competition score progression, family-stratified practice ablations, micro-benchmarks, calibration metrics, crash-recovery checks, and campaign telemetry.
- [docker/README.md](docker/README.md): Containerized OR-Tools and CUDA build verification workflows.

## License

Copyright 2026 Emanuel Lázaro. Licensed under the [Apache License, Version 2.0](LICENSE).

## Citation

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff) (and available via GitHub's "Cite this repository" sidebar widget). If you use `SLPebble` in academic or benchmark work, please cite it as:

```bibtex
@software{silva_slpebble_2026,
  author       = {Silva, Emanuel L{\'a}zaro Cust{\'o}dio},
  title        = {{SLPebble}},
  version      = {0.1.0},
  year         = {2026},
  month        = dec,
  license      = {Apache-2.0},
  url          = {https://github.com/emanuellcs/slpebble}
}
```
