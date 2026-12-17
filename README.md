# SLPebble

`SLPebble` is a Rust workspace solver for **Santa 2026 - The Elf Calculator**, formulating minimum-length bounded-register arithmetic straight-line program (SLP) synthesis over $\{+, -, \times, \div\}$ as Value-DAG discovery paired with read-before-write black pebbling and exact Steiner-DAG recombination.

## Problem Specification

For each of $1{,}000$ independent puzzles (`scored_0001` through `scored_1000`), an input specifies starting positive integers $S_0$, sorted target integers $T$, an intermediate ceiling $V \le 10^{18}$, and $R = 48$ registers indexed $0 \dots 47$. Initial values occupy registers $0 \dots |S_0|-1$, and all other registers begin undefined. Each instruction `["op", i, j, d]` reads defined registers $i$ and $j$ before writing destination $d$ (allowing $d \in \{i, j\}$ and $i = j$) subject to:

$$
1 \le \text{res} \le V, \qquad a - b > 0 \text{ for subtraction}, \qquad b \mid a \text{ for division}.
$$

Every target $t \in T$ must appear in some register at least once (at initialization or after an instruction). A submission is a two-column UTF-8 CSV (`id,program`) using RFC-4180 quoting with at most $4{,}096$ instructions and $131{,}072$ UTF-8 bytes per JSON cell, scored by total length $\sum_{p=1}^{1000} |\text{program}_p|$ with zero partial credit if any instruction is illegal.

## Workspace Architecture

`SLPebble` separates five architectural layers across 10 core crates plus an independent, zero-shared-code verifier (`slpebble-verify`):

```mermaid
flowchart TD
    core["slpebble-core (L0: SSA Value-DAG, u128 ops, replay verifier)"]
    pebble["slpebble-pebble (L0: RBW pebbling, rematerialization, coloring)"]
    num["slpebble-num (L1/L2: MR-7, Pollard-Rho, coprime basis, LLL)"]
    mitm_cpu["slpebble-mitm-cpu (L2: F1/F2 frontiers, MITM A/B/D)"]
    mitm_gpu["slpebble-mitm-gpu (L2: Reciprocal60, Bloom, --features cuda)"]
    cpsat["slpebble-cpsat (L3/L0/L1: Union hypergraph, --features ortools)"]
    construct["slpebble-construct (L1: Fingerprinter, Solvers A-E)"]
    lns["slpebble-lns (L3: 5 LNS ops, egg e-graph, SA, Elite Archive)"]
    store["slpebble-store (L0/L4: SQLite WAL, rkyv+zstd, CSV export)"]
    orch["slpebble-orchestrator (L4: slpebble CLI, Thompson bandit)"]
    verify["slpebble-verify (Standalone: csv + serde_json only)"]

    pebble --> core
    num --> core
    mitm_cpu --> core
    mitm_cpu --> num
    mitm_gpu --> core
    mitm_gpu --> mitm_cpu
    cpsat --> core
    cpsat --> pebble
    cpsat --> num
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
    store --> core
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

## Build, Environment, and Verification

### Rust Toolchain (Default Host Build)

Requires Rust 2024 edition (`rustc >= 1.89`, tested on `1.100.1`). Default builds run in pure Rust plus bundled SQLite/zstd without requiring `cmake`, `libortools`, or CUDA:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release --workspace
```

### Python Virtual Environment Policy

Host Python scripts run strictly from a repository-local virtual environment (`.venv/`, excluded by `.gitignore`) using the Python standard library only (`requirements.txt`):

```bash
python3 -m venv .venv
.venv/bin/python -m pip --version
```

### Containerized Toolchains (Docker)

To keep the host environment reproducible and free of global packages, missing native solvers, alternate Python versions (`3.12`), and CUDA compilation checks run in Docker containers:

- **OR-Tools CP-SAT and Python 3.12 (`--features ortools`, added in Milestone 4):** `docker/ortools.Dockerfile` packages Ubuntu 24.04, Python 3.12, `ortools`, `scipy`, OR-Tools v9.15 C++ binaries, and the Rust toolchain.
- **CUDA PTX Compile Verification (`--features cuda`, added in Milestone 6):** `docker/cuda-check.Dockerfile` validates `nvcc` PTX code generation and `cargo check -p slpebble-mitm-gpu --features cuda` against `nvidia/cuda:12.8.1-devel-ubuntu24.04`; GPU kernel execution targets CUDA-capable NVIDIA hosts.

### CLI Subcommands and Workflow

All solver stages operate idempotently against a single SQLite WAL archive (`submissions/slpebble.db`) where Best-Known-Program (`bkp`) promotion enforces monotonic length improvement and strict verification:

- `lift-baseline --puzzles <puzzles.csv> --practice <practice_puzzles.csv> --sample <sample_submission.csv> --db <db> [--export <submission.csv>]`: Lifts initial baselines into SSA Value-DAGs, runs guarded canonicalization and Tier 1A pebbling, and initializes SQLite tables.
- `bench-practice --practice <practice_puzzles.csv> [--db <db>]`: Evaluates deterministic binary baselines and Layer 1 Solvers A through E across all 200 labeled practice puzzles.
- `construct --puzzles <puzzles.csv> --db <db> [--export <submission.csv>]`: Runs Layer 1 constructors across all 1,000 scored puzzles and seeds diverse elites.
- `lns --db <db> [--practice] [--time-limit 0.6] [--recombine-time 0.4] [--backend <microlp|pumpkin|subprocess|ortools>] [--workers 8]`: Executes 3-wave memetic LNS bursts (`JointConeCut`, `HubPerturb`, `WindowOrderBeam`, value-guarded `egg` rewrites, `PruneAndSqueeze`) plus archive harvesting.
- `recombine --db <db> [--practice] [--backend <...>] [--time-limit 1.5] [--max-elites 6]`: Runs standalone Union Hypergraph Steiner-DAG exact recombination over `elite_archive` and mined bridges.
- `calibrate --db <db> [--model-out <calibration.json>] [--workers 8]`: Computes Tier A certified hard lower bounds (`hard_lb`) and fits Tier B within-family 10th-percentile quantile floors (`ach_floor`) over practice BKPs without pooling marginal family proportions.
- `run --db <db> [--hours <f64> | --seconds <f64>] [queue/verifier options]`: Launches the continuous 3-queue Thompson Sampling orchestrator (`FastCpu`, `HeavyCpu`, `Gpu`) with novelty reheating, 50/50 delayed provenance credit assignment, single-writer WAL persistence, periodic JSON telemetry, and verified rolling CSV exports.
- `export --db <db> --output <submission.csv> [--practice]` and `stats --db <db>`: Export current BKPs atomically or inspect partition metrics.

### Zero-Trust Dual Submission Verification

Every generated `submission.csv` must pass both independent verifiers before acceptance:

```bash
./target/release/slpebble-verify \
  --puzzles ../competition-data/puzzles.csv \
  --submission submissions/submission.csv

.venv/bin/python scripts/verify_submission.py \
  ../competition-data/puzzles.csv \
  submissions/submission.csv
```

### Multi-Day Cloud and GPU Campaign Execution

For extended campaigns on multi-core servers or NVIDIA GPU hosts:

1. Build with both native OR-Tools CP-SAT and CUDA support on the GPU host (`cargo build --release -p slpebble-orchestrator -p slpebble-verify --features ortools,cuda`) or inside Docker with `--gpus all`.
2. Ensure Tier A/B bounds are initialized once (`slpebble calibrate --db submissions/slpebble.db --model-out submissions/calibration.json`).
3. Launch a bounded or multi-hour run sizing `--fast-workers`, `--heavy-workers * --solver-workers`, and `--gpu-workers` to physical cores and RAM, enabling `--cuda` on GPU hosts:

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
  --max-elites 12 \
  --export-every-saved 10 \
  --puzzles ../competition-data/puzzles.csv \
  --export submissions/submission.csv \
  --telemetry submissions/telemetry.json \
  --stop-file submissions/STOP \
  --verify-bin ./target/release/slpebble-verify \
  --verify-python .venv/bin/python \
  --verify-script scripts/verify_submission.py
```

Creating `submissions/STOP` triggers clean queue drain, final dual-verified export, `PRAGMA wal_checkpoint(TRUNCATE)`, and exit; interrupted runs resume seamlessly from persisted `bkp`, `elite_archive`, `hypergraph_bridges`, and `bandit_stats` rows in SQLite.

### Competition Data Security

Because this repository is public, all competition CSVs (`puzzles.csv`, `practice_puzzles.csv`, `sample_submission.csv`), generated submissions, and SQLite databases are strictly `.gitignore`d and must reside outside version control (for example, in `../competition-data/` or `submissions/`).

## Documentation

- [docs/research.md](docs/research.md): Host profiling, crate validation, algorithmic literature review, and specification reconciliation.
- [docs/architecture.md](docs/architecture.md): Mathematical formulations, Layer 0 through Layer 4 design contracts, concurrency model, and invariance boundaries.
- [docs/roadmap.md](docs/roadmap.md): Phased 8-milestone execution plan (`M0` through `M7`), exit gates, and risk mitigations.
- [docs/results.md](docs/results.md): Verified M0 through M7 score progression, family-stratified practice ablations, micro-benchmarks, crash-recovery checks, and 600s full-fleet soak results.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
