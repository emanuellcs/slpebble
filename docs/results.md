# Empirical Evaluation and Verification Ledger

This document reports verified score progression, family-stratified practice ablations, `criterion` micro-benchmarks, containerized native solver and CUDA compile checks, calibration diagnostics, crash-recovery tests, and bounded full-fleet campaign telemetry on the reference host (Fedora Linux 45, Intel Core i7-1355U 10C/12T, 15 GiB RAM, `rustc 1.100.1`).

## 1. Scored Competition Progression (`puzzles.csv`, 1,000 Puzzles)

The total competition score is $`\sum_{p=1}^{1000} \lvert \text{program}_p \rvert`$ under exact 48-register read-before-write semantics and $1 \le v \le V \le 10^{18}$.

| Pipeline Stage | Total Ops | Cumulative Saved | Reduction | Min | Median | Max | Max Cell Bytes | Dual Verification |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Sample baseline (`sample_submission.csv`) | 1,490,379 | 0 | 0.00% | 3 | 1,596 | 2,873 | 34,477 | Rust + Python pass |
| Layer 0 DAG lift and Tier 1A pebbling | 1,235,814 | 254,565 | 17.08% | 2 | 1,281 | 2,621 | 32,198 | Rust + Python pass |
| Layer 1 constructive portfolio | 519,483 | 970,896 | 65.14% | 2 | 288 | 2,060 | 28,566 | Rust + Python pass |
| Exact Steiner-DAG recombination | 497,542 | 992,837 | 66.62% | 2 | 288 | 2,049 | 28,302 | Rust + Python pass |
| Memetic LNS and OR-Tools recombination | 469,779 | 1,020,600 | 68.48% | 2 | 274 | 2,014 | 27,842 | Rust + Python pass |
| Layer 4 adaptive bandit (600 s run) | **459,923** | **1,030,456** | **69.14%** | **2** | **274** | **1,985** | **27,544** | Rust + Python pass |

## 2. Family-Stratified Practice Evaluation (`practice_puzzles.csv`, 200 Puzzles)

Controlled fixed-seed evaluations (`--seed 2026` during LNS) across all five labeled puzzle families and three difficulty tiers:

| Family | Tier | Count | Construct LB | Binary Baseline | Layer 1 Construct | Exact Recombination | LNS Only (Arm A) | LNS + OR-Tools (Arm B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | `hard` | 42 | 1,274 | 86,465 | 49,214 | 46,527 | 45,100 | 44,733 |
| `independent` | `medium` | 3 | 33 | 1,276 | 306 | 278 | 244 | 239 |
| `mixed` | `hard` | 44 | 1,315 | 74,359 | 42,757 | 38,982 | 36,289 | 35,696 |
| `mixed` | `medium` | 4 | 41 | 882 | 215 | 201 | 169 | 165 |
| `multiplicative` | `hard` | 38 | 1,138 | 30,063 | 7,097 | 6,385 | 5,813 | 5,811 |
| `multiplicative` | `medium` | 2 | 23 | 310 | 70 | 65 | 58 | 58 |
| `shared` | `hard` | 46 | 1,378 | 58,712 | 19,005 | 17,547 | 16,422 | 16,223 |
| `shared` | `medium` | 5 | 50 | 926 | 189 | 171 | 146 | 143 |
| `tiny` | `easy` | 16 | 36 | 70 | 50 | 50 | 50 | 50 |
| **Total** | **All** | **200** | **5,288** | **253,063** | **118,903** | **110,206** | **104,291** | **103,118** |

Observations across practice ablations:

- Solver A certified exact global optimality on `16 / 16` `tiny` instances (`max_peak = 3`).
- Over the `118,903`-instruction constructive archive, OR-Tools Steiner recombination achieved `125 / 184` (`67.93%`) non-tiny wins in `62.60 s`.
- Starting from a recombined practice archive at `110,199` instructions under `--seed 2026`, LNS + OR-Tools (`Arm B`: `103,118`) saved `7,081` instructions overall and `1,173` beyond LNS alone (`Arm A`: `104,291`), improving monotonically in every non-tiny `(family, tier)` cell. The retained persistent practice partition stands at `103,535` instructions (`5,479` Tier A calibrated `hard_lb`, `max_peak = 48`).

## 3. Micro-Benchmarks (`criterion`)

| Crate | Benchmark | Median (95% CI) | Target / Scope |
| :--- | :--- | :--- | :--- |
| `slpebble-pebble` | `tier1a_schedule_300_ops` | `27.541 us` (`[27.368 us, 27.740 us]`) | Under `50 us` target (300-node DAG) |
| `slpebble-num` | `factor_1000_semiprimes_near_1e18` | `280.38 ms` (`[278.74 ms, 282.11 ms]`) | Balanced `30x30`-bit semiprimes near $10^{18}$ |
| `slpebble-num` | `factor_1000_random_60bit` | `17.738 ms` (`[17.649 ms, 17.832 ms]`) | Uniform 60-bit (`[2.5e17, 1e18]`) |
| `slpebble-mitm-cpu` | `build_frontiers_p44` | `4.9863 ms` (`[4.9688 ms, 5.0000 ms]`) | Under `15 ms` target ($\lvert P \rvert = 44$) |
| `slpebble-mitm-cpu` | `fast_repair_depth3_hit` | `2.2837 us` (`[2.2651 us, 2.3089 us]`) | Depth-3 path synthesis hit |
| `slpebble-mitm-cpu` | `fast_repair_miss_60bit` | `456.56 us` (`[453.72 us, 459.84 us]`) | Exhaustive 60-bit miss scan |
| `slpebble-mitm-gpu` | `cpu_affine_scan_u1024_f2_64k_t32` | `2.3164 ms` (`[2.2954 ms, 2.3368 ms]`) | 1,024 divisors, 64k `F2`, 32 targets |

All benchmark suites (`cargo bench --workspace -- --test`) compile and pass cleanly.

## 4. Containerized Native Verification (OR-Tools and CUDA)

- **OR-Tools C++ and Python 3.12 (`docker/ortools.Dockerfile`):**
  - `cargo test -p slpebble-cpsat --features ortools --release`: `10 passed, 0 failed`, `cargo clippy -p slpebble-cpsat --features ortools --all-targets -- -D warnings`: exit 0.
  - `cargo build --release -p slpebble-orchestrator --features ortools -p slpebble-verify`: exit 0.
  - `/opt/venv/bin/python /workspace/scripts/solve_exact.py`: verified stdin/stdout JSON CP-SAT solve (`status: Optimal`).
- **CUDA PTX Compilation and Lint (`docker/cuda-check.Dockerfile`, CUDA 12.8.1, `nvcc` V12.8.93, Rust `1.100.1`):**
  - `cargo check -p slpebble-mitm-gpu --features cuda`: exit 0 (`build.rs` compiles `kernels/affine_scan.cu` to PTX via `nvcc --ptx -O3 -arch=compute_75`).
  - `cargo clippy -p slpebble-mitm-gpu --features cuda --all-targets -- -D warnings`: exit 0.
  - `cargo check -p slpebble-orchestrator --features cuda`: exit 0.
  - Live CUDA kernel execution requires a host equipped with an NVIDIA GPU and driver.

## 5. Calibration, Crash Recovery, and Bounded Campaign Telemetry

### 5.1 Tier A Lower Bounds and Within-Family Quantile Calibration

Running `slpebble calibrate` across the persistent store outputs:

```text
CALIBRATE_SUMMARY total_puzzles=1200 practice_fit=200 scored_hard_lb=27892 scored_ach_floor=321962.1
```

Uncentered RMS scaling across six non-negative structural features trained strictly within each practice family ($\tau = 0.10$, $\lambda = 10^{-3}$, zero cross-family leakage) avoids small-cluster constant-offset inflation on `mixed` puzzles and yields `0` admissibility violations (`hard_lb <= bkp_ops` across all `1,200` puzzles):

| Family | Training Rows | Pinball Loss ($\tau = 0.10$) |
| :--- | ---: | ---: |
| `independent` | 45 | 61.38 |
| `mixed` | 48 | 25.89 |
| `multiplicative` | 40 | 2.56 |
| `shared` | 51 | 8.35 |
| `tiny` | 16 | 0.07 |

### 5.2 Crash-and-Resume Verification (`SIGKILL`)

Executed on an isolated temporary WAL database copy seeded at `469,779`:

1. Terminated `slpebble run` abruptly via `SIGKILL` after `9.0 s`:
   - `PRAGMA integrity_check`: `ok`
   - Persisted `bandit_stats`: `70` rows
   - Scored partition: `1,000` puzzles at `469,241` ops (`-538` instructions persisted prior to termination).
2. Resumed for an `8 s` budget from the recovered WAL database:
   - Loaded `initial_total=469241`, completed `51` jobs (`44` improved), exited cleanly at `final_total=468322` (`-919` ops), writing `26` verified rolling exports and `107` `bandit_stats` rows (`PRAGMA integrity_check == ok`).
   - Subsequent dual-verified rolling export check reduced the temporary copy further to `468,141` (`6` dual-verified exports, with both Rust and Python verifiers passing identically).

### 5.3 Bounded 600 s Full-Fleet Campaign Telemetry

Configuration inside `slpebble-ortools`: `6` fast workers (`Lns*`, `ConstructReseed`), `2` heavy workers (`Recombine`, `MemeticBurst` using `ortools`, `solver_workers = 2`, `max_elites = 10`), `1` GPU queue worker (`CpuAffineScanner` fallback on host), `600 s` dispatch window followed by `212.38 s` graceful tail-job drain (`812.38 s` total wall-clock).

- **Campaign Result:** `469,779 -> 459,923` (`-9,856` net instructions saved), `753` jobs completed, `369` jobs improved (`49.0%`), `851` elites added, `19,342` bridges added, `225` Rust-verified rolling CSV exports, zero crashes.
- **Per-Queue Dispatch (`submissions/soak_telemetry.json`):** `fast_cpu = 215`, `heavy_cpu = 147`, `gpu = 391`.

| Bandit Arm | Queue | Jobs | Direct Wins | Attributed Credit ($\Delta L$) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `memetic_burst` | `HeavyCpu` | 120 | 113 | 3,440.00 | Highest yield per heavy job |
| `lns_cone` | `FastCpu` | 70 | 61 | 2,994.00 | Multi-cone MITM cut repair |
| `affine_scan` | `Gpu` | 391 | 46 | 1,905.10 | Includes delayed edge credit |
| `lns_window` | `FastCpu` | 16 | 15 | 728.00 | High yield per beam window job |
| `lns_prune` | `FastCpu` | 123 | 123 | 547.40 | Includes delayed edge credit |
| `recombine` | `HeavyCpu` | 27 | 11 | 235.50 | Exact CP-SAT over novel bridges |
| `lns_egraph` | `FastCpu` | 5 | 0 | 6.00 | Delayed CP-SAT edge provenance credit |
| `lns_hub` | `FastCpu` | 1 | 0 | 0.00 | Precondition-gated sampling |
| `construct_reseed` | `FastCpu` | 0 | 0 | 0.00 | Discounted behind active LNS |

Sum across `arm_credit_sum`: `3440.0 + 2994.0 + 1905.09977827051 + 728.0 + 547.40022172949 + 235.5 + 6.0 = 9,856.0`, verifying exact conservation under 50/50 delayed edge-provenance splitting.

## 6. Final Archive Status and Zero-Trust Dual Verification

- **SQLite Archive (`submissions/slpebble.db`):**
  - `PRAGMA integrity_check`: `ok`
  - Stored rows: `bandit_stats = 366`, `elite_archive = 10,568`, `hypergraph_bridges = 216,391`
  - `SCORED count=1000 solved=1000 total_ops=459923 hard_lb=27892 max_ops=1985 max_bytes=27544 max_peak=48`
  - `PRACTICE count=200 solved=200 total_ops=103535 hard_lb=5479 max_ops=1914 max_bytes=26359 max_peak=48`
- **Standalone Rust Verifier (`./target/release/slpebble-verify`):**

```text
VERIFIED rows=1000 total_score=459923 min=2 med=274 max=1985 max_cell_bytes=27544
```

- **Independent Pure-Python Arbitrary-Precision Verifier (`.venv/bin/python scripts/verify_submission.py`):**

```text
PYTHON_VERIFIED rows=1000 total_score=459923 min=2 med=274 max=1985 max_cell_bytes=27544
```
