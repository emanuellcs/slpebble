# SLPebble Empirical Results and Verification Ledger

This document records verified milestone progression, family-stratified practice ablations, micro-benchmarks, containerized native checks, calibration statistics, crash-recovery logs, and bounded soak results observed across `SLPebble` (`M0` through `M7`) on the reference host (Fedora Linux 45, Intel Core i7-1355U 10C/12T, 15 GiB RAM, `rustc 1.100.1`).

## 1. Scored Competition Progression (`puzzles.csv`, 1,000 Puzzles)

Total score equals $\sum_{p=1}^{1000} |\text{program}_p|$ under exact 48-register read-before-write legality and $1 \le v \le \text{value\_limit} \le 10^{18}$.

| Stage | Milestone / PR | Total Ops | Cumulative Saved | Min | Median | Max | Max Cell Bytes | Dual Verification |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Sample baseline | `sample_submission.csv` | 1,490,379 | 0 | N/A | N/A | N/A | N/A | Competition reference |
| Layer 0 lift | M1 (PR #2) | 1,235,814 | 254,565 | 2 | 1,281 | 2,621 | 32,198 | Rust + Python pass |
| Layer 1 portfolio | M3 (PR #4) | 519,483 | 970,896 | 2 | 288 | 2,060 | 28,566 | Rust + Python pass |
| Union CP-SAT recombine | M4 (PR #5) | 497,542 | 992,837 | 2 | 288 | 2,049 | 28,302 | Rust + Python pass |
| Memetic LNS + OR-Tools | M5 (PR #6) | 469,779 | 1,020,600 | 2 | 274 | 2,014 | 27,842 | Rust + Python pass |
| Layer 4 bandit + 600s soak | M7 (PR #8) | **459,923** | **1,030,456** | **2** | **274** | **1,985** | **27,544** | Rust + Python pass |

## 2. Family-Stratified Practice Progression (`practice_puzzles.csv`, 200 Puzzles)

Controlled fixed-seed ablations across all 5 labeled puzzle families and 3 tiers (`--seed 2026` in M5):

| Family | Tier | Count | Construct LB | Binary Baseline (M3) | Layer 1 Construct (M3) | Recombine Clean Ablation (M4) | LNS Only Arm A (M5) | LNS + OR-Tools Arm B (M5) |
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

Notes on practice runs:
- M3 Solver A certified exact global optimality on `16 / 16` tiny puzzles (`max_peak = 3`).
- In M4 clean ablation over M3 (`118,903`), OR-Tools recombination achieved `125 / 184` (`67.93%`) non-tiny wins in `62.60s`.
- In M5 clean ablation over persistent M4 (`110,199`), LNS + OR-Tools Arm B achieved `-7,081` instructions (`-1,173` beyond LNS-only Arm A `104,291`), improving strictly across every non-tiny `(family, tier)` cell; the separate persistent practice database closed M5 at `103,535` ops (`5,479` Tier A calibrated `hard_lb` after M7, `max_peak = 48`).

## 3. Micro-Benchmarks (`criterion`)

| Milestone | Crate | Benchmark | Median (95% CI) | Target / Scope |
| :--- | :--- | :--- | :--- | :--- |
| M1 | `slpebble-pebble` | `tier1a_schedule_300_ops` | `27.541 us` (`[27.368 us, 27.740 us]`) | `< 50 us` target (300-node DAG) |
| M2 | `slpebble-num` | `factor_1000_semiprimes_near_1e18` | `280.38 ms` (`[278.74 ms, 282.11 ms]`) | Worst-case `30x30`-bit semiprimes |
| M2 | `slpebble-num` | `factor_1000_random_60bit` | `17.738 ms` (`[17.649 ms, 17.832 ms]`) | Uniform 60-bit (`[2.5e17, 1e18]`) |
| M2 | `slpebble-mitm-cpu` | `build_frontiers_p44` | `4.9863 ms` (`[4.9688 ms, 5.0000 ms]`) | `< 15 ms` target (`|P| = 44`) |
| M2 | `slpebble-mitm-cpu` | `fast_repair_depth3_hit` | `2.2837 us` (`[2.2651 us, 2.3089 us]`) | Depth-3 path synthesis |
| M2 | `slpebble-mitm-cpu` | `fast_repair_miss_60bit` | `456.56 us` (`[453.72 us, 459.84 us]`) | Exhaustive 60-bit miss scan |
| M6 | `slpebble-mitm-gpu` | `cpu_affine_scan_u1024_f2_64k_t32` | `2.3164 ms` (`[2.2954 ms, 2.3368 ms]`) | 1,024 divisors, 64k `F2`, 32 targets |

## 4. Containerized Native Verification (OR-Tools & CUDA)

- **OR-Tools C++ & Python 3.12 (`docker/ortools.Dockerfile`):**
  - M4 `cargo test -p slpebble-cpsat --features ortools --release`: `10 passed, 0 failed` (`0.06s`), `clippy --all-targets -- -D warnings`: exit 0.
  - M7 `cargo build --release -p slpebble-orchestrator --features ortools -p slpebble-verify`: exit 0 (built the binary driving the M7 soak test).
- **CUDA PTX Compilation & Lint (`docker/cuda-check.Dockerfile`, CUDA 12.8.1, `nvcc` V12.8.93, Rust `1.100.1`):**
  - `cargo check -p slpebble-mitm-gpu --features cuda`: exit 0 (`build.rs` compiled `kernels/affine_scan.cu` to PTX via `nvcc --ptx -O3 -arch=compute_75`).
  - `cargo clippy -p slpebble-mitm-gpu --features cuda --all-targets -- -D warnings`: exit 0.
  - `cargo check -p slpebble-orchestrator --features cuda`: exit 0.
  - Note: Because the reference workstation has no NVIDIA GPU device, live CUDA kernel runtime execution requires running `--features cuda` on an NVIDIA GPU host.

## 5. Layer 4 Calibration, Crash Recovery, and 600s Full-Fleet Soak

### 5.1 Tier A Lower Bounds and Within-Family Quantile Calibration (`calibrate`)

```text
CALIBRATE_SUMMARY total_puzzles=1200 practice_fit=200 scored_hard_lb=27892 scored_ach_floor=321962.1
```

Uncentered RMS scaling across 6 non-negative features trained strictly within each practice family (`tau = 0.10`, `l2_reg = 1e-3`, zero cross-family leakage) eliminated small-cluster constant-offset inflation on `mixed` puzzles and converged with `0` admissibility violations (`hard_lb <= bkp_ops` on all 1,200 puzzles):

| Family | Training Rows | Pinball Loss (`tau = 0.10`) |
| :--- | ---: | ---: |
| `independent` | 45 | 61.38 |
| `mixed` | 48 | 25.89 |
| `multiplicative` | 40 | 2.56 |
| `shared` | 51 | 8.35 |
| `tiny` | 16 | 0.07 |

### 5.2 Simulated `SIGKILL` Crash-and-Resume Verification

Tested on an isolated temporary copy (`/tmp/slpebble-sigkill-test/test.db`) seeded at `469,779`:
1. Killed `slpebble run` via OS `SIGKILL` (`returncode = -9`) after 9.0 seconds:
   - `PRAGMA integrity_check`: `ok`
   - Persisted `bandit_stats`: `70` rows
   - Scored archive: `1,000` puzzles at `469,241` ops (`-538` ops saved cleanly before termination).
2. Resumed for 8s budget from the post-crash WAL database:
   - Loaded `initial_total=469241`, completed `51` jobs (`44` improved), exited cleanly at `final_total=468322` (`-919` ops), committing `26` Rust-verified rolling exports and `107` `bandit_stats` rows (`PRAGMA integrity_check == ok`).
   - Subsequent dual-verified rolling export smoke run (`--verify-bin` + `.venv/bin/python scripts/verify_submission.py`) reduced the temporary copy further to `468,141` (`6` dual-verified exports, both Rust and Python verifiers passing identically).

### 5.3 Bounded Full-Fleet Soak Telemetry (`slpebble-ortools`)

Configuration: `6` fast workers (`Lns*`, `ConstructReseed`), `2` heavy workers (`Recombine` + `MemeticBurst` using `ortools`, `solver_workers=2`, `max_elites=10`), `1` GPU queue worker (`CpuAffineScanner` fallback on host), `600s` dispatch window + `212.38s` graceful tail-job drain (`812.38s` total wall-clock; note running with `RUST_LOG=info,egg=warn` suppresses per-iteration `egg::run` info logs).

- **Campaign Result:** `469,779 -> 459,923` (**`-9,856` net instructions saved**), `753` jobs completed, `369` jobs improved (`49.0%`), `851` elites added, `19,342` bridges added, `225` Rust-verified rolling CSV exports, zero crashes, zero OOM.
- **Per-Queue Jobs (`soak_telemetry.json`):** `fast_cpu = 215`, `heavy_cpu = 147`, `gpu = 391`.

| Bandit Arm | Queue | Jobs | Direct Wins | Attributed Credit (`Delta L`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `memetic_burst` | `HeavyCpu` | 120 | 113 | 3,440.00 | Highest yield per heavy job |
| `lns_cone` | `FastCpu` | 70 | 61 | 2,994.00 | Multi-cone MITM cut repair |
| `affine_scan` | `Gpu` | 391 | 46 | 1,905.10 | Includes delayed edge credit |
| `lns_window` | `FastCpu` | 16 | 15 | 728.00 | High yield per long beam job |
| `lns_prune` | `FastCpu` | 123 | 123 | 547.40 | Includes delayed edge credit |
| `recombine` | `HeavyCpu` | 27 | 11 | 235.50 | Exact CP-SAT over novel bridges |
| `lns_egraph` | `FastCpu` | 5 | 0 | 6.00 | 100% delayed CP-SAT edge credit |
| `lns_hub` | `FastCpu` | 1 | 0 | 0.00 | Validated precondition gating |
| `construct_reseed` | `FastCpu` | 0 | 0 | 0.00 | Discounted behind active LNS |

Exact sum across `arm_credit_sum`: `3440.0 + 2994.0 + 1905.09977827051 + 728.0 + 547.40022172949 + 235.5 + 6.0 = 9,856.0`, verifying exact conservation under 50/50 delayed edge-provenance splitting.

## 6. Final Archive Status and Zero-Trust Dual Verification

- **SQLite (`submissions/slpebble.db`):**
  - `PRAGMA integrity_check`: `ok`
  - Persisted counts: `bandit_stats = 366`, `elite_archive = 10,568`, `hypergraph_bridges = 216,391`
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
