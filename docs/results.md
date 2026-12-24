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
| Layer 4 adaptive bandit (600 s run) | 459,923 | 1,030,456 | 69.14% | 2 | 274 | 1,985 | 27,544 | Rust + Python pass |
| Layer 0/1/2 bugfixes (`core`, `pebble`, `num`, MITM, constructive) | 379,073 | 1,111,306 | 74.57% | 2 | 219 | 1,985 | 27,544 | Rust + Python pass |
| Backward Beam-Dictionary constructor (`slpebble construct`) | 156,804 | 1,333,575 | 89.48% | 2 | 157 | 343 | 4,873 | Rust + Python pass |
| Layer 3/4 hardening and 180 s OR-Tools soak (`slpebble run`) | 156,459 | 1,333,920 | 89.50% | 2 | 157 | 342 | 4,869 | Rust + Python pass |
| Value-set `triwalk` annealing and `mc_split` crossover (`slpebble triwalk`) | 155,061 | 1,335,318 | 89.60% | 2 | 154 | 342 | 4,869 | Rust + Python pass |
| Deep-rebuild `triwalk` (`(2,2)` lateral split + Horner chains, cooldown-gated) | 154,804 | 1,335,575 | 89.61% | 2 | 154 | 342 | 4,869 | Rust + Python pass |
| Bonoron-pruned OR-Tools recombination + `AddCumulative` oracle (`slpebble recombine`) | 154,784 | 1,335,595 | 89.61% | 2 | 154 | 342 | 4,869 | Rust + Python pass |
| Register-aware `triwalk` and upgraded Tier 2B rematerialization (`slpebble triwalk`) | 154,561 | 1,335,818 | 89.63% | 2 | 154 | 342 | 4,837 | Rust + Python pass |
| Multi-lineage pre-seeding and v2 two-level bandit (240 s OR-Tools `slpebble run`) | 154,421 | 1,335,958 | 89.64% | 2 | 154 | 342 | 4,837 | Rust + Python pass |
| Mixed-cluster calibrator fix and 45-min OR-Tools soak (`slpebble run`) | **153,782** | **1,336,597** | **89.68%** | **2** | **153** | **340** | **4,789** | Rust + Python pass |

Scored `slpebble construct` execution details after adding `beam_dict.rs`:

- Executed in `1,148.86 s` across all `1,000` scored puzzles (`911` newly promoted BKPs, `16` certified `tiny`, `7,580` bloated elites pruned, `max_peak = 48`).
- Achieved `6.432 bits/op` (`5.830 ops/target`) over `1,008,539` target bits (`26,898` required targets), with operation counts `+ = 53,594`, `- = 46,748`, `* = 52,563`, `/ = 3,899` (`63.99%` additive/subtractive).
- Full-$V$ backward beam configurations won `774 / 1,000` puzzles (`116,625` ops, `6.618 bits/op`, mean peak `39.0` regs), stepped register-windowed configurations (`active_v_window`) won `162 / 1,000` puzzles (`38,560` ops, `5.915 bits/op`, mean peak `40.7` regs), and prior/tiny/structured seeds retained `64 / 1,000` puzzles (`1,619` ops, `5.358 bits/op`).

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
- Starting from a recombined practice archive at `110,199` instructions under `--seed 2026`, LNS + OR-Tools (`Arm B`: `103,118`) saved `7,081` instructions overall and `1,173` beyond LNS alone (`Arm A`: `104,291`), improving monotonically in every non-tiny `(family, tier)` cell. Prior to the final practice upgrade below, the retained persistent practice partition stood at `103,535` instructions (`5,479` Tier A calibrated `hard_lb`, `max_peak = 48`).
- After the Layer 0/1/2 bugfix pass, isolated `bench-practice` constructive output improved from `118,903` to `115,552` (isolated temp practice DB `87,778`). Adding the Backward Beam-Dictionary constructor reduced isolated `bench-practice` constructive output further to `32,109` (`-87.31%` vs binary baseline `253,063`, `-73.00%` vs `118,903`; `6.386 bits/op` across `205,055` target bits in `193.11 s`), reaching `32,090` in an isolated temporary practice database:

| Family | Tier | Count | Construct LB | Binary Baseline | Initial Layer 1 | Beam-Dict Construct | Isolated Practice DB | Max Peak (DB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | `hard` | 42 | 1,274 | 86,465 | 49,214 | 11,011 | 11,011 | 48 |
| `independent` | `medium` | 3 | 33 | 1,276 | 306 | 194 | 194 | 33 |
| `mixed` | `hard` | 44 | 1,315 | 74,359 | 42,757 | 9,024 | 9,024 | 48 |
| `mixed` | `medium` | 4 | 41 | 882 | 215 | 166 | 164 | 15 |
| `multiplicative` | `hard` | 38 | 1,138 | 30,063 | 7,097 | 4,438 | 4,438 | 44 |
| `multiplicative` | `medium` | 2 | 23 | 310 | 70 | 63 | 58 | 10 |
| `shared` | `hard` | 46 | 1,378 | 58,712 | 19,005 | 7,007 | 7,007 | 48 |
| `shared` | `medium` | 5 | 50 | 926 | 189 | 156 | 144 | 13 |
| `tiny` | `easy` | 16 | 36 | 70 | 50 | 50 | 50 | 3 |
| **Total** | **All** | **200** | **5,288** | **253,063** | **118,903** | **32,109** | **32,090** | **48** |

Final practice evaluation after adding GCD/smooth/LLL middle-layer hub pre-seeding (`bench-practice --seed 2030`, `282.54 s`, `31,865` ops, `16 / 16` `tiny` certified) followed by register-aware `triwalk` polish (`triwalk --practice --time-limit 0.8 --workers 8 --seed 2030`, `90.51 s`, `31,846 -> 31,619`, `-227` ops, `96 / 184` active wins, `2` `mc_split` wins, `1,079` elites added, `110,664` steps, `5,311` accepted, `43` uphill, `sched_lt150 = 288 / 288`, `sched_ge150 = 200 / 209`, `excursions = 0`, `repairs = 7`, `tier2b_rescues = 19`, `max_peak = 48`):

| Family | Tier | Count | Construct LB | Pre-Seeded Construct | Final `triwalk` DB | `triwalk` Wins | Hard LB | Max Peak |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | `hard` | 42 | 1,274 | 10,886 | 10,876 | 9 | 1,358 | 48 |
| `independent` | `medium` | 3 | 33 | 194 | 194 | 0 | 39 | 33 |
| `mixed` | `hard` | 44 | 1,315 | 8,977 | 8,956 | 16 | 1,407 | 48 |
| `mixed` | `medium` | 4 | 41 | 166 | 161 | 1 | 49 | 15 |
| `multiplicative` | `hard` | 38 | 1,138 | 4,426 | 4,357 | 30 | 1,213 | 41 |
| `multiplicative` | `medium` | 2 | 23 | 63 | 57 | 1 | 27 | 9 |
| `shared` | `hard` | 46 | 1,378 | 6,947 | 6,838 | 34 | 1,472 | 47 |
| `shared` | `medium` | 5 | 50 | 156 | 130 | 5 | 60 | 13 |
| `tiny` | `easy` | 16 | 36 | 50 | 50 | 0 | 44 | 3 |
| **Total** | **All** | **200** | **5,288** | **31,865** | **31,619** | **96** | **5,669** | **48** |

## 3. Micro-Benchmarks (`criterion`)

| Crate | Benchmark | Median (95% CI) | Target / Scope |
| :--- | :--- | :--- | :--- |
| `slpebble-pebble` | `tier1a_schedule_300_ops` | `11.647 us` (`[11.523 us, 11.678 us]`) | Under `50 us` target (300-node DAG; `-52.45%` vs `27.541 us` baseline) |
| `slpebble-num` | `factor_1000_semiprimes_near_1e18` | `280.38 ms` (`[278.74 ms, 282.11 ms]`) | Balanced `30x30`-bit semiprimes near $10^{18}$ |
| `slpebble-num` | `factor_1000_random_60bit` | `17.738 ms` (`[17.649 ms, 17.832 ms]`) | Uniform 60-bit (`[2.5e17, 1e18]`) |
| `slpebble-mitm-cpu` | `build_frontiers_p44` | `4.9863 ms` (`[4.9688 ms, 5.0000 ms]`) | Under `15 ms` target ($\lvert P \rvert = 44$) |
| `slpebble-mitm-cpu` | `fast_repair_depth3_hit` | `2.2837 us` (`[2.2651 us, 2.3089 us]`) | Depth-3 path synthesis hit |
| `slpebble-mitm-cpu` | `fast_repair_miss_60bit` | `456.56 us` (`[453.72 us, 459.84 us]`) | Exhaustive 60-bit miss scan |
| `slpebble-mitm-gpu` | `cpu_affine_scan_u1024_f2_64k_t32` | `1.2822 ms` (`[1.2634 ms, 1.2869 ms]`) | 1,024 divisors, 64k `F2`, 32 targets |
| `slpebble-mitm-gpu` | `cpu_deep_rebuild_fast_v24` | `473.54 us` (`[470.41 us, 486.08 us]`) | Low-latency CPU `(2,2)` lateral + Horner (`v_keep = 24`) |

All benchmark suites (`cargo bench --workspace -- --test`) compile and pass cleanly.

## 4. Containerized Native Verification (OR-Tools and CUDA)

- **OR-Tools C++ and Python 3.12 (`docker/ortools.Dockerfile`):**
  - `cargo test -p slpebble-cpsat --features ortools --release`: `20 passed, 0 failed` (`5.13 s`), covering Bonoron bitset pruning brute-force parity, persistent NDJSON `solve_exact.py --worker` and one-shot modes, `only_enforce_if` / global constraints / `ModelInvalid`, and `AddCumulative` `PebbleOrderOracle` differential parity across 20 `N <= 16` DAGs plus `N = 40` scaling.
  - `cargo clippy -p slpebble-cpsat --features ortools --all-targets -- -D warnings` and `cargo clippy -p slpebble-orchestrator --features ortools --all-targets -- -D warnings`: exit 0.
  - `cargo build --release -p slpebble-orchestrator --features ortools -p slpebble-verify`: exit 0.
- **CUDA PTX Compilation and Lint (`docker/cuda-check.Dockerfile`, CUDA 12.8.1, `nvcc` V12.8.93, Rust `1.100.1`):**
  - `cargo check -p slpebble-mitm-gpu --features cuda` and `SLPEBBLE_CUDA_ARCH=compute_80 cargo check -p slpebble-mitm-gpu --features cuda`: exit 0 (`build.rs` compiles `kernels/affine_scan.cu` and `kernels/deep_rebuild.cu` to PTX for `sm_75` and `sm_80`).
  - `cargo clippy -p slpebble-mitm-gpu --features cuda --all-targets -- -D warnings` and `cargo clippy -p slpebble-orchestrator --features cuda --all-targets -- -D warnings`: exit 0.
  - PTX instruction audit (`sm_75` and `sm_80`): all four entry points present (`affine_scan_stage1`, `affine_scan_stage2`, `deep_rebuild_lateral_22`, `deep_rebuild_horner`), with zero `div.u64`/`rem.u64` in `affine_scan_stage1`, `affine_scan_stage2`, and `deep_rebuild_lateral_22` (only the 4 dynamic reverse-division ops inside `deep_rebuild_horner`).
  - Live CUDA kernel execution requires a host equipped with an NVIDIA GPU and driver.
- **Combined Cluster Image (`docker/cluster.Dockerfile`, CUDA 12.8.1 + OR-Tools `v9.15.6755`):**
  - Verified `nvcc` 12.8.93, `ortools` 9.15.6755, `scipy` 1.15.2, `cargo check -p slpebble-orchestrator --features ortools,cuda`, and `cargo clippy -p slpebble-mitm-gpu --features cuda --all-targets -- -D warnings`: exit 0.

## 5. Calibration, Crash Recovery, and Bounded Campaign Telemetry

### 5.1 Tier A Lower Bounds and Within-Family Quantile Calibration

Running `slpebble calibrate` after upgrading the practice archive to `31,619` ops and fixing mixed-cluster scaling inside `predict_ach_floor` (`cluster_to_full_features` weighting each sub-cluster by `c.count / denom`, eliminating unscaled intercept and `mean_bits` multiplication across fragmented sub-clusters that previously inflated `scored_ach_floor` to `373,474.6`) outputs:

```text
CALIBRATE_SUMMARY total_puzzles=1200 practice_fit=200 scored_hard_lb=28905 scored_ach_floor=149836.6
```

`scored_hard_lb` stands at `28,905` and `practice_hard_lb` at `5,669`, with `0` admissibility violations (`hard_lb <= bkp_ops` across all `1,200` puzzles). On the pre-soak archive, `720 / 1,000` scored puzzles (`149,836.6` vs `154,421`) and `155 / 200` practice puzzles (`29,930.6` vs `31,619`) satisfy `ach_floor < bkp_ops`. Recalibrated within-family pinball losses ($\tau = 0.10$, $\lambda = 10^{-3}$, uncentered RMS scaling, zero cross-family leakage; persisted in `submissions/calibration.json`) are:

| Family | Training Rows | Pinball Loss ($\tau = 0.10$) |
| :--- | ---: | ---: |
| `independent` | 45 | 1.3214 |
| `mixed` | 48 | 1.1767 |
| `multiplicative` | 40 | 0.5864 |
| `shared` | 51 | 2.6544 |
| `tiny` | 16 | 0.0694 |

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

### 5.4 Bounded 180 s Post-Hardening OR-Tools Soak

Executed inside `slpebble-ortools` on a snapshot of the `156,804` archive (`6` fast workers, `2` heavy workers with `ortools` and `solver_workers = 2`, `1` GPU queue worker with CPU fallback, `max_elites = 10`, `--export-interval-secs 60.0`):

- **Campaign Result:** `156,804 -> 156,459` (`-345` net instructions saved), `4,493` jobs completed, `284` jobs improved, `2,407` elites added, `135,928` bridges added, `3` verified rolling/final exports (zero leftover staging files), `elapsed_sec = 180.59` (`0.59 s` cancellation tail drain), `PRAGMA integrity_check == ok`.
- **Per-Queue Dispatch:** `fast_cpu = 3,417`, `heavy_cpu = 311`, `gpu = 765`.

| Bandit Arm | Queue | Jobs | Direct Wins | Attributed Credit ($\Delta L$) |
| :--- | :--- | ---: | ---: | ---: |
| `lns_prune` | `FastCpu` | 1,891 | 181 | 225.0 |
| `lns_cone` | `FastCpu` | 713 | 42 | 45.0 |
| `memetic_burst` | `HeavyCpu` | 212 | 23 | 26.0 |
| `lns_window` | `FastCpu` | 175 | 15 | 20.0 |
| `lns_hub` | `FastCpu` | 287 | 9 | 14.0 |
| `lns_egraph` | `FastCpu` | 326 | 12 | 13.0 |
| `affine_scan` | `Gpu` | 765 | 2 | 2.0 |
| `recombine` | `HeavyCpu` | 99 | 0 | 0.0 |
| `construct_reseed` | `FastCpu` | 25 | 0 | 0.0 |

Sum across `arm_credit_sum`: `225.0 + 45.0 + 26.0 + 20.0 + 14.0 + 13.0 + 2.0 = 345.0`, matching `ops_saved = 345`.

### 5.5 Isolated `triwalk` and `mc_split` Ablations

Evaluated on isolated snapshots of the `156,459` / `103,535` archive (`--workers 8 --seed 2026`, `p_up` decaying geometrically from `0.02` to `0.0005`):

- **Practice Partition (`--practice --time-limit 0.5`, `19.88 s`):** `103,535 -> 76,963` (`-26,572` ops saved, `155 / 184` active wins, `40` `mc_split` wins, `1,087` elites added, `68,425` steps, `7,638` accepted, `35` uphill, `sched_lt150 = 210 / 210` (`100.00%`), `sched_ge150 = 856 / 948` (`90.30%`), `max_peak = 48`):

| Family | Tier | Count | Wins | Win % | Hard LB | Before Ops | After Ops | Saved | Max Peak |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | `hard` | 42 | 30 | 71.43% | 1,358 | 44,970 | 31,768 | 13,202 | 48 |
| `independent` | `medium` | 3 | 2 | 66.67% | 39 | 239 | 233 | 6 | 38 |
| `mixed` | `hard` | 44 | 37 | 84.09% | 1,407 | 35,925 | 26,182 | 9,743 | 48 |
| `mixed` | `medium` | 4 | 3 | 75.00% | 49 | 169 | 163 | 6 | 15 |
| `multiplicative` | `hard` | 38 | 38 | 100.00% | 1,213 | 5,788 | 5,054 | 734 | 48 |
| `multiplicative` | `medium` | 2 | 1 | 50.00% | 27 | 58 | 57 | 1 | 10 |
| `shared` | `hard` | 46 | 39 | 84.78% | 1,472 | 16,192 | 13,326 | 2,866 | 48 |
| `shared` | `medium` | 5 | 5 | 100.00% | 60 | 144 | 130 | 14 | 11 |
| `tiny` | `easy` | 16 | 0 | 0.00% | 44 | 50 | 50 | 0 | 3 |

- **Scored Partition (`--time-limit 1.8`, `288.19 s`):** `156,459 -> 155,061` (`-1,398` ops saved, `535 / 986` active wins, `17` `mc_split` wins, `5,074` elites added, `1,161,498` steps, `49,818` accepted, `242` uphill, `sched_lt150 = 1,840 / 1,840` (`100.00%`), `sched_ge150 = 682 / 919` (`74.21%`), `max_peak = 48`). On `< 150`-op puzzles every schedule check succeeded within 48 registers, whereas `25.79%` of `>= 150`-op checks encountered the 48-register wall, motivating register-aware annealing.

### 5.6 Deep-Rebuild Hook Ablation and Scored Evaluation

Evaluated on isolated snapshots (`--workers 8 --seed 2027`) after tuning `DeepRebuildConfig::fast_cpu()`, adding thread-local `FrontierScratch` reuse in `DeepRebuildBridge`, and gating CPU deep-rebuild probes behind `steps_since_improve >= 48 && steps_since_hook >= 24` (while accelerated CUDA hooks run unconditionally on deep cones):

- **Practice Cooldown Ablation (`--practice --time-limit 0.6`, baseline `103,535`):**
  - Without deep rebuild (`--no-deep-rebuild`): `76,921` (`-26,614` ops, `155` wins, `76,289` steps, `8,486` accepted, `35` uphill, `sched_lt150 = 233 / 233`, `sched_ge150 = 915 / 1,027`, `21.38 s`).
  - With cooldown-gated CPU deep rebuild (default): `77,032` (`-26,503` ops, `155` wins, `72,294` steps (`-5.24%` throughput overhead), `8,201` accepted, `30` uphill, `sched_lt150 = 226 / 226`, `sched_ge150 = 897 / 998`, `22.75 s`; `shared/hard` improved `13,211 -> 13,181`, while the `+111`-op delta lies within the `553`-op wall-clock variance across repeated `--no-deep-rebuild` runs: `77,101`, `76,548`, `76,921`).
  - Prior ungated `fast_cpu()` testing dropped throughput `-39%` (`68,340 -> 41,648` steps), confirming the necessity of cooldown gating on CPU-only hosts.
- **Scored Partition (`--time-limit 1.5`, `227.84 s`):** `155,061 -> 154,804` (`-257` ops saved, `176 / 986` active wins, `7` `mc_split` wins, `2,830` elites added, `1,012,639` steps, `38,137` accepted, `261` uphill, `sched_lt150 = 860 / 860` (`100.00%`), `sched_ge150 = 194 / 372` (`52.15%`), `max_peak = 48`). Nearly half (`47.85%`) of `>= 150`-op schedule checks hit the 48-register wall, further reinforcing register-aware annealing.

### 5.7 Bonoron-Pruned OR-Tools Recombination Evaluations

Executed inside `slpebble-ortools` (`--backend ortools --workers 4 --solver-workers 2 --max-elites 8`) with dense bitset dominator/slack/core pruning, persistent NDJSON worker support, and the `O(m)` `AddCumulative` pebbling order oracle (`ops <= 96`):

- **Practice Partition (`--practice --time-limit 1.5`, `22.82 s`):** `103,535 -> 103,215` (`-320` ops saved, `19 / 184` non-tiny wins: `6` Stage 1, `2` Stage 2, `11` Stage 3 cluster, `0` cycle exhausted, `avg_nodes = 1,027.5`, `avg_edges = 4,266.9`, `max_peak = 48`).
- **Scored Partition (`--time-limit 1.2`, `84.88 s`):** `154,804 -> 154,784` (`-20` ops saved, `11` wins: `6` Stage 1, `1` Stage 2, `4` Stage 3 cluster, `0` cycle exhausted, `avg_nodes = 453.1`, `avg_edges = 1,468.6`, `max_peak = 48`).

### 5.8 Register-Aware `triwalk` and Upgraded Tier 2B Ablation and Scored Evaluation

Evaluated on isolated snapshots (`--workers 8 --seed 2028`) with exact RBW `spanning_candidates`, 3-slot `E1Pool`, general 1/2-op delayed-placement backtracking Tier 2B rematerialization, `OrderEval` + Bonoron `reg_cost`, temporary `49..=51` register excursions (`max_overflow = 3`, `lambda_reg = 0.03`), and bottleneck-repair targeting:

- **Practice Ablation (`--practice --time-limit 0.8`, baseline `103,535`):**

| Configuration | After Ops | Saved | Wins (`184`) | `sched_lt150` | `sched_ge150` | Steps | Excursions / Repairs | Tier 2B Rescues | Elapsed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `--no-reg-aware` | 76,401 | 27,134 | 161 | `259 / 259` (`100.00%`) | `1,085 / 1,160` (`93.53%`) | 92,833 | `0 / 0` | 59 | `26.62 s` |
| Default (`reg_aware = true`) | **75,952** | **27,583** | **171** | `298 / 298` (`100.00%`) | **`1,244 / 1,253` (`99.28%`)** | 91,740 | `8 / 11` | **14** | **`23.30 s`** |

  Per-family highlights for `reg_aware = true` versus `--no-reg-aware`: `independent/hard` improved `31,989 -> 31,530` (`31 -> 39` wins, `92.86%`), `shared/hard` improved `13,060 -> 12,981` (`42` wins), `mixed/hard` moved `25,709 -> 25,787` (`38 -> 40` wins), and `multiplicative/hard` moved `5,014 -> 5,025` (`38 / 38` wins, `max_peak = 47`). Throughput rose `+12.9%` (`3,487 -> 3,937 steps/s`) because `reg_cost` pruned high-overflow states early and lowered Tier 2B rescues from `59` to `14`.
- **Scored Partition (`--time-limit 1.8`, `245.90 s`):** `154,784 -> 154,561` (`-223` ops saved, `152 / 986` active wins, `1` `mc_split` win, `2,903` elites added, `1,346,465` steps, `46,617` accepted, `417` uphill, `sched_lt150 = 1,477 / 1,477` (`100.00%`), `sched_ge150 = 686 / 733` (`93.59%`, up `+41.44` percentage points from `52.15%`), `excursions = 1`, `repairs = 61`, `tier2b_rescues = 40`, `max_peak = 48`).

### 5.9 Multi-Lineage Pre-Seeding and v2 Two-Level Bandit Campaigns

Evaluated inside `slpebble-ortools` (`--backend ortools --lineage-frac 0.20 --fast-workers 6 --heavy-workers 2 --gpu-workers 1 --solver-workers 2 --max-elites 10 --seed 2029 --export-interval-secs 0`) after adding `extract_preseed_hubs`, `generate_diverse_lineage`, `OPERATOR_VERSION = 2`, `PuzzleBucket` two-level dispatch across all `13` arms, flipped staleness exploration plus separate novelty reheating, wall-second cost normalization, baseline-protected `credit_only` attribution, bridge-only `AffineScan`, and `DeepRebuildBridge`:

- **Practice Campaign (`--practice --seconds 45`, `elapsed_sec = 61.99`):** `103,535 -> 80,030` (`-23,505` ops saved), `498` jobs completed, `318` improved (`63.9%`), `lineage_jobs = 115` (`lineage_wall_secs = 51.98 s`), `1,050` elites added, `5,437` bridges added, `PRAGMA integrity_check == ok`. Queue dispatch: `fast_cpu = 402`, `gpu = 63`, `heavy_cpu = 33`. All `13` arms executed, with `triwalk` (`79 / 72 / 5,310.42`), `construct_reseed` (`115 / 29 / 4,436.00`), `triwalk_reg_aware` (`66 / 55 / 3,911.00`), `deep_rebuild` (`55 / 46 / 3,643.65`), `lns_cone` (`64 / 51 / 2,631.08`), `memetic_burst` (`32 / 26 / 2,517.50`), `lns_prune` (`41 / 22 / 768.00`), `mc_split` (`25 / 10 / 119.35`), `lns_hub` (`5 / 3 / 81.00`), `lns_window` (`4 / 2 / 78.00`), `lns_egraph` (`3 / 2 / 9.00`), `affine_scan` (`8 / 0 / 0.00`), and `recombine` (`1 / 0 / 0.00`). Sum across `arm_credit_sum`: `23,505.0` (exact diff `0.0`).
- **Scored Campaign (`--seconds 240`, `elapsed_sec = 247.41`, `7.41 s` tail drain):** `154,561 -> 154,421` (`-140` ops saved), `11,101` jobs completed, `113` improved, `lineage_jobs = 76` (`lineage_wall_secs = 308.54 s`), `8,100` elites added, `372,345` bridges added, `PRAGMA integrity_check == ok`. Queue dispatch: `fast_cpu = 9,171`, `gpu = 1,325`, `heavy_cpu = 605`.

| Bandit Arm | Queue | Jobs | Direct Wins | Attributed Credit ($\Delta L$) |
| :--- | :--- | ---: | ---: | ---: |
| `lns_egraph` | `FastCpu` | 1,498 | 20 | 23.175 |
| `deep_rebuild` | `Gpu` | 270 | 16 | 21.750 |
| `triwalk_reg_aware` | `FastCpu` | 159 | 15 | 19.000 |
| `lns_cone` | `FastCpu` | 515 | 13 | 18.994 |
| `memetic_burst` | `HeavyCpu` | 312 | 19 | 16.250 |
| `triwalk` | `FastCpu` | 232 | 12 | 13.033 |
| `construct_reseed` | `FastCpu` | 76 | 3 | 10.000 |
| `lns_window` | `FastCpu` | 279 | 6 | 7.322 |
| `mc_split` | `FastCpu` | 2,478 | 6 | 6.933 |
| `lns_prune` | `FastCpu` | 3,778 | 3 | 3.000 |
| `affine_scan` | `Gpu` | 1,055 | 0 | 0.375 |
| `lns_hub` | `FastCpu` | 156 | 0 | 0.167 |
| `recombine` | `HeavyCpu` | 293 | 0 | 0.000 |

Sum across `arm_credit_sum`: `140.0` (exact diff `0.0` against `ops_saved = 140`), with delayed provenance credit flowing to both `affine_scan` (`0.375`) and `lns_hub` (`0.167`) without false attribution to pre-existing baseline edges.

### 5.10 Final 45-Minute OR-Tools Soak Telemetry

Executed inside `slpebble-ortools` (`--seconds 2700 --backend ortools --lineage-frac 0.20 --fast-workers 6 --heavy-workers 2 --gpu-workers 1 --solver-workers 2 --max-elites 12 --seed 2030 --export-interval-secs 300.0`) with live in-flight Rust and Python dual verification on every rolling export, starting from the `154,421` scored archive and recalibrated `total_ach_floor = 149,836.6`. No plateau occurred at the `900 s` (`175` ops saved over the prior `600 s`) or `1,800 s` (`128` ops saved over the prior `600 s`) checkpoints, so the campaign ran its full `2,700 s` budget:

- **Campaign Result:** `154,421 -> 153,782` (`-639` net instructions saved), `151,655` jobs completed, `469` improved, `lineage_jobs = 786` (`lineage_wall_secs = 3,209.77 s`), `60,411` elites added, `1,864,796` bridges added, `9` live dual-verified rolling/final exports, `elapsed_sec = 2,700.41` (`0.41 s` cancellation tail drain), `PRAGMA integrity_check == ok`, `WAL checkpoint == (0, 0, 0)`.
- **Per-Queue Dispatch (`submissions/soak_telemetry.json`):** `fast_cpu = 127,900`, `gpu = 17,206`, `heavy_cpu = 6,549`.

| Bandit Arm | Queue | Jobs | Direct Wins | Attributed Credit ($\Delta L$) |
| :--- | :--- | ---: | ---: | ---: |
| `construct_reseed` | `FastCpu` | 786 | 27 | 143.496 |
| `deep_rebuild` | `Gpu` | 2,727 | 106 | 129.771 |
| `triwalk` | `FastCpu` | 2,559 | 85 | 97.997 |
| `triwalk_reg_aware` | `FastCpu` | 2,075 | 74 | 88.093 |
| `lns_egraph` | `FastCpu` | 24,402 | 50 | 64.308 |
| `memetic_burst` | `HeavyCpu` | 2,750 | 52 | 32.411 |
| `lns_prune` | `FastCpu` | 64,912 | 19 | 25.535 |
| `lns_cone` | `FastCpu` | 3,602 | 18 | 24.978 |
| `mc_split` | `FastCpu` | 25,580 | 26 | 16.445 |
| `lns_window` | `FastCpu` | 2,295 | 11 | 14.904 |
| `lns_hub` | `FastCpu` | 1,689 | 0 | 0.500 |
| `recombine` | `HeavyCpu` | 3,799 | 1 | 0.500 |
| `affine_scan` | `Gpu` | 14,479 | 0 | 0.062 |

Sum across `arm_credit_sum`: `639.0` (exact diff `0.0` against `ops_saved = 639`). Randomized hub-pre-seeded lineage generation (`construct_reseed`) led total credit at `143.496` (`5.31` ops/win), followed by `(2,2)` lateral plus Horner deep rebuild (`129.771`), `triwalk` (`97.997`), and `triwalk_reg_aware` (`88.093`).

## 6. Final Archive Status and Zero-Trust Dual Verification

- **SQLite Archive (`submissions/slpebble.db`):**
  - `PRAGMA integrity_check`: `ok` (`WAL checkpoint`: `(0, 0, 0)`)
  - Stored rows: `bandit_stats = 11,743` (`46` v1 + `11,697` v2), `elite_archive = 91,467`, `hypergraph_bridges = 2,589,460`
  - `SCORED count=1000 solved=1000 total_ops=153782 hard_lb=28905 max_ops=340 max_bytes=4789 max_peak=48`
  - `PRACTICE count=200 solved=200 total_ops=31619 hard_lb=5669 max_ops=337 max_bytes=4776 max_peak=48`
- **Standalone Rust Verifier (`./target/release/slpebble-verify`):**

```text
VERIFIED rows=1000 total_score=153782 min=2 med=153 max=340 max_cell_bytes=4789
```

- **Independent Pure-Python Arbitrary-Precision Verifier (`.venv/bin/python scripts/verify_submission.py`):**

```text
PYTHON_VERIFIED rows=1000 total_score=153782 min=2 med=153 max=340 max_cell_bytes=4789
```
