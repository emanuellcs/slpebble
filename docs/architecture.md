# SLPebble Architecture Specification

`SLPebble` synthesizes minimal-length bounded-register arithmetic straight-line programs by decoupling arithmetic discovery (performed in canonical Static Single Assignment Value-DAG space) from 48-register management (enforced via read-before-write black pebbling and interval graph coloring). Five architectural layers communicate through typed, verified exchange contracts backed by a monotonic SQLite WAL archive.

## System Topology and Dataflow

```mermaid
flowchart LR
    Data["Competition CSVs<br/>puzzles and practice_puzzles"] --> L1["Layer 1: Fingerprinter, Beam-Dict, Solvers A-E"]
    Sample["Baseline CSV"] --> Lift["Layer 0: Program-to-DAG Lifter"]
    Lift --> Store["Layer 0/4: SQLite WAL BKP Archive"]
    L1 -->|"Verified CandidateDag"| Store
    Store -->|"Snapshot"| L3["Layer 3: LNS Operators 1-5 and SA"]
    L3 <-->|"Fast CPU MITM"| L2["Layer 2: CPU and Feature-Gated CUDA MITM"]
    Store <-->|"Elite Archive"| L3
    L3 -->|"Union Hypergraph and Bridges"| CPSAT["Layer 3: Exact Steiner Recombiner"]
    CPSAT <-->|"Tier 1/2 Pebbling and Splits"| Pebble["Layer 0: RBW Pebbling and Coloring"]
    CPSAT -->|"Verified New BKP"| Store
    L4["Layer 4: Bounds, Calibrator, Thompson Bandit"] -->|"3-Queue Dispatch"| L2
    L4 -->|"3-Queue Dispatch"| L3
    L4 -->|"3-Queue Dispatch"| CPSAT
    Store --> Export["RFC-4180 submission.csv"]
    Export --> Verify1["slpebble-verify<br/>Standalone Rust"]
    Export --> Verify2["scripts/verify_submission.py<br/>Pure Python"]
```

## Module Map

| Layer | Crates | Key Modules | Core Responsibility |
| :--- | :--- | :--- | :--- |
| Layer 0 | `slpebble-core`, `slpebble-pebble`, `slpebble-store` | `arith.rs`, `dag.rs`, `lift.rs`, `tier1a.rs`, `tier1b.rs`, `tier2.rs`, `color.rs`, `codec.rs` | `u128` arithmetic laws, canonical Value-DAG, RBW pebbling, interval coloring, WAL storage |
| Layer 1 | `slpebble-construct` | `fingerprint.rs`, `beam_dict.rs`, `solver_tiny.rs`, `solver_mult.rs`, `solver_shared.rs`, `solver_indep.rs`, `solver_mixed.rs` | Target Affinity Graph, Backward Beam-Dictionary search, exact tiny IDA*, coprime VASC, MSA hubs, multi-scale MITM, co-synthesis |
| Layer 2 | `slpebble-num`, `slpebble-mitm-cpu`, `slpebble-mitm-gpu` | `mont.rs`, `factor.rs`, `coprime.rs`, `lll.rs`, `frontier.rs`, `search.rs`, `reciprocal.rs`, `bloom.rs`, `deep_rebuild.rs`, `cuda.rs` | Primality/factorization, LLL, $F_1/F_2$ frontiers, Primitives A/B/D, Granlund-Montgomery CUDA scanner, `(2,2)` lateral split and Horner deep rebuild |
| Layer 3 | `slpebble-lns`, `slpebble-cpsat` | `archive.rs`, `ops.rs`, `egraph.rs`, `triwalk.rs`, `mc_split.rs`, `memetic.rs`, `hypergraph.rs`, `scc.rs`, `recombine.rs`, `backend.rs` | Non-descendant LNS, guarded `egg` rewrites, value-set triple annealing, min-cut crossover, Elite Archive, Steiner-DAG IP, Tarjan SCC + lazy cuts |
| Layer 4 | `slpebble-orchestrator` | `bounds.rs`, `calibrate.rs`, `bandit.rs`, `campaign.rs`, `main.rs` | Certified lower bounds, quantile calibrator, Thompson Sampling 3-queue dispatcher, CLI |
| Standalone Gate | `slpebble-verify` | `src/main.rs` | Zero-shared-code RFC-4180 CSV and arithmetic/register submission verifier |

## 1. Layer 0: Trusted Core, Pebbling, and Storage

### 1.1 Arithmetic Invariants (`slpebble-core`)

Every primitive operation evaluates in `u128` inside `checked_apply(op, a, b, value_limit) -> Option<u64>`:

- **Addition:** $a + b \le V$ with $a, b \ge 1$.
- **Subtraction:** $a > b$ (strictly positive result $1 \le a - b \le V$).
- **Multiplication:** $`(a \text{ as } \text{u128}) \times (b \text{ as } \text{u128}) \le V`$.
- **Division:** $b > 0$, $a \bmod b = 0$, and $1 \le a / b \le V$.

Because roughly $10\%$ of competition puzzles satisfy $V / \max T \le 1.025$ (down to $1.000$), `Puzzle` exposes tight-headroom diagnostics:

```math
\text{headroom\_ratio}(p) = \frac{V}{\max(T)}, \qquad \text{slack}(v) = V - v, \qquad \text{is\_tight}(p) \iff V - \max(T) \le \frac{\max(T)}{40}.
```

Constructors and search engines query `slack(t)` and `can_multiply(a, b)` prior to generating multiplicative overshoots or ceiling affine steps.

### 1.2 Canonical SSA Value-DAG and Pebbling-Guarded Cleanup

A `ValueDag` stores nodes in a contiguous arena (`Vec<Node>`) with `Root { reg: Reg }` nodes binding registers $0 \dots \lvert S_0 \rvert - 1$ (deduplicating repeated values in $S_0$ to the lowest slot index) and `Op { op, left: NodeId, right: NodeId }` nodes canonicalizing $`\text{left} \le \text{right}`$ for commutative operators (`Add`, `Mul`). Two Zobrist hashes (`value_hash` over distinct non-root values and `edge_hash` over canonical node expressions) support $O(1)$ deduplication and Jaccard similarity comparisons.

To preserve Tier 2B rematerialized DAGs (`multi_instance == true`, where a cheap constant such as $1 = x / x$ was duplicated across a bottleneck interval), Layer 0 provides two distinct canonicalization routines:

1. **`canonicalize()`:** Runs fixed-point target-rooted Dead-Code Elimination (DCE) unconditionally. When `!multi_instance`, it also applies Global Value Numbering (CSE) and one-step root-dominance simplification; when `multi_instance == true`, CSE and root-dominance are skipped so existing register splits remain intact.
2. **`canonicalize_with_guard(puzzle, is_feasible)`:** Runs fixed-point DCE, then tests every candidate GVN/CSE node merge (even across duplicated instances) and every candidate root-dominance simplification against the pebbling feasibility oracle `is_feasible(&trial)`. A merge or replacement commits only when peak register pressure stays at most `48`. Whenever all computed values become unique after guarded merges, `multi_instance` resets to `false`.

### 1.3 Read-Before-Write Pebbling Semantics (`slpebble-pebble`)

Let $\pi = (v_1, \dots, v_N)$ be a topological order of a DAG $G$, $L_0 \subseteq S_0$ the subset of distinct starting values referenced by at least one node in $\pi$, $U_t$ the distinct source operands of $v_t$ ($\lvert U_t \rvert \in \{1, 2\}$), and $`D_t = \{x \in U_t : \text{last\_use}_\pi(x) = t\}`$ the operands whose final distinct consumer node is $v_t$. Self-operations (`["*", r, r, dst]`) count as one distinct consumer node of `r` so `rem_uses[r]` reaches zero if $v_t$ is its final consumer.

Because source operands are read before destination registers are overwritten, live occupancy during step $t$ and the post-step live set $L_t$ satisfy:

```math
R_t(\pi) =
\begin{cases}
\lvert L_{t-1} \rvert & \text{if } D_t \neq \emptyset \text{ (in-place overwrite; zero spike)}, \\
\lvert L_{t-1} \rvert + 1 & \text{if } D_t = \emptyset \text{ (fresh register required)},
\end{cases}
```

```math
L_t =
\begin{cases}
(L_{t-1} \setminus D_t) \cup \{v_t\} & \text{if } \text{out\_deg}(v_t) > 0, \\
L_{t-1} \setminus D_t & \text{if } \text{out\_deg}(v_t) = 0 \text{ (sink target; immediately freed)}.
\end{cases}
```

Under the sink-target boundary condition, a sink target with $D_t = \emptyset$ does not remain in $L_t$, yet still requires $`\lvert L_{t-1} \rvert + 1 \le 48`$ during step $t$ so the instruction writes into a destination register distinct from all live operands.

**Theorem 1 (Interval Graph Coloring):** For any fixed topological order $\pi$, every value occupies a contiguous half-open interval $`[t_{\text{def}}, t_{\text{last\_use}})`$ (with sink targets occupying $`[t, t+\epsilon)`$), and intervals active at step $t$ do not interfere under read-before-write semantics. Because interval graphs are perfect, the minimum register count equals the maximum clique size $`\max_{1 \le t \le N} R_t(\pi)`$, achieved in $O(N)$ time via greedy left-to-right allocation over a zero-allocation `u64` free-register bitmask (`trailing_zeros()`). Selecting the smallest free index biases long-lived hubs toward single-digit registers (`0..9`), shortening JSON instruction cells.

**Theorem 2 (Zero-Spike Dominance):** From any partial live set $L$, if a ready node $v$ has $D(v, L) \neq \emptyset$, scheduling $v$ immediately cannot increase peak register pressure $`\max_t R_t(\pi)`$. By an exchange argument, advancing $v$ ahead of any spike steps replaces a dying operand $u \in D(v, L)$ without enlarging $\lvert L \rvert$, shrinks remaining consumer counts on $v$'s other operand, and preserves or expands every subsequent dying set $D_s$.

```mermaid
flowchart TD
    Start(["Initial State<br/>Live Roots L0"]) --> CheckCascade{"Ready node exists<br/>with D(v, L) non-empty"}
    CheckCascade -->|"Yes: Schedule top cascade<br/>(largest dying set, sink first)"| CheckCascade
    CheckCascade -->|"No: Cascade queue empty"| CheckDone{"All DAG nodes<br/>scheduled"}
    CheckDone -->|"Yes: Peak at most 48"| Colored["Colored Program<br/>Valid RBW 48-reg schedule"]
    CheckDone -->|"No: Select Spike node<br/>(pressure +1)"| CheckTier1{"Tier 1A peak<br/>exceeds 48"}
    CheckTier1 -->|"No"| CheckCascade
    CheckTier1 -->|"Yes: Escalate"| Tier2A["Tier 1B Beam and<br/>Tier 2A ExactOrderOracle"]
    Tier2A -->|"Found schedule at most 48"| Colored
    Tier2A -->|"Proven over 48"| Tier2B["Tier 2B Rematerialization<br/>Split cheap spanning node across bottleneck"]
    Tier2B -->|"Multi-instance schedule at most 48"| Colored
    Tier2B -->|"Budget exhausted"| Cut["Emit Bottleneck Antichain Cut"]
```

Pebbling runs in four escalated tiers:

- **Tier 1A:** Dominance-collapsed portfolio of six priority rules (Last-Use Proximity, Generalized Ershov demand, Minimum Active-Cut, Target-Cone DFS, Reverse-DAG Dual, Peak-Biased Restart), exposing `eval_tier1a_best_unchecked` to return `(order, OrderEval)` ranked by `(peak, overflow_steps, reg_cost)` where `reg_cost = 16 * (peak - 48) + sum_t max(0, r_t - 46)` when `peak > 48` (and `0` otherwise).
- **Tier 1B:** Width-64 dominance-collapsed beam search using incremental 64-bit Zobrist state hashing (`sched_hash`), ready-sink zero-spike dominance draining (`live_count + 1 <= limit`), and progress-normalized beam sorting, pruning partial states whose pressure exceeds `48`, plus `eval_tier1a_or_1b_best_unchecked` for unconstrained minimum-`(peak, overflow_steps, reg_cost)` evaluation when `peak` lies in `49..=64`.
- **Tier 2A (`ExactOrderOracle`):** Contracts forced unary/self-op chains and pure $S_0$-rooted private trees into super-nodes carrying exact internal scratch demand, then runs exact dominance-collapsed branch-and-bound in `slpebble-pebble` or exact MILP/CP-SAT position ordering in `slpebble-cpsat` while preserving an acyclic crate dependency graph.
- **Tier 2B (Rematerialization):** Over the peak interval $[t_1, t_2]$ around `worst_step`, filters `spanning_candidates` to nodes defined strictly before `worst_step` with consumers after $t_2$, zero consumers in $(\text{worst\_step}, t_2]$, and either zero consumers at `worst_step` or `ws_dying_zero` (so diverting later uses turns `worst_step` into a dying overwrite). Builds an exact 3-slot 1-op cache (`E1Pool`, capped at `192` longest-surviving post-$t_2$ nodes) guaranteeing single-node exclusion completeness and maximum `min_last_use`, then searches general 1-op and 2-op live recipes (covering `Root`s, neither-parent-live `Op`s, and self-ops) with delayed placement right before `place_step <= first_use_gt_t2`. Runs bounded depth-by-depth backtracking (frontier width `3`, top `4` candidates per state, `24` max evaluations, deduplicated by `edge_hash`) using fast `eval_tier1a_or_1b_best_unchecked(..., 32)` intermediate checks and requiring strict `(peak, overflow_steps, reg_cost)` improvement before advancing.

### 1.4 Persistence and Dual Verification (`slpebble-store`, `slpebble-verify`)

SQLite operates in WAL mode (`synchronous = NORMAL`) storing `puzzles`, `bkp`, `elite_archive` (`rkyv` 0.8 + `zstd` level 3 snapshots), `hypergraph_bridges`, and `bandit_stats`. Every BKP promotion enforces replay verification and strict lexicographic improvement on `(instructions, peak_regs, bit_sum)`. Exported CSV files are written atomically via `sync_all()` + rename and validated by two independent checkers:

1. `slpebble-verify`: standalone Rust binary depending exclusively on `anyhow`, `clap`, `csv`, `serde`, and `serde_json` with zero shared `slpebble-*` crates.
2. `scripts/verify_submission.py`: pure-Python standard-library arbitrary-precision verifier executed inside `.venv/`.

## 2. Layer 1: Algebraic Fingerprinter and Family Constructors

`slpebble-construct` constructs a typed **Target Affinity Graph** over required targets using five diagnostic signal groups:

1. Smoothness, largest prime factor $P^+(t_i)$, Bernstein coprime-basis rank $\lvert \mathcal{B}(T) \rvert$, pairwise GCDs, and divisibility edges.
2. Nearest-neighbor gaps $\lvert t_i - t_j \rvert$ and difference-GCDs $`\gcd(\lvert t_i - t_j \rvert, \lvert t_k - t_l \rvert)`$.
3. Small-denominator continued-fraction ratios, exact de Weger integer LLL linear relations, and shifted roots $\lfloor t_i^{1/2} \rfloor$, $\lfloor t_i^{1/3} \rfloor$.
4. Pairwise intersections of one-step backward neighborhoods $B_1(t_i, S_0 \cup F_1)$.
5. Scale, $\lvert T \rvert$, `headroom_ratio`, and tight $V$ flag.

Connected components route target subsets to five constructors emitting verified `CandidateDag` seeds:

- **Solver A (`tiny`):** Canonicalized IDA* with Zobrist hashing and admissible $\max(h_1, h_2, h_3)$ combining required target count $h_1 = \lvert T_{\text{req}} \rvert$, squaring-growth horizon $h_2$ under $M_{k+1} = \min(V, \max(M_k^2, 2M_k))$, and one-step lookahead $h_3$, paired with bounded exact MILP/CP-SAT certification.
- **Solver B (`multiplicative`):** Bernstein coprime basis with correlation-contracted composite super-atoms, joint basis factory, three Vector Addition-Subtraction Chain (VASC) topologies (signed Bos-Coster/Olivos with $V$-guarded divisive overshoot skipping when $z \cdot b > V$, Pippenger frequent-subvector hub mining, and exponent-space exact Steiner optimization), and $t = M \pm c$ impure wrappers.
- **Solver C (`shared`):** Four-probe latent hub mining (GCD/diff-GCD, CF ratio voting, integer LLL + simultaneous Diophantine approximation, shifted-root and $B_1$ intersections), directed arithmetic proximity graph, Chu-Liu/Edmonds Minimum Spanning Arborescence with greedy Steiner hub activation, and pool-aware beam decoding.
- **Solver D (`independent`):** Multi-scale dictionary engineering ($K \in \{4, 10, 16, 22, 28\}$) reserving scratch slots, maximizing unique scale-weighted $F_2(P)$ log-bucket expansion plus Primitive D multi-target bridge votes, and entropy-preserving eviction when $\lvert P \rvert \ge 42$.
- **Solver E (`mixed`):** Three-phase backbone-first co-synthesis resolving structured sub-clusters first, preserving target priority ordering alongside a Backward Beam-Dictionary pass over `indep_targets`, topping up tails selectively, and emitting interleaved diversification seeds.
- **Backward Beam-Dictionary (`beam_dict.rs`):** Constructs targets over an incremental 0/1-op dictionary `DynamicDict` maintaining $D = V \cup E_1(V)$ (tracking implicit $1 = v / v$ without binding it to a single parent), an ascending `d_sorted` index rebuilt once per committed target, a `1,048,576`-bit L1 presence bitset (`small_d_bits`), stratified bit-bucket `E1` compaction capped at `max_e1 = 120_000`, and non-FIFO utility/anchor eviction under `active_v_window`.
  - Ranks partial beam states by entropy-rate cost $g + \max(\log_2(u)/R, 1.25)$ ($R \in [6.5, 9.5]$ bits/op) plus multi-need and optional full-$V$ reuse-span penalties (`span_weight`), advancing backward from each remaining target after draining `0`/`1`/`2`-op hits.
  - Expands unresolved subgoals (`<= max_needs`) across five move families with `value_limit` ($V \le 10^{18}$) overshoot guards: (0) direct 1-op inverses, nearest `D` differences, `isqrt_u64`/`icbrt_u64` near-powers; (1) quotient-remainder splits $r = q \cdot m \pm \text{rem}$ for $q \in \{q_0 - 1, q_0, q_0 + 1\}$ and reverse division $r \cdot m$; (2) $O(\lvert D \rvert)$ two-pointer `D x D` product sweeps and binary-searched nearest products $\lvert r - X \cdot p \rvert$; (3) cached Pollard-Rho divisor tails near $\sqrt{r}$ on $r$ and small shifts $r \pm c$; and (4) $O(\lvert D \rvert)$ two-pointer `D + D` / `D - D` sweeps and $V \pm D$ search.
  - `solve_beam_dict_portfolio` evaluates full-$V$ schedules (`R in {7.5, 8.0, 8.5}`), a pre-seeded hub arm, and stepped register-windowed configurations (`[112, 92, 76, 64, 54, 46, 40]`) with `ProfileOrdered` fallback whenever full-$V$ exceeds 48 registers, while supporting deterministic seeded restarts (`--seed`, `--beam-restarts`).
  - **Middle-Layer Hub Pre-Seeding and Diverse Lineages:** `extract_preseed_hubs` mines up to 8 non-trivial middle-layer hubs from pairwise `>= 10`-bit target GCDs, shared smooth prime-power and composite factors, and multi-anchor LLL / difference-GCD / shifted-target hidden bases; `seed_preseed_hubs` materializes selected hubs within `<= 10` ops (`beam_width: 24`) prior to initializing `DynamicDict`. `generate_diverse_lineage` (`DiverseLineageConfig`) randomizes target ordering, beam width (up to `max_beam_width`), entropy rate, window cap, and optional hub pre-seeding to synthesize low-overlap alternative lineages for crossover and exact recombination.

Across `slpebble-construct`, `DagBuilder::compact_entropy_pool` stratifies retained pool values across all populated bit-buckets while preserving roots, top-$k$ largest anchors, and top-$k$ hubs, preventing eviction of large ($> 2^{36}$) anchors, and `synthesize_value_safe` inserts quotient-remainder and Pollard-Rho decomposition ahead of binary Horner fallback. `fingerprint.rs` tightens `MultiplicativeGcd` ($g > 2^{10}$ or $g > \min(t_i, t_j)^{1/4}$) and `RationalRatio` ($10^{-6}$ tolerance) thresholds to prevent random 60-bit giant-component collapse.

## 3. Layer 2: Factorization-Augmented CPU and CUDA MITM

Let $F_0 = P$, $F_1(P)$ be the legal one-step closure, $F_2(P)$ be the deduplicated two-step closure tracking `parent_f1_idx` for shared-root detection, and $B_1(x, P)$ denote legal one-step backward pre-images respecting $V$. Because each instruction reads at most two operands and every non-final intermediate feeds a consumer, an unshared $k$-step single-target tree consumes at most $k + 1$ leaves from $P$, bounding distinct reachable targets per step and motivating structural reuse, factorization, and affine decomposition on large 60-bit targets.

- **CPU Primitives A, B, and D (`slpebble-mitm-cpu`):** Zero-allocation thread-local `FrontierScratch` performs Depth 1 to 4 bidirectional MITM and 64-bit factorization (trial division to `97`, 7-base deterministic Sinclair Miller-Rabin, batched-GCD Brent Pollard-Rho) across $t$ and every legal $N \in B_1(t, P)$ (skipping $t \cdot p > V$). Divisor pairs synthesize Topologies 3A, 3C (including discriminant search $\Delta = p^2 \pm 4t$), 4A, 4B, 4C (Diamond), 5A, 6A, and 7A. Primitive D ranks non-pool intermediates by global net instruction savings plus log-bucket entropy gain.
- **Affine-Product Scanner, Deep Rebuild, and CUDA Bridge (`slpebble-mitm-gpu`):** Reduces $t = u \cdot v \pm w$ ($w < u$) from $O(\lvert U \rvert \cdot \lvert F_2 \rvert)$ to $O(\lvert U \rvert)$ via Euclidean division $t = q u + r$: exact split ($r = 0$), floor hit ($v = q, w = r$, unconditionally $\le t \le V$), and ceiling hit ($v = q + 1, w = u - r$, strictly guarded by $u - r \le V - t$). For $u = 1$, quotient is trivial ($q = t, r = 0$); for every $2 \le u \le 2^{60}$ with $\ell = \lceil \log_2 u \rceil \in [1, 60]$ and $s = \ell - 1$, precomputing $m = \lceil 2^{64+s} / u \rceil \le 2^{64} - 1$ satisfies:

```math
0 \le m u - 2^{64+s} < u \le 2^\ell = 2^{s+1} \implies t(m u - 2^{64+s}) < 2^{60+s+1} < 2^{64+s} \quad (\forall t \le 2^{60}),
```

guaranteeing exact branchless quotient extraction $\lfloor t / u \rfloor = \lfloor m t / 2^{64} \rfloor \gg s$ without correction logic. Stage 1 probes a 32-byte L2 cache-sector blocked Bloom filter (`8` `u32` words = `256` bits, default `28` bits per key with 8 lane probes via `splitmix64` matching CUDA `bloom_contains_dev` bit-for-bit) across a 2D CUDA grid `(ceil(num_u / 128), min(num_targets, 65535))` with optional in-kernel residual bit-length and Dual-Bloom (`w_bloom_words`) filtering ahead of `F2` Bloom checks. Stage 2 replaces 64-bit integer divisions with `__umul64hi` overflow checks, verifies exact membership in resident epoch-cached `f2_table_keys`, compacts outputs via warp-aggregated `atomicAdd`, and transfers only `0..num_hits` slices into reusable host buffers. `CudaAffineScanner` exposes fallible `try_scan_affine` / `try_scan_affine_filtered` returning typed `GpuError` and logs warnings on adapter fallback rather than silently swallowing errors; `execute_gpu_job` supplies `pool + F1 + F2` as `w_allowed` (when `<= 262,144`) to filter unmaterializable remainders before saturating `max_hits`.

- **Deep-Rebuild Engines (`deep_rebuild.rs`, `kernels/deep_rebuild.cu`):** Implements two high-depth cone-rebuild topologies with exact CPU reference implementations, provenance reconstruction, and matching CUDA PTX kernels over epoch-cached resident Bloom and `splitmix64` open-addressed hash tables:
  1. **`(2,2)` Lateral Split (`deep_rebuild_lateral_22`):** Searches $X = d_1 \circ d_2$ for $d_1, d_2 \in E_{\le 2}(V_{\text{keep}})$ across all six legal arithmetic match directions using precomputed `Reciprocal60` magic multipliers and `__umul64hi` ceiling checks (zero `div.u64`/`rem.u64` instructions in PTX), deduplicating shared `F1` intermediates during step materialization.
  2. **Horner Chain (`deep_rebuild_horner`):** Searches $X = ((s \circ_3 c) \circ_2 b) \circ_1 a$ for $a, b, c \in V_{\text{keep}}$ (cached in `__shared__` memory up to `256` entries) and $s \in E_{\le 1}(V_{\text{keep}})$ (including implicit $1 = r/r$), testing direct 3-op hits and all six inverse branches (`+`, `-` both orders, `*`, `/` both orders) with strict $[1, V]$ and exact-divisibility guards.

  `build.rs` compiles both `kernels/affine_scan.cu` and `kernels/deep_rebuild.cu` to PTX via `nvcc --ptx -O3 -arch=<arch>` under `--features cuda`, selecting `<arch>` from `SLPEBBLE_CUDA_ARCH` (default `compute_75`), and every GPU hit is verified on CPU via `checked_apply` before admission.

## 4. Layer 3: Memetic LNS and Exact Steiner-DAG Recombination

```mermaid
flowchart LR
    Archive["Elite Diversity Archive<br/>Capacity 60-150"] -->|"Sample Seeds"| LNS["Wave 1: Parallel LNS and SA Plateau Walk"]
    LNS -->|"Novelties and Provenance"| Archive
    Archive -->|"Union Hypergraph and Cross-Bridges"| Recomb["Wave 2: Exact Steiner Recombiner"]
    Recomb -->|"Check Peak at most 48"| PebbleCheck["Layer 0 Pebbling and Tier 2B Split"]
    PebbleCheck -->|"Feasible BKP Improvement"| Ratchet["Wave 3: Update BKP and Re-Seed LNS"]
    PebbleCheck -->|"Proven over 48: Lazy Antichain Cut"| Recomb
    Ratchet --> Archive
```

- **Five Orthogonal LNS Operators (`slpebble-lns`):** Compute legal context from non-descendants $I(K) = \mathcal{V} \setminus \text{Desc}(K)$: (1) Joint Multi-Cone Cut Resynthesis (ancestor-overlap grouping and dynamic `FrontierScratch` refresh); (2) Hub Perturbation and Suffix Rebuild (pre-filtered `1..=140` op cuts, deduplicated ranked alternatives, internal deadline); (3) Sliding-Window Target-Order Beam Search (`seen_masks` dominance and subset-safe frontier refreshes); (4) Bounded Value-Guarded `egg` E-Graph Rewrites (`Option<u64>` `Analysis` merging novel equal intermediates, canonicalized commutative `orig_edges`, zero-cost re-extraction of emitted intermediates, bounded at `2,000` e-nodes, `5` iterations, and `40 ms`); (5) Dead-Weight Pruning and Register-Pressure Squeeze (iterative multi-fusion loop with verified Tier 1B scheduling). `*_with(..., allow_uphill)` variants allow controlled `+1` op SA proposals during exploration while keeping polish passes strictly non-increasing. `EliteArchive` (default capacity `80`, clamped to `4..=256`) applies integer quality ceilings on Jaccard (`best + ceil(best/4) + 8`) and cone-champion (`best + ceil(best/2) + 8`) admission, bounded sole-champion immunity, and returns `false` without advancing `generation` on immediate eviction.
- **Value-Set Triple Annealing (`triwalk.rs`):** Represents candidates as an unordered value set $V$ linked by canonical Add ($1 \le a \le b$, $a + b = c \le V$) and Mul ($2 \le a \le b$, $a \cdot b = c \le V$, excluding trivial $1 \cdot x = x$ self-loops) triples with LIFO `TrialUndo` insertion/rollback. An $O(\text{triples})$ forward BFS from $S_0$ automatically re-orients Add/Mul triples into legal Sub/Div directions while handling implicit $1 = r / r$ without binding `1` to a single removable non-root operand, followed by reverse-BFS DCE. Move families combine greedy 1-for-0 pruning, Swap (1-for-0 / 1-for-1 over the exact reachable set $R$), Bridge Swap (1-for-2 with geometric uphill probability decaying from `p_up_start = 0.02` to `p_up_end = 0.0005`), and `k`-to-`m` Rebuild (target exclusive cone and non-descendant hub private cone via quotient-remainder splits, subpool MITM, mini backward Q/R beam, and a pluggable `DeepRebuildHook` trait backed by `DeepRebuildBridge` wrapping `CpuDeepRebuilder` with thread-local `FrontierScratch` reuse or feature-gated `CudaDeepRebuilder`). Accelerated hooks (`is_accelerated() == true`) run on every non-improving deep cone; CPU fallback probes on stalled plateaus (`steps_since_improve >= 48` with a `24`-step cooldown) to bound CPU overhead while preserving fast Swap/QR step throughput. By default (`reg_aware = true`), tight states (`peak >= 42` or `ops >= 90`) score transitions with combined Metropolis energy $`\text{ops} + \lambda_{\text{eff}} \cdot \text{reg\_cost}`$ (default `lambda_reg = 0.03`, ramping `3x` over the final `15%` of the walk), permitting temporary `49..=51` register excursions (`max_overflow = 3`) while redirecting overflow states toward `worst_live` bottleneck swaps, neutral `reg_cost` drops, and bottleneck-targeted cone rebuilds (resetting to `best_feasible` after `120` stagnant overflow steps). 48-register feasibility is verified on new-best op counts within tight peak ceilings and periodically (`schedule_check_every = 32`), escalating to upgraded Tier 2B rematerialization with infeasible-hash deduplication when beating `best_feasible`.
- **Exact Min-$s$-$t$-Cut Lineage Crossover (`mc_split.rs`):** Applies pure-Rust Dinic max-flow / min-cut across two parent DAGs' target value cones, sweeping shared-value cut weights $w_{\text{shared}} \in \{0, 1, 2\}$ against unique-value capacity `2` (falling back to up to `4` cone-advantage pinned cuts when natural cuts are trivial). Each non-trivial target partition $X$ is reconstructed via guaranteed-acyclic Kahn forward BFS from $S_0$ over $E_A(X) \cup E_B(T \setminus X)$ under both parent tie-break orders, followed by reverse-BFS DCE and verified pebbling finalization. `run_memetic` allocates `triwalk_frac = 0.35` of Wave 1 to `triwalk` and invokes `mc_split_archive` prior to Wave 2 CP-SAT.
- **Exact Union Hypergraph Recombiner (`slpebble-cpsat`):** Builds $\mathcal{H} = (\mathcal{V}, \mathcal{E})$ across archive candidates with separate Add/Sub and Mul/Div mining budgets (preventing additive pairs from starving multiplicative/divisive edges), explicit `truncated` tracking, target/overlap prioritization above `2,500` nodes, deduplicated distinct-consumer `mine_one_node_bridges` (including $p / z = w$ inverses), self-loop handling in `dag_edge_indices`, reachability and root-dominance pruning, and solves:

```math
\begin{aligned}
\min \quad & \sum_{v \in \mathcal{V} \setminus S_0} x_v \\
\text{s.t.} \quad & x_t = 1 && \forall t \in T_{\text{req}}, \\
& \sum_{e \in \mathcal{E}^-(v)} y_e = x_v && \forall v \in \mathcal{V} \setminus S_0, \\
& \sum_{e \in \mathcal{E}^-(v) : u \in U_e} y_e \le x_u && \forall v \in \mathcal{V} \setminus S_0,\; \forall u \in \bigcup_{e \in \mathcal{E}^-(v)} U_e, \\
& x_v \in \{0, 1\},\; y_e \in \{0, 1\}.
\end{aligned}
```

Tarjan strongly connected components eliminate ordering variables across acyclic inter-SCC edges; cyclic SCCs up to `scc_rank_limit = 400` receive explicit rank precedence constraints tightened by the incumbent op budget (`min(|C|, op_cutoff)`), and all non-trivial SCCs receive upfront direct 2-cycle exclusion bans, while larger SCCs also add up to `max_cycle_cuts = 10` lazy external-support cuts $`\sum_{v_e \in K_{\text{cyc}},\, U_e \cap K_{\text{cyc}} = \emptyset} y_e \ge x_{v^*}`$. Before building the MILP/CP-SAT model, `UnionHypergraph::prune_bonoron(Some(op_cutoff), prune_dominated)` executes a worklist dense `u64`-bitset dominator fixpoint (for graphs up to `8,192` nodes, up to 16 outer rounds) computing mandatory values $`M = \bigcup_{t \in T} \text{dom}[t]`$, deleting provably cyclic edges ($v \in \text{dom}[u]$), pruning nodes and edges whose non-mandatory dominator overhead exceeds the slack `op_cutoff - |M|`, and eliminating dominated incoming edges for nodes reachable inside the zero-cost acyclic mandatory core (`prune_dominated = true`, automatically retrying with `prune_dominated = false` if lazy 48-register pebbling cuts occur). Non-target, non-RINS-pinned nodes enforce out-degree support $x_u \le \sum_{e \in \mathcal{E}^+(u)} y_e$ with strict `< inc_ops` cutoffs and per-round lazy-cut budgets with varied seeds. Large hypergraphs (`> 4,000` nodes or `>= 400` ops) invoke RINS consensus fixing and rotating overlapping target-cluster sweeps (`cluster_window = 24`, `cluster_stride = 16`, up to `6` windows seeded across all targets, preserving `outside_needed` copies by `NodeId` and refreshing hashes after splicing). `tiny_exact.rs` adds deterministic $r / r = 1$ bridges, 2-cycle bans, cycle-edge cuts, and guards `proven_optimal` against truncation and 48-register infeasibility; `vasc_exact.rs` guards `basis <= 1` and exponent overflow, adds $V$-guarded overshoot vectors up to `256` nodes, computes an $O(\lvert E \rvert)$ addition-only upper bound and feasible warm start, adds out-degree support, SCC MTZ ranks, and upfront 2-cycle bans. `ExactModel` supports `only_enforce_if` literals, `BoolOr`, `AllDifferent`, `MaxEquality`, `Interval`/`OptionalInterval`, and `Cumulative` constraints with `i128` verification in `verify_solution` and explicit `SolveStatus::ModelInvalid` diagnostics. `ExactSolverBackend` unifies pure-Rust `MicrolpBackend` (partial warm starts, `best_bound: None` on non-optimal `Feasible`) and `PumpkinBackend` (both returning `BackendUnavailable` on CP-SAT-only global constraints), persistent NDJSON subprocess OR-Tools/SciPy (`scripts/solve_exact.py --worker`, with `LinearExpr.weighted_sum`, concurrent bounded `stderr` draining, wall-clock kill timeouts, single auto-restart, and deterministic `Drop` reaping), and native `--features ortools` `OrToolsBackend` (`raw_proto_mut()` enforcement literals, global constraints, `stop_after_first_solution`, hint deduplication, `seed & 0x7FFF_FFFF`, solution verification). `PebbleOrderOracle` uses the exact $O(m)$ `AddCumulative` read-before-write formulation (`ops <= 96`, placing ops at distinct times $1 \dots m$, referenced roots on $[0, t_{\text{last}}(r))$, non-sink ops on $[t_{\text{def}}, t_{\text{last}})$, sink ops on $[t_{\text{def}}, t_{\text{def}} + 1)$, and omitting unreferenced roots) on OR-Tools/subprocess backends and the time-indexed MILP formulation (`ops <= 24`) on pure-Rust backends, sharing a single persistent subprocess worker across stages and lazy `max_pebble_cuts = 4` repair rounds.

## 5. Layer 4: Bounds, Calibration, and Non-Stationary Thompson Bandit

`slpebble-orchestrator` computes Tier A certified hard lower bounds combining required targets $h_1$, bounded squaring-growth horizons $h_2$ (to $\max T_{\text{req}}$) and $h_{d_{\min}} = h_1 + (\max(d_{\min}, 1) - 1)$ (to $\min T_{\text{req}}$), and general disjoint one-/two-step reachability $h_3$ across all $h_1 \ge 1$:

```math
\text{hard\_lb}(p) = \max(h_1, h_2, h_{d_{\min}}, h_3), \qquad h_3 \ge h_1 + \mathbb{I}[T_{\text{req}} \cap F_1(S_0) = \emptyset] + \mathbb{I}[T_{\text{req}} \cap (F_1(S_0) \cup F_2(S_0)) = \emptyset].
```

Tier B fits regularized 10th-percentile quantile weights ($\tau = 0.10$, $\lambda = 10^{-3}$) strictly within each puzzle family over six non-negative RMS-scaled structural features ($`n_{\text{req}}`$, $`n_{\text{req}} \cdot \bar{b}/60`$, coprime rank, $`(1 - f_{\text{smooth}}) n_{\text{req}}`$, $`\mathbb{I}[\text{is\_tight}] n_{\text{req}}`$, and $`\bar{b}/60`$), preventing marginal practice-set family proportions from biasing scored headroom estimates. For `mixed` puzzles with multiple affinity clusters, `predict_ach_floor` computes a target-count-weighted average of full-size per-cluster within-family predictions (`cluster_to_full_features`) so unscaled intercept and $\bar{b}/60$ terms are never multiplied by fragmented cluster counts.

Three hardware worker queues (`FastCpu`, `HeavyCpu`, `Gpu`) dispatch `(puzzle, arm)` pairs across `13` arms (`OPERATOR_VERSION = 2`) using a two-level per-queue / per-bucket Thompson Sampling bandit over four `PuzzleBucket` strata (`Tiny`, `SmallLt80`, `Medium80To149`, `LargeTight150Plus`), with a `10%` cross-arm exploration floor, coprime stride scanning, per-job deadlines, deferred elite hydration on worker threads (sorting candidates before deduplicating and keeping loaded BKP DAGs uncanonicalized), shared `AtomicBool` cancellation for fast stop-file/deadline draining, and `Store::open_readonly` background timer exports (`--export-interval-secs`, default `120.0`, unique PID/sequence staging files with RAII cleanup on verifier failure). An explicit `--lineage-frac` fraction (default `0.20`) reserves `FastCpu` wall-seconds for `ConstructReseed` (invoking `generate_diverse_lineage`) separately from incumbent polishing arms (`Lns*`, `Triwalk`, `TriwalkRegAware`, `McSplit`, `Recombine`, `MemeticBurst`, `AffineScan`, `DeepRebuild`). `AffineScan` runs strictly as a bridge harvester without invoking `hub_perturb_with`, while `DeepRebuild` routes through `DeepRebuildBridge` on `Gpu`.

Per-arm discounted Gamma-Poisson posteriors normalize costs by true elapsed wall-seconds (floored at `0.005 s`, without upper clamping) and automatically reset posteriors and overwrite stale priors on `operator_version` mismatch (`from_row_with_priors`, `maybe_reset_for_version_with_priors`):

```math
\alpha \leftarrow \gamma_m \alpha + (1 - \gamma_m)\alpha^{\text{floor}} + \Delta L, \qquad \beta \leftarrow \gamma_m \beta + (1 - \gamma_m)\beta^{(0)} + \max(c_{\text{sec}}, 0.005),
```

with $\gamma_m \in \{0.88, 0.90, 0.92, 0.94\}$. Candidates are scored by drawing $\tilde{\lambda} \sim \text{Gamma}(\alpha, \text{scale} = 1 / \beta)$ and combining a flipped staleness exploration bonus (growing with idle age), a separate novelty-reheat bonus (`reheat`, which does not overwrite `last_spent_quanta`), and achievable headroom potential:

```math
S = \tilde{\lambda} \cdot \left(1 + \theta_{\text{fresh}} \cdot \left(1 - e^{-\text{age} / \max(\tau_{\text{fresh}}, 1)}\right) + \theta_{\text{fresh}} \cdot \text{clamp}(\nu, 0, 2)\right) \cdot \max(\text{gap}, 0.5)^{0.35},
```

with defaults $\theta_{\text{fresh}} = 0.45$ and $\tau_{\text{fresh}} = 8.0$. Precondition gates disable saturated (`bkp <= hard_lb`), tiny, or novelty-exhausted arms (`has_novel_since_recombine`, `has_novel_since_mc_split`, and register-tightness gating for `TriwalkRegAware`). `seed_baseline_edges` marks initial BKP edges as `None` in `HashMap<_, Option<ArmKind>>` so pre-existing edges never generate spurious delayed credit; `split_delayed_credit` assigns `50%` of each BKP reduction directly to the winning arm and distributes `50%` proportionally across non-baseline contributing arms (retaining `100%` for the winner when none survive) on `Recombine`, `MemeticBurst`, and `McSplit`, applying contributor rewards via `credit_only` so $\alpha$ never decreases and `beta` / staleness stay uncharged.
