# SLPebble Architecture Specification

`SLPebble` synthesizes minimal-length bounded-register arithmetic straight-line programs by decoupling arithmetic discovery (conducted in canonical Static Single Assignment Value-DAG space) from 48-register management (enforced by read-before-write black pebbling and linear-time interval coloring). Five layers communicate through typed, verified exchange contracts and feed a monotonic SQLite WAL archive.

## System Topology and Dataflow

```mermaid
flowchart LR
    Data["puzzles.csv and practice_puzzles.csv"] --> L1["Layer 1: Fingerprinter and Solvers A-E"]
    Sample["sample_submission.csv"] --> Lift["Layer 0: Program-to-DAG Lifter"]
    Lift --> Store["Layer 0/4: SQLite WAL BKP Archive"]
    L1 -->|"Verified CandidateDag"| Store
    Store -->|"Snapshot"| L3["Layer 3: LNS Operators 1-5 and SA"]
    L3 <-->|"Fast CPU MITM"| L2["Layer 2: CPU and Feature-Gated CUDA MITM"]
    Store <-->|"Elite Archive"| L3
    L3 -->|"Union Hypergraph + Bridges"| CPSAT["Layer 3: Exact Steiner Recombiner"]
    CPSAT <-->|"Tier 1/2 Pebbling and Splits"| Pebble["Layer 0: RBW Pebbling and Coloring"]
    CPSAT -->|"Verified New BKP"| Store
    L4["Layer 4: Bounds, Quantile Calibrator, Thompson Bandit"] -->|"3-Queue Dispatch"| L2
    L4 -->|"3-Queue Dispatch"| L3
    L4 -->|"3-Queue Dispatch"| CPSAT
    Store --> Export["RFC-4180 submission.csv"]
    Export --> Verify1["slpebble-verify (Standalone Rust)"]
    Export --> Verify2["scripts/verify_submission.py (Pure Python)"]
```

## 1. Layer 0: Trusted Core, Pebbling, and Storage

### 1.1 Arithmetic Invariants (`slpebble-core`)

Every primitive operation evaluates in `u128` inside `checked_apply(op, a, b, value_limit) -> Option<u64>`:
- **Addition:** $a + b \le V$ and $a, b \ge 1$.
- **Subtraction:** $a > b$ (strictly positive result $a - b \ge 1$, $a - b \le V$).
- **Multiplication:** `(a as u128) * (b as u128) <= value_limit as u128`.
- **Division:** $b > 0$, $a \bmod b = 0$, and $1 \le a / b \le V$.

Because roughly $10\%$ of competition puzzles satisfy $V / \max T \le 1.025$ (down to $1.000$), `Puzzle` exposes tight-headroom diagnostics:

$$
\text{headroom\_ratio}(p) = \frac{V}{\max(T)}, \qquad \text{slack}(v) = V - v, \qquad \text{is\_tight}(p) \iff V - \max(T) \le \frac{\max(T)}{40}.
$$

Constructors and search engines query `slack(t)` and `can_multiply(a, b)` prior to generating multiplicative overshoots or ceiling affine candidates.

### 1.2 Canonical SSA Value-DAG and Pebbling-Guarded Cleanup

A `ValueDag` stores nodes in a contiguous arena (`Vec<Node>`) with `Root { reg: Reg }` nodes binding registers $0 \dots |S_0|-1$ (deduplicating repeated values in $S_0$ to the lowest slot index) and `Op { op, left: NodeId, right: NodeId }` nodes canonicalizing `left <= right` for commutative operators (`Add`, `Mul`). Two Zobrist hashes (`value_hash` over distinct non-root values and `edge_hash` over canonical node expressions) support $O(1)$ deduplication and archive Jaccard similarity.

To protect Tier 2B rematerialized DAGs (`multi_instance == true`, where a cheap node such as $1 = x/x$ was duplicated across a bottleneck interval), Layer 0 provides two distinct canonicalization routines:
1. **`canonicalize()`:** Runs fixed-point target-rooted Dead-Code Elimination (DCE) unconditionally. When `!multi_instance`, it also applies Global Value Numbering (CSE) and 1-step root-dominance simplification; when `multi_instance == true`, CSE and root-dominance are skipped so existing register splits stay intact.
2. **`canonicalize_with_guard(puzzle, is_feasible)`:** Runs fixed-point DCE, then tests every candidate GVN/CSE node merge (even across multi-instance nodes) and every candidate root-dominance simplification through the pebbling feasibility oracle `is_feasible(&trial)`. A merge or replacement commits only when peak register pressure remains $\le 48$. Whenever all computed values become unique after guarded merges, `multi_instance` resets to `false`.

### 1.3 Read-Before-Write Pebbling Semantics (`slpebble-pebble`)

Let $\pi = (v_1, \dots, v_N)$ be a topological order of a DAG $G$, $L_0 \subseteq S_0$ the subset of distinct starting values referenced by at least one node in $\pi$, $U_t$ the distinct source operands of $v_t$ ($|U_t| \in \{1, 2\}$), and $D_t = \{x \in U_t : \text{last\_use}_\pi(x) = t\}$ the operands whose final distinct consumer node is $v_t$. Self-operations (`["*", r, r, dst]`) count as one distinct consumer node of `r` so `rem_uses[r]` reaches zero if `v_t` is its last consumer.

Because source operands are read before destination registers are overwritten, live occupancy during step $t$ and post-step live set $L_t$ satisfy:

$$
R_t(\pi) =
\begin{cases}
|L_{t-1}| & \text{if } D_t \neq \emptyset \text{ (in-place overwrite; zero spike)}, \\
|L_{t-1}| + 1 & \text{if } D_t = \emptyset \text{ (fresh register required)},
\end{cases}
$$

$$
L_t =
\begin{cases}
(L_{t-1} \setminus D_t) \cup \{v_t\} & \text{if } \text{out\_deg}(v_t) > 0, \\
L_{t-1} \setminus D_t & \text{if } \text{out\_deg}(v_t) = 0 \text{ (sink target; immediately freed)}.
\end{cases}
$$

Note the sink-target boundary condition: a sink target with $D_t = \emptyset$ does not remain in $L_t$, yet still requires $|L_{t-1}| + 1 \le 48$ during step $t$ to hold a destination slot distinct from all live values.

**Theorem 1 (Interval Graph Coloring):** For any fixed topological order $\pi$, every value occupies a contiguous half-open interval $[t_{\text{def}}, t_{\text{last\_use}})$ (with sink targets occupying $[t, t+\epsilon)$), and intervals meeting at $t$ do not interfere under read-before-write. Because interval graphs are perfect, the minimum register count equals the maximum clique size $\max_{1 \le t \le N} R_t(\pi)$, achieved in $O(N \log R)$ time by greedy left-to-right allocation using a min-heap over free registers $\{0, \dots, 47\}$. Choosing the smallest free index biases long-lived hubs toward single-digit indices (`0..9`), reducing JSON cell byte counts.

**Theorem 2 (Zero-Spike Dominance):** From any partial live set $L$, if a ready node $v$ has $D(v, L) \neq \emptyset$, scheduling $v$ immediately cannot increase peak register pressure $\max_t R_t(\pi)$. By an exchange argument, moving $v$ ahead of any spike steps replaces a dying operand $u \in D(v, L)$ without adding to $|L|$, strictly shrinks remaining consumer counts on $v$'s other operand, and preserves or expands every subsequent dying set $D_s$.

```mermaid
stateDiagram-v2
    [*] --> DrainCascade: "Ready node exists with D(v, L) != empty"
    DrainCascade --> DrainCascade: "Schedule top cascade node (|D|=2 sink -> |D|=2 int -> |D|=1 sink -> |D|=1 int)"
    DrainCascade --> SpikeSelect: "Cascade queue empty"
    SpikeSelect --> DrainCascade: "Schedule one Spike Frontier node (|D|=0, pressure +1)"
    SpikeSelect --> ColoredProgram: "All nodes scheduled with max R_t <= 48"
    SpikeSelect --> Tier1B_Tier2A: "Tier 1A peak > 48"
    Tier1B_Tier2A --> ColoredProgram: "Beam or ExactOrderOracle finds <= 48"
    Tier1B_Tier2A --> Tier2B_Split: "Proven > 48: split cheap spanning node across [t1, t2]"
    Tier2B_Split --> ColoredProgram: "Multi-instance DAG feasible <= 48"
    Tier2B_Split --> RejectCut: "Over budget: emit bottleneck antichain"
```

Pebbling runs in four escalated tiers:
- **Tier 1A (5 to 40 $\mu$s):** Dominance-collapsed portfolio of 6 priority rules (Last-Use Proximity, Generalized Ershov demand, Minimum Active-Cut, Target-Cone DFS, Reverse-DAG Dual, Peak-Biased Restart).
- **Tier 1B (0.5 to 3 ms):** Width-64 dominance-collapsed beam search deduplicated by scheduled-node bitsets, pruning states with peak $> 48$.
- **Tier 2A (`ExactOrderOracle`):** Contracts forced unary/self-op chains and pure $S_0$-rooted private trees into super-nodes carrying exact internal scratch demand, then runs exact dominance-collapsed branch-and-bound in `slpebble-pebble` or exact MILP/CP-SAT position ordering in `slpebble-cpsat` (keeping crate dependencies acyclic).
- **Tier 2B (Rematerialization):** Over the peak interval $[t_1, t_2]$, scores long-lived spanning nodes by reconstruction cost ($1$ for $1 = x/x$ or post-bottleneck 1-step recomputations, $2$ for 2-step), clones the cheapest splitter into a second instance serving post-$t_2$ consumers (`multi_instance = true`), and re-runs Tier 1/2A.

### 1.4 Persistence and Dual Zero-Trust Verification (`slpebble-store`, `slpebble-verify`)

SQLite runs in WAL mode (`synchronous = NORMAL`) storing `puzzles`, `bkp`, `elite_archive` (`rkyv` + `zstd` binary `ValueDag` blobs), `hypergraph_bridges`, and `bandit_stats`. Every BKP promotion requires strict replay verification and monotonic improvement (`instructions` strictly smaller, or tie with strictly lower `peak_regs` then smaller intermediate bit sum). All exported `submission.csv` files pass two independent gates:
1. `slpebble-verify`: standalone Rust binary depending strictly on `csv`, `serde`, `serde_json`, `clap` with zero shared `slpebble-*` code.
2. `scripts/verify_submission.py`: pure-Python standard-library arbitrary-precision verifier run via `.venv/bin/python`.

## 2. Layer 1: Algebraic Fingerprinter and Family Constructors

`slpebble-construct` avoids brittle whole-puzzle labels by constructing a typed **Target Affinity Graph** over $T$ using five diagnostic feature groups (< 100 ms/puzzle):
1. Smoothness, $P^+(t_i)$, coprime basis rank $|\mathcal{B}(T)|$, pairwise GCDs, and divisibility edges.
2. Nearest-neighbor gaps $|t_i - t_j|$ and difference-GCDs $\gcd(|t_i - t_j|, |t_k - t_l|)$.
3. Small-denominator continued-fraction ratios, exact de Weger integer LLL linear relations, and shifted roots $\lfloor t_i^{1/2} \rfloor, \lfloor t_i^{1/3} \rfloor$.
4. Pairwise intersections of 1-step backward neighborhoods $B_1(t_i, S_0 \cup F_1)$.
5. Scale, $|T|$, `headroom_ratio`, and tight-$V$ flag.

Connected components route target subsets to five constructors outputting diverse verified `CandidateDag` seeds:
- **Solver A (`tiny`):** Canonicalized IDA* with Zobrist hashing and admissible $\max(h_1, h_2, h_3)$ combining unique target count $h_1 = |T_{\text{rem}}|$, squaring-growth horizon $h_2$ under $M_{k+1} = \min(V, \max(M_k^2, 2M_k))$, and 1-step lookahead $h_3$, plus bounded exact MILP/CP-SAT certification (`L <= 16`).
- **Solver B (`multiplicative`):** Bernstein coprime basis + correlation-contracted composite super-atoms, co-optimized basis factory, and three Vector Addition-Subtraction Chain (VASC) topologies (signed Bos-Coster/Olivos with explicit $V$-guarded divisive overshoot skipping when $z \cdot b > V$, Pippenger frequent-subvector hub mining, and exponent-space exact Steiner optimization), plus $t = M \pm c$ impure wrappers.
- **Solver C (`shared`):** Four-probe latent hub mining (GCD/diff-GCD, CF ratio voting, integer LLL + simultaneous Diophantine approximation, shifted-root/$B_1$ intersections), directed arithmetic proximity graph, Chu-Liu/Edmonds Minimum Spanning Arborescence with greedy Steiner hub activation, and pool-aware beam decoding.
- **Solver D (`independent`):** Multi-scale dictionary engineering ($K \in \{4, 10, 16, 22, 28\}$) reserving 5 to 8 scratch slots, maximizing unique scale-weighted $F_2(P)$ log-bucket expansion plus Primitive D multi-target bridge votes, paired with entropy-preserving eviction when $|P| \ge 42$.
- **Solver E (`mixed`):** Three-phase backbone-first co-synthesis (structured sub-clusters first, scale-histogram audit, selective top-up for independent residuals, plus interleaved diversification seeds).

## 3. Layer 2: Factorization-Augmented CPU and GPU MITM

Let $F_0 = P$, $F_1(P)$ ($\le 4{,}500$ legal 1-step values), $F_2(P)$ ($\sim 5 \times 10^5$ legal 2-step values stored with `parent_f1_idx` for shared-root collapse), and $B_1(x, P)$ ($\le 150$ legal 1-step backward pre-images respecting $V$). Because every instruction reads at most two operands and every non-final intermediate feeds another, an unshared $k$-step single-target DAG consumes at most $k+1$ leaves from $P$, bounding distinct reachable values near $2^{7.4k + 5.4}$ and putting random 60-bit targets at an information-theoretic floor of roughly 7 to 8 steps.

- **CPU Primitives A, B, and D (`slpebble-mitm-cpu`):** Zero-allocation thread-local `FrontierScratch` runs Depth 1 to 4 bidirectional MITM (`F1`, `F2`, `B1`, `B2`) plus 64-bit factorization (7-base Sinclair Miller-Rabin, trial division to 97, batched-GCD Brent Pollard-Rho) across $t$ and every legal $N \in B_1(t, P)$ (skipping $t \cdot p > V$). Divisor pairs yield Topologies 3A, 3C (also via integer discriminant $\Delta = p^2 \pm 4t$), 4A, 4B, 4C (Diamond), 5A, 6A, and 7A. Primitive D ranks shared non-pool intermediates by global net step savings plus log-bucket entropy gain.
- **Affine-Product Scanner & Feature-Gated CUDA (`slpebble-mitm-gpu`):** Reduces $t = u \cdot v \pm w$ ($w < u$) from $O(|U| \cdot |F_2|)$ to $O(|U|)$ via Euclidean division $t = q u + r$: exact split ($r=0$), floor hit ($v = q, w = r$, unconditionally $\le t \le V$), and ceiling hit ($v = q+1, w = u - r$, strictly guarded by $u - r \le V - t$). For every $2 \le u \le 2^{60}$ with $\ell = \lceil \log_2 u \rceil \in [1, 60]$, setting $s = \ell - 1$ and $m = \lceil 2^{63+\ell}/u \rceil \le 2^{64}-1$ guarantees $t(mu - 2^{64+s}) < 2^{60+\ell} = 2^{61+s} < 2^{64+s}$ for all $t < 2^{60}$, so $\lfloor t / u \rfloor = \lfloor m t / 2^{64} \rfloor \gg s$ executes branchlessly without correction (`u = 1` handled explicitly). Stage 1 probes an L2-resident 32/64-byte sector-aligned blocked Bloom filter of $F_2(P)$, and Stage 2 verifies exact VRAM membership plus 1-step $B_1(x, P) \cap F_2(P)$ escalation. Every GPU candidate is verified on CPU via `checked_apply`.

## 4. Layer 3: Memetic LNS and Exact Steiner-DAG Recombination

```mermaid
flowchart LR
    Archive["Elite Diversity Archive (Cap 60-150)"] -->|"Sample Seeds"| LNS["Wave 1: Parallel LNS + SA Plateau Walk"]
    LNS -->|"Novelties + Provenance"| Archive
    Archive -->|"Union Hypergraph + Cross-Bridges"| Recomb["Wave 2: Exact Steiner Recombiner"]
    Recomb -->|"Check Peak <= 48"| PebbleCheck["Layer 0 Pebbling + Tier 2B Split"]
    PebbleCheck -->|"Feasible BKP Drop"| Ratchet["Wave 3: Update BKP and Re-Seed LNS"]
    PebbleCheck -->|"Proven > 48: Lazy Antichain Cut"| Recomb
    Ratchet --> Archive
```

- **Five Orthogonal LNS Operators (`slpebble-lns`):** Always compute legal context from all **non-descendants** $I(K) = \mathcal{V} \setminus \text{Desc}(K)$: (1) Joint Multi-Cone Cut Resynthesis; (2) Hub Perturbation & Suffix Rebuild; (3) Sliding-Window Target-Order Beam Search; (4) Bounded Value-Guarded `egg` E-Graph Rewrites (`Option<u64>` `Analysis` enforcing $1 \le v \le V$ and exact division, exporting both CSE drops and hyperedges); (5) Dead-Weight Pruning & Register-Pressure Squeeze. A Simulated Annealing walker accepts $\Delta = 0$ moves improving structural health potential $\Phi(G)$ and manages an Elite Archive preserving Jaccard novelty ($< 0.75$) or per-target exclusive-cone dominance.
- **Exact Union Hypergraph Recombiner (`slpebble-cpsat`):** Builds $\mathcal{H} = (\mathcal{V}, \mathcal{E})$ across archive candidates, mines additive, exact multiplicative/divisive (`({v, d}, Div -> v/d)` and `({v, v/d}, Div -> d)`), and 1-node cross-bridges, applies reachability and root-dominance pruning, and solves:

$$
\min \sum_{v \in \mathcal{V} \setminus S_0} x_v \quad \text{s.t.} \quad x_t = 1 \; (\forall t \in T_{\text{req}}), \quad \sum_{e \in \mathcal{E}^-(v)} y_e = x_v, \quad \sum_{e \in \mathcal{E}^-(v):\, u \in U_e} y_e \le x_u.
$$

Tarjan SCCs eliminate ordering variables across acyclic inter-SCC edges; SCCs with $2 \le |C| \le 150$ receive precedence constraints, while $|C| > 150$ use lazy external-support cuts $\sum_{v_e \in K_{\text{cyc}},\, U_e \cap K_{\text{cyc}} = \emptyset} y_e \ge x_{v^*}$. Large puzzles (> 4,000 nodes or 150+ ops) apply RINS consensus fixing and overlapping target-cluster solves. `ExactSolverBackend` isolates pure-Rust `microlp`/`pumpkin-solver`, Python container `ortools`/`scipy` subprocesses, and feature-gated `cpsat-rs`.

## 5. Layer 4: Bounds, Calibration, and Non-Stationary Thompson Bandit

`slpebble-orchestrator` computes Tier A certified hard lower bounds (target count, squaring-growth envelope, 1-step reachability/disjoint-$B_1$ floor, exact tiny certificates) and Tier B within-family 10th-percentile quantile floors $\hat{L}_p^{\text{ach}}$ calibrated conditionally on structural features (never using practice-set marginal family proportions). Three hardware queues (GPU, Heavy-CPU, Fast-CPU) dispatch `(puzzle, operator)` arms via discounted Gamma-Poisson Thompson Sampling:

$$
\alpha_{p,m} \leftarrow \gamma_m \alpha_{p,m} + (1 - \gamma_m)\alpha_{p,m}^{\text{floor}} + \Delta L, \qquad \beta_{p,m} \leftarrow \gamma_m \beta_{p,m} + (1 - \gamma_m)\beta_{p,m}^{(0)} + c,
$$

sampling $\tilde{\lambda}_{p,m} \sim \text{Gamma}(\alpha_{p,m}, \text{scale} = 1 / \beta_{p,m})$, scaled by lineage-novelty freshness reheating $F(\nu_{p,m}) = 1 + \theta_{\text{fresh}} e^{-t_{\text{spent}}/\tau}$ and precondition indicators, with 50/50 delayed provenance credit splitting when CP-SAT selects operator-discovered hyperedges. Rolling atomic exports run automatically after every batch of $\ge 5$ instructions saved and pass dual verification.
