//! Ring 3 criterion micro-benchmark for Tier 1A pebbling on a 300-node DAG.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use slpebble_core::{NodeId, Op, Puzzle, ValueDag, checked_apply};
use slpebble_pebble::schedule_tier1a_unchecked;

fn make_300_node_dag() -> (Puzzle, ValueDag) {
    let starts = vec![3, 5, 7, 11];
    let value_limit = 1_000_000_000_000_000_000u64;
    let mut puzzle = Puzzle {
        id: "bench_300".to_owned(),
        starting_values: starts,
        targets: Vec::new(),
        value_limit,
        registers: 48,
    };
    let (mut dag, _) = ValueDag::with_roots(&puzzle);

    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_rand = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        state
    };

    let mut attempts = 0usize;
    while dag.op_count() < 300 && attempts < 20_000 {
        attempts += 1;
        let n = dag.nodes.len();
        let window_lo = n.saturating_sub(24);
        let a = if next_rand() % 4 == 0 {
            (next_rand() as usize) % n.min(20)
        } else {
            window_lo + ((next_rand() as usize) % (n - window_lo))
        };
        let b = window_lo + ((next_rand() as usize) % (n - window_lo));
        let op = match next_rand() % 4 {
            0 => Op::Add,
            1 => Op::Sub,
            2 => Op::Mul,
            _ => Op::Div,
        };
        let va = dag.nodes[a].val;
        let vb = dag.nodes[b].val;
        if let Some(res) = checked_apply(op, va, vb, value_limit)
            && !dag.nodes.iter().any(|x| x.val == res)
        {
            dag.push_op(res, op, NodeId(a as u32), NodeId(b as u32));
        }
    }

    let len = dag.nodes.len();
    let mut targets: Vec<u64> = dag.nodes[len.saturating_sub(30)..]
        .iter()
        .map(|n| n.val)
        .collect();
    targets.sort_unstable();
    targets.dedup();
    puzzle.targets = targets;
    dag.canonicalize(&puzzle)
        .expect("canonicalize 300-node dag");
    (puzzle, dag)
}

fn bench_tier1a(c: &mut Criterion) {
    let (puzzle, dag) = make_300_node_dag();
    assert!(dag.op_count() >= 150);
    slpebble_core::verify_dag(&puzzle, &dag).expect("verified bench dag");
    c.bench_function("tier1a_schedule_300_ops", |b| {
        b.iter(|| schedule_tier1a_unchecked(black_box(&dag)).unwrap());
    });
}

criterion_group!(benches, bench_tier1a);
criterion_main!(benches);
