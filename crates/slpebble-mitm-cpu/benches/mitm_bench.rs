//! Ring 3 criterion benchmarks for `F1+F2` frontier building and `fast_repair` synthesis.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use slpebble_mitm_cpu::{
    FrontierScratch, MitmConfig, TargetScratch, build_frontiers, search_target,
};

fn make_pool_44() -> Vec<u64> {
    let mut pool = Vec::with_capacity(44);
    // 12 small atoms
    pool.extend([1u64, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]);

    let mut state = 0x1234_5678_9ABC_DEF0u64;
    // 16 mid-scale values in [1_000, 50_000_000) so products <= 10^18 populate F2 densely.
    while pool.len() < 28 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let cand = 1_000 + ((state >> 16) % 49_999_000);
        if !pool.contains(&cand) {
            pool.push(cand);
        }
    }
    // 16 large values in [10^9, 10^16).
    while pool.len() < 44 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let cand = 1_000_000_000 + ((state >> 10) % 9_999_999_000_000_000);
        if !pool.contains(&cand) {
            pool.push(cand);
        }
    }
    pool
}

fn bench_mitm_cpu(c: &mut Criterion) {
    let pool = make_pool_44();
    let value_limit = 1_000_000_000_000_000_000u64;

    let mut scratch = FrontierScratch::new();
    // Warm capacity once so benchmark measures steady-state zero-alloc frontier builds.
    build_frontiers(&pool, value_limit, &mut scratch);

    c.bench_function("build_frontiers_p44", |b| {
        b.iter(|| {
            build_frontiers(black_box(&pool), black_box(value_limit), &mut scratch);
            scratch.f2.len()
        });
    });

    build_frontiers(&pool, value_limit, &mut scratch);
    let hit_target = (pool[12] + pool[13]) * pool[14] + pool[28];
    assert!(hit_target <= value_limit);

    let fast_cfg = MitmConfig::fast_repair();
    let mut tscratch = TargetScratch::default();
    assert!(
        search_target(&scratch, hit_target, &fast_cfg, &mut tscratch).is_some(),
        "depth-3 hit benchmark target must be synthesized"
    );

    c.bench_function("fast_repair_depth3_hit", |b| {
        b.iter(|| {
            search_target(&scratch, black_box(hit_target), &fast_cfg, &mut tscratch)
                .map_or(0, |path| path.cost())
        });
    });

    let miss_target = 777_123_456_789_012_341u64;
    c.bench_function("fast_repair_miss_60bit", |b| {
        b.iter(|| {
            search_target(&scratch, black_box(miss_target), &fast_cfg, &mut tscratch)
                .map_or(0, |path| path.cost())
        });
    });
}

criterion_group!(benches, bench_mitm_cpu);
criterion_main!(benches);
