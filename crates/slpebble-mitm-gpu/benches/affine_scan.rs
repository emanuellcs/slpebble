//! Ring 3 criterion benchmark for 60-bit Granlund-Montgomery blocked-Bloom CPU affine scanning.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use slpebble_mitm_cpu::AffineScanner;
use slpebble_mitm_gpu::CpuAffineScanner;

fn bench_affine_scan(c: &mut Criterion) {
    let value_limit = 1_000_000_000_000_000_000u64;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state
    };

    let f2_values: Vec<u64> = (0..65_536)
        .map(|_| 1_000 + (next_u64() % 1_000_000_000_000u64))
        .collect();
    let u_candidates: Vec<u64> = (0..1_024)
        .map(|_| 2 + (next_u64() % 10_000_000u64))
        .collect();
    let mut targets: Vec<u64> = (0..31)
        .map(|_| 10_000_000 + (next_u64() % 900_000_000_000_000_000u64))
        .collect();
    targets.push(u_candidates[17] * f2_values[23] + 19);

    let scanner = CpuAffineScanner::default();
    c.bench_function("cpu_affine_scan_u1024_f2_64k_t32", |b| {
        b.iter(|| {
            scanner.scan_affine(
                black_box(&u_candidates),
                black_box(&f2_values),
                black_box(&targets),
                black_box(value_limit),
                16,
            )
        });
    });
}

criterion_group!(benches, bench_affine_scan);
criterion_main!(benches);
