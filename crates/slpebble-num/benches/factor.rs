//! Ring 3 criterion micro-benchmark for 64-bit factorization near 10^18.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use slpebble_num::{factor_into, is_prime_u64};

fn make_1000_semiprimes() -> Vec<u64> {
    // Generate 1,000 deterministic well-separated ~60-bit semiprimes near 10^18
    // (p in ~3e8..6.5e8, q in ~7.5e8..1.3e9 so |p - q| is large).
    let mut primes_p = Vec::with_capacity(150);
    for i in 0..150u64 {
        let mut cand = 300_000_001 + i * 2_100_000;
        while !is_prime_u64(cand) {
            cand += 2;
        }
        primes_p.push(cand);
    }
    let mut primes_q = Vec::with_capacity(150);
    for i in 0..150u64 {
        let mut cand = 750_000_001 + i * 3_500_000;
        while !is_prime_u64(cand) {
            cand += 2;
        }
        primes_q.push(cand);
    }

    let mut out = Vec::with_capacity(1_000);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..1_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let p = primes_p[(state >> 32) as usize % primes_p.len()];
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let q = primes_q[(state >> 32) as usize % primes_q.len()];
        out.push(p * q);
    }
    out
}

fn make_1000_random_60bit() -> Vec<u64> {
    let lo = 250_000_000_000_000_000u64;
    let span = 1_000_000_000_000_000_000u64 - lo + 1;
    let mut out = Vec::with_capacity(1_000);
    let mut state = 0x517C_C1B7_2722_0A95u64;
    for _ in 0..1_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let hi = u128::from(state) * u128::from(span);
        out.push(lo + ((hi >> 64) as u64));
    }
    out
}

fn bench_factor_1000_semiprimes(c: &mut Criterion) {
    let semiprimes = make_1000_semiprimes();
    c.bench_function("factor_1000_semiprimes_near_1e18", |b| {
        let mut out = Vec::with_capacity(16);
        let mut scratch = Vec::with_capacity(16);
        b.iter(|| {
            let mut sum = 0u64;
            for &n in &semiprimes {
                factor_into(black_box(n), &mut out, &mut scratch);
                sum = sum.wrapping_add(out[0].0);
            }
            sum
        });
    });

    let random_60bit = make_1000_random_60bit();
    c.bench_function("factor_1000_random_60bit", |b| {
        let mut out = Vec::with_capacity(16);
        let mut scratch = Vec::with_capacity(16);
        b.iter(|| {
            let mut sum = 0u64;
            for &n in &random_60bit {
                factor_into(black_box(n), &mut out, &mut scratch);
                sum = sum.wrapping_add(out[0].0);
            }
            sum
        });
    });
}

criterion_group!(benches, bench_factor_1000_semiprimes);
criterion_main!(benches);
