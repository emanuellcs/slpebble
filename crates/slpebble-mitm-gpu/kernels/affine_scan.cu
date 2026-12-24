#include <stdint.h>

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ bool mul_le_limit_dev(
    uint64_t a,
    uint64_t b,
    uint64_t limit,
    uint64_t* out_prod
) {
    uint64_t hi = (uint64_t)__umul64hi((unsigned long long)a, (unsigned long long)b);
    if (hi != 0ULL) {
        return false;
    }
    uint64_t prod = a * b;
    if (prod > limit) {
        return false;
    }
    *out_prod = prod;
    return true;
}

__device__ __forceinline__ bool bloom_contains_dev(
    const uint32_t* __restrict__ bloom_words,
    uint32_t num_blocks,
    uint64_t val
) {
    if (num_blocks == 0U) {
        return false;
    }
    uint64_t h1 = splitmix64_dev(val);
    uint64_t h2 = splitmix64_dev(val ^ 0x9E3779B97F4A7C15ULL);
    uint64_t block_idx = ((h2 >> 32) * (uint64_t)num_blocks) >> 32;
    uint32_t base = (uint32_t)block_idx * 8U;

    #pragma unroll
    for (int lane = 0; lane < 6; ++lane) {
        uint32_t bit = (uint32_t)((h1 >> (lane * 5)) & 31ULL);
        if ((bloom_words[base + lane] & (1U << bit)) == 0U) {
            return false;
        }
    }
    #pragma unroll
    for (int lane = 6; lane < 8; ++lane) {
        uint32_t bit = (uint32_t)((h2 >> ((lane - 6) * 5)) & 31ULL);
        if ((bloom_words[base + lane] & (1U << bit)) == 0U) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool w_passes_filter_dev(
    uint64_t w,
    uint32_t max_w_bits,
    const uint32_t* __restrict__ w_bloom_words,
    uint32_t w_num_blocks
) {
    if (w == 0ULL) {
        return true;
    }
    if (max_w_bits > 0U && max_w_bits < 64U) {
        uint32_t bits = 64U - (uint32_t)__clzll((unsigned long long)w);
        if (bits > max_w_bits) {
            return false;
        }
    }
    if (w_num_blocks > 0U && !bloom_contains_dev(w_bloom_words, w_num_blocks, w)) {
        return false;
    }
    return true;
}

__device__ __forceinline__ bool hash_table_contains_dev(
    const uint64_t* __restrict__ table_keys,
    uint32_t table_mask,
    uint64_t key
) {
    if (key == 0ULL) {
        return false;
    }
    uint32_t slot = (uint32_t)splitmix64_dev(key) & table_mask;
    while (true) {
        uint64_t cur = table_keys[slot];
        if (cur == key) {
            return true;
        }
        if (cur == 0ULL) {
            return false;
        }
        slot = (slot + 1U) & table_mask;
    }
}

__device__ __forceinline__ void warp_emit_candidate(
    bool hit,
    uint32_t target_idx,
    uint32_t u_idx,
    uint32_t is_ceil,
    uint32_t* __restrict__ stage1_packed,
    uint32_t* __restrict__ stage1_u,
    uint32_t* __restrict__ stage1_count,
    uint32_t max_stage1
) {
    uint32_t active = __activemask();
    uint32_t ballot = __ballot_sync(active, hit ? 1 : 0);
    if (ballot == 0U) {
        return;
    }
    int lane = (int)(threadIdx.x & 31U);
    int leader = __ffs(ballot) - 1;
    uint32_t total = (uint32_t)__popc(ballot);
    uint32_t base = 0U;
    if (lane == leader) {
        base = atomicAdd(stage1_count, total);
    }
    base = __shfl_sync(active, base, leader);
    if (hit) {
        uint32_t mask_before = (lane == 0) ? 0U : ((1U << lane) - 1U);
        uint32_t out_idx = base + (uint32_t)__popc(ballot & mask_before);
        if (out_idx < max_stage1) {
            stage1_packed[out_idx] = (target_idx << 1) | (is_ceil & 1U);
            stage1_u[out_idx] = u_idx;
        }
    }
}

extern "C" __global__ void affine_scan_stage1(
    const uint64_t* __restrict__ u_vals,
    const uint64_t* __restrict__ u_magics,
    const uint8_t* __restrict__ u_shifts,
    uint32_t num_u,
    const uint64_t* __restrict__ targets,
    uint32_t num_targets,
    const uint32_t* __restrict__ bloom_words,
    uint32_t num_blocks,
    uint32_t max_w_bits,
    const uint32_t* __restrict__ w_bloom_words,
    uint32_t w_num_blocks,
    uint64_t value_limit,
    uint32_t* __restrict__ stage1_packed,
    uint32_t* __restrict__ stage1_u,
    uint32_t* __restrict__ stage1_count,
    uint32_t max_stage1
) {
    uint32_t u_idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid_u = (u_idx < num_u);
    uint64_t u = valid_u ? u_vals[u_idx] : 1ULL;
    uint64_t magic = valid_u ? u_magics[u_idx] : 0ULL;
    uint32_t shift = valid_u ? (uint32_t)u_shifts[u_idx] : 0U;

    for (uint32_t ti = blockIdx.y; ti < num_targets; ti += gridDim.y) {
        uint64_t t = targets[ti];
        bool ok_t = valid_u && (u >= 1ULL) && (t >= 1ULL) && (t <= value_limit);

        uint64_t q = 0ULL;
        uint64_t r = 0ULL;
        if (ok_t) {
            q = (u == 1ULL)
                ? t
                : ((uint64_t)__umul64hi((unsigned long long)t, (unsigned long long)magic) >> shift);
            r = t - q * u;
        }

        bool floor_hit = ok_t && (q >= 1ULL) && (r == 0ULL || r <= value_limit)
            && w_passes_filter_dev(r, max_w_bits, w_bloom_words, w_num_blocks)
            && bloom_contains_dev(bloom_words, num_blocks, q);
        warp_emit_candidate(
            floor_hit, ti, u_idx, 0U, stage1_packed, stage1_u, stage1_count, max_stage1
        );

        uint64_t comp = ok_t && (r > 0ULL) ? (u - r) : 0ULL;
        bool ceil_hit = ok_t && (r > 0ULL) && (comp <= (value_limit - t))
            && w_passes_filter_dev(comp, max_w_bits, w_bloom_words, w_num_blocks)
            && bloom_contains_dev(bloom_words, num_blocks, q + 1ULL);
        warp_emit_candidate(
            ceil_hit, ti, u_idx, 1U, stage1_packed, stage1_u, stage1_count, max_stage1
        );
    }
}

extern "C" __global__ void affine_scan_stage2(
    const uint32_t* __restrict__ stage1_packed,
    const uint32_t* __restrict__ stage1_u,
    uint32_t num_stage1,
    const uint64_t* __restrict__ u_vals,
    const uint64_t* __restrict__ u_magics,
    const uint8_t* __restrict__ u_shifts,
    const uint64_t* __restrict__ targets,
    const uint64_t* __restrict__ f2_table_keys,
    uint32_t f2_table_mask,
    uint64_t value_limit,
    uint32_t* __restrict__ hit_target_u_flags,
    uint64_t* __restrict__ hit_v,
    uint64_t* __restrict__ hit_w,
    uint32_t* __restrict__ hit_count,
    uint32_t max_hits
) {
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = false;
    uint32_t ti = 0U;
    uint32_t u_idx = 0U;
    uint64_t v = 0ULL;
    uint64_t w = 0ULL;
    uint32_t flags = 0U;

    if (cid < num_stage1) {
        uint32_t packed = stage1_packed[cid];
        ti = packed >> 1;
        uint32_t is_ceil = packed & 1U;
        u_idx = stage1_u[cid];

        uint64_t t = targets[ti];
        uint64_t u = u_vals[u_idx];
        uint64_t magic = u_magics[u_idx];
        uint32_t shift = (uint32_t)u_shifts[u_idx];

        uint64_t q = (u == 1ULL)
            ? t
            : ((uint64_t)__umul64hi((unsigned long long)t, (unsigned long long)magic) >> shift);
        uint64_t r = t - q * u;

        uint64_t prod = 0ULL;
        bool arith_ok = false;

        if (is_ceil == 0U) {
            if (q >= 1ULL && (r == 0ULL || r <= value_limit)) {
                v = q;
                if (mul_le_limit_dev(u, v, value_limit, &prod)) {
                    if (r == 0ULL) {
                        if (prod == t) {
                            w = 0ULL;
                            flags = 2U;
                            arith_ok = true;
                        }
                    } else if (r <= value_limit - prod && prod + r == t) {
                        w = r;
                        flags = 1U;
                        arith_ok = true;
                    }
                }
            }
        } else if (r > 0ULL && (u - r) <= (value_limit - t)) {
            v = q + 1ULL;
            w = u - r;
            if (mul_le_limit_dev(u, v, value_limit, &prod) && prod > w && (prod - w) == t) {
                flags = 0U;
                arith_ok = true;
            }
        }

        if (arith_ok && hash_table_contains_dev(f2_table_keys, f2_table_mask, v)) {
            keep = true;
        }
    }

    uint32_t active = __activemask();
    uint32_t ballot = __ballot_sync(active, keep ? 1 : 0);
    if (ballot == 0U) {
        return;
    }
    int lane = (int)(threadIdx.x & 31U);
    int leader = __ffs(ballot) - 1;
    uint32_t total = (uint32_t)__popc(ballot);
    uint32_t base = 0U;
    if (lane == leader) {
        base = atomicAdd(hit_count, total);
    }
    base = __shfl_sync(active, base, leader);
    if (keep) {
        uint32_t mask_before = (lane == 0) ? 0U : ((1U << lane) - 1U);
        uint32_t slot = base + (uint32_t)__popc(ballot & mask_before);
        if (slot < max_hits) {
            hit_target_u_flags[slot * 2U] = (ti << 2) | (flags & 3U);
            hit_target_u_flags[slot * 2U + 1U] = u_idx;
            hit_v[slot] = v;
            hit_w[slot] = w;
        }
    }
}
