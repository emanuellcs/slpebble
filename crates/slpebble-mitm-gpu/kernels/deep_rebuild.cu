#include <stdint.h>

#define HORNER_MAX_SHARED_V 256U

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

__device__ __forceinline__ void rec60_div_rem_dev(
    uint64_t t,
    uint64_t divisor,
    uint64_t magic,
    uint32_t shift,
    uint64_t* out_q,
    uint64_t* out_r
) {
    uint64_t q = (divisor == 1ULL)
        ? t
        : ((uint64_t)__umul64hi((unsigned long long)t, (unsigned long long)magic) >> shift);
    *out_q = q;
    *out_r = t - q * divisor;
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

__device__ __forceinline__ bool membership_check_dev(
    const uint32_t* __restrict__ bloom_words,
    uint32_t num_blocks,
    const uint64_t* __restrict__ table_keys,
    uint32_t table_mask,
    uint64_t key
) {
    if (key == 0ULL) {
        return false;
    }
    if (num_blocks > 0U && !bloom_contains_dev(bloom_words, num_blocks, key)) {
        return false;
    }
    return hash_table_contains_dev(table_keys, table_mask, key);
}

__device__ __forceinline__ void warp_emit_lat22(
    bool hit,
    uint64_t left,
    uint64_t right,
    uint32_t op,
    uint64_t* __restrict__ hit_left,
    uint64_t* __restrict__ hit_right,
    uint32_t* __restrict__ hit_op,
    uint32_t* __restrict__ hit_count,
    uint32_t max_hits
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
        base = atomicAdd(hit_count, total);
    }
    base = __shfl_sync(active, base, leader);
    if (hit) {
        uint32_t mask_before = (lane == 0) ? 0U : ((1U << lane) - 1U);
        uint32_t slot = base + (uint32_t)__popc(ballot & mask_before);
        if (slot < max_hits) {
            hit_left[slot] = left;
            hit_right[slot] = right;
            hit_op[slot] = op;
        }
    }
}

extern "C" __global__ void deep_rebuild_lateral_22(
    const uint64_t* __restrict__ d_vals,
    const uint64_t* __restrict__ d_magics,
    const uint8_t* __restrict__ d_shifts,
    uint32_t num_d_scan,
    uint64_t target,
    uint64_t target_magic,
    uint8_t target_shift,
    uint64_t value_limit,
    const uint32_t* __restrict__ d_bloom_words,
    uint32_t d_num_blocks,
    const uint64_t* __restrict__ d_table_keys,
    uint32_t d_table_mask,
    uint64_t* __restrict__ hit_left,
    uint64_t* __restrict__ hit_right,
    uint32_t* __restrict__ hit_op,
    uint32_t* __restrict__ hit_count,
    uint32_t max_hits
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < num_d_scan) && (target >= 1ULL) && (target <= value_limit);
    uint64_t d = valid ? d_vals[idx] : 1ULL;
    uint64_t dm = valid ? d_magics[idx] : 0ULL;
    uint32_t ds = valid ? (uint32_t)d_shifts[idx] : 0U;
    if (d == 0ULL || d > value_limit) {
        valid = false;
    }

    // 0: Add (d + other = target)
    uint64_t other0 = (valid && d < target) ? (target - d) : 0ULL;
    bool hit0 = valid && (d < target)
        && membership_check_dev(d_bloom_words, d_num_blocks, d_table_keys, d_table_mask, other0);
    warp_emit_lat22(hit0, d, other0, 0U, hit_left, hit_right, hit_op, hit_count, max_hits);

    // 1: Sub forward (d - other = target)
    uint64_t other1 = (valid && d > target) ? (d - target) : 0ULL;
    bool hit1 = valid && (d > target)
        && membership_check_dev(d_bloom_words, d_num_blocks, d_table_keys, d_table_mask, other1);
    warp_emit_lat22(hit1, d, other1, 1U, hit_left, hit_right, hit_op, hit_count, max_hits);

    // 2: Sub reversed (other - d = target)
    bool ok2 = valid && (d <= value_limit - target);
    uint64_t other2 = ok2 ? (target + d) : 0ULL;
    bool hit2 = ok2
        && membership_check_dev(d_bloom_words, d_num_blocks, d_table_keys, d_table_mask, other2);
    warp_emit_lat22(hit2, other2, d, 1U, hit_left, hit_right, hit_op, hit_count, max_hits);

    // 3: Mul (d * other = target) via precomputed reciprocal of d
    uint64_t q3 = 0ULL;
    uint64_t r3 = 1ULL;
    if (valid && d >= 2ULL && target > d) {
        rec60_div_rem_dev(target, d, dm, ds, &q3, &r3);
    }
    bool hit3 = valid && (d >= 2ULL) && (target > d) && (r3 == 0ULL) && (q3 >= 2ULL)
        && membership_check_dev(d_bloom_words, d_num_blocks, d_table_keys, d_table_mask, q3);
    warp_emit_lat22(hit3, d, q3, 2U, hit_left, hit_right, hit_op, hit_count, max_hits);

    // 4: Div forward (d / other = target) via precomputed reciprocal of target
    uint64_t q4 = 0ULL;
    uint64_t r4 = 1ULL;
    if (valid && d > target) {
        rec60_div_rem_dev(d, target, target_magic, (uint32_t)target_shift, &q4, &r4);
    }
    bool hit4 = valid && (d > target) && (r4 == 0ULL) && (q4 >= 2ULL)
        && membership_check_dev(d_bloom_words, d_num_blocks, d_table_keys, d_table_mask, q4);
    warp_emit_lat22(hit4, d, q4, 3U, hit_left, hit_right, hit_op, hit_count, max_hits);

    // 5: Div reversed (other / d = target) via __umul64hi ceiling check
    uint64_t other5 = 0ULL;
    bool ok5 = valid && (d >= 2ULL) && mul_le_limit_dev(target, d, value_limit, &other5);
    bool hit5 = ok5
        && membership_check_dev(d_bloom_words, d_num_blocks, d_table_keys, d_table_mask, other5);
    warp_emit_lat22(hit5, other5, d, 3U, hit_left, hit_right, hit_op, hit_count, max_hits);
}

__device__ __forceinline__ void warp_emit_horner(
    bool hit,
    uint32_t y2_idx,
    uint32_t b_idx,
    uint32_t c_idx,
    uint32_t inv2,
    uint32_t inv3,
    uint64_t s_val,
    uint32_t* __restrict__ hit_y2_idx,
    uint32_t* __restrict__ hit_bc_packed,
    uint32_t* __restrict__ hit_inv_packed,
    uint64_t* __restrict__ hit_s,
    uint32_t* __restrict__ hit_count,
    uint32_t max_hits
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
        base = atomicAdd(hit_count, total);
    }
    base = __shfl_sync(active, base, leader);
    if (hit) {
        uint32_t mask_before = (lane == 0) ? 0U : ((1U << lane) - 1U);
        uint32_t slot = base + (uint32_t)__popc(ballot & mask_before);
        if (slot < max_hits) {
            hit_y2_idx[slot] = y2_idx;
            hit_bc_packed[slot] = (b_idx << 16) | (c_idx & 0xFFFFU);
            hit_inv_packed[slot] = (inv2 << 8) | (inv3 & 0xFFU);
            hit_s[slot] = s_val;
        }
    }
}

__device__ __forceinline__ bool horner_inv_branch(
    uint32_t inv_code,
    uint64_t cur,
    uint64_t v,
    uint64_t v_magic,
    uint32_t v_shift,
    uint64_t value_limit,
    uint64_t* out_prev
) {
    if (cur == 0ULL || v == 0ULL || cur > value_limit || v > value_limit) {
        return false;
    }
    switch (inv_code) {
        case 0U:
            if (cur > v) {
                *out_prev = cur - v;
                return true;
            }
            return false;
        case 1U:
            if (v <= value_limit - cur) {
                *out_prev = cur + v;
                return true;
            }
            return false;
        case 2U:
            if (v > cur) {
                *out_prev = v - cur;
                return true;
            }
            return false;
        case 3U:
            if (v >= 2ULL && cur > v) {
                uint64_t q = 0ULL;
                uint64_t r = 1ULL;
                rec60_div_rem_dev(cur, v, v_magic, v_shift, &q, &r);
                if (r == 0ULL && q >= 2ULL) {
                    *out_prev = q;
                    return true;
                }
            }
            return false;
        case 4U:
            if (v >= 2ULL) {
                return mul_le_limit_dev(cur, v, value_limit, out_prev);
            }
            return false;
        case 5U:
            if (cur >= 2ULL && v > cur && (v % cur) == 0ULL) {
                *out_prev = v / cur;
                return true;
            }
            return false;
        default:
            return false;
    }
}

extern "C" __global__ void deep_rebuild_horner(
    const uint64_t* __restrict__ v_keep,
    const uint64_t* __restrict__ v_magics,
    const uint8_t* __restrict__ v_shifts,
    uint32_t num_v,
    const uint64_t* __restrict__ y2_vals,
    uint32_t num_y2,
    uint64_t value_limit,
    const uint32_t* __restrict__ e1_bloom_words,
    uint32_t e1_num_blocks,
    const uint64_t* __restrict__ e1_table_keys,
    uint32_t e1_table_mask,
    uint32_t* __restrict__ hit_y2_idx,
    uint32_t* __restrict__ hit_bc_packed,
    uint32_t* __restrict__ hit_inv_packed,
    uint64_t* __restrict__ hit_s,
    uint32_t* __restrict__ hit_count,
    uint32_t max_hits
) {
    __shared__ uint64_t s_v[HORNER_MAX_SHARED_V];
    __shared__ uint64_t s_magic[HORNER_MAX_SHARED_V];
    __shared__ uint8_t s_shift[HORNER_MAX_SHARED_V];
    __shared__ uint64_t s_y1[6];
    __shared__ uint32_t s_inv2[6];
    __shared__ uint32_t s_y1_cnt;

    uint32_t n_v = (num_v > HORNER_MAX_SHARED_V) ? HORNER_MAX_SHARED_V : num_v;
    for (uint32_t i = threadIdx.x; i < n_v; i += blockDim.x) {
        s_v[i] = v_keep[i];
        s_magic[i] = v_magics[i];
        s_shift[i] = v_shifts[i];
    }
    __syncthreads();

    uint32_t b_idx = blockIdx.x;
    if (b_idx >= n_v || n_v == 0U || num_y2 == 0U) {
        return;
    }
    uint64_t b_val = s_v[b_idx];
    uint64_t b_magic = s_magic[b_idx];
    uint32_t b_shift = (uint32_t)s_shift[b_idx];

    for (uint32_t y2_idx = blockIdx.y; y2_idx < num_y2; y2_idx += gridDim.y) {
        if (threadIdx.x == 0U) {
            uint64_t y2 = y2_vals[y2_idx];
            uint32_t cnt = 0U;
            #pragma unroll
            for (uint32_t inv2 = 0U; inv2 < 6U; ++inv2) {
                uint64_t y1 = 0ULL;
                if (horner_inv_branch(inv2, y2, b_val, b_magic, b_shift, value_limit, &y1)) {
                    s_y1[cnt] = y1;
                    s_inv2[cnt] = inv2;
                    cnt += 1U;
                }
            }
            s_y1_cnt = cnt;
        }
        __syncthreads();

        uint32_t y1_cnt = s_y1_cnt;

        // Direct 3-op check: s = y1 in E_{<=1}(V_keep).
        bool direct_valid = (threadIdx.x < y1_cnt);
        uint64_t d_y1 = direct_valid ? s_y1[threadIdx.x] : 0ULL;
        uint32_t d_inv2 = direct_valid ? s_inv2[threadIdx.x] : 0U;
        bool direct_hit = direct_valid
            && membership_check_dev(
                e1_bloom_words, e1_num_blocks, e1_table_keys, e1_table_mask, d_y1
            );
        warp_emit_horner(
            direct_hit,
            y2_idx,
            b_idx,
            0xFFFFU,
            d_inv2,
            255U,
            d_y1,
            hit_y2_idx,
            hit_bc_packed,
            hit_inv_packed,
            hit_s,
            hit_count,
            max_hits
        );

        // Full 4-op Horner step: invert y1 by c in V_keep and probe E_{<=1}(V_keep).
        for (uint32_t k = 0U; k < y1_cnt; ++k) {
            uint64_t y1 = s_y1[k];
            uint32_t inv2 = s_inv2[k];
            for (uint32_t c_base = 0U; c_base < n_v; c_base += blockDim.x) {
                uint32_t c_idx = c_base + threadIdx.x;
                bool c_valid = (c_idx < n_v);
                uint64_t c_val = c_valid ? s_v[c_idx] : 1ULL;
                uint64_t c_magic = c_valid ? s_magic[c_idx] : 0ULL;
                uint32_t c_shift = c_valid ? (uint32_t)s_shift[c_idx] : 0U;

                #pragma unroll
                for (uint32_t inv3 = 0U; inv3 < 6U; ++inv3) {
                    uint64_t s_cand = 0ULL;
                    bool ok = c_valid
                        && horner_inv_branch(
                            inv3, y1, c_val, c_magic, c_shift, value_limit, &s_cand
                        );
                    bool hit = ok
                        && membership_check_dev(
                            e1_bloom_words, e1_num_blocks, e1_table_keys, e1_table_mask, s_cand
                        );
                    warp_emit_horner(
                        hit,
                        y2_idx,
                        b_idx,
                        c_idx,
                        inv2,
                        inv3,
                        s_cand,
                        hit_y2_idx,
                        hit_bc_packed,
                        hit_inv_packed,
                        hit_s,
                        hit_count,
                        max_hits
                    );
                }
            }
        }
        __syncthreads();
    }
}
