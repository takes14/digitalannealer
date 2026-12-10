/**
 * @file da_update_dense.cu
 * @brief Dense mode Digital Annealer kernels and their host-side launchers.
 *
 * Each sweep is one parallel trial of the Digital Annealer (Aramon et al. 2019):
 * every spin i is accepted independently when ΔE_i − E_off ≤ −ln(u_i)/β,
 * one accepted spin is chosen uniformly at random and flipped, and the dynamic
 * offset E_off resets to 0 on a flip or grows by offset_delta otherwise.
 *
 * Two update kernels implement that transition:
 *
 * 1. **daUpdateDenseRegKernel<FloatT, K>** (N ≤ K_max × blockDim): every thread
 *    owns K spins (i = tid + k·blockDim) and keeps their ΔE, signs, the offset and
 *    the running energy in registers.  An accepted sweep costs two block barriers
 *    (scan, selection broadcast) and a rejected sweep one; there is no serial
 *    section.  The owning thread picks its candidate from an acceptance bitmask,
 *    and the next sweep's random numbers are generated while the selected J row
 *    is in flight.
 *
 * 2. **daUpdateDenseKernel<FloatT>** (larger N): spins and ΔE live in global
 *    memory.  It shares the single-barrier scan and stateless selection; only
 *    the owning thread replays its own acceptance draws to locate the
 *    candidate.  (A shared-memory-resident layout would need ≥ 5 bytes per spin,
 *    far above the 48 KB per-block limit at the sizes that reach this kernel.)
 *
 * Randomness is stateless Philox4x32-10 (see rng.cuh): acceptance draws are
 * addressed by (sweep, element group, thread, replica) with one block serving
 * 4 floats or 2 doubles, and the candidate index by (sweep, replica) in a
 * separate tag, so the two streams never overlap and no RNG state is stored.
 */

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../utils/cuda_check.cuh"
#include "../utils/kernel_forward_decl.cuh"
#include "../utils/rng.cuh"

namespace digitalannealer {

namespace {

constexpr unsigned kFullWarpMask = 0xFFFFFFFFu;

/// Threads per block for the warp-per-row initial ΔE kernel.
constexpr int kInitialDeltaEThreads = 256;

/// Target block count used to size the replica dimension of the initial ΔE grid.
constexpr int kInitialDeltaETargetBlocks = 4096;

/// Sum @p value across a full warp; every lane receives the total.
template <typename FloatT>
__device__ __forceinline__ FloatT warpReduceSum(FloatT value) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        value += __shfl_xor_sync(kFullWarpMask, value, d);
    }
    return value;
}

/// Inclusive warp scan of @p value using shuffles.
__device__ __forceinline__ int warpInclusiveScan(int value, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(kFullWarpMask, value, d);
        if (lane >= d)
            value += up;
    }
    return value;
}

struct BlockScanResult {
    int exclusive;  ///< Candidates owned by lower thread indices.
    int total;      ///< Candidates in the whole block.
};

/**
 * @brief Block-wide exclusive scan of one int per thread with a single barrier.
 *
 * Lane 31 of each warp publishes its warp total to @p warp_totals; after the
 * barrier every warp scans those (at most 32) totals itself instead of
 * waiting on a second barrier.  @p warp_totals must not be rewritten until
 * every warp has read it: callers alternate between two buffers by sweep
 * parity.  Requires blockDim.x to be a multiple of 32 and at most 1024.
 */
__device__ __forceinline__ BlockScanResult blockExclusiveScan(int value, int* warp_totals) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;

    const int inclusive = warpInclusiveScan(value, lane);
    if (lane == 31)
        warp_totals[warp] = inclusive;
    __syncthreads();

    int scanned = (lane < num_warps) ? warp_totals[lane] : 0;
    scanned = warpInclusiveScan(scanned, lane);
    const int total = __shfl_sync(kFullWarpMask, scanned, 31);
    const int lower_warps = __shfl_sync(kFullWarpMask, scanned, (warp + 31) & 31);
    const int warp_base = (warp > 0) ? lower_warps : 0;
    return {warp_base + inclusive - value, total};
}

/// Clamp a non-positive inverse temperature to a tiny positive value.
template <typename FloatT>
__device__ __forceinline__ FloatT inverseOf(FloatT beta) {
    if (beta <= static_cast<FloatT>(0))
        beta = static_cast<FloatT>(1.0e-10);
    return static_cast<FloatT>(1) / beta;
}

/// Philox block that serves element k of a thread (group k / values-per-block).
__device__ __forceinline__ uint4 acceptanceBlock(uint64_t seed, unsigned int sweep, int group,
                                                 int tid, int physical) {
    return philox4_block(
        seed, sweep,
        static_cast<unsigned int>(PhiloxTag::DenseAcceptance) | static_cast<unsigned int>(group),
        static_cast<unsigned int>(tid), static_cast<unsigned int>(physical));
}

/// 32-bit word that picks the flipped candidate of a sweep.
__device__ __forceinline__ unsigned int selectionWord(uint64_t seed, unsigned int sweep,
                                                      int physical) {
    return philox4_block(seed, sweep, static_cast<unsigned int>(PhiloxTag::DenseSelection), 0u,
                         static_cast<unsigned int>(physical))
        .x;
}

/// Fill @p neg_log[k] = −ln(u_k) for the K elements owned by this thread.
template <typename FloatT, int K>
__device__ __forceinline__ void fillAcceptanceDraws(FloatT (&neg_log)[K], uint64_t seed,
                                                    unsigned int sweep, int tid, int physical) {
    constexpr int kPerBlock = kPhiloxValuesPerBlock<FloatT>;
#pragma unroll
    for (int g = 0; g < (K + kPerBlock - 1) / kPerBlock; ++g) {
        const uint4 block = acceptanceBlock(seed, sweep, g, tid, physical);
#pragma unroll
        for (int j = 0; j < kPerBlock; ++j) {
            if (g * kPerBlock + j < K)
                neg_log[g * kPerBlock + j] = philox_neg_log<FloatT>(block, j);
        }
    }
}

/**
 * @brief Acceptance draws −ln(u) for the K elements owned by one thread.
 *
 * A Philox block yields P uniform values (P = 4 for float, 2 for double).
 * - Spin-major (K ≥ P): block {sweep, DenseAcceptance | g, tid, replica}
 *   serves elements g·P … g·P+P−1 of one sweep.
 * - Sweep-major (K < P): block {sweep / P, DenseAcceptanceSweepMajor | k, tid,
 *   replica} serves element k for P consecutive sweeps and is cached, so a
 *   block is still evaluated only once per P values.
 */
template <typename FloatT, int K>
struct AcceptanceDraws {
    static constexpr int kPerBlock = kPhiloxValuesPerBlock<FloatT>;
    static constexpr bool kSweepMajor = K < kPerBlock;

    uint4 cached[kSweepMajor ? K : 1];

    /// Fill neg_log for @p sweep; @p fresh forces regeneration of cached blocks.
    __device__ __forceinline__ void prepare(FloatT (&neg_log)[K], uint64_t seed, unsigned int sweep,
                                            bool fresh, int tid, int physical) {
        if constexpr (kSweepMajor) {
            const int component = static_cast<int>(sweep % kPerBlock);
            if (fresh || component == 0) {
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    cached[k] = philox4_block(
                        seed, sweep / kPerBlock,
                        static_cast<unsigned int>(PhiloxTag::DenseAcceptanceSweepMajor) |
                            static_cast<unsigned int>(k),
                        static_cast<unsigned int>(tid), static_cast<unsigned int>(physical));
                }
            }
#pragma unroll
            for (int k = 0; k < K; ++k)
                neg_log[k] = philox_neg_log<FloatT>(cached[k], component);
        } else {
            fillAcceptanceDraws<FloatT, K>(neg_log, seed, sweep, tid, physical);
        }
    }
};

/// ΔE_i −= 4 s_i s_sel J_{sel,i} for owned element k (skipped for the flipped spin).
template <typename FloatT>
__device__ __forceinline__ void applyCouplingUpdate(FloatT& de, FloatT j_val, uint32_t negative,
                                                    int k, FloatT new_s_sel, bool apply) {
    if (apply) {
        const FloatT s_i =
            ((negative >> k) & 1u) ? static_cast<FloatT>(-1) : static_cast<FloatT>(1);
        de -= static_cast<FloatT>(4) * s_i * new_s_sel * j_val;
    }
}

}  // namespace

// ============================================================================
// Initialisation kernels
// ============================================================================

/**
 * @brief Initialize cuRAND states for per-replica exchange/selection RNG.
 *
 * Each thread initializes one curandState with the given @p seed and its
 * global thread index as the sequence offset.  Used by the PT exchange and the
 * sparse kernels; the dense update kernels are stateless.
 *
 * Grid/Block: caller-determined; must collectively cover [0, n_states).
 */
__global__ void initRngStates(curandState* states, int n_states, uint64_t seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_states) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}

/**
 * @brief Initialize spins randomly to +1 or -1 using Philox RNG.
 *
 * No per-spin curandState needed — uses stateless Philox generation in a
 * separate initialization domain shared by dense/sparse DA and PT.
 */
__global__ void initSpinsKernel(int8_t* __restrict__ spins, int n_spins, int n_replicas,
                                uint64_t seed) {
    int replica = blockIdx.x;
    if (replica >= n_replicas)
        return;

    int8_t* my_spins = spins + static_cast<size_t>(replica) * n_spins;

    for (int i = threadIdx.x; i < n_spins; i += blockDim.x) {
        float r = philox_uniform<float>(seed, replica, i, 0, PhiloxDomain::Initialization);
        my_spins[i] = (r < 0.5f) ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
    }
}

/**
 * @brief Compute initial ΔE for all spins and replicas (dense mode).
 *
 * dimod convention: E = Σ h_i s_i + Σ_{i<j} J_ij s_i s_j, so
 * ΔE_i = −2 s_i (h_i + Σ_{j≠i} J_ij s_j).
 *
 * One warp per row i reads J[i][·] contiguously (coalesced) and reduces with
 * shuffles; it loops over replicas blockIdx.y, blockIdx.y + gridDim.y, … so the
 * row is reused from cache.  No reduction crosses blocks, so results are
 * deterministic.
 *
 * Grid:  (ceil(N / warps_per_block), replica_stride)
 * Block: multiple of 32 threads.
 */
template <typename FloatT>
__launch_bounds__(kInitialDeltaEThreads) __global__
    void computeInitialDeltaEKernel(const int8_t* __restrict__ spins, const FloatT* __restrict__ h,
                                    const FloatT* __restrict__ J, FloatT* __restrict__ delta_e,
                                    int n_spins, int n_replicas) {
    const int lane = threadIdx.x & 31;
    const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
    const int i = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (i >= n_spins)
        return;  // whole warp exits together

    const FloatT* row = J + static_cast<size_t>(i) * static_cast<size_t>(n_spins);
    const FloatT h_i = h[i];
    for (int r = blockIdx.y; r < n_replicas; r += gridDim.y) {
        const int8_t* my_spins = spins + static_cast<size_t>(r) * n_spins;
        FloatT field = static_cast<FloatT>(0);
        for (int j = lane; j < n_spins; j += 32) {
            if (j != i)
                field += __ldg(&row[j]) * static_cast<FloatT>(my_spins[j]);
        }
        field = warpReduceSum(field);
        if (lane == 0) {
            delta_e[static_cast<size_t>(r) * n_spins + i] =
                static_cast<FloatT>(-2.0) * static_cast<FloatT>(my_spins[i]) * (h_i + field);
        }
    }
}

/**
 * @brief Compute energy for all replicas (dense mode).
 *
 * E = Σ_i s_i (h_i + Σ_{j>i} J_ij s_j), the dimod convention over the upper
 * triangle.  One block per replica; each warp handles rows i ≡ warp (mod
 * warps) and reads J[i][j>i] contiguously.  Per-warp partials are reduced in a
 * fixed order, so the result is deterministic.
 *
 * Grid:  (n_replicas, 1, 1)
 * Block: multiple of 32 threads, at most 1024.
 */
template <typename FloatT>
__launch_bounds__(1024) __global__
    void computeEnergyKernel(const int8_t* __restrict__ spins, const FloatT* __restrict__ h,
                             const FloatT* __restrict__ J, FloatT* __restrict__ energies,
                             int n_spins, int n_replicas) {
    const int replica = blockIdx.x;
    if (replica >= n_replicas)
        return;

    __shared__ FloatT warp_partials[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    const int8_t* my_spins = spins + static_cast<size_t>(replica) * n_spins;

    FloatT partial = static_cast<FloatT>(0);
    for (int i = warp; i < n_spins; i += num_warps) {
        const FloatT* row = J + static_cast<size_t>(i) * static_cast<size_t>(n_spins);
        FloatT upper = static_cast<FloatT>(0);
        for (int j = i + 1 + lane; j < n_spins; j += 32) {
            upper += __ldg(&row[j]) * static_cast<FloatT>(my_spins[j]);
        }
        upper = warpReduceSum(upper);
        partial += static_cast<FloatT>(my_spins[i]) * (h[i] + upper);
    }

    if (lane == 0)
        warp_partials[warp] = partial;
    __syncthreads();

    if (warp == 0) {
        FloatT total = (lane < num_warps) ? warp_partials[lane] : static_cast<FloatT>(0);
        total = warpReduceSum(total);
        if (lane == 0)
            energies[replica] = total;
    }
}

// ============================================================================
// Register-resident dense update kernel (N ≤ K × blockDim)
// ============================================================================

/**
 * @brief Dense DA update with all per-spin state held in registers.
 *
 * Thread tid owns spins i = tid + k·blockDim for k < K.  ΔE values sit in
 * de[K]; spin signs are bits of @c negative (bit k set ⇔ s_i = −1).  The
 * dynamic offset and running energy are replicated in every thread, which all
 * apply the same deterministic updates.
 *
 * Per sweep:
 *  1. Acceptance bitmask from ΔE_i − E_off ≤ −ln(u_i)/β.
 *  2. Block exclusive scan of per-thread counts (one barrier).  With no
 *     candidate the offset grows and the sweep ends here.
 *  3. target = ⌊x·total / 2^32⌋; the thread whose range holds target flips
 *     its candidate in registers and publishes (index, old ΔE, new sign).
 *  4. Second barrier; every thread reads the selection, then updates its ΔE
 *     from the selected J row.
 *
 * Small K (float ≤ 8, double ≤ 2) prefetches the next sweep's draws into
 * neg_log[K] while the J row is in flight.  Larger K would spill with that
 * extra array, so it generates each Philox block inside the acceptance test.
 *
 * Grid:  (n_replicas, 1, 1) — one block per temperature index
 * Block: multiple of 32, with K·blockDim ≥ n_spins
 */
template <typename FloatT, int K>
__launch_bounds__(1024, 1) __global__ void daUpdateDenseRegKernel(DenseUpdateParams<FloatT> p) {
    static_assert(K >= 1 && K <= 32, "K must fit in a 32-bit mask");

    __shared__ int warp_totals[2][32];
    __shared__ unsigned int selection_words[2];
    __shared__ int selected_index;
    __shared__ int selected_spin;
    __shared__ FloatT selected_delta_e;

    const int tid = threadIdx.x;
    const int bdim = static_cast<int>(blockDim.x);
    const int temp_idx = blockIdx.x;
    const int physical = (p.replica_map != nullptr) ? p.replica_map[temp_idx] : temp_idx;
    const int n_spins = p.n_spins;

    int8_t* g_spins = p.spins + static_cast<size_t>(physical) * n_spins;
    FloatT* g_delta_e = p.delta_e + static_cast<size_t>(physical) * n_spins;
    const FloatT* my_betas =
        p.per_replica_schedule ? (p.betas + static_cast<size_t>(temp_idx) * p.num_sweeps) : p.betas;

    // Thread 0 computes each sweep's selection word one sweep ahead into
    // selection_words[sweep & 1]; it is read after that sweep's scan barrier.
    // The buffer is rewritten only after the next barrier, once every thread
    // has read it.
    if (tid == 0 && p.num_sweeps > 0)
        selection_words[0] = selectionWord(p.rng_seed, p.sweep_offset, physical);

    // ---- Load owned state into registers ----
    FloatT de[K];
    uint32_t negative = 0;
    uint32_t valid = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * bdim;
        de[k] = static_cast<FloatT>(0);
        if (i < n_spins) {
            de[k] = g_delta_e[i];
            valid |= 1u << k;
            if (g_spins[i] < 0)
                negative |= 1u << k;
        }
    }
    FloatT offset = (p.offsets != nullptr) ? p.offsets[physical] : static_cast<FloatT>(0);
    FloatT energy = (p.energies != nullptr) ? p.energies[physical] : static_cast<FloatT>(0);

    // Prefetching keeps K extra values live; the cut-offs are where ptxas
    // starts spilling under the 64-register budget (sm_80).
    constexpr bool kPrefetchDraws = std::is_same_v<FloatT, double> ? (K <= 2) : (K <= 8);
    static_assert(kPrefetchDraws || K % kPhiloxValuesPerBlock<FloatT> == 0,
                  "Fused draws need whole Philox blocks");
    constexpr int kPerBlock = kPhiloxValuesPerBlock<FloatT>;
    FloatT neg_log[kPrefetchDraws ? K : 1];
    AcceptanceDraws<FloatT, kPrefetchDraws ? K : kPerBlock> draws;
    FloatT beta_next = static_cast<FloatT>(1);
    if (p.num_sweeps > 0) {
        if constexpr (kPrefetchDraws)
            draws.prepare(neg_log, p.rng_seed, p.sweep_offset, /*fresh=*/true, tid, physical);
        beta_next = my_betas[0];
    }

    // Work for the next sweep that does not depend on the current selection.
    auto prepare_next_sweep = [&](unsigned int next_global_sweep, int next_sweep) {
        if constexpr (kPrefetchDraws)
            draws.prepare(neg_log, p.rng_seed, next_global_sweep, /*fresh=*/false, tid, physical);
        if (tid == 0)
            selection_words[next_sweep & 1] =
                selectionWord(p.rng_seed, next_global_sweep, physical);
    };

    for (int sweep = 0; sweep < p.num_sweeps; ++sweep) {
        const FloatT inv_beta = inverseOf(beta_next);
        const bool has_next = (sweep + 1 < p.num_sweeps);
        if (has_next)
            beta_next = __ldg(&my_betas[sweep + 1]);
        const unsigned int global_sweep = p.sweep_offset + static_cast<unsigned int>(sweep);

        // ---- 1. Acceptance bitmask ----
        uint32_t accepted = 0;
        if constexpr (kPrefetchDraws) {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if (de[k] - offset <= neg_log[k] * inv_beta)
                    accepted |= 1u << k;
            }
        } else {
#pragma unroll
            for (int g = 0; g < K / kPerBlock; ++g) {
                const uint4 block = acceptanceBlock(p.rng_seed, global_sweep, g, tid, physical);
#pragma unroll
                for (int j = 0; j < kPerBlock; ++j) {
                    const int k = g * kPerBlock + j;
                    if (de[k] - offset <= philox_neg_log<FloatT>(block, j) * inv_beta)
                        accepted |= 1u << k;
                }
            }
        }
        accepted &= valid;
        const int count = __popc(accepted);

        // ---- 2. Single-barrier scan ----
        const BlockScanResult scan = blockExclusiveScan(count, warp_totals[sweep & 1]);
        const unsigned int sel_word = selection_words[sweep & 1];
        if (scan.total == 0) {
            offset += p.offset_delta;
            if (has_next)
                prepare_next_sweep(global_sweep + 1u, sweep + 1);
            continue;
        }

        // ---- 3. Owner flips its candidate ----
        const int target = philox_uniform_index(sel_word, scan.total);
        if (target >= scan.exclusive && target < scan.exclusive + count) {
            uint32_t remaining = accepted;
            for (int skip = target - scan.exclusive; skip > 0; --skip)
                remaining &= remaining - 1u;
            const int k_sel = __ffs(remaining) - 1;
            FloatT old_de = static_cast<FloatT>(0);
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if (k == k_sel) {
                    old_de = de[k];
                    de[k] = -de[k];
                }
            }
            negative ^= 1u << k_sel;
            selected_index = tid + k_sel * bdim;
            selected_delta_e = old_de;
            selected_spin = ((negative >> k_sel) & 1u) ? -1 : 1;
        }
        __syncthreads();

        const int sel = selected_index;
        const FloatT new_s_sel = static_cast<FloatT>(selected_spin);
        energy += selected_delta_e;
        offset = static_cast<FloatT>(0);

        // ---- 4. ΔE update (J loads overlap next-sweep draws when prefetching) ----
        const FloatT* row = p.J + static_cast<size_t>(sel) * static_cast<size_t>(n_spins) + tid;
        if constexpr (kPrefetchDraws) {
            FloatT j_val[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                j_val[k] =
                    (tid + k * bdim < n_spins) ? __ldg(&row[k * bdim]) : static_cast<FloatT>(0);
            }
            if (has_next)
                prepare_next_sweep(global_sweep + 1u, sweep + 1);
#pragma unroll
            for (int k = 0; k < K; ++k)
                applyCouplingUpdate(de[k], j_val[k], negative, k, new_s_sel, tid + k * bdim != sel);
        } else {
            if (has_next)
                prepare_next_sweep(global_sweep + 1u, sweep + 1);
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const int i = tid + k * bdim;
                if (i < n_spins)
                    applyCouplingUpdate(de[k], __ldg(&row[k * bdim]), negative, k, new_s_sel,
                                        i != sel);
            }
        }
    }

    // ---- Write back ----
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * bdim;
        if (i < n_spins) {
            g_delta_e[i] = de[k];
            g_spins[i] = ((negative >> k) & 1u) ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
        }
    }
    if (tid == 0) {
        if (p.energies != nullptr)
            p.energies[physical] = energy;
        if (p.offsets != nullptr)
            p.offsets[physical] = offset;
    }
}

// ============================================================================
// Generic dense update kernel (any N)
// ============================================================================

/**
 * @brief Dense DA update for problems beyond the register-resident limit.
 *
 * Same transition as daUpdateDenseRegKernel.  Spins and ΔE stay in global
 * memory.  Thread tid owns i = tid + k·blockDim; the owning
 * thread regenerates its own acceptance draws to find the selected candidate,
 * so no per-spin flags are stored.
 *
 * float allows two resident 1024-thread blocks per SM (32 registers); double
 * needs more registers to avoid spills and allows one.
 *
 * Grid:  (n_replicas, 1, 1)
 * Block: multiple of 32, at most 1024
 */
template <typename FloatT>
__launch_bounds__(1024, std::is_same_v<FloatT, double> ? 1 : 2) __global__
    void daUpdateDenseKernel(DenseUpdateParams<FloatT> p) {
    constexpr int kPerBlock = kPhiloxValuesPerBlock<FloatT>;
    __shared__ int warp_totals[2][32];
    __shared__ unsigned int selection_words[2];  // same protocol as the register kernel
    __shared__ int selected_index;
    __shared__ FloatT selected_delta_e;

    const int tid = threadIdx.x;
    const int bdim = static_cast<int>(blockDim.x);
    const int temp_idx = blockIdx.x;
    const int physical = (p.replica_map != nullptr) ? p.replica_map[temp_idx] : temp_idx;
    const int n_spins = p.n_spins;

    int8_t* spins = p.spins + static_cast<size_t>(physical) * n_spins;
    FloatT* delta_e = p.delta_e + static_cast<size_t>(physical) * n_spins;
    const FloatT* my_betas =
        p.per_replica_schedule ? (p.betas + static_cast<size_t>(temp_idx) * p.num_sweeps) : p.betas;

    FloatT offset = (p.offsets != nullptr) ? p.offsets[physical] : static_cast<FloatT>(0);
    FloatT energy = (p.energies != nullptr) ? p.energies[physical] : static_cast<FloatT>(0);
    FloatT beta_next = (p.num_sweeps > 0) ? my_betas[0] : static_cast<FloatT>(1);
    if (tid == 0 && p.num_sweeps > 0)
        selection_words[0] = selectionWord(p.rng_seed, p.sweep_offset, physical);

    for (int sweep = 0; sweep < p.num_sweeps; ++sweep) {
        const FloatT inv_beta = inverseOf(beta_next);
        const bool has_next = (sweep + 1 < p.num_sweeps);
        if (has_next)
            beta_next = __ldg(&my_betas[sweep + 1]);
        const unsigned int global_sweep = p.sweep_offset + static_cast<unsigned int>(sweep);

        // ---- Count own candidates ----
        int count = 0;
        {
            uint4 block = make_uint4(0u, 0u, 0u, 0u);
            int k = 0;
            for (int i = tid; i < n_spins; i += bdim, ++k) {
                const int j = k % kPerBlock;
                if (j == 0)
                    block = acceptanceBlock(p.rng_seed, global_sweep, k / kPerBlock, tid, physical);
                if (delta_e[i] - offset <= philox_neg_log<FloatT>(block, j) * inv_beta)
                    ++count;
            }
        }

        const BlockScanResult scan = blockExclusiveScan(count, warp_totals[sweep & 1]);
        const unsigned int sel_word = selection_words[sweep & 1];
        if (tid == 0 && has_next)
            selection_words[(sweep + 1) & 1] =
                selectionWord(p.rng_seed, global_sweep + 1u, physical);
        if (scan.total == 0) {
            offset += p.offset_delta;
            continue;
        }

        // ---- Owner replays its draws to locate and flip the candidate ----
        const int target = philox_uniform_index(sel_word, scan.total);
        if (target >= scan.exclusive && target < scan.exclusive + count) {
            int remaining = target - scan.exclusive;
            uint4 block = make_uint4(0u, 0u, 0u, 0u);
            int k = 0;
            for (int i = tid; i < n_spins; i += bdim, ++k) {
                const int j = k % kPerBlock;
                if (j == 0)
                    block = acceptanceBlock(p.rng_seed, global_sweep, k / kPerBlock, tid, physical);
                if (delta_e[i] - offset <= philox_neg_log<FloatT>(block, j) * inv_beta) {
                    if (remaining == 0) {
                        selected_index = i;
                        selected_delta_e = delta_e[i];
                        spins[i] = -spins[i];
                        delta_e[i] = -delta_e[i];
                        break;
                    }
                    --remaining;
                }
            }
        }
        __syncthreads();

        const int sel = selected_index;
        energy += selected_delta_e;
        offset = static_cast<FloatT>(0);

        // ---- ΔE update for owned indices ----
        const FloatT new_s_sel = static_cast<FloatT>(spins[sel]);
        const FloatT* row = p.J + static_cast<size_t>(sel) * static_cast<size_t>(n_spins);
        for (int i = tid; i < n_spins; i += bdim) {
            if (i != sel) {
                delta_e[i] -= static_cast<FloatT>(4) * static_cast<FloatT>(spins[i]) * new_s_sel *
                              __ldg(&row[i]);
            }
        }
        // The next write to spins[sel] or selected_index happens only after
        // the next sweep's scan barrier, which every thread reaches after the
        // reads above.
    }

    if (tid == 0) {
        if (p.energies != nullptr)
            p.energies[physical] = energy;
        if (p.offsets != nullptr)
            p.offsets[physical] = offset;
    }
}

// ============================================================================
// Host-side launchers
// ============================================================================

template <typename FloatT>
void launchDenseUpdate(const DenseUpdateParams<FloatT>& params, int n_replicas, int threads,
                       int reg_k, cudaStream_t stream) {
    if (n_replicas <= 0)
        return;
    // Both kernels scan with full-warp shuffles, and the register kernel only
    // touches spins i < reg_k × threads.
    if (threads < 32 || threads > 1024 || threads % 32 != 0) {
        throw std::invalid_argument(
            "Dense update block size must be a multiple of 32 in [32, 1024], got " +
            std::to_string(threads));
    }
    if (reg_k > 0 && static_cast<long long>(reg_k) * threads < params.n_spins) {
        throw std::invalid_argument("Register-resident dense kernel covers " +
                                    std::to_string(static_cast<long long>(reg_k) * threads) +
                                    " spins (K=" + std::to_string(reg_k) + " x " +
                                    std::to_string(threads) +
                                    " threads) but n_spins=" + std::to_string(params.n_spins));
    }
    switch (reg_k) {
        case 0:
            daUpdateDenseKernel<FloatT><<<n_replicas, threads, 0, stream>>>(params);
            break;
        case 1:
            daUpdateDenseRegKernel<FloatT, 1><<<n_replicas, threads, 0, stream>>>(params);
            break;
        case 2:
            daUpdateDenseRegKernel<FloatT, 2><<<n_replicas, threads, 0, stream>>>(params);
            break;
        case 4:
            daUpdateDenseRegKernel<FloatT, 4><<<n_replicas, threads, 0, stream>>>(params);
            break;
        case 8:
            daUpdateDenseRegKernel<FloatT, 8><<<n_replicas, threads, 0, stream>>>(params);
            break;
        case 16:
            if constexpr (kDenseRegMaxK<FloatT> >= 16) {
                daUpdateDenseRegKernel<FloatT, 16><<<n_replicas, threads, 0, stream>>>(params);
                break;
            }
            [[fallthrough]];
        default:
            throw std::invalid_argument("Unsupported register-resident elements per thread: " +
                                        std::to_string(reg_k));
    }
    CUDA_CHECK_LAST_ERROR();
}

template <typename FloatT>
void launchInitialDeltaE(const int8_t* spins, const FloatT* h, const FloatT* J, FloatT* delta_e,
                         int n_spins, int n_replicas, cudaStream_t stream) {
    if (n_spins <= 0 || n_replicas <= 0)
        return;
    constexpr int kRowsPerBlock = kInitialDeltaEThreads / 32;
    const int row_blocks = (n_spins + kRowsPerBlock - 1) / kRowsPerBlock;
    const int replica_stride =
        std::max(1, std::min({n_replicas, 65535, kInitialDeltaETargetBlocks / row_blocks}));
    const dim3 grid(static_cast<unsigned int>(row_blocks),
                    static_cast<unsigned int>(replica_stride));
    computeInitialDeltaEKernel<FloatT>
        <<<grid, kInitialDeltaEThreads, 0, stream>>>(spins, h, J, delta_e, n_spins, n_replicas);
    CUDA_CHECK_LAST_ERROR();
}

template <typename FloatT>
void launchDenseEnergy(const int8_t* spins, const FloatT* h, const FloatT* J, FloatT* energies,
                       int n_spins, int n_replicas, cudaStream_t stream) {
    if (n_replicas <= 0)
        return;
    const int threads = std::min(1024, std::max(32, ((n_spins + 31) / 32) * 32));
    computeEnergyKernel<FloatT>
        <<<n_replicas, threads, 0, stream>>>(spins, h, J, energies, n_spins, n_replicas);
    CUDA_CHECK_LAST_ERROR();
}

// Explicit instantiations
template void launchDenseUpdate<float>(const DenseUpdateParams<float>&, int, int, int,
                                       cudaStream_t);
template void launchDenseUpdate<double>(const DenseUpdateParams<double>&, int, int, int,
                                        cudaStream_t);
template void launchInitialDeltaE<float>(const int8_t*, const float*, const float*, float*, int,
                                         int, cudaStream_t);
template void launchInitialDeltaE<double>(const int8_t*, const double*, const double*, double*, int,
                                          int, cudaStream_t);
template void launchDenseEnergy<float>(const int8_t*, const float*, const float*, float*, int, int,
                                       cudaStream_t);
template void launchDenseEnergy<double>(const int8_t*, const double*, const double*, double*, int,
                                        int, cudaStream_t);

}  // namespace digitalannealer
