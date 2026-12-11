/**
 * @file da_sweep_common.cuh
 * @brief Building blocks of one Digital Annealer sweep shared by the dense and
 *        sparse update kernels.
 *
 * Both kernels count accepted spins with the same Philox acceptance draws,
 * scan the counts across the block and pick the flipped candidate with the
 * same selection word.  Keeping these helpers in one place means the two modes
 * make identical decisions from identical states.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "../utils/rng.cuh"

namespace digitalannealer {

constexpr unsigned kFullWarpMask = 0xFFFFFFFFu;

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

}  // namespace digitalannealer
