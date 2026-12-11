/**
 * @file pt_exchange_pair.cuh
 * @brief Replica-exchange decision shared by every PT exchange path.
 *
 * Both the stand-alone exchange kernel and the persistent dense PT kernel call
 * these helpers, so an exchange step makes identical decisions and consumes the
 * same random numbers whichever path runs it.
 */

#pragma once

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <type_traits>

namespace digitalannealer {

/// Barrier between the parity passes of a block-wide exchange step.
struct PtExchangeBlockSync {
    __device__ __forceinline__ void operator()() const { __syncthreads(); }
};

/// Barrier between the parity passes of a warp-wide exchange step.
struct PtExchangeWarpSync {
    __device__ __forceinline__ void operator()() const { __syncwarp(); }
};

/**
 * @brief Attempt the exchange of temperature slots k and k + 1 of one read.
 *
 * Metropolis criterion: accept with probability
 * min(1, exp((β_k − β_{k+1})(E_k − E_{k+1}))), i.e. exp(−delta) with
 * delta = (β_{k+1} − β_k)(E_k − E_{k+1}).  A draw is consumed from
 * @p rng_state only when delta > 0.  On acceptance the two map entries swap.
 *
 * @param replica_map  temp_idx → physical replica of this read.
 * @param energies     Energy per physical replica of this read.
 * @param betas        Inverse temperature per temp_idx.
 * @param rng_state    State of temperature slot k (advanced in place).
 * @return Whether the exchange was accepted.
 */
template <typename FloatT>
__device__ __forceinline__ bool ptExchangePair(int* replica_map, const FloatT* energies,
                                               const FloatT* betas, curandState* rng_state, int k) {
    const int r1 = replica_map[k];
    const int r2 = replica_map[k + 1];
    const FloatT delta = (betas[k + 1] - betas[k]) * (energies[r1] - energies[r2]);

    bool accept = (delta <= static_cast<FloatT>(0));
    if (!accept) {
        // Equivalent to r <= exp(-delta), but avoids exp underflow for large delta.
        if constexpr (std::is_same_v<FloatT, double>) {
            const double r = curand_uniform_double(rng_state);  // (0, 1]
            accept = (log(r) <= -static_cast<double>(delta));
        } else {
            const float r = curand_uniform(rng_state);  // (0, 1]
            accept = (__logf(r) <= -static_cast<float>(delta));
        }
    }
    if (accept) {
        replica_map[k] = r2;
        replica_map[k + 1] = r1;
    }
    return accept;
}

/**
 * @brief One exchange step of one read: all even pairs, then all odd pairs.
 *
 * The odd pass sees the map left by the even pass.  Threads @p lane,
 * @p lane + @p stride, … of a cooperating group take one pair each, so no two
 * threads touch the same map entry or RNG state within a pass; @p sync must
 * order the two passes (and make the even pass's map writes visible).
 *
 * @param attempt_counts  Optional [num_replicas − 1] counters (nullptr = skip).
 * @param accept_counts   Optional [num_replicas − 1] counters (nullptr = skip).
 */
template <typename FloatT, typename Sync>
__device__ __forceinline__ void ptExchangeStep(int* replica_map, const FloatT* energies,
                                               const FloatT* betas, curandState* rng_states,
                                               int num_replicas, int lane, int stride,
                                               int* attempt_counts, int* accept_counts, Sync sync) {
#pragma unroll 1
    for (int parity = 0; parity < 2; ++parity) {
        for (int k = parity + 2 * lane; k + 1 < num_replicas; k += 2 * stride) {
            const bool accepted = ptExchangePair(replica_map, energies, betas, &rng_states[k], k);
            if (attempt_counts != nullptr)
                atomicAdd(&attempt_counts[k], 1);
            if (accepted && accept_counts != nullptr)
                atomicAdd(&accept_counts[k], 1);
        }
        sync();
    }
}

}  // namespace digitalannealer
