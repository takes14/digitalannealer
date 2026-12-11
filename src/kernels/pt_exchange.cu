/**
 * @file pt_exchange.cu
 * @brief Parallel Tempering replica exchange kernels and their launcher.
 *
 * Implements zero-copy replica exchange by swapping indices in replica_map.
 * Buffers hold num_batches independent reads back to back: read b owns
 * entries [b × num_replicas, (b + 1) × num_replicas) of replica_map, the
 * energies and the exchange RNG states, and its map values are read-local
 * physical indices.
 */

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <algorithm>
#include <cstdint>

#include "../utils/cuda_check.cuh"
#include "../utils/kernel_forward_decl.cuh"
#include "pt_exchange_pair.cuh"

namespace digitalannealer {

namespace {

/// Threads of one exchange block; each takes one pair per parity pass.
constexpr int kExchangeThreads = 128;

/// Threads per block of the small per-replica initialisation kernels.
constexpr int kReplicaInitThreads = 256;

}  // namespace

/**
 * @brief One exchange step (even pairs, then odd pairs) for every read.
 *
 * Grid:  (num_batches, 1, 1) — one block per read
 * Block: any size; threads stride over the pairs of a parity pass
 */
template <typename FloatT>
__global__ void ptExchangeRoundKernel(int* replica_map, const FloatT* energies, const FloatT* betas,
                                      curandState* rng_states, int num_replicas,
                                      int* attempt_counts, int* accept_counts) {
    const size_t base = static_cast<size_t>(blockIdx.x) * num_replicas;
    ptExchangeStep(replica_map + base, energies + base, betas, rng_states + base, num_replicas,
                   static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x), attempt_counts,
                   accept_counts, PtExchangeBlockSync{});
}

template <typename FloatT>
void launchPtExchangeRound(int* replica_map, const FloatT* energies, const FloatT* betas,
                           curandState* rng_states, int num_replicas, int num_batches,
                           cudaStream_t stream, int* attempt_counts, int* accept_counts) {
    if (num_replicas < 2 || num_batches <= 0)
        return;
    const int pairs_per_pass = num_replicas / 2;
    const int threads = std::min(kExchangeThreads, ((pairs_per_pass + 31) / 32) * 32);
    ptExchangeRoundKernel<FloatT><<<num_batches, threads, 0, stream>>>(
        replica_map, energies, betas, rng_states, num_replicas, attempt_counts, accept_counts);
    CUDA_CHECK_LAST_ERROR();
}

template void launchPtExchangeRound<float>(int*, const float*, const float*, curandState*, int, int,
                                           cudaStream_t, int*, int*);
template void launchPtExchangeRound<double>(int*, const double*, const double*, curandState*, int,
                                            int, cudaStream_t, int*, int*);

/**
 * @brief Initialize every read's replica map to the identity (slot t → replica t).
 *
 * Called at the beginning of each PT read so replica states start at the
 * temperature they were initialized for.
 *
 * Grid/Block: 1-D, must collectively cover [0, num_replicas × num_batches).
 */
__global__ void initReplicaMapKernel(int* replica_map, int num_replicas, int num_batches) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_replicas) * num_batches) {
        replica_map[idx] = static_cast<int>(idx % num_replicas);
    }
}

/**
 * @brief Seed each read's exchange RNG states: state t of read b gets
 *        curand_init(seeds[b], t, 0), as a single-read initialisation would.
 *
 * Grid:  (ceil(num_replicas / blockDim), num_batches)
 */
__global__ void initExchangeRngStatesKernel(curandState* states, int num_replicas,
                                            const uint64_t* seeds) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_replicas) {
        curand_init(seeds[blockIdx.y], idx, 0,
                    &states[static_cast<size_t>(blockIdx.y) * num_replicas + idx]);
    }
}

void launchInitReplicaMap(int* replica_map, int num_replicas, int num_batches,
                          cudaStream_t stream) {
    const long long total = static_cast<long long>(num_replicas) * num_batches;
    if (total <= 0)
        return;
    const int grid = static_cast<int>((total + kReplicaInitThreads - 1) / kReplicaInitThreads);
    initReplicaMapKernel<<<grid, kReplicaInitThreads, 0, stream>>>(replica_map, num_replicas,
                                                                   num_batches);
    CUDA_CHECK_LAST_ERROR();
}

void launchInitExchangeRngStates(curandState* states, int num_replicas, int num_batches,
                                 const uint64_t* seeds, cudaStream_t stream) {
    if (num_replicas <= 0 || num_batches <= 0)
        return;
    const dim3 grid((num_replicas + kReplicaInitThreads - 1) / kReplicaInitThreads, num_batches);
    initExchangeRngStatesKernel<<<grid, kReplicaInitThreads, 0, stream>>>(states, num_replicas,
                                                                          seeds);
    CUDA_CHECK_LAST_ERROR();
}

}  // namespace digitalannealer
