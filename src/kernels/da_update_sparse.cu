/**
 * @file da_update_sparse.cu
 * @brief Sparse (CSR) mode Digital Annealer kernels and their host-side launcher.
 *
 * The update kernel runs the same parallel trial as the dense kernels
 * (Aramon et al. 2019): every spin i is accepted independently when
 * ΔE_i − E_off ≤ −ln(u_i)/β, one accepted spin is chosen uniformly at random
 * and flipped, and the dynamic offset E_off resets to 0 on a flip or grows by
 * offset_delta otherwise.  Only the ΔE update differs: a flip of spin k visits
 * the CSR row of k (its neighbours) instead of a dense row of J.
 *
 * Spins and ΔE live in global memory, so the problem size is bounded only by
 * VRAM.  Per sweep, thread tid reads its own spins i = tid + k·blockDim
 * (coalesced), the block counts candidates with one exclusive scan, and the
 * owning thread replays its own acceptance draws to locate the chosen one.
 * Randomness uses the dense kernels' stateless Philox addresses (see
 * da_sweep_common.cuh), so from the same state, seed and block size the sparse
 * and dense generic kernels flip the same spins.
 */

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../utils/cuda_check.cuh"
#include "../utils/kernel_forward_decl.cuh"
#include "../utils/rng.cuh"
#include "da_sweep_common.cuh"

namespace digitalannealer {

/**
 * @brief Compute initial delta_E for all spins using CSR format.
 *
 * dimod convention: delta_E_i = −2 s_i (h_i + Σ_{j∈neighbours(i)} J_ij s_j)
 * Each thread handles one or more spins in a grid-stride loop, traversing
 * the sparse neighbourhood stored in CSR row @p row_offsets / @p col_indices.
 *
 * Grid:  (n_replicas, 1, 1)
 * Block: up to n_spins threads (grid-stride loop for larger problems).
 *
 * @tparam FloatT        float or double
 * @param spins          Spin configurations [n_replicas × n_spins] (int8, ±1).
 * @param h              Linear biases [n_spins].
 * @param row_offsets    CSR row pointers [n_spins + 1].
 * @param col_indices    CSR column indices [nnz].
 * @param values         CSR non-zero coupling values [nnz].
 * @param delta_e        Output ΔE values [n_replicas × n_spins].
 * @param n_spins        Number of spin variables.
 * @param n_replicas     Number of replicas (grid size).
 */
template <typename FloatT>
__global__ void computeInitialDeltaESparseKernel(
    const int8_t* __restrict__ spins, const FloatT* __restrict__ h,
    const int* __restrict__ row_offsets, const int* __restrict__ col_indices,
    const FloatT* __restrict__ values, FloatT* __restrict__ delta_e, int n_spins, int n_replicas) {
    int replica = blockIdx.x;
    if (replica >= n_replicas)
        return;

    const int8_t* my_spins = spins + static_cast<size_t>(replica) * n_spins;
    FloatT* my_delta_e = delta_e + static_cast<size_t>(replica) * n_spins;

    for (int i = threadIdx.x; i < n_spins; i += blockDim.x) {
        FloatT local_field = h[i];
        int row_start = __ldg(&row_offsets[i]);
        int row_end = __ldg(&row_offsets[i + 1]);
        for (int idx = row_start; idx < row_end; idx++) {
            int j = __ldg(&col_indices[idx]);
            local_field += __ldg(&values[idx]) * static_cast<FloatT>(my_spins[j]);
        }
        my_delta_e[i] = static_cast<FloatT>(-2.0) * static_cast<FloatT>(my_spins[i]) * local_field;
    }
}

/**
 * @brief Sparse DA update: same transition as the dense kernels, CSR ΔE update.
 *
 * Thread tid owns i = tid + k·blockDim.  A sweep costs one barrier when no
 * spin is accepted and three otherwise (scan, selection broadcast, and the end
 * of the neighbour update, whose writes land in ΔE entries owned by other
 * threads).  The owning thread replays its own acceptance draws to locate the
 * selected candidate, so no per-spin flags or thresholds are stored.
 *
 * Grid:  (n_replicas, 1, 1)
 * Block: multiple of 32, at most 1024
 */
template <typename FloatT>
__launch_bounds__(1024, std::is_same_v<FloatT, double> ? 1 : 2) __global__
    void daUpdateSparseKernel(SparseUpdateParams<FloatT> p) {
    constexpr int kPerBlock = kPhiloxValuesPerBlock<FloatT>;
    __shared__ int warp_totals[2][32];
    __shared__ unsigned int selection_words[2];  // same protocol as the dense kernels
    __shared__ int selected_index;
    __shared__ FloatT selected_delta_e;

    const int tid = threadIdx.x;
    const int bdim = static_cast<int>(blockDim.x);
    const int temp_idx = blockIdx.x;
    const uint64_t seed = p.rng_seed;
    const int physical = (p.replica_map != nullptr) ? p.replica_map[temp_idx] : temp_idx;
    const size_t slot = static_cast<size_t>(physical);
    const int n_spins = p.n_spins;

    int8_t* spins = p.spins + slot * n_spins;
    FloatT* delta_e = p.delta_e + slot * n_spins;
    const FloatT* my_betas =
        p.per_replica_schedule ? (p.betas + static_cast<size_t>(temp_idx) * p.num_sweeps) : p.betas;

    FloatT offset = (p.offsets != nullptr) ? p.offsets[slot] : static_cast<FloatT>(0);
    FloatT energy = (p.energies != nullptr) ? p.energies[slot] : static_cast<FloatT>(0);
    FloatT beta_next = (p.num_sweeps > 0) ? my_betas[0] : static_cast<FloatT>(1);
    if (tid == 0 && p.num_sweeps > 0)
        selection_words[0] = selectionWord(seed, p.sweep_offset, physical);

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
                    block = acceptanceBlock(seed, global_sweep, k / kPerBlock, tid, physical);
                if (delta_e[i] - offset <= philox_neg_log<FloatT>(block, j) * inv_beta)
                    ++count;
            }
        }

        const BlockScanResult scan = blockExclusiveScan(count, warp_totals[sweep & 1]);
        const unsigned int sel_word = selection_words[sweep & 1];
        if (tid == 0 && has_next)
            selection_words[(sweep + 1) & 1] = selectionWord(seed, global_sweep + 1u, physical);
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
                    block = acceptanceBlock(seed, global_sweep, k / kPerBlock, tid, physical);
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

        // ---- ΔE update for the neighbours of the flipped spin ----
        // CSR rows hold no diagonal and no duplicate columns (checked by the
        // bindings), so every j ≠ sel and each is written by one thread.  The
        // expression matches the dense update term for term.
        const FloatT new_s_sel = static_cast<FloatT>(spins[sel]);
        const int row_end = __ldg(&p.row_offsets[sel + 1]);
        for (int idx = __ldg(&p.row_offsets[sel]) + tid; idx < row_end; idx += bdim) {
            const int j = __ldg(&p.col_indices[idx]);
            delta_e[j] -= static_cast<FloatT>(4) * static_cast<FloatT>(spins[j]) * new_s_sel *
                          __ldg(&p.values[idx]);
        }
        // Neighbour j may belong to another thread, which reads delta_e[j] in
        // the next sweep's count.  This barrier also orders the reads of
        // selected_index above before its next write.
        __syncthreads();
    }

    if (tid == 0) {
        if (p.energies != nullptr)
            p.energies[slot] = energy;
        if (p.offsets != nullptr)
            p.offsets[slot] = offset;
    }
}

/**
 * @brief Compute energy for all replicas using CSR format.
 *
 * dimod convention: E = Σ_i h_i s_i + Σ_{i<j} J_ij s_i s_j
 * Each thread accumulates partial sums; results are reduced via a
 * power-of-two tree reduction in shared memory.
 *
 * Grid:  (n_replicas, 1, 1)
 * Block: power-of-two threads ≤ n_spins.
 * Shared memory: blockDim.x × sizeof(FloatT) for the reduction tree.
 *
 * @tparam FloatT        float or double
 * @param spins          Spin configurations [n_replicas × n_spins] (int8, ±1).
 * @param h              Linear biases [n_spins].
 * @param row_offsets    CSR row pointers [n_spins + 1].
 * @param col_indices    CSR column indices [nnz].
 * @param values         CSR non-zero coupling values [nnz].
 * @param energies       Output energies [n_replicas].
 * @param n_spins        Number of spin variables.
 * @param n_replicas     Number of replicas (grid size).
 */
template <typename FloatT>
__global__ void computeEnergySparseKernel(
    const int8_t* __restrict__ spins, const FloatT* __restrict__ h,
    const int* __restrict__ row_offsets, const int* __restrict__ col_indices,
    const FloatT* __restrict__ values, FloatT* __restrict__ energies, int n_spins, int n_replicas) {
    int replica = blockIdx.x;
    if (replica >= n_replicas)
        return;

    const int8_t* my_spins = spins + static_cast<size_t>(replica) * n_spins;
    extern __shared__ char shared_energy_raw[];
    FloatT* shared_energy = reinterpret_cast<FloatT*>(shared_energy_raw);

    FloatT local_energy = static_cast<FloatT>(0);

    for (int i = threadIdx.x; i < n_spins; i += blockDim.x) {
        local_energy += h[i] * static_cast<FloatT>(my_spins[i]);
    }

    for (int i = threadIdx.x; i < n_spins; i += blockDim.x) {
        int row_start = __ldg(&row_offsets[i]);
        int row_end = __ldg(&row_offsets[i + 1]);
        for (int idx = row_start; idx < row_end; idx++) {
            int j = __ldg(&col_indices[idx]);
            if (i < j) {
                local_energy += __ldg(&values[idx]) * static_cast<FloatT>(my_spins[i]) *
                                static_cast<FloatT>(my_spins[j]);
            }
        }
    }

    shared_energy[threadIdx.x] = local_energy;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_energy[threadIdx.x] += shared_energy[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        energies[replica] = shared_energy[0];
    }
}

// ============================================================================
// Host-side launcher
// ============================================================================

template <typename FloatT>
void launchSparseUpdate(const SparseUpdateParams<FloatT>& params, int n_replicas, int threads,
                        cudaStream_t stream) {
    if (threads < 32 || threads > 1024 || threads % 32 != 0) {
        throw std::invalid_argument(
            "sparse update block size must be a multiple of 32 in "
            "[32, 1024], got " +
            std::to_string(threads));
    }
    if (n_replicas <= 0)
        return;
    daUpdateSparseKernel<FloatT><<<n_replicas, threads, 0, stream>>>(params);
    CUDA_CHECK_LAST_ERROR();
}

// Explicit instantiations
template __global__ void computeInitialDeltaESparseKernel<float>(const int8_t*, const float*,
                                                                 const int*, const int*,
                                                                 const float*, float*, int, int);
template __global__ void computeInitialDeltaESparseKernel<double>(const int8_t*, const double*,
                                                                  const int*, const int*,
                                                                  const double*, double*, int, int);

template void launchSparseUpdate<float>(const SparseUpdateParams<float>&, int, int, cudaStream_t);
template void launchSparseUpdate<double>(const SparseUpdateParams<double>&, int, int, cudaStream_t);

template __global__ void computeEnergySparseKernel<float>(const int8_t*, const float*, const int*,
                                                          const int*, const float*, float*, int,
                                                          int);
template __global__ void computeEnergySparseKernel<double>(const int8_t*, const double*, const int*,
                                                           const int*, const double*, double*, int,
                                                           int);

}  // namespace digitalannealer
