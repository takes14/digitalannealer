/**
 * @file memory_strategy.h
 * @brief Execution-mode-aware memory configuration for DA and PT engines.
 *
 * Provides a compile-time/runtime decision point for selecting:
 * - Pool vs individual cudaMalloc
 * - Philox stateless RNG vs curandState
 * - Dense- and sparse-kernel launch shapes (register-resident K and block size)
 *
 * The MemoryConfig is computed once before kernel launch and threaded through
 * to the engine's allocation and kernel-launch paths.
 */

#pragma once

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../utils/cuda_check.cuh"
#include "../utils/cuda_helpers.cuh"
#include "../utils/device_pool.cuh"
#include "../utils/kernel_forward_decl.cuh"

namespace digitalannealer {

// =============================================================================
// Constants (migrated from vram_check.cuh)
// =============================================================================

/// Conversion factor: bytes × kBytesToMB = megabytes
constexpr double kBytesToMB = 1.0 / (1024.0 * 1024.0);

/// Safety margin for VRAM pre-checks (90% of free memory)
constexpr double kVramSafetyMargin = 0.9;

/// Conservative pool sub-allocation counts used for alignment-overhead estimates.
/// Keep these synchronized with engine allocation sites.
constexpr size_t kDenseDAAllocCount = 7;
constexpr size_t kSparseDAAllocCount = 9;
constexpr size_t kDensePTAllocCount = 13;
constexpr size_t kSparsePTAllocCount = 13;
constexpr size_t kDensePTStatsAllocCount = 15;
constexpr size_t kSparsePTStatsAllocCount = 15;
/// Sub-allocations of a device-resident PT model (dense: h, J; sparse: h + CSR).
constexpr size_t kDensePTModelAllocCount = 2;
constexpr size_t kSparsePTModelAllocCount = 4;

/**
 * @brief Add per-sub-allocation alignment overhead to a base VRAM estimate.
 *
 * DeviceMemoryPool aligns each sub-allocation to kPoolAlignment (256 bytes),
 * which adds up to (alloc_count × 256) bytes of padding in the worst case.
 * This function adds that overhead to the raw VRAM estimate so that
 * VRAM pre-checks are conservative and never underestimate.
 *
 * @param base_bytes  Raw VRAM estimate without alignment overhead.
 * @param alloc_count Number of sub-allocations made from the pool.
 * @return Total estimated bytes including alignment padding.
 */
inline size_t addPoolAlignmentOverhead(size_t base_bytes, size_t alloc_count) {
    return base_bytes + alloc_count * kPoolAlignment;
}

/// Query free/total device memory with error handling.
inline void getCudaMemInfoChecked(size_t* free_mem, size_t* total_mem) {
    // Clear stale asynchronous kernel errors from previous launches so VRAM
    // pre-checks do not fail with unrelated historical errors.
    (void)cudaGetLastError();

    cudaError_t err = cudaMemGetInfo(free_mem, total_mem);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error at cudaMemGetInfo - ") +
                                 cudaGetErrorString(err));
    }
}

/**
 * @brief Validate that the required VRAM fits within the safety-capped free memory.
 *
 * @param required_bytes Total pool bytes required, including alignment overhead.
 * @param mode_label     Human-readable mode suffix used in the error message.
 *                       Example: "dense DA mode (Philox)".
 * @throws std::runtime_error if the requirement exceeds the safety margin.
 */
inline void validateAvailableVram(size_t required_bytes, const char* mode_label) {
    size_t free_mem = 0;
    size_t total_mem = 0;
    getCudaMemInfoChecked(&free_mem, &total_mem);
    (void)total_mem;
    if (required_bytes > static_cast<size_t>(free_mem * kVramSafetyMargin)) {
        throw std::runtime_error(
            std::string("Estimated insufficient GPU memory for ") + mode_label +
            ". Required: " + std::to_string(required_bytes * kBytesToMB) +
            " MB, Available: " + std::to_string(free_mem * kBytesToMB) + " MB.");
    }
}

/**
 * @brief How many per-batch blocks of @p per_batch_bytes fit next to
 *        @p fixed_bytes within the safety-capped free VRAM.
 *
 * @return The count (0 if not even one fits; INT_MAX-capped).
 */
inline int maxBatchesForAvailableVram(size_t fixed_bytes, size_t per_batch_bytes) {
    size_t free_mem = 0;
    size_t total_mem = 0;
    getCudaMemInfoChecked(&free_mem, &total_mem);
    (void)total_mem;
    const size_t budget = static_cast<size_t>(free_mem * kVramSafetyMargin);
    if (budget <= fixed_bytes)
        return 0;
    if (per_batch_bytes == 0)
        return std::numeric_limits<int>::max();
    const size_t count = (budget - fixed_bytes) / per_batch_bytes;
    return static_cast<int>(std::min<size_t>(count, std::numeric_limits<int>::max()));
}

/**
 * @brief Memory configuration selected based on execution mode and problem size.
 *
 * This struct is populated by selectMemoryStrategy() and consumed by the
 * engine functions to parameterize allocation and kernel launches.
 */
struct MemoryConfig {
    /// Total VRAM bytes needed for Philox-based allocation (no d_rng_states).
    size_t total_pool_bytes = 0;
};

// ============================================================================
// VRAM size estimation helpers
// ============================================================================

/**
 * @brief VRAM of the dense model buffers (h and J), shared by every read and replica.
 */
template <typename FloatT>
inline size_t denseModelVramBytes(int n_spins) {
    const size_t N = static_cast<size_t>(n_spins);
    return N * sizeof(FloatT) + N * N * sizeof(FloatT);
}

/**
 * @brief VRAM of the sparse model buffers (h and the CSR arrays).
 */
template <typename FloatT>
inline size_t sparseModelVramBytes(int n_spins, int nnz) {
    return static_cast<size_t>(n_spins) * sizeof(FloatT) +
           static_cast<size_t>(n_spins + 1) * sizeof(int) +
           static_cast<size_t>(nnz) * (sizeof(int) + sizeof(FloatT));
}

/**
 * @brief Compute the total VRAM required for dense DA mode (Philox RNG).
 *
 * Philox eliminates every curandState: acceptance draws and candidate
 * selection are both stateless in the dense kernels.
 */
template <typename FloatT>
inline size_t estimateVramDenseDA(int n_spins, int num_reads, int num_sweeps) {
    const size_t N = static_cast<size_t>(n_spins);
    const size_t M = static_cast<size_t>(num_reads);

    size_t total = 0;
    total += N * sizeof(FloatT);                                // d_h
    total += N * N * sizeof(FloatT);                            // d_J
    total += static_cast<size_t>(num_sweeps) * sizeof(FloatT);  // d_betas
    total += M * N * sizeof(int8_t);                            // d_spins
    total += M * N * sizeof(FloatT);                            // d_delta_e
    total += M * sizeof(FloatT);                                // d_energies
    return total;
}

/**
 * @brief Compute the total VRAM required for dense PT mode (Philox RNG).
 *
 * Model buffers are shared; replica state is held for @p num_batches reads
 * processed together (0 gives the shared part alone).
 */
template <typename FloatT>
inline size_t estimateVramDensePT(int n_spins, int num_replicas, int exchange_interval,
                                  int num_batches = 1) {
    const size_t N = static_cast<size_t>(n_spins);
    const size_t R = static_cast<size_t>(num_replicas);
    const size_t EI = static_cast<size_t>(exchange_interval);
    const size_t B = static_cast<size_t>(num_batches);
    const size_t M = B * R;  // replica slots

    size_t total = denseModelVramBytes<FloatT>(n_spins);  // d_h, d_J
    total += R * sizeof(FloatT);                          // d_betas
    total += R * EI * sizeof(FloatT);                     // d_pt_schedule (per-round launches)
    total += M * N * sizeof(int8_t);                      // d_spins
    total += M * N * sizeof(FloatT);                      // d_delta_e
    total += M * sizeof(FloatT);                          // d_energies
    total += M * sizeof(FloatT);                          // d_offsets (persistent dynamic offset)
    total += 2 * M * sizeof(FloatT);                      // d_energy_exchange (persistent kernel)
    total += M * sizeof(int);                             // d_replica_map
    total += M * sizeof(curandState);                     // d_exchange_rng
    total += 2 * B * sizeof(uint64_t);                    // d_read_seeds, d_exchange_seeds
    return total;
}

/**
 * @brief Compute the total VRAM required for sparse DA mode (Philox RNG).
 */
template <typename FloatT>
inline size_t estimateVramSparseDA(int n_spins, int nnz, int num_reads, int num_sweeps) {
    const size_t N = static_cast<size_t>(n_spins);
    const size_t M = static_cast<size_t>(num_reads);

    size_t total = 0;
    total += N * sizeof(FloatT);                                // d_h
    total += static_cast<size_t>(n_spins + 1) * sizeof(int);    // d_row_offsets
    total += static_cast<size_t>(nnz) * sizeof(int);            // d_col_indices
    total += static_cast<size_t>(nnz) * sizeof(FloatT);         // d_values
    total += static_cast<size_t>(num_sweeps) * sizeof(FloatT);  // d_betas
    total += M * N * sizeof(int8_t);                            // d_spins
    total += M * N * sizeof(FloatT);                            // d_delta_e
    total += M * sizeof(FloatT);                                // d_energies
    return total;
}

/**
 * @brief Compute the total VRAM required for sparse PT mode (Philox RNG).
 */
template <typename FloatT>
inline size_t estimateVramSparsePT(int n_spins, int nnz, int num_replicas, int exchange_interval) {
    const size_t N = static_cast<size_t>(n_spins);
    const size_t M = static_cast<size_t>(num_replicas);
    const size_t EI = static_cast<size_t>(exchange_interval);

    size_t total = sparseModelVramBytes<FloatT>(n_spins, nnz);  // d_h and CSR
    total += M * sizeof(FloatT);                                // d_betas
    total += M * N * sizeof(int8_t);                            // d_spins
    total += M * N * sizeof(FloatT);                            // d_delta_e
    total += M * sizeof(FloatT);                                // d_energies
    total += M * sizeof(int);                                   // d_replica_map
    total += M * sizeof(curandState);                           // d_exchange_rng
    total += M * EI * sizeof(FloatT);                           // d_pt_schedule
    total += M * sizeof(FloatT);  // d_offsets (persistent dynamic offset)
    return total;
}

/**
 * @brief Dense-kernel launch parameters derived from device limits and problem size.
 */
struct DenseKernelLaunchConfig {
    int init_threads = 1;
    int update_threads = 32;
    /// Elements per thread of the register-resident kernel; 0 selects the generic kernel.
    int reg_k = 0;
};

/// Align dense update blocks to full warps for warp-shuffle prefix sums.
inline int alignDenseUpdateThreads(int threads) {
    const int warp_aligned = (threads / 32) * 32;
    return warp_aligned > 0 ? warp_aligned : 32;
}

/// Preferred block size of the register-resident dense kernel.
constexpr int kDenseRegPreferredThreads = 256;

/// Largest K tried with kDenseRegPreferredThreads-thread blocks before growing to
/// larger blocks.  Measured on an A800: beyond it, a bigger block with this K is
/// faster than a 256-thread block with a larger K.
template <typename FloatT>
inline constexpr int kDenseRegPreferredMaxK = std::is_same_v<FloatT, double> ? 2 : 4;

/**
 * @brief Choose elements per thread for the register-resident dense kernel.
 *
 * Fewer threads per block make the per-sweep barriers and scans cheaper, but
 * more elements per thread lengthen each thread's serial work.  Measured on an
 * A800, the fastest choice is:
 *  1. the smallest K ≤ kDenseRegPreferredMaxK<FloatT> that covers N with at
 *     most kDenseRegPreferredThreads threads; otherwise
 *  2. the smallest K ≥ kDenseRegPreferredMaxK<FloatT> (up to
 *     kDenseRegMaxK<FloatT>) that covers N with @p max_threads threads.
 *
 * @return K (a power of two), or 0 when the problem needs the generic kernel.
 */
template <typename FloatT>
inline int selectDenseRegK(int n_spins, int max_threads) {
    const long long n = n_spins;
    const int preferred_threads = std::min(kDenseRegPreferredThreads, max_threads);
    for (int k = 1; k <= kDenseRegPreferredMaxK<FloatT>; k <<= 1) {
        if (static_cast<long long>(k) * preferred_threads >= n)
            return k;
    }
    for (int k = kDenseRegPreferredMaxK<FloatT>; k <= kDenseRegMaxK<FloatT>; k <<= 1) {
        if (static_cast<long long>(k) * max_threads >= n)
            return k;
    }
    return 0;
}

/**
 * @brief Build launch parameters shared by dense DA/PT update paths.
 *
 * Problems that fit kDenseRegMaxK<FloatT> spins per thread use the
 * register-resident kernel with the smallest warp-aligned block covering N;
 * larger ones use the generic global-memory kernel.  Both update kernels need
 * warp-aligned blocks for their warp-shuffle scans.
 */
template <typename FloatT>
inline DenseKernelLaunchConfig makeDenseKernelLaunchConfig(const cudaDeviceProp& prop,
                                                           int n_spins) {
    DenseKernelLaunchConfig cfg;
    cfg.init_threads = choose_threads_for_spin_kernels(prop, n_spins);
    const int max_update_threads = alignDenseUpdateThreads(max_threads_for_1d_block(prop));
    cfg.reg_k = selectDenseRegK<FloatT>(n_spins, max_update_threads);
    if (cfg.reg_k > 0) {
        // Smallest warp-aligned block whose threads cover N with reg_k spins each.
        const int per_thread_cover = (n_spins + cfg.reg_k - 1) / cfg.reg_k;
        cfg.update_threads = std::min(max_update_threads, ((per_thread_cover + 31) / 32) * 32);
        cfg.update_threads = std::max(cfg.update_threads, 32);
    } else {
        cfg.update_threads = alignDenseUpdateThreads(cfg.init_threads);
    }
    return cfg;
}

/// Most reads one dense PT launch can batch (the gridDim.y limit).
constexpr int kDensePTMaxBatchReads = 65535;

/// Replica slots per SM that a per-round dense PT batch may hold.  Per-round
/// launches gain nothing once every SM has blocks queued, so this keeps the
/// pool at a few blocks' state per SM instead of growing with num_reads up to
/// the VRAM limit.
constexpr int kDensePTRoundSlotsPerSM = 8;

/// Reads per batch on the per-round path for @p num_replicas replicas.
inline int maxRoundBatchReads(int num_replicas, int sm_count) {
    const long long slots = static_cast<long long>(kDensePTRoundSlotsPerSM) * std::max(sm_count, 1);
    return static_cast<int>(
        std::clamp<long long>(slots / std::max(num_replicas, 1), 1, kDensePTMaxBatchReads));
}

/// Elements per thread at which the persistent PT kernel spills registers.
constexpr int kDensePTPersistentSpillK = 16;

/// Longest exchange interval at which Auto still runs the persistent PT kernel
/// with K = kDensePTPersistentSpillK.  Under the 64-register cap that variant
/// spills and its sweep costs ~7% more than the per-round kernel's; measured on
/// an A800 (N = 12000 and 16000, float), saving the per-round launches stops
/// paying for that at about 10 sweeps per round.
constexpr int kDensePTPersistentMaxIntervalAtSpillK = 10;

/**
 * @brief Whether Auto mode should prefer the persistent dense PT kernel.
 *
 * Measured on an A800 at exchange intervals 1 to 100, every register-resident
 * K wins or ties except float K = 16, which wins only while rounds are short.
 * That includes double's largest K (8; N = 6000 and 8000), which ties with the
 * per-round kernel at long rounds.  Residency is checked separately
 * (densePTPersistentMaxBatches).
 */
inline bool preferPersistentDensePT(int reg_k, int exchange_interval) {
    if (reg_k <= 0)
        return false;
    return reg_k < kDensePTPersistentSpillK ||
           exchange_interval <= kDensePTPersistentMaxIntervalAtSpillK;
}

/**
 * @brief Block size of the sparse update kernel for @p n_spins spins.
 *
 * One block per replica with up to the device's 1-D block limit, warp-aligned
 * for the block scan.  This is also the block size of the dense generic kernel
 * (used when the register kernel cannot hold the problem), so in that case both
 * modes draw the same random streams and flip the same spins.
 */
inline int sparseUpdateThreads(const cudaDeviceProp& prop, int n_spins) {
    return alignDenseUpdateThreads(choose_threads_for_spin_kernels(prop, n_spins));
}

/**
 * @brief Select the memory strategy for dense DA (single-temperature) mode.
 *
 * Estimates total VRAM consumption for a dense Digital Annealer run.  The
 * dense kernels use only static shared memory, so no shared-memory sizing is
 * needed.
 *
 * @tparam FloatT      float or double
 * @param n_spins      Number of spin variables.
 * @param num_reads    Number of independent runs (parallel replicas).
 * @param num_sweeps   Number of annealing sweeps. Affects d_betas size.
 * @return Populated MemoryConfig for the DA engine.
 */
template <typename FloatT>
inline MemoryConfig selectDenseDAStrategy(int n_spins, int num_reads, int num_sweeps) {
    MemoryConfig cfg;
    cfg.total_pool_bytes = estimateVramDenseDA<FloatT>(n_spins, num_reads, num_sweeps);
    return cfg;
}

/**
 * @brief Pool size of a dense DA run, checked against the free VRAM.
 *
 * The single source of the dense DA estimate, its alignment overhead and the
 * insufficient-memory error, shared by da_sample_gpu and the
 * check_vram_dense_da binding.
 *
 * @return Pool bytes to allocate.
 * @throws std::runtime_error if they exceed the safety-capped free VRAM.
 */
template <typename FloatT>
inline size_t checkedDenseDAPoolBytes(int n_spins, int num_reads, int num_sweeps) {
    const size_t pool_bytes = addPoolAlignmentOverhead(
        selectDenseDAStrategy<FloatT>(n_spins, num_reads, num_sweeps).total_pool_bytes,
        kDenseDAAllocCount);
    validateAvailableVram(pool_bytes, "dense DA mode (Philox)");
    return pool_bytes;
}

}  // namespace digitalannealer
