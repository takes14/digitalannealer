/**
 * @file pt_engine.cu
 * @brief Parallel Tempering Digital Annealer Engine - CUDA implementation (optimised)
 *
 * - DeviceMemoryPool (RAII) replaces individual cudaMalloc/Free calls
 * - Philox stateless RNG eliminates per-spin RNG state
 * - Dense PT batches reads along grid y and, for register-resident problem
 *   sizes, runs every sweep and exchange step of a batch in one cooperative
 *   launch (launchDensePTPersistent); otherwise one update launch and one
 *   exchange launch per round
 * - initSpinsKernel uses Philox (no rng_states param)
 */

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "../utils/cuda_check.cuh"
#include "../utils/cuda_helpers.cuh"
#include "../utils/cuda_stream.cuh"
#include "../utils/device_pool.cuh"
#include "../utils/device_props_cache.cuh"
#include "../utils/kernel_forward_decl.cuh"
#include "da_engine.h"
#include "memory_strategy.h"
#include "pt_engine.h"
#include "seed_constants.h"

namespace digitalannealer {

// =============================================================================
// Internal helpers
// =============================================================================

/**
 * @brief Upload a flat per-replica-per-sweep beta schedule for one PT round.
 *
 * Each replica keeps a constant temperature within an exchange round, so its
 * schedule is @p sweeps copies of its fixed beta value, laid out as
 * [replica_0_beta × sweeps | replica_1_beta × sweeps | ...].  The update
 * kernel indexes it as betas[temp_idx × num_sweeps + sweep], so the layout
 * depends on the round length: callers re-upload whenever that length changes
 * (a shorter final round, then the first full round of the next read).
 *
 * @tparam FloatT       float or double
 * @param d_schedule    Device buffer of at least num_replicas × sweeps values.
 * @param betas         Per-replica inverse temperatures [num_replicas] (host).
 * @param num_replicas  Number of replicas.
 * @param sweeps        Number of sweeps in this round.
 * @param stream        Stream to enqueue the copy on.
 */
template <typename FloatT>
static void uploadConstantBetaSchedule(FloatT* d_schedule, const FloatT* betas, int num_replicas,
                                       int sweeps, cudaStream_t stream) {
    std::vector<FloatT> schedule(static_cast<size_t>(num_replicas) * sweeps);
    for (int r = 0; r < num_replicas; r++) {
        std::fill_n(schedule.begin() + static_cast<size_t>(r) * sweeps, sweeps, betas[r]);
    }
    // Pageable source: the call returns once the data is staged, so the local
    // vector may be released immediately.
    CUDA_CHECK(cudaMemcpyAsync(d_schedule, schedule.data(), schedule.size() * sizeof(FloatT),
                               cudaMemcpyHostToDevice, stream));
}

/**
 * @brief Compute bounded adaptation warmup length in exchange cycles.
 *
 * Uses ~10% of available exchange cycles with a small minimum burn-in to
 * improve equilibration while preserving enough counted exchanges.
 */
static int computeAdaptWarmupExchangeCycles(int num_sweeps, int exchange_interval) {
    if (num_sweeps <= 0 || exchange_interval <= 0)
        return 0;
    const int total_exchange_cycles = std::max(0, (num_sweeps - 1) / exchange_interval);
    if (total_exchange_cycles <= 0)
        return 0;
    // If there is only a single exchange cycle, treat it as fully counted (no warmup)
    if (total_exchange_cycles == 1)
        return 0;

    constexpr int kWarmupMinExchangeCycles = 2;
    constexpr int kWarmupFractionDen = 10;  // ~10%
    const int warmup_from_fraction =
        (total_exchange_cycles + (kWarmupFractionDen - 1)) / kWarmupFractionDen;
    const int warmup_before_clamp = std::max(kWarmupMinExchangeCycles, warmup_from_fraction);
    // Ensure at least one exchange cycle remains after warmup
    const int max_warmup = total_exchange_cycles - 1;
    return std::min(max_warmup, warmup_before_clamp);
}

/// Convert per-pair attempt/accept counters on the device into acceptance rates.
template <typename FloatT>
static void copyAcceptanceRates(const int* d_attempt_counts, const int* d_accept_counts,
                                int num_pairs, FloatT* out_acceptance) {
    std::vector<int> h_attempts(num_pairs);
    std::vector<int> h_accepted(num_pairs);
    CUDA_CHECK(cudaMemcpy(h_attempts.data(), d_attempt_counts, num_pairs * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_accepted.data(), d_accept_counts, num_pairs * sizeof(int),
                          cudaMemcpyDeviceToHost));
    for (int i = 0; i < num_pairs; i++) {
        out_acceptance[i] =
            (h_attempts[i] > 0)
                ? static_cast<FloatT>(static_cast<double>(h_accepted[i]) / h_attempts[i])
                : static_cast<FloatT>(0);
    }
}

// =============================================================================
// Device-resident models
// =============================================================================

/// Pool size of a device model, checked against the free VRAM.
static size_t checkedModelPoolBytes(size_t model_bytes, size_t alloc_count, const char* label) {
    const size_t pool_bytes = addPoolAlignmentOverhead(model_bytes, alloc_count);
    validateAvailableVram(pool_bytes, label);
    return pool_bytes;
}

template <typename FloatT>
PtDenseModel<FloatT>::PtDenseModel(const FloatT* h, const FloatT* J, int n_spins)
    : n_spins_(n_spins),
      pool_(checkedModelPoolBytes(denseModelVramBytes<FloatT>(n_spins), kDensePTModelAllocCount,
                                  "dense PT model")),
      d_h_(pool_.allocate<FloatT>(n_spins)),
      d_J_(pool_.allocate<FloatT>(static_cast<size_t>(n_spins) * n_spins)) {
    CUDA_CHECK(cudaMemcpy(d_h_, h, n_spins * sizeof(FloatT), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_J_, J, static_cast<size_t>(n_spins) * n_spins * sizeof(FloatT),
                          cudaMemcpyHostToDevice));
}

template <typename FloatT>
PtSparseModel<FloatT>::PtSparseModel(const FloatT* h, const int* row_offsets,
                                     const int* col_indices, const FloatT* values, int n_spins,
                                     int nnz)
    : n_spins_(n_spins),
      nnz_(nnz),
      pool_(checkedModelPoolBytes(sparseModelVramBytes<FloatT>(n_spins, nnz),
                                  kSparsePTModelAllocCount, "sparse PT model")),
      d_h_(pool_.allocate<FloatT>(n_spins)),
      d_row_offsets_(pool_.allocate<int>(static_cast<size_t>(n_spins) + 1)),
      d_col_indices_(pool_.allocate<int>(nnz)),
      d_values_(pool_.allocate<FloatT>(nnz)) {
    CUDA_CHECK(cudaMemcpy(d_h_, h, n_spins * sizeof(FloatT), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_row_offsets_, row_offsets,
                          (static_cast<size_t>(n_spins) + 1) * sizeof(int),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_indices_, col_indices, static_cast<size_t>(nnz) * sizeof(int),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_values_, values, static_cast<size_t>(nnz) * sizeof(FloatT),
                          cudaMemcpyHostToDevice));
}

// =============================================================================
// Dense PT runner (sampling and exchange statistics)
// =============================================================================

/**
 * @brief Run dense PT reads in batches and return samples or exchange stats.
 *
 * Reads are processed in batches of B; read b of a batch occupies replica slots
 * [b × R, (b + 1) × R) of every per-replica buffer and keeps its own seeds
 * (generate_pt_actual_seed / generate_pt_exchange_seed of its read index), so
 * each read's result does not depend on B or on the launch mode.
 *
 * Launch modes per batch:
 *  - persistent: one cooperative launch of the register-resident kernel runs
 *    every sweep and exchange step (densePTPersistentMaxBatches limits B to
 *    what can be co-resident; Auto applies preferPersistentDensePT);
 *  - per-round: launchDenseUpdate for exchange_interval sweeps, then one
 *    launchPtExchangeRound, repeated (generic kernel, large ladders, or when
 *    the cooperative launch is refused); maxRoundBatchReads limits B.
 *
 * Exactly one of (@p out_samples, @p out_energies) and @p out_acceptance is
 * used: sampling recomputes final energies and copies each read's lowest-energy
 * replica; statistics mode counts attempts/accepts after a warmup.
 */
template <typename FloatT>
static void runDensePT(const PtDenseModel<FloatT>& model, const FloatT* betas, int num_replicas,
                       int num_sweeps, int num_reads, int exchange_interval, FloatT offset_delta,
                       int64_t seed, int8_t* out_samples, FloatT* out_energies,
                       FloatT* out_acceptance, const PtRunOptions& options) {
    const bool collect_stats = (out_acceptance != nullptr);
    const int n_spins = model.n_spins();
    const FloatT* d_h = model.h();
    const FloatT* d_J = model.J();
    const int R = num_replicas;
    const int num_pairs = std::max(0, R - 1);
    const cudaDeviceProp& prop = getCachedDeviceProperties();
    const DenseKernelLaunchConfig dense_launch = makeDenseKernelLaunchConfig<FloatT>(prop, n_spins);

    // ---- Launch mode ----
    int persistent_batches = 0;
    const bool try_persistent = options.mode == PtLaunchMode::Persistent ||
                                (options.mode == PtLaunchMode::Auto &&
                                 preferPersistentDensePT(dense_launch.reg_k, exchange_interval));
    if (try_persistent) {
        persistent_batches =
            densePTPersistentMaxBatches<FloatT>(R, dense_launch.update_threads, dense_launch.reg_k);
    }
    if (options.mode == PtLaunchMode::Persistent && persistent_batches == 0) {
        throw std::runtime_error(
            "Persistent dense PT kernel is unavailable for this problem size, replica count or "
            "device");
    }

    // ---- Memory: fixed run buffers + per-read replica state (model is resident) ----
    const size_t shared_bytes = estimateVramDensePT<FloatT>(n_spins, R, exchange_interval, 0);
    const size_t fixed_bytes = shared_bytes - denseModelVramBytes<FloatT>(n_spins);
    const size_t per_read_bytes =
        estimateVramDensePT<FloatT>(n_spins, R, exchange_interval, 1) - shared_bytes;
    const size_t stats_bytes = collect_stats ? 2 * static_cast<size_t>(num_pairs) * sizeof(int) : 0;
    const size_t alloc_count =
        (collect_stats ? kDensePTStatsAllocCount : kDensePTAllocCount) - kDensePTModelAllocCount;
    validateAvailableVram(
        addPoolAlignmentOverhead(fixed_bytes + stats_bytes + per_read_bytes, alloc_count),
        collect_stats ? "dense PT exchange stats" : "dense PT mode (Philox)");

    int batch = std::min(
        {num_reads, kDensePTMaxBatchReads,
         maxBatchesForAvailableVram(
             addPoolAlignmentOverhead(fixed_bytes + stats_bytes, alloc_count), per_read_bytes)});
    // Persistent batches are bounded by residency; per-round ones only need to
    // keep every SM busy.
    batch =
        std::min(batch, persistent_batches > 0 ? persistent_batches
                                               : maxRoundBatchReads(R, prop.multiProcessorCount));
    if (options.max_batch_reads > 0)
        batch = std::min(batch, options.max_batch_reads);
    batch = std::max(batch, 1);

    DeviceMemoryPool pool(addPoolAlignmentOverhead(
        fixed_bytes + stats_bytes + per_read_bytes * static_cast<size_t>(batch), alloc_count));

    const size_t slots = static_cast<size_t>(batch) * R;
    FloatT* d_betas = pool.allocate<FloatT>(R);
    FloatT* d_pt_schedule = pool.allocate<FloatT>(static_cast<size_t>(R) * exchange_interval);
    int8_t* d_spins = pool.allocate<int8_t>(slots * n_spins);
    FloatT* d_delta_e = pool.allocate<FloatT>(slots * n_spins);
    FloatT* d_energies = pool.allocate<FloatT>(slots);
    FloatT* d_offsets = pool.allocate<FloatT>(slots);  // persistent dynamic offset
    FloatT* d_energy_exchange = pool.allocate<FloatT>(2 * slots);
    int* d_replica_map = pool.allocate<int>(slots);
    curandState* d_exchange_rng = pool.allocate<curandState>(slots);
    uint64_t* d_read_seeds = pool.allocate<uint64_t>(batch);
    uint64_t* d_exchange_seeds = pool.allocate<uint64_t>(batch);
    int* d_attempt_counts = collect_stats ? pool.allocate<int>(num_pairs) : nullptr;
    int* d_accept_counts = collect_stats ? pool.allocate<int>(num_pairs) : nullptr;

    CudaStream stream;

    // ---- Run inputs ----
    CUDA_CHECK(cudaMemcpyAsync(d_betas, betas, R * sizeof(FloatT), cudaMemcpyHostToDevice, stream));
    if (collect_stats) {
        CUDA_CHECK(cudaMemsetAsync(d_attempt_counts, 0, num_pairs * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_accept_counts, 0, num_pairs * sizeof(int), stream));
    }

    // Statistics skip a bounded initial burn-in of exchange steps.
    const int warmup_exchange_steps =
        collect_stats ? computeAdaptWarmupExchangeCycles(num_sweeps, exchange_interval) : 0;

    // Round length the device schedule is currently laid out for (0 = not uploaded).
    int schedule_sweeps = 0;
    std::vector<uint64_t> h_read_seeds(batch);
    std::vector<uint64_t> h_exchange_seeds(batch);
    std::vector<FloatT> h_energies(slots);

    for (int first_read = 0; first_read < num_reads; first_read += batch) {
        const int B = std::min(batch, num_reads - first_read);
        const int batch_slots = B * R;

        // ---- Per-read seeds and initial state ----
        for (int b = 0; b < B; b++) {
            h_read_seeds[b] = generate_pt_actual_seed(seed, first_read + b);
            h_exchange_seeds[b] = generate_pt_exchange_seed(seed, first_read + b);
        }
        // Pageable sources: each call returns once the data is staged.
        CUDA_CHECK(cudaMemcpyAsync(d_read_seeds, h_read_seeds.data(), B * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_exchange_seeds, h_exchange_seeds.data(), B * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, stream));

        launchInitExchangeRngStates(d_exchange_rng, R, B, d_exchange_seeds, stream);
        launchInitReplicaMap(d_replica_map, R, B, stream);
        launchInitSpinsBatched(d_spins, n_spins, R, B, d_read_seeds, dense_launch.init_threads,
                               stream);
        launchInitialDeltaE<FloatT>(d_spins, d_h, d_J, d_delta_e, n_spins, batch_slots, stream);
        // One-time O(N²) energies, tracked incrementally from here on.
        launchDenseEnergy<FloatT>(d_spins, d_h, d_J, d_energies, n_spins, batch_slots, stream);
        CUDA_CHECK(cudaMemsetAsync(d_offsets, 0, batch_slots * sizeof(FloatT), stream));

        DenseUpdateParams<FloatT> update;
        update.spins = d_spins;
        update.delta_e = d_delta_e;
        update.J = d_J;
        update.offset_delta = offset_delta;
        update.n_spins = n_spins;
        update.energies = d_energies;
        update.offsets = d_offsets;
        update.read_seeds = d_read_seeds;

        // ---- Sweeps and exchange steps ----
        bool ran_persistent = false;
        if (persistent_batches > 0) {
            DensePTParams<FloatT> pt;
            pt.betas = d_betas;
            pt.replica_map = d_replica_map;
            pt.exchange_rng = d_exchange_rng;
            pt.energy_exchange = d_energy_exchange;
            pt.exchange_interval = exchange_interval;
            pt.warmup_exchange_steps = warmup_exchange_steps;
            pt.attempt_counts = d_attempt_counts;
            pt.accept_counts = d_accept_counts;
            update.num_sweeps = num_sweeps;
            update.sweep_offset = 0;
            ran_persistent = launchDensePTPersistent<FloatT>(
                update, pt, R, B, dense_launch.update_threads, dense_launch.reg_k, stream);
            if (!ran_persistent && options.mode == PtLaunchMode::Persistent) {
                throw std::runtime_error("Cooperative launch of the persistent PT kernel failed");
            }
        }
        if (!ran_persistent) {
            update.betas = d_pt_schedule;
            update.per_replica_schedule = true;
            update.replica_map = d_replica_map;
            int sweeps_done = 0;
            int exchange_steps = 0;
            while (sweeps_done < num_sweeps) {
                const int sweeps_this_round = std::min(exchange_interval, num_sweeps - sweeps_done);
                if (sweeps_this_round != schedule_sweeps) {
                    uploadConstantBetaSchedule(d_pt_schedule, betas, R, sweeps_this_round, stream);
                    schedule_sweeps = sweeps_this_round;
                }
                update.num_sweeps = sweeps_this_round;
                update.sweep_offset = static_cast<unsigned int>(sweeps_done);
                launchDenseUpdate<FloatT>(update, R, dense_launch.update_threads,
                                          dense_launch.reg_k, stream, B);
                sweeps_done += sweeps_this_round;

                // Energies are already current through incremental tracking.
                if (sweeps_done < num_sweeps) {
                    exchange_steps++;
                    const bool counted = exchange_steps > warmup_exchange_steps;
                    launchPtExchangeRound<FloatT>(
                        d_replica_map, d_energies, d_betas, d_exchange_rng, R, B, stream,
                        counted ? d_attempt_counts : nullptr, counted ? d_accept_counts : nullptr);
                }
            }
        }

        if (collect_stats)
            continue;

        // ---- Best replica of each read ----
        // Recompute energies from the final spins: the incrementally tracked
        // values drift by rounding over long runs and would otherwise be both
        // the reported energy and the best-replica criterion.
        launchDenseEnergy<FloatT>(d_spins, d_h, d_J, d_energies, n_spins, batch_slots, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_energies.data(), d_energies, batch_slots * sizeof(FloatT),
                              cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; b++) {
            const FloatT* read_energies = h_energies.data() + static_cast<size_t>(b) * R;
            int best_replica = 0;
            for (int r = 1; r < R; r++) {
                if (read_energies[r] < read_energies[best_replica])
                    best_replica = r;
            }
            const int read = first_read + b;
            CUDA_CHECK(
                cudaMemcpyAsync(out_samples + static_cast<size_t>(read) * n_spins,
                                d_spins + (static_cast<size_t>(b) * R + best_replica) * n_spins,
                                n_spins * sizeof(int8_t), cudaMemcpyDeviceToHost, stream));
            out_energies[read] = read_energies[best_replica];
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (collect_stats) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        copyAcceptanceRates(d_attempt_counts, d_accept_counts, num_pairs, out_acceptance);
    }
    // Pool and stream destructors free all device memory (RAII).
}

// =============================================================================
// Sparse PT runner (sampling and exchange statistics)
// =============================================================================

/**
 * @brief Run sparse PT reads one at a time and return samples or exchange stats.
 *
 * Same exchange protocol as runDensePT with CSR J and the sparse update kernel
 * (launchSparseUpdate).  Spins and ΔE stay in global memory, so the problem
 * size is bounded only by VRAM.  Exactly one of (@p out_samples,
 * @p out_energies) and @p out_acceptance is used: sampling recomputes final
 * energies and copies each read's lowest-energy replica; statistics mode
 * counts attempts/accepts after a warmup.
 */
template <typename FloatT>
static void runSparsePT(const PtSparseModel<FloatT>& model, const FloatT* betas, int num_replicas,
                        int num_sweeps, int num_reads, int exchange_interval, FloatT offset_delta,
                        int64_t seed, int8_t* out_samples, FloatT* out_energies,
                        FloatT* out_acceptance) {
    const bool collect_stats = (out_acceptance != nullptr);
    const int n_spins = model.n_spins();
    const int nnz = model.nnz();
    const int num_pairs = std::max(0, num_replicas - 1);
    const cudaDeviceProp& prop = getCachedDeviceProperties();

    // ---- Memory: replica state only (model is resident) ----
    const size_t run_bytes =
        estimateVramSparsePT<FloatT>(n_spins, nnz, num_replicas, exchange_interval) -
        sparseModelVramBytes<FloatT>(n_spins, nnz);
    const size_t stats_bytes = collect_stats ? 2 * static_cast<size_t>(num_pairs) * sizeof(int) : 0;
    const size_t alloc_count =
        (collect_stats ? kSparsePTStatsAllocCount : kSparsePTAllocCount) - kSparsePTModelAllocCount;
    const size_t required_pool_bytes =
        addPoolAlignmentOverhead(run_bytes + stats_bytes, alloc_count);
    validateAvailableVram(required_pool_bytes,
                          collect_stats ? "sparse PT exchange stats" : "sparse PT mode (Philox)");

    DeviceMemoryPool pool(required_pool_bytes);

    FloatT* d_betas_dev = pool.allocate<FloatT>(num_replicas);
    int8_t* d_spins = pool.allocate<int8_t>(static_cast<size_t>(num_replicas) * n_spins);
    FloatT* d_delta_e = pool.allocate<FloatT>(static_cast<size_t>(num_replicas) * n_spins);
    FloatT* d_energies = pool.allocate<FloatT>(num_replicas);
    int* d_replica_map = pool.allocate<int>(num_replicas);
    curandState* d_exchange_rng = pool.allocate<curandState>(num_replicas);
    FloatT* d_pt_schedule =
        pool.allocate<FloatT>(static_cast<size_t>(num_replicas) * exchange_interval);
    FloatT* d_offsets = pool.allocate<FloatT>(num_replicas);  // persistent dynamic offset
    int* d_attempt_counts = collect_stats ? pool.allocate<int>(num_pairs) : nullptr;
    int* d_accept_counts = collect_stats ? pool.allocate<int>(num_pairs) : nullptr;

    CudaStream stream;

    CUDA_CHECK(cudaMemcpyAsync(d_betas_dev, betas, num_replicas * sizeof(FloatT),
                               cudaMemcpyHostToDevice, stream));
    if (collect_stats) {
        CUDA_CHECK(cudaMemsetAsync(d_attempt_counts, 0, num_pairs * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(d_accept_counts, 0, num_pairs * sizeof(int), stream));
    }

    const int threads_for_sparse = choose_threads_for_spin_kernels(prop, n_spins);
    const int update_threads = sparseUpdateThreads(prop, n_spins);
    const int threads_for_energy =
        select_power_of_two_threads(n_spins, choose_threads_for_1d(prop, 256));
    const int threads_for_replica_kernels = choose_threads_for_1d(prop, 256);
    const int grid_size_replicas =
        (num_replicas + threads_for_replica_kernels - 1) / threads_for_replica_kernels;

    // Statistics skip a bounded initial burn-in of exchange steps.
    const int warmup_exchange_cycles =
        collect_stats ? computeAdaptWarmupExchangeCycles(num_sweeps, exchange_interval) : 0;

    // Update arguments fixed for the whole run; each round sets its length,
    // the read's seed and the sweep offset.
    SparseUpdateParams<FloatT> update;
    update.spins = d_spins;
    update.delta_e = d_delta_e;
    update.row_offsets = model.row_offsets();
    update.col_indices = model.col_indices();
    update.values = model.values();
    update.betas = d_pt_schedule;
    update.offset_delta = offset_delta;
    update.n_spins = n_spins;
    update.per_replica_schedule = true;
    update.replica_map = d_replica_map;
    update.energies = d_energies;
    update.offsets = d_offsets;

    std::vector<FloatT> h_energies(num_replicas);
    // Round length the device schedule is currently laid out for (0 = not uploaded).
    int schedule_sweeps = 0;
    for (int read = 0; read < num_reads; read++) {
        uint64_t actual_seed = generate_pt_actual_seed(seed, read);
        uint64_t exchange_seed = generate_pt_exchange_seed(seed, read);

        initRngStates<<<grid_size_replicas, threads_for_replica_kernels, 0, stream>>>(
            d_exchange_rng, num_replicas, exchange_seed);
        CUDA_CHECK_LAST_ERROR();

        launchInitReplicaMap(d_replica_map, num_replicas, /*num_batches=*/1, stream);

        initSpinsKernel<<<num_replicas, threads_for_sparse, 0, stream>>>(d_spins, n_spins,
                                                                         num_replicas, actual_seed);
        CUDA_CHECK_LAST_ERROR();

        computeInitialDeltaESparseKernel<FloatT><<<num_replicas, threads_for_sparse, 0, stream>>>(
            d_spins, model.h(), model.row_offsets(), model.col_indices(), model.values(), d_delta_e,
            n_spins, num_replicas);
        CUDA_CHECK_LAST_ERROR();

        // Initial energies (one-time — tracked incrementally from here on)
        computeEnergySparseKernel<FloatT>
            <<<num_replicas, threads_for_energy, threads_for_energy * sizeof(FloatT), stream>>>(
                d_spins, model.h(), model.row_offsets(), model.col_indices(), model.values(),
                d_energies, n_spins, num_replicas);
        CUDA_CHECK_LAST_ERROR();

        // Zero-init persistent dynamic offsets for this read
        CUDA_CHECK(cudaMemsetAsync(d_offsets, 0, num_replicas * sizeof(FloatT), stream));

        int sweeps_done = 0;
        int exchange_cycles = 0;
        while (sweeps_done < num_sweeps) {
            const int sweeps_this_round = std::min(exchange_interval, num_sweeps - sweeps_done);

            if (sweeps_this_round != schedule_sweeps) {
                uploadConstantBetaSchedule(d_pt_schedule, betas, num_replicas, sweeps_this_round,
                                           stream);
                schedule_sweeps = sweeps_this_round;
            }

            update.num_sweeps = sweeps_this_round;
            update.rng_seed = actual_seed;
            update.sweep_offset = static_cast<unsigned int>(sweeps_done);
            launchSparseUpdate<FloatT>(update, num_replicas, update_threads, stream);

            sweeps_done += sweeps_this_round;

            // Replica exchanges (energies already up-to-date via incremental tracking)
            if (sweeps_done < num_sweeps) {
                exchange_cycles++;
                const bool counted = collect_stats && exchange_cycles > warmup_exchange_cycles;
                launchPtExchangeRound<FloatT>(d_replica_map, d_energies, d_betas_dev,
                                              d_exchange_rng, num_replicas, /*num_batches=*/1,
                                              stream, counted ? d_attempt_counts : nullptr,
                                              counted ? d_accept_counts : nullptr);
            }
        }

        if (collect_stats)
            continue;

        // ---- End-of-run: best replica of the read ----
        // Recompute energies from the final spins (see runDensePT).
        computeEnergySparseKernel<FloatT>
            <<<num_replicas, threads_for_energy, threads_for_energy * sizeof(FloatT), stream>>>(
                d_spins, model.h(), model.row_offsets(), model.col_indices(), model.values(),
                d_energies, n_spins, num_replicas);
        CUDA_CHECK_LAST_ERROR();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_energies.data(), d_energies, num_replicas * sizeof(FloatT),
                              cudaMemcpyDeviceToHost));
        int best_replica = 0;
        FloatT best_energy = h_energies[0];
        for (int r = 1; r < num_replicas; r++) {
            if (h_energies[r] < best_energy) {
                best_energy = h_energies[r];
                best_replica = r;
            }
        }
        CUDA_CHECK(cudaMemcpy(out_samples + static_cast<size_t>(read) * n_spins,
                              d_spins + static_cast<size_t>(best_replica) * n_spins,
                              n_spins * sizeof(int8_t), cudaMemcpyDeviceToHost));
        out_energies[read] = best_energy;
    }

    if (collect_stats) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        copyAcceptanceRates(d_attempt_counts, d_accept_counts, num_pairs, out_acceptance);
    }
    // Pool and stream destructors free all device memory (RAII).
}

// =============================================================================
// Public API: device-resident models
// =============================================================================

/**
 * @brief Run Parallel Tempering Digital Annealer sampling on a dense device model.
 *
 * For each read, all replicas are initialized with independent random spin
 * configurations, then swept concurrently.  Every @p exchange_interval sweeps,
 * replica exchange is attempted between adjacent temperature pairs using the
 * Metropolis criterion.  The lowest-energy final replica of each read is
 * returned.  Reads run in batches (see runDensePT).
 *
 * @throws std::runtime_error if VRAM is insufficient.
 */
template <typename FloatT>
void pt_sample_gpu(const PtDenseModel<FloatT>& model, const FloatT* betas, int num_replicas,
                   int num_sweeps, int num_reads, int exchange_interval, FloatT offset_delta,
                   int64_t seed, int8_t* out_samples, FloatT* out_energies) {
    runDensePT<FloatT>(model, betas, num_replicas, num_sweeps, num_reads, exchange_interval,
                       offset_delta, seed, out_samples, out_energies,
                       /*out_acceptance=*/nullptr, PtRunOptions{});
}

/**
 * @brief Run short PT rounds on a dense device model and return per-pair
 *        exchange acceptance rates (counted after a bounded warmup).
 */
template <typename FloatT>
void pt_exchange_stats_gpu(const PtDenseModel<FloatT>& model, const FloatT* betas, int num_replicas,
                           int num_sweeps, int num_reads, int exchange_interval,
                           FloatT offset_delta, int64_t seed, FloatT* out_acceptance) {
    runDensePT<FloatT>(model, betas, num_replicas, num_sweeps, num_reads, exchange_interval,
                       offset_delta, seed, /*out_samples=*/nullptr, /*out_energies=*/nullptr,
                       out_acceptance, PtRunOptions{});
}

/// Sparse counterpart of pt_sample_gpu (one read at a time, see runSparsePT).
template <typename FloatT>
void pt_sample_sparse_gpu(const PtSparseModel<FloatT>& model, const FloatT* betas, int num_replicas,
                          int num_sweeps, int num_reads, int exchange_interval, FloatT offset_delta,
                          int64_t seed, int8_t* out_samples, FloatT* out_energies) {
    runSparsePT<FloatT>(model, betas, num_replicas, num_sweeps, num_reads, exchange_interval,
                        offset_delta, seed, out_samples, out_energies,
                        /*out_acceptance=*/nullptr);
}

/// Sparse counterpart of pt_exchange_stats_gpu.
template <typename FloatT>
void pt_exchange_stats_sparse_gpu(const PtSparseModel<FloatT>& model, const FloatT* betas,
                                  int num_replicas, int num_sweeps, int num_reads,
                                  int exchange_interval, FloatT offset_delta, int64_t seed,
                                  FloatT* out_acceptance) {
    runSparsePT<FloatT>(model, betas, num_replicas, num_sweeps, num_reads, exchange_interval,
                        offset_delta, seed, /*out_samples=*/nullptr, /*out_energies=*/nullptr,
                        out_acceptance);
}

// =============================================================================
// Public API: host inputs (upload a model for this call only)
// =============================================================================

namespace detail {

template <typename FloatT>
void pt_sample_gpu(const FloatT* h, const FloatT* J, const FloatT* betas, int n_spins,
                   int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                   FloatT offset_delta, int64_t seed, int8_t* out_samples, FloatT* out_energies,
                   const PtRunOptions& options) {
    const PtDenseModel<FloatT> model(h, J, n_spins);
    runDensePT<FloatT>(model, betas, num_replicas, num_sweeps, num_reads, exchange_interval,
                       offset_delta, seed, out_samples, out_energies,
                       /*out_acceptance=*/nullptr, options);
}

template <typename FloatT>
void pt_exchange_stats_gpu(const FloatT* h, const FloatT* J, const FloatT* betas, int n_spins,
                           int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                           FloatT offset_delta, int64_t seed, FloatT* out_acceptance,
                           const PtRunOptions& options) {
    const PtDenseModel<FloatT> model(h, J, n_spins);
    runDensePT<FloatT>(model, betas, num_replicas, num_sweeps, num_reads, exchange_interval,
                       offset_delta, seed, /*out_samples=*/nullptr,
                       /*out_energies=*/nullptr, out_acceptance, options);
}

}  // namespace detail

/**
 * @brief Run Parallel Tempering DA sampling on GPU (dense mode, host inputs).
 *
 * Uploads a PtDenseModel for this call and runs pt_sample_gpu on it.
 *
 * @tparam FloatT            float or double
 * @param h                  Linear biases [n_spins].
 * @param J                  Interaction matrix [n_spins × n_spins], row-major.
 * @param betas              Per-replica inverse temperatures [num_replicas].
 * @param n_spins            Number of spin variables.
 * @param num_replicas       Number of temperature replicas.
 * @param num_sweeps         Total number of annealing sweeps.
 * @param num_reads          Number of independent PT runs to perform.
 * @param exchange_interval  Sweeps between replica exchange attempts.
 * @param offset_delta       Dynamic offset increment on rejection.
 * @param seed               Random seed (-1 for time-based entropy).
 * @param out_samples        Output spin configurations [num_reads × n_spins].
 * @param out_energies       Output energies [num_reads].
 *
 * @throws std::runtime_error if VRAM is insufficient.
 */
template <typename FloatT>
void pt_sample_gpu(const FloatT* h, const FloatT* J, const FloatT* betas, int n_spins,
                   int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                   FloatT offset_delta, int64_t seed, int8_t* out_samples, FloatT* out_energies) {
    detail::pt_sample_gpu<FloatT>(h, J, betas, n_spins, num_replicas, num_sweeps, num_reads,
                                  exchange_interval, offset_delta, seed, out_samples, out_energies,
                                  PtRunOptions{});
}

/// pt_exchange_stats_gpu on host inputs (uploads a model for this call).
template <typename FloatT>
void pt_exchange_stats_gpu(const FloatT* h, const FloatT* J, const FloatT* betas, int n_spins,
                           int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                           FloatT offset_delta, int64_t seed, FloatT* out_acceptance) {
    detail::pt_exchange_stats_gpu<FloatT>(h, J, betas, n_spins, num_replicas, num_sweeps, num_reads,
                                          exchange_interval, offset_delta, seed, out_acceptance,
                                          PtRunOptions{});
}

/// pt_sample_sparse_gpu on host inputs (uploads a model for this call).
template <typename FloatT>
void pt_sample_sparse_gpu(const FloatT* h, const int* row_offsets, const int* col_indices,
                          const FloatT* values, const FloatT* betas, int n_spins, int nnz,
                          int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                          FloatT offset_delta, int64_t seed, int8_t* out_samples,
                          FloatT* out_energies) {
    const PtSparseModel<FloatT> model(h, row_offsets, col_indices, values, n_spins, nnz);
    pt_sample_sparse_gpu<FloatT>(model, betas, num_replicas, num_sweeps, num_reads,
                                 exchange_interval, offset_delta, seed, out_samples, out_energies);
}

/// pt_exchange_stats_sparse_gpu on host inputs (uploads a model for this call).
template <typename FloatT>
void pt_exchange_stats_sparse_gpu(const FloatT* h, const int* row_offsets, const int* col_indices,
                                  const FloatT* values, const FloatT* betas, int n_spins, int nnz,
                                  int num_replicas, int num_sweeps, int num_reads,
                                  int exchange_interval, FloatT offset_delta, int64_t seed,
                                  FloatT* out_acceptance) {
    const PtSparseModel<FloatT> model(h, row_offsets, col_indices, values, n_spins, nnz);
    pt_exchange_stats_sparse_gpu<FloatT>(model, betas, num_replicas, num_sweeps, num_reads,
                                         exchange_interval, offset_delta, seed, out_acceptance);
}

// =============================================================================
// Explicit template instantiations
// =============================================================================

template class PtDenseModel<float>;
template class PtDenseModel<double>;
template class PtSparseModel<float>;
template class PtSparseModel<double>;

#define DA_INSTANTIATE_PT_MODEL_API(T)                                                           \
    template void pt_sample_gpu<T>(const PtDenseModel<T>&, const T*, int, int, int, int, T,      \
                                   int64_t, int8_t*, T*);                                        \
    template void pt_exchange_stats_gpu<T>(const PtDenseModel<T>&, const T*, int, int, int, int, \
                                           T, int64_t, T*);                                      \
    template void pt_sample_sparse_gpu<T>(const PtSparseModel<T>&, const T*, int, int, int, int, \
                                          T, int64_t, int8_t*, T*);                              \
    template void pt_exchange_stats_sparse_gpu<T>(const PtSparseModel<T>&, const T*, int, int,   \
                                                  int, int, T, int64_t, T*);
DA_INSTANTIATE_PT_MODEL_API(float)
DA_INSTANTIATE_PT_MODEL_API(double)
#undef DA_INSTANTIATE_PT_MODEL_API

template void pt_sample_gpu<float>(const float*, const float*, const float*, int, int, int, int,
                                   int, float, int64_t, int8_t*, float*);
template void pt_sample_gpu<double>(const double*, const double*, const double*, int, int, int, int,
                                    int, double, int64_t, int8_t*, double*);

template void pt_sample_sparse_gpu<float>(const float*, const int*, const int*, const float*,
                                          const float*, int, int, int, int, int, int, float,
                                          int64_t, int8_t*, float*);
template void pt_sample_sparse_gpu<double>(const double*, const int*, const int*, const double*,
                                           const double*, int, int, int, int, int, int, double,
                                           int64_t, int8_t*, double*);

template void pt_exchange_stats_gpu<float>(const float*, const float*, const float*, int, int, int,
                                           int, int, float, int64_t, float*);
template void pt_exchange_stats_gpu<double>(const double*, const double*, const double*, int, int,
                                            int, int, int, double, int64_t, double*);

template void pt_exchange_stats_sparse_gpu<float>(const float*, const int*, const int*,
                                                  const float*, const float*, int, int, int, int,
                                                  int, int, float, int64_t, float*);
template void pt_exchange_stats_sparse_gpu<double>(const double*, const int*, const int*,
                                                   const double*, const double*, int, int, int, int,
                                                   int, int, double, int64_t, double*);

template void detail::pt_sample_gpu<float>(const float*, const float*, const float*, int, int, int,
                                           int, int, float, int64_t, int8_t*, float*,
                                           const PtRunOptions&);
template void detail::pt_sample_gpu<double>(const double*, const double*, const double*, int, int,
                                            int, int, int, double, int64_t, int8_t*, double*,
                                            const PtRunOptions&);
template void detail::pt_exchange_stats_gpu<float>(const float*, const float*, const float*, int,
                                                   int, int, int, int, float, int64_t, float*,
                                                   const PtRunOptions&);
template void detail::pt_exchange_stats_gpu<double>(const double*, const double*, const double*,
                                                    int, int, int, int, int, double, int64_t,
                                                    double*, const PtRunOptions&);

}  // namespace digitalannealer
