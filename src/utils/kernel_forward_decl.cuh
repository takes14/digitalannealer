/**
 * @file kernel_forward_decl.cuh
 * @brief Forward declarations for CUDA kernels used by both DA and PT engines.
 *
 * This header consolidates kernel forward declarations that are shared between
 * da_engine.cu and pt_engine.cu, eliminating duplication and ensuring consistency.
 *
 * The dense update and initialisation kernels are reached through host-side
 * launchers (launchDenseUpdate, launchInitialDeltaE, launchDenseEnergy) that
 * own their grid shapes.
 */

#pragma once

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace digitalannealer {

// =============================================================================
// Common initialization kernels (defined in da_update_dense.cu)
// =============================================================================

/**
 * @brief Initialize cuRAND states for per-replica PT exchange RNG.
 * (Per-spin RNG states are no longer needed — Philox is stateless.)
 */
__global__ void initRngStates(curandState* states, int num_states, uint64_t seed);

/**
 * @brief Initialize spins randomly to +1 or -1 using stateless Philox RNG.
 *
 * New signature (Philox): no curandState* parameter.
 */
__global__ void initSpinsKernel(int8_t* spins, int n_spins, int n_replicas, uint64_t seed);

/**
 * @brief Initialize spins of @p num_batches reads, each with its own seed.
 *
 * Replica r of read b is filled exactly as initSpinsKernel would fill replica r
 * of a single-read launch seeded with @p read_seeds[b]; buffers hold reads back
 * to back ([num_batches × replicas_per_read × n_spins]).
 */
void launchInitSpinsBatched(int8_t* spins, int n_spins, int replicas_per_read, int num_batches,
                            const uint64_t* read_seeds, int threads, cudaStream_t stream);

// =============================================================================
// Dense mode (defined in da_update_dense.cu)
// =============================================================================

/**
 * @brief Largest elements-per-thread K of the register-resident dense kernel.
 *
 * Problems with N ≤ K_max × blockDim run in daUpdateDenseRegKernel; larger
 * ones use the generic kernel.  double holds twice the registers per value, so
 * its limit is lower to avoid spills.
 */
template <typename FloatT>
inline constexpr int kDenseRegMaxK = std::is_same_v<FloatT, double> ? 8 : 16;

/**
 * @brief Arguments shared by the dense update kernels.
 *
 * @var spins                Spin configurations [n_physical × n_spins] (±1).
 * @var delta_e              ΔE per spin [n_physical × n_spins], kept up to date.
 * @var J                    Interaction matrix [n_spins × n_spins], row-major.
 * @var betas                Inverse temperatures: [num_sweeps], or
 *                           [n_replicas × num_sweeps] when per_replica_schedule.
 * @var offset_delta         Dynamic offset increment after a sweep without flips.
 * @var replica_map          temp_idx → physical replica (nullptr for identity).
 * @var rng_seed             Base seed of the stateless Philox streams.
 * @var energies             Running energy per physical replica (nullptr to skip).
 * @var sweep_offset         Global index of the first sweep, for RNG continuity
 *                           across launches.
 * @var offsets              Persistent dynamic offset per physical replica
 *                           (nullptr to start from 0 and discard).
 * @var read_seeds           Per-read seeds [gridDim.y] for launches that batch
 *                           reads along grid y (nullptr: rng_seed for all).
 *
 * A launch covers gridDim.y reads of gridDim.x replicas each.  Read b owns
 * replica slots [b × gridDim.x, (b + 1) × gridDim.x) of every per-replica
 * buffer, and replica_map values are read-local physical indices.  Random
 * streams are keyed by (read seed, read-local physical index), so a read gives
 * the same result whether it runs alone or in a batch.
 */
template <typename FloatT>
struct DenseUpdateParams {
    int8_t* spins = nullptr;
    FloatT* delta_e = nullptr;
    const FloatT* J = nullptr;
    const FloatT* betas = nullptr;
    FloatT offset_delta = FloatT(0);
    int n_spins = 0;
    int num_sweeps = 0;
    bool per_replica_schedule = false;
    const int* replica_map = nullptr;
    uint64_t rng_seed = 0;
    FloatT* energies = nullptr;
    unsigned int sweep_offset = 0;
    FloatT* offsets = nullptr;
    const uint64_t* read_seeds = nullptr;
};

/**
 * @brief Extra arguments of the persistent dense PT kernel.
 *
 * One cooperative launch runs every sweep of gridDim.y reads.  Block
 * (p, b) is physical replica p of read b for the whole launch; an exchange
 * step every @c exchange_interval sweeps reassigns temperatures through the
 * read's replica map instead of moving replica state.
 *
 * @var betas                   Inverse temperature per temp_idx [gridDim.x].
 * @var replica_map             temp_idx → read-local physical replica
 *                              [gridDim.y × gridDim.x]; read at start, written
 *                              back at the end.
 * @var exchange_rng            Exchange RNG state per temp_idx
 *                              [gridDim.y × gridDim.x]; same protocol.
 * @var energy_exchange         Scratch [2 × gridDim.y × gridDim.x] through
 *                              which replicas publish energies to exchange
 *                              steps (alternating halves).
 * @var exchange_interval       Sweeps between exchange steps (≥ 1).
 * @var warmup_exchange_steps   Exchange steps 1..warmup are not counted.
 * @var attempt_counts          Optional [gridDim.x − 1] per-pair counters.
 * @var accept_counts           Optional [gridDim.x − 1] per-pair counters.
 */
template <typename FloatT>
struct DensePTParams {
    const FloatT* betas = nullptr;
    int* replica_map = nullptr;
    curandState* exchange_rng = nullptr;
    FloatT* energy_exchange = nullptr;
    int exchange_interval = 1;
    int warmup_exchange_steps = 0;
    int* attempt_counts = nullptr;
    int* accept_counts = nullptr;
};

/**
 * @brief Launch the dense DA update for @p n_replicas temperature indices.
 *
 * @param threads      Block size (multiple of 32, at most 1024).
 * @param reg_k        Elements per thread for the register-resident kernel
 *                     (1, 2, 4, 8, or 16 for float, with reg_k × threads ≥ n_spins),
 *                     or 0 for the generic global-memory kernel.
 * @param num_batches  Reads batched along grid y (see DenseUpdateParams).
 * @throws std::invalid_argument if @p threads or @p reg_k violates the above.
 */
template <typename FloatT>
void launchDenseUpdate(const DenseUpdateParams<FloatT>& params, int n_replicas, int threads,
                       int reg_k, cudaStream_t stream, int num_batches = 1);

/**
 * @brief Reads per cooperative launch of the persistent dense PT kernel.
 *
 * @return How many reads of @p n_replicas blocks can be co-resident on the
 *         current device, or 0 when the persistent kernel cannot run
 *         (reg_k == 0, no cooperative launch support, too many replicas).
 */
template <typename FloatT>
int densePTPersistentMaxBatches(int n_replicas, int threads, int reg_k);

/**
 * @brief Run every sweep and exchange step of @p num_batches reads in one
 *        cooperative launch (register-resident kernel only).
 *
 * @p params.num_sweeps is the total sweep count; betas, per_replica_schedule
 * and replica_map of @p params are ignored in favour of @p pt.  The final
 * replica state, energies, offsets, replica map and exchange RNG states match
 * what launchDenseUpdate + launchPtExchangeRound rounds would leave.
 *
 * @return false, with nothing enqueued, if the device cannot co-schedule the
 *         grid; the caller then falls back to per-round launches.
 */
template <typename FloatT>
bool launchDensePTPersistent(const DenseUpdateParams<FloatT>& params,
                             const DensePTParams<FloatT>& pt, int n_replicas, int num_batches,
                             int threads, int reg_k, cudaStream_t stream);

/**
 * @brief Compute initial ΔE for all spins of @p n_replicas replicas (dense mode).
 */
template <typename FloatT>
void launchInitialDeltaE(const int8_t* spins, const FloatT* h, const FloatT* J, FloatT* delta_e,
                         int n_spins, int n_replicas, cudaStream_t stream);

/**
 * @brief Compute the energy of each of @p n_replicas replicas (dense mode).
 */
template <typename FloatT>
void launchDenseEnergy(const int8_t* spins, const FloatT* h, const FloatT* J, FloatT* energies,
                       int n_spins, int n_replicas, cudaStream_t stream);

// =============================================================================
// Sparse mode kernels (defined in da_update_sparse.cu)
//
// The kernel declarations below repeat the definitions' __restrict__
// qualifiers exactly.  da_update_sparse.cu includes this header, and with
// relocatable device code a mismatch makes the launches from the engines fail
// with "invalid device function".
// =============================================================================

/**
 * @brief Compute initial delta_E for all spins (sparse CSR mode)
 */
template <typename FloatT>
__global__ void computeInitialDeltaESparseKernel(
    const int8_t* __restrict__ spins, const FloatT* __restrict__ h,
    const int* __restrict__ row_offsets, const int* __restrict__ col_indices,
    const FloatT* __restrict__ values, FloatT* __restrict__ delta_e, int n_spins, int n_replicas);

/**
 * @brief Arguments of the sparse update kernel.
 *
 * Same fields and semantics as DenseUpdateParams for one read (no batching
 * along grid y), with the couplings given as a symmetric CSR matrix without
 * diagonal entries or duplicate columns.
 *
 * @var row_offsets  CSR row pointers [n_spins + 1].
 * @var col_indices  CSR column indices [nnz].
 * @var values       CSR coupling values [nnz].
 */
template <typename FloatT>
struct SparseUpdateParams {
    int8_t* spins = nullptr;
    FloatT* delta_e = nullptr;
    const int* row_offsets = nullptr;
    const int* col_indices = nullptr;
    const FloatT* values = nullptr;
    const FloatT* betas = nullptr;
    FloatT offset_delta = FloatT(0);
    int n_spins = 0;
    int num_sweeps = 0;
    bool per_replica_schedule = false;
    const int* replica_map = nullptr;
    uint64_t rng_seed = 0;
    FloatT* energies = nullptr;
    unsigned int sweep_offset = 0;
    FloatT* offsets = nullptr;
};

/**
 * @brief Launch the sparse DA update for @p n_replicas temperature indices.
 *
 * Spins and ΔE stay in global memory, so any N that fits in VRAM runs.  From
 * the same state, seed and block size the result equals the dense generic
 * kernel (launchDenseUpdate with reg_k = 0) on the dense form of the matrix.
 *
 * @param threads  Block size (multiple of 32, at most 1024).
 * @throws std::invalid_argument if @p threads violates the above.
 */
template <typename FloatT>
void launchSparseUpdate(const SparseUpdateParams<FloatT>& params, int n_replicas, int threads,
                        cudaStream_t stream);

/**
 * @brief Compute energy for all replicas (sparse CSR mode)
 */
template <typename FloatT>
__global__ void computeEnergySparseKernel(
    const int8_t* __restrict__ spins, const FloatT* __restrict__ h,
    const int* __restrict__ row_offsets, const int* __restrict__ col_indices,
    const FloatT* __restrict__ values, FloatT* __restrict__ energies, int n_spins, int n_replicas);

// =============================================================================
// PT-specific kernels (defined in pt_exchange.cu)
// =============================================================================

/**
 * @brief One exchange step (even pairs, then odd pairs) for each of
 *        @p num_batches reads, in a single launch.
 *
 * Buffers hold reads back to back with @p num_replicas entries each; the
 * RNG state of temperature slot k decides the pair (k, k + 1).
 *
 * @param attempt_counts Optional [num_replicas-1] per-pair attempt counter (nullptr to skip)
 * @param accept_counts  Optional [num_replicas-1] per-pair accept counter (nullptr to skip)
 */
template <typename FloatT>
void launchPtExchangeRound(int* replica_map, const FloatT* energies, const FloatT* betas,
                           curandState* rng_states, int num_replicas, int num_batches,
                           cudaStream_t stream, int* attempt_counts = nullptr,
                           int* accept_counts = nullptr);

/**
 * @brief Set the replica map of each of @p num_batches reads to the identity.
 */
void launchInitReplicaMap(int* replica_map, int num_replicas, int num_batches, cudaStream_t stream);

/**
 * @brief Seed state t of read b with curand_init(seeds[b], t, 0).
 *
 * @param seeds  Device array [num_batches] of per-read exchange seeds.
 */
void launchInitExchangeRngStates(curandState* states, int num_replicas, int num_batches,
                                 const uint64_t* seeds, cudaStream_t stream);

}  // namespace digitalannealer
