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
 * @brief Initialize cuRAND states for per-replica selection/exchange RNG.
 * (Per-spin RNG states are no longer needed — Philox is stateless.)
 */
__global__ void initRngStates(curandState* states, int num_states, uint64_t seed);

/**
 * @brief Initialize spins randomly to +1 or -1 using stateless Philox RNG.
 *
 * New signature (Philox): no curandState* parameter.
 */
__global__ void initSpinsKernel(int8_t* spins, int n_spins, int n_replicas, uint64_t seed);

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
};

/**
 * @brief Launch the dense DA update for @p n_replicas temperature indices.
 *
 * @param threads  Block size (multiple of 32, at most 1024).
 * @param reg_k    Elements per thread for the register-resident kernel
 *                 (1, 2, 4, 8, or 16 for float, with reg_k × threads ≥ n_spins),
 *                 or 0 for the generic global-memory kernel.
 * @throws std::invalid_argument if @p threads or @p reg_k violates the above.
 */
template <typename FloatT>
void launchDenseUpdate(const DenseUpdateParams<FloatT>& params, int n_replicas, int threads,
                       int reg_k, cudaStream_t stream);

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
// =============================================================================

/**
 * @brief Compute initial delta_E for all spins (sparse CSR mode)
 */
template <typename FloatT>
__global__ void computeInitialDeltaESparseKernel(const int8_t* spins, const FloatT* h,
                                                 const int* row_offsets, const int* col_indices,
                                                 const FloatT* values, FloatT* delta_e, int n_spins,
                                                 int n_replicas);

/**
 * @brief Main DA update kernel for sparse CSR mode (optimised).
 *
 * Key changes from original:
 * - No curandState* rng_states parameter (Philox stateless RNG)
 * - Added rng_seed (uint64_t) parameter
 * - Added energies pointer for incremental per-replica energy tracking
 *   (used by PT engine; pass nullptr to disable tracking)
 * - Added sweep_offset for Philox RNG continuity across kernel re-launches
 * - Added offsets pointer for persistent dynamic offset across kernel re-launches
 */
template <typename FloatT>
__global__ void daUpdateSparseKernel(int8_t* spins, FloatT* delta_e, curandState* selection_rng,
                                     const FloatT* h, const int* row_offsets,
                                     const int* col_indices, const FloatT* values,
                                     const FloatT* betas, FloatT offset_delta, int n_spins,
                                     int num_sweeps, bool per_replica_schedule,
                                     const int* replica_map, uint64_t rng_seed, FloatT* energies,
                                     unsigned int sweep_offset = 0, FloatT* offsets = nullptr);

/**
 * @brief Compute energy for all replicas (sparse CSR mode)
 */
template <typename FloatT>
__global__ void computeEnergySparseKernel(const int8_t* spins, const FloatT* h,
                                          const int* row_offsets, const int* col_indices,
                                          const FloatT* values, FloatT* energies, int n_spins,
                                          int n_replicas);

/**
 * @brief Get shared memory size required for sparse SMR kernel
 */
template <typename FloatT>
__host__ size_t getSparseSharedMemSize(int n_spins);

// =============================================================================
// PT-specific kernels (defined in pt_exchange.cu)
// =============================================================================

/**
 * @brief Attempt replica exchanges between adjacent temperature pairs
 *
 * @param attempt_counts Optional [num_replicas-1] per-pair attempt counter (nullptr to skip)
 * @param accept_counts  Optional [num_replicas-1] per-pair accept counter (nullptr to skip)
 */
template <typename FloatT>
__global__ void ptExchangeKernel(int* replica_map, const FloatT* energies, const FloatT* betas,
                                 curandState* rng_state, int num_replicas, int exchange_parity,
                                 int* attempt_counts = nullptr, int* accept_counts = nullptr);

/**
 * @brief Initialize replica map to identity mapping
 */
__global__ void initReplicaMapKernel(int* replica_map, int num_replicas);

}  // namespace digitalannealer
