/**
 * @file pt_engine.h
 * @brief Parallel Tempering Digital Annealer Engine - C++ interface header
 */

#pragma once

#include <cstdint>

#include "../utils/device_pool.cuh"
#include "seed_constants.h"

namespace digitalannealer {

/**
 * @brief How the dense PT engine executes the sweeps and exchange steps of a batch.
 *
 * - Auto: the persistent cooperative kernel when the problem uses the
 *   register-resident kernel and the batch can be co-resident; per-round
 *   launches otherwise.
 * - MultiLaunch: always one update launch and one exchange launch per round.
 * - Persistent: require the persistent kernel (throws std::runtime_error if
 *   it cannot run).
 *
 * Every mode returns the same samples, energies and statistics.
 */
enum class PtLaunchMode { Auto, MultiLaunch, Persistent };

/// Execution options of the dense PT engine (testing and tuning only).
struct PtRunOptions {
    PtLaunchMode mode = PtLaunchMode::Auto;
    /// Upper bound on reads per batch (0 = limited only by VRAM and residency).
    int max_batch_reads = 0;
};

/**
 * @brief Dense PT model (h and J) uploaded to the device once.
 *
 * Beta adaptation runs several exchange-statistics passes before the sampling
 * run on the same problem; building the model once lets every pass share one
 * upload of the O(N²) coupling matrix instead of repeating it per call.
 *
 * @throws std::runtime_error (constructor) if the model does not fit in VRAM.
 */
template <typename FloatT>
class PtDenseModel {
public:
    /**
     * @param h        Linear biases [n_spins] (host).
     * @param J        Symmetric interaction matrix [n_spins × n_spins], row-major (host).
     * @param n_spins  Number of spin variables.
     */
    PtDenseModel(const FloatT* h, const FloatT* J, int n_spins);

    int n_spins() const { return n_spins_; }
    const FloatT* h() const { return d_h_; }
    const FloatT* J() const { return d_J_; }

private:
    int n_spins_;
    DeviceMemoryPool pool_;
    FloatT* d_h_;
    FloatT* d_J_;
};

/**
 * @brief Sparse PT model (h and a symmetric CSR J) uploaded to the device once.
 *
 * The CSR arrays must already satisfy the sparse kernel contract (see
 * validate_csr_internal in the bindings); the model does not re-check them.
 *
 * @throws std::runtime_error (constructor) if the model does not fit in VRAM.
 */
template <typename FloatT>
class PtSparseModel {
public:
    /**
     * @param h            Linear biases [n_spins] (host).
     * @param row_offsets  CSR row pointers [n_spins + 1] (host).
     * @param col_indices  CSR column indices [nnz] (host).
     * @param values       CSR non-zero values [nnz] (host).
     * @param n_spins      Number of spin variables.
     * @param nnz          Number of stored CSR entries.
     */
    PtSparseModel(const FloatT* h, const int* row_offsets, const int* col_indices,
                  const FloatT* values, int n_spins, int nnz);

    int n_spins() const { return n_spins_; }
    int nnz() const { return nnz_; }
    const FloatT* h() const { return d_h_; }
    const int* row_offsets() const { return d_row_offsets_; }
    const int* col_indices() const { return d_col_indices_; }
    const FloatT* values() const { return d_values_; }

private:
    int n_spins_;
    int nnz_;
    DeviceMemoryPool pool_;
    FloatT* d_h_;
    int* d_row_offsets_;
    int* d_col_indices_;
    FloatT* d_values_;
};

/// pt_sample_gpu on a device-resident dense model.
template <typename FloatT>
void pt_sample_gpu(const PtDenseModel<FloatT>& model, const FloatT* betas, int num_replicas,
                   int num_sweeps, int num_reads, int exchange_interval, FloatT offset_delta,
                   int64_t seed, int8_t* out_samples, FloatT* out_energies);

/// pt_exchange_stats_gpu on a device-resident dense model.
template <typename FloatT>
void pt_exchange_stats_gpu(const PtDenseModel<FloatT>& model, const FloatT* betas, int num_replicas,
                           int num_sweeps, int num_reads, int exchange_interval,
                           FloatT offset_delta, int64_t seed, FloatT* out_acceptance);

/// pt_sample_sparse_gpu on a device-resident sparse model.
template <typename FloatT>
void pt_sample_sparse_gpu(const PtSparseModel<FloatT>& model, const FloatT* betas, int num_replicas,
                          int num_sweeps, int num_reads, int exchange_interval, FloatT offset_delta,
                          int64_t seed, int8_t* out_samples, FloatT* out_energies);

/// pt_exchange_stats_sparse_gpu on a device-resident sparse model.
template <typename FloatT>
void pt_exchange_stats_sparse_gpu(const PtSparseModel<FloatT>& model, const FloatT* betas,
                                  int num_replicas, int num_sweeps, int num_reads,
                                  int exchange_interval, FloatT offset_delta, int64_t seed,
                                  FloatT* out_acceptance);

/**
 * @brief Run Parallel Tempering DA sampling on GPU
 *
 * @tparam FloatT float or double
 * @param h Linear biases [n_spins]
 * @param J Interaction matrix [n_spins x n_spins], row-major
 * @param betas Inverse temperatures for each replica [num_replicas]
 * @param n_spins Number of spin variables
 * @param num_replicas Number of temperature replicas
 * @param num_sweeps Number of annealing sweeps
 * @param num_reads Number of independent runs
 * @param exchange_interval Sweeps between replica exchange attempts
 * @param offset_delta Dynamic offset increment
 * @param seed Random seed (-1 for random)
 * @param out_samples Output samples [num_reads x n_spins]
 * @param out_energies Output energies [num_reads]
 */
template <typename FloatT>
void pt_sample_gpu(const FloatT* h, const FloatT* J, const FloatT* betas, int n_spins,
                   int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                   FloatT offset_delta, int64_t seed, int8_t* out_samples, FloatT* out_energies);

/**
 * @brief Run Parallel Tempering DA sampling on GPU with sparse (CSR) input
 *
 * @tparam FloatT float or double
 * @param h Linear biases [n_spins]
 * @param row_offsets CSR row pointers [n_spins + 1]
 * @param col_indices CSR column indices [nnz]
 * @param values CSR non-zero values [nnz]
 * @param betas Inverse temperatures for each replica [num_replicas]
 * @param n_spins Number of spin variables
 * @param nnz Number of non-zero entries in interaction matrix
 * @param num_replicas Number of temperature replicas
 * @param num_sweeps Number of annealing sweeps
 * @param num_reads Number of independent runs
 * @param exchange_interval Sweeps between replica exchange attempts
 * @param offset_delta Dynamic offset increment
 * @param seed Random seed (-1 for random)
 * @param out_samples Output samples [num_reads x n_spins]
 * @param out_energies Output energies [num_reads]
 */
template <typename FloatT>
void pt_sample_sparse_gpu(const FloatT* h, const int* row_offsets, const int* col_indices,
                          const FloatT* values, const FloatT* betas, int n_spins, int nnz,
                          int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                          FloatT offset_delta, int64_t seed, int8_t* out_samples,
                          FloatT* out_energies);

/**
 * @brief Run short PT rounds on GPU (dense) and return per-pair exchange acceptance rates.
 *
 * Used during beta adaptation to collect exchange statistics from the actual GPU
 * kernels, replacing the previous CPU-based adaptation that produced unreliable
 * statistics for large problem sizes.
 *
 * @tparam FloatT           float or double
 * @param h                 Linear biases [n_spins].
 * @param J                 Interaction matrix [n_spins × n_spins].
 * @param betas             Per-replica inverse temperatures [num_replicas].
 * @param n_spins           Number of spin variables.
 * @param num_replicas      Number of replicas.
 * @param num_sweeps        Number of sweeps per read.
 * @param num_reads         Number of reads to average stats over.
 * @param exchange_interval Sweeps between exchanges.
 * @param offset_delta      Dynamic offset increment.
 * @param seed              RNG seed.
 * @param out_acceptance    Output acceptance rates [num_replicas-1].
 */
template <typename FloatT>
void pt_exchange_stats_gpu(const FloatT* h, const FloatT* J, const FloatT* betas, int n_spins,
                           int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                           FloatT offset_delta, int64_t seed, FloatT* out_acceptance);

namespace detail {

/// pt_sample_gpu with explicit execution options.
template <typename FloatT>
void pt_sample_gpu(const FloatT* h, const FloatT* J, const FloatT* betas, int n_spins,
                   int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                   FloatT offset_delta, int64_t seed, int8_t* out_samples, FloatT* out_energies,
                   const PtRunOptions& options);

/// pt_exchange_stats_gpu with explicit execution options.
template <typename FloatT>
void pt_exchange_stats_gpu(const FloatT* h, const FloatT* J, const FloatT* betas, int n_spins,
                           int num_replicas, int num_sweeps, int num_reads, int exchange_interval,
                           FloatT offset_delta, int64_t seed, FloatT* out_acceptance,
                           const PtRunOptions& options);

}  // namespace detail

/**
 * @brief Run short PT rounds on GPU (sparse CSR) and return per-pair exchange acceptance rates.
 */
template <typename FloatT>
void pt_exchange_stats_sparse_gpu(const FloatT* h, const int* row_offsets, const int* col_indices,
                                  const FloatT* values, const FloatT* betas, int n_spins, int nnz,
                                  int num_replicas, int num_sweeps, int num_reads,
                                  int exchange_interval, FloatT offset_delta, int64_t seed,
                                  FloatT* out_acceptance);

}  // namespace digitalannealer
