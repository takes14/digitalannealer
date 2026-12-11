#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "engine/da_engine.h"
#include "engine/memory_strategy.h"
#include "engine/pt_engine.h"
#include "engine/seed_constants.h"
#include "utils/cuda_helpers.cuh"
#include "utils/device_props_cache.cuh"

namespace digitalannealer {
__global__ void initRngStates(curandState* states, int num_states, uint64_t seed);
__global__ void initSpinsKernel(int8_t* spins, int n_spins, int n_replicas, uint64_t seed);
}  // namespace digitalannealer

namespace {

using digitalannealer::DenseUpdateParams;
using digitalannealer::initRngStates;
using digitalannealer::initSpinsKernel;
using digitalannealer::SparseUpdateParams;

// Advance a specific RNG state index (single-thread) to mirror expected consumption patterns in
// tests
__global__ void consumeUniformIdx(curandState* states, int idx, int draws) {
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    curandState local = states[idx];
    for (int i = 0; i < draws; ++i) {
        curand_uniform(&local);
    }
    states[idx] = local;
}

// Fetch the next uniform draw from a specific RNG state (single-thread) for test comparison
__global__ void nextUniformIdx(const curandState* states, float* outputs, int state_idx,
                               int output_idx) {
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    curandState local = states[state_idx];
    outputs[output_idx] = curand_uniform(&local);
}

bool has_cuda_device() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

/// Owning device allocation for tests; freed on scope exit, so ASSERT-style
/// early returns do not leak.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        if (cudaMalloc(&ptr_, std::max<size_t>(count, 1) * sizeof(T)) != cudaSuccess)
            ptr_ = nullptr;
    }
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return ptr_; }
    bool ok() const { return ptr_ != nullptr; }
    cudaError_t upload(const std::vector<T>& host) {
        return cudaMemcpy(ptr_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    cudaError_t download(std::vector<T>& host) const {
        host.resize(count_);
        return cudaMemcpy(host.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost);
    }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

/// One dense update kernel variant: register-resident with @c reg_k elements
/// per thread, or the generic kernel when @c reg_k is 0.
struct DenseVariant {
    int reg_k;
    int n_spins;
    int threads;
};

/// Every kernel variant @p FloatT dispatches to, at a size that exercises it.
/// With @p exact_fit the register kernels get n_spins = reg_k × threads (every
/// slot valid); otherwise three slots stay empty.  The generic kernel gets a
/// size that is not a multiple of the block.
template <typename FloatT>
std::vector<DenseVariant> allDenseVariants(bool exact_fit) {
    std::vector<DenseVariant> variants;
    for (int k = 1; k <= digitalannealer::kDenseRegMaxK<FloatT>; k <<= 1)
        variants.push_back({k, exact_fit ? k * 32 : k * 32 - 3, 32});
    variants.push_back({0, 100, 32});
    return variants;
}

/**
 * Exact one-sweep outcome distribution of the Digital Annealer parallel trial
 * for independent acceptance probabilities @p p: entry j < N is
 * P(flip j) = p_j · E[1 / (1 + X_{−j})], where X_{−j} (the number of other
 * accepted spins) is Poisson-binomial; entry N is P(no flip) = Π (1 − p_i).
 */
std::vector<double> exactParallelTrialOutcome(const std::vector<double>& p) {
    const int n = static_cast<int>(p.size());
    std::vector<double> out(n + 1, 0.0);
    std::vector<double> dist(n + 1);
    for (int j = 0; j < n; ++j) {
        std::fill(dist.begin(), dist.end(), 0.0);
        dist[0] = 1.0;
        int support = 0;
        for (int i = 0; i < n; ++i) {
            if (i == j)
                continue;
            ++support;
            for (int c = support; c > 0; --c)
                dist[c] = dist[c] * (1.0 - p[i]) + dist[c - 1] * p[i];
            dist[0] *= 1.0 - p[i];
        }
        double inv_mean = 0.0;
        for (int c = 0; c <= support; ++c)
            inv_mean += dist[c] / (c + 1);
        out[j] = p[j] * inv_mean;
    }
    out[n] = 1.0;
    for (double pi : p)
        out[n] *= 1.0 - pi;
    return out;
}

/**
 * Chi-square statistic of @p observed against @p expected probabilities over
 * @p total trials.  Bins expecting fewer than 5 counts are pooled into one.
 * Returns {statistic, degrees of freedom}.
 */
std::pair<double, int> chiSquare(const std::vector<long long>& observed,
                                 const std::vector<double>& expected, long long total) {
    double chi2 = 0.0;
    int bins = 0;
    double pooled_expected = 0.0;
    long long pooled_observed = 0;
    for (size_t b = 0; b < expected.size(); ++b) {
        const double e = expected[b] * static_cast<double>(total);
        if (e < 5.0) {
            pooled_expected += e;
            pooled_observed += observed[b];
            continue;
        }
        chi2 += (observed[b] - e) * (observed[b] - e) / e;
        ++bins;
    }
    if (pooled_expected >= 5.0) {
        chi2 += (pooled_observed - pooled_expected) * (pooled_observed - pooled_expected) /
                pooled_expected;
        ++bins;
    } else {
        // Too rare to test individually; these outcomes must stay rare.
        chi2 += (pooled_observed > 5 + 10 * pooled_expected) ? 1e9 : 0.0;
    }
    return {chi2, bins - 1};
}

/// Upper 1e-6 quantile of the chi-square distribution (Wilson–Hilferty).
double chiSquareCritical(int df) {
    constexpr double kZ = 4.7534;  // standard normal 1 − 1e-6 quantile
    const double a = 2.0 / (9.0 * df);
    const double c = 1.0 - a + kZ * std::sqrt(a);
    return df * c * c * c;
}

/// Host ΔE_i = 2 s_i (h_i + Σ_{j≠i} J_ij s_j) in double precision.
template <typename FloatT>
std::vector<double> hostDeltaE(const std::vector<FloatT>& h, const std::vector<FloatT>& J,
                               const int8_t* s, int n) {
    std::vector<double> de(n);
    for (int i = 0; i < n; ++i) {
        double field = h[i];
        for (int j = 0; j < n; ++j) {
            if (j != i)
                field += static_cast<double>(J[static_cast<size_t>(i) * n + j]) * s[j];
        }
        de[i] = -2.0 * s[i] * field;
    }
    return de;
}

/// Host dimod energy Σ_i h_i s_i + Σ_{i<j} J_ij s_i s_j in double precision.
template <typename FloatT>
double hostEnergy(const std::vector<FloatT>& h, const std::vector<FloatT>& J, const int8_t* s,
                  int n) {
    double e = 0.0;
    for (int i = 0; i < n; ++i) {
        e += static_cast<double>(h[i]) * s[i];
        for (int j = i + 1; j < n; ++j)
            e += static_cast<double>(J[static_cast<size_t>(i) * n + j]) * s[i] * s[j];
    }
    return e;
}

/**
 * One sweep from a fixed state on many replicas; the outcome histogram must
 * match the exact parallel-trial distribution, and offsets and energies must
 * follow the flip/no-flip rule.  sweep_offset = 5 is not a multiple of the
 * Philox values per block, so the first sweep starts mid-block.
 */
template <typename FloatT>
void checkOneSweepTransition(const DenseVariant& v, uint64_t seed) {
    const int n = v.n_spins;
    constexpr int M = 200000;
    std::mt19937 gen(static_cast<uint32_t>(seed));
    std::uniform_real_distribution<double> field_dist(0.0, 1.2);
    std::uniform_real_distribution<double> coupling_dist(-0.02, 0.02);

    std::vector<int8_t> s0(n);
    std::vector<FloatT> h(n), J(static_cast<size_t>(n) * n, FloatT(0));
    for (int i = 0; i < n; ++i) {
        s0[i] = (i % 3 == 1) ? -1 : 1;
        h[i] = static_cast<FloatT>(-s0[i] * field_dist(gen));  // mostly uphill moves
    }
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const auto c = static_cast<FloatT>(coupling_dist(gen));
            J[static_cast<size_t>(i) * n + j] = c;
            J[static_cast<size_t>(j) * n + i] = c;
        }
    }
    const FloatT beta = FloatT(1.5);
    const FloatT e_off = FloatT(0.4);
    const FloatT offset_delta = FloatT(0.25);

    const std::vector<double> dE = hostDeltaE(h, J, s0.data(), n);
    const double e0 = hostEnergy(h, J, s0.data(), n);
    std::vector<double> p_acc(n);
    int intermediate = 0;
    for (int i = 0; i < n; ++i) {
        p_acc[i] = std::min(1.0, std::exp(-static_cast<double>(beta) * (dE[i] - e_off)));
        intermediate += (p_acc[i] > 0.05 && p_acc[i] < 0.95) ? 1 : 0;
    }
    ASSERT_GE(intermediate, std::min(n, 8)) << "acceptance probabilities should be non-trivial";
    const std::vector<double> expected = exactParallelTrialOutcome(p_acc);
    double expected_sum = 0.0;
    for (double e : expected)
        expected_sum += e;
    ASSERT_NEAR(expected_sum, 1.0, 1e-9);

    std::vector<int8_t> spins_host(static_cast<size_t>(M) * n);
    for (int r = 0; r < M; ++r)
        std::copy(s0.begin(), s0.end(), spins_host.begin() + static_cast<size_t>(r) * n);

    DeviceBuffer<int8_t> d_spins(spins_host.size());
    DeviceBuffer<FloatT> d_delta_e(spins_host.size()), d_h(n), d_J(J.size()), d_betas(1);
    DeviceBuffer<FloatT> d_offsets(M), d_energies(M);
    ASSERT_TRUE(d_spins.ok() && d_delta_e.ok() && d_h.ok() && d_J.ok() && d_betas.ok() &&
                d_offsets.ok() && d_energies.ok());
    ASSERT_EQ(cudaSuccess, d_spins.upload(spins_host));
    ASSERT_EQ(cudaSuccess, d_h.upload(h));
    ASSERT_EQ(cudaSuccess, d_J.upload(J));
    ASSERT_EQ(cudaSuccess, d_betas.upload(std::vector<FloatT>{beta}));
    ASSERT_EQ(cudaSuccess, d_offsets.upload(std::vector<FloatT>(M, e_off)));
    ASSERT_EQ(cudaSuccess, d_energies.upload(std::vector<FloatT>(M, static_cast<FloatT>(e0))));
    digitalannealer::launchInitialDeltaE<FloatT>(d_spins.get(), d_h.get(), d_J.get(),
                                                 d_delta_e.get(), n, M, nullptr);

    DenseUpdateParams<FloatT> update;
    update.spins = d_spins.get();
    update.delta_e = d_delta_e.get();
    update.J = d_J.get();
    update.betas = d_betas.get();
    update.offset_delta = offset_delta;
    update.n_spins = n;
    update.num_sweeps = 1;
    update.rng_seed = seed;
    update.energies = d_energies.get();
    update.sweep_offset = 5;
    update.offsets = d_offsets.get();
    digitalannealer::launchDenseUpdate<FloatT>(update, M, v.threads, v.reg_k, nullptr);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    std::vector<int8_t> spins_out;
    std::vector<FloatT> offsets_out, energies_out;
    ASSERT_EQ(cudaSuccess, d_spins.download(spins_out));
    ASSERT_EQ(cudaSuccess, d_offsets.download(offsets_out));
    ASSERT_EQ(cudaSuccess, d_energies.download(energies_out));

    const double energy_tol = (std::is_same_v<FloatT, float> ? 1e-4 : 1e-9) * (1.0 + std::abs(e0));
    std::vector<long long> observed(n + 1, 0);
    for (int r = 0; r < M; ++r) {
        const int8_t* out = spins_out.data() + static_cast<size_t>(r) * n;
        int flipped = -1;
        int n_flipped = 0;
        for (int i = 0; i < n; ++i) {
            if (out[i] != s0[i]) {
                flipped = i;
                ++n_flipped;
            }
        }
        ASSERT_LE(n_flipped, 1) << "A sweep flips at most one spin (replica " << r << ")";
        if (flipped < 0) {
            ++observed[n];
            ASSERT_EQ(offsets_out[r], e_off + offset_delta) << "replica " << r;
            ASSERT_EQ(energies_out[r], static_cast<FloatT>(e0)) << "replica " << r;
        } else {
            ++observed[flipped];
            ASSERT_EQ(offsets_out[r], FloatT(0)) << "replica " << r;
            ASSERT_NEAR(energies_out[r], e0 + dE[flipped], energy_tol) << "replica " << r;
        }
    }

    const auto [chi2, df] = chiSquare(observed, expected, M);
    ASSERT_GT(df, 0);
    EXPECT_LT(chi2, chiSquareCritical(df))
        << "Outcome histogram deviates from the exact transition probabilities (df=" << df << ")";
}

/**
 * Runs the same sweeps once as a single launch and once split PT-style into
 * rounds of uneven length (carrying sweep_offset, offsets and energies), with
 * a non-identity replica map and per-temperature schedules.  The results must
 * be bit-identical, which covers the double-buffered shared state across
 * sweeps and the sweep-major draw cache across launch boundaries.  The final
 * ΔE and energies must also match a recomputation from the final spins.
 */
template <typename FloatT>
void checkSplitLaunchConsistency(const DenseVariant& v, uint64_t seed) {
    const int n = v.n_spins;
    constexpr int R = 6;
    const int replica_map[R] = {3, 0, 5, 1, 4, 2};
    const std::vector<int> rounds = {5, 3, 8, 1, 11, 9, 2};
    int total_sweeps = 0;
    for (int len : rounds)
        total_sweeps += len;

    std::mt19937 gen(static_cast<uint32_t>(seed));
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<FloatT> h(n), J(static_cast<size_t>(n) * n, FloatT(0));
    for (int i = 0; i < n; ++i)
        h[i] = static_cast<FloatT>(0.5 * normal(gen));
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const auto c = static_cast<FloatT>(normal(gen) / std::sqrt(static_cast<double>(n)));
            J[static_cast<size_t>(i) * n + j] = c;
            J[static_cast<size_t>(j) * n + i] = c;
        }
    }
    auto schedule = [&](int sweeps) {
        std::vector<FloatT> betas(static_cast<size_t>(R) * sweeps);
        for (int t = 0; t < R; ++t) {
            std::fill_n(betas.begin() + static_cast<size_t>(t) * sweeps, sweeps,
                        static_cast<FloatT>(0.3 + 0.5 * t));
        }
        return betas;
    };

    DeviceBuffer<int8_t> d_spins(static_cast<size_t>(R) * n);
    DeviceBuffer<FloatT> d_delta_e(static_cast<size_t>(R) * n), d_h(n), d_J(J.size());
    DeviceBuffer<FloatT> d_betas(static_cast<size_t>(R) * total_sweeps), d_energies(R),
        d_offsets(R);
    DeviceBuffer<int> d_map(R);
    ASSERT_TRUE(d_spins.ok() && d_delta_e.ok() && d_h.ok() && d_J.ok() && d_betas.ok() &&
                d_energies.ok() && d_offsets.ok() && d_map.ok());
    ASSERT_EQ(cudaSuccess, d_h.upload(h));
    ASSERT_EQ(cudaSuccess, d_J.upload(J));
    ASSERT_EQ(cudaSuccess, d_map.upload(std::vector<int>(replica_map, replica_map + R)));

    std::vector<int8_t> initial_spins;
    struct Result {
        std::vector<int8_t> spins;
        std::vector<FloatT> delta_e, energies, offsets;
    };
    auto run = [&](const std::vector<int>& lengths, Result& out) {
        initSpinsKernel<<<R, 32>>>(d_spins.get(), n, R, seed);
        ASSERT_EQ(cudaSuccess, d_spins.download(initial_spins));
        digitalannealer::launchInitialDeltaE<FloatT>(d_spins.get(), d_h.get(), d_J.get(),
                                                     d_delta_e.get(), n, R, nullptr);
        digitalannealer::launchDenseEnergy<FloatT>(d_spins.get(), d_h.get(), d_J.get(),
                                                   d_energies.get(), n, R, nullptr);
        ASSERT_EQ(cudaSuccess, d_offsets.upload(std::vector<FloatT>(R, FloatT(0))));
        unsigned int done = 0;
        for (int len : lengths) {
            ASSERT_EQ(cudaSuccess, d_betas.upload(schedule(len)));
            DenseUpdateParams<FloatT> update;
            update.spins = d_spins.get();
            update.delta_e = d_delta_e.get();
            update.J = d_J.get();
            update.betas = d_betas.get();
            update.offset_delta = FloatT(0.2);
            update.n_spins = n;
            update.num_sweeps = len;
            update.per_replica_schedule = true;
            update.replica_map = d_map.get();
            update.rng_seed = seed;
            update.energies = d_energies.get();
            update.sweep_offset = done;
            update.offsets = d_offsets.get();
            digitalannealer::launchDenseUpdate<FloatT>(update, R, v.threads, v.reg_k, nullptr);
            done += static_cast<unsigned int>(len);
        }
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        ASSERT_EQ(cudaSuccess, d_spins.download(out.spins));
        ASSERT_EQ(cudaSuccess, d_delta_e.download(out.delta_e));
        ASSERT_EQ(cudaSuccess, d_energies.download(out.energies));
        ASSERT_EQ(cudaSuccess, d_offsets.download(out.offsets));
    };

    Result whole, split;
    run({total_sweeps}, whole);
    if (::testing::Test::HasFatalFailure())
        return;
    run(rounds, split);
    if (::testing::Test::HasFatalFailure())
        return;

    EXPECT_EQ(whole.spins, split.spins);
    EXPECT_EQ(whole.delta_e, split.delta_e);
    EXPECT_EQ(whole.energies, split.energies);
    EXPECT_EQ(whole.offsets, split.offsets);
    EXPECT_NE(whole.spins, initial_spins) << "the run should flip some spins";

    const double tol = std::is_same_v<FloatT, float> ? 1e-3 : 1e-9;
    for (int r = 0; r < R; ++r) {
        const int8_t* s = whole.spins.data() + static_cast<size_t>(r) * n;
        const std::vector<double> de = hostDeltaE(h, J, s, n);
        for (int i = 0; i < n; ++i) {
            ASSERT_NEAR(whole.delta_e[static_cast<size_t>(r) * n + i], de[i],
                        tol * (1.0 + std::abs(de[i])))
                << "replica " << r << " spin " << i;
        }
        const double e = hostEnergy(h, J, s, n);
        EXPECT_NEAR(whole.energies[r], e, tol * (1.0 + std::abs(e))) << "replica " << r;
    }
}

template <typename FloatT>
std::string variantName(const DenseVariant& v) {
    return std::string(std::is_same_v<FloatT, float> ? "float" : "double") +
           (v.reg_k > 0 ? " reg_k=" + std::to_string(v.reg_k) : std::string(" generic")) +
           " N=" + std::to_string(v.n_spins);
}

/// Symmetric CSR matrix (no diagonal, sorted columns) and its dense form.
template <typename FloatT>
struct SparseCouplings {
    std::vector<int> row_offsets, col_indices;
    std::vector<FloatT> values, dense;
};

/// Random couplings in which each pair i < j is present with probability
/// @p density; spin 0 is left without neighbours.
template <typename FloatT>
SparseCouplings<FloatT> randomSparseCouplings(int n, double density, std::mt19937& gen) {
    std::bernoulli_distribution present(density);
    std::normal_distribution<double> normal(0.0, 1.0);
    SparseCouplings<FloatT> c;
    c.dense.assign(static_cast<size_t>(n) * n, FloatT(0));
    for (int i = 1; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (!present(gen))
                continue;
            const auto v = static_cast<FloatT>(normal(gen));
            c.dense[static_cast<size_t>(i) * n + j] = v;
            c.dense[static_cast<size_t>(j) * n + i] = v;
        }
    }
    c.row_offsets.push_back(0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const FloatT v = c.dense[static_cast<size_t>(i) * n + j];
            if (v != FloatT(0)) {
                c.col_indices.push_back(j);
                c.values.push_back(v);
            }
        }
        c.row_offsets.push_back(static_cast<int>(c.col_indices.size()));
    }
    return c;
}

/**
 * The sparse kernel must reproduce the dense generic kernel bit for bit from
 * the same state, seed and block size: both use the same acceptance draws,
 * scan and selection word, and the CSR update applies the dense update term
 * for every non-zero coupling (the zero ones leave ΔE unchanged).  The dense
 * generic kernel is checked against the exact parallel-trial distribution
 * (EveryDenseKernelVariantMatchesTransitionProbabilities), so this pins the
 * sparse transition kernel to it as well.
 *
 * The sparse run is split PT-style into uneven rounds with a replica map and
 * per-temperature schedules; the dense run is one launch.  Final ΔE and
 * energies must also match a host recomputation from the final spins.
 */
template <typename FloatT>
void checkSparseMatchesDenseGeneric(int n, int threads, double density, uint64_t seed) {
    constexpr int R = 6;
    const int replica_map[R] = {3, 0, 5, 1, 4, 2};
    const std::vector<int> rounds = {5, 3, 8, 1, 11, 9, 2, 61};
    int total_sweeps = 0;
    for (int len : rounds)
        total_sweeps += len;

    std::mt19937 gen(static_cast<uint32_t>(seed));
    std::normal_distribution<double> normal(0.0, 1.0);
    const SparseCouplings<FloatT> c = randomSparseCouplings<FloatT>(n, density, gen);
    std::vector<FloatT> h(n);
    for (int i = 0; i < n; ++i)
        h[i] = static_cast<FloatT>(0.5 * normal(gen));
    auto schedule = [&](int sweeps) {
        std::vector<FloatT> betas(static_cast<size_t>(R) * sweeps);
        for (int t = 0; t < R; ++t) {
            std::fill_n(betas.begin() + static_cast<size_t>(t) * sweeps, sweeps,
                        static_cast<FloatT>(0.2 + 0.4 * t));
        }
        return betas;
    };

    const size_t state_size = static_cast<size_t>(R) * n;
    DeviceBuffer<int8_t> d_spins(state_size);
    DeviceBuffer<FloatT> d_delta_e(state_size), d_h(n), d_J(c.dense.size());
    DeviceBuffer<int> d_rows(c.row_offsets.size()), d_cols(c.col_indices.size()), d_map(R);
    DeviceBuffer<FloatT> d_vals(c.values.size());
    DeviceBuffer<FloatT> d_betas(static_cast<size_t>(R) * total_sweeps), d_energies(R),
        d_offsets(R);
    ASSERT_TRUE(d_spins.ok() && d_delta_e.ok() && d_h.ok() && d_J.ok() && d_rows.ok() &&
                d_cols.ok() && d_map.ok() && d_vals.ok() && d_betas.ok() && d_energies.ok() &&
                d_offsets.ok());
    ASSERT_EQ(cudaSuccess, d_h.upload(h));
    ASSERT_EQ(cudaSuccess, d_J.upload(c.dense));
    ASSERT_EQ(cudaSuccess, d_rows.upload(c.row_offsets));
    ASSERT_EQ(cudaSuccess, d_cols.upload(c.col_indices));
    ASSERT_EQ(cudaSuccess, d_vals.upload(c.values));
    ASSERT_EQ(cudaSuccess, d_map.upload(std::vector<int>(replica_map, replica_map + R)));

    std::vector<int8_t> initial_spins;
    struct Result {
        std::vector<int8_t> spins;
        std::vector<FloatT> delta_e, energies, offsets;
    };
    // Same initial state for both runs: spins, ΔE and energies from the dense kernels.
    auto reset = [&]() {
        initSpinsKernel<<<R, 32>>>(d_spins.get(), n, R, seed);
        ASSERT_EQ(cudaSuccess, d_spins.download(initial_spins));
        digitalannealer::launchInitialDeltaE<FloatT>(d_spins.get(), d_h.get(), d_J.get(),
                                                     d_delta_e.get(), n, R, nullptr);
        digitalannealer::launchDenseEnergy<FloatT>(d_spins.get(), d_h.get(), d_J.get(),
                                                   d_energies.get(), n, R, nullptr);
        ASSERT_EQ(cudaSuccess, d_offsets.upload(std::vector<FloatT>(R, FloatT(0))));
    };
    auto collect = [&](Result& out) {
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        ASSERT_EQ(cudaSuccess, d_spins.download(out.spins));
        ASSERT_EQ(cudaSuccess, d_delta_e.download(out.delta_e));
        ASSERT_EQ(cudaSuccess, d_energies.download(out.energies));
        ASSERT_EQ(cudaSuccess, d_offsets.download(out.offsets));
    };

    Result dense, sparse;
    reset();
    if (::testing::Test::HasFatalFailure())
        return;
    {
        ASSERT_EQ(cudaSuccess, d_betas.upload(schedule(total_sweeps)));
        DenseUpdateParams<FloatT> update;
        update.spins = d_spins.get();
        update.delta_e = d_delta_e.get();
        update.J = d_J.get();
        update.betas = d_betas.get();
        update.offset_delta = FloatT(0.2);
        update.n_spins = n;
        update.num_sweeps = total_sweeps;
        update.per_replica_schedule = true;
        update.replica_map = d_map.get();
        update.rng_seed = seed;
        update.energies = d_energies.get();
        update.offsets = d_offsets.get();
        digitalannealer::launchDenseUpdate<FloatT>(update, R, threads, /*reg_k=*/0, nullptr);
    }
    collect(dense);
    if (::testing::Test::HasFatalFailure())
        return;

    reset();
    if (::testing::Test::HasFatalFailure())
        return;
    unsigned int done = 0;
    for (int len : rounds) {
        ASSERT_EQ(cudaSuccess, d_betas.upload(schedule(len)));
        SparseUpdateParams<FloatT> update;
        update.spins = d_spins.get();
        update.delta_e = d_delta_e.get();
        update.row_offsets = d_rows.get();
        update.col_indices = d_cols.get();
        update.values = d_vals.get();
        update.betas = d_betas.get();
        update.offset_delta = FloatT(0.2);
        update.n_spins = n;
        update.num_sweeps = len;
        update.per_replica_schedule = true;
        update.replica_map = d_map.get();
        update.rng_seed = seed;
        update.energies = d_energies.get();
        update.sweep_offset = done;
        update.offsets = d_offsets.get();
        digitalannealer::launchSparseUpdate<FloatT>(update, R, threads, nullptr);
        done += static_cast<unsigned int>(len);
    }
    collect(sparse);
    if (::testing::Test::HasFatalFailure())
        return;

    EXPECT_EQ(dense.spins, sparse.spins);
    EXPECT_EQ(dense.delta_e, sparse.delta_e);
    EXPECT_EQ(dense.energies, sparse.energies);
    EXPECT_EQ(dense.offsets, sparse.offsets);
    EXPECT_NE(sparse.spins, initial_spins) << "the run should flip some spins";

    const double tol = std::is_same_v<FloatT, float> ? 1e-3 : 1e-9;
    for (int r = 0; r < R; ++r) {
        const int8_t* s = sparse.spins.data() + static_cast<size_t>(r) * n;
        const std::vector<double> de = hostDeltaE(h, c.dense, s, n);
        for (int i = 0; i < n; ++i) {
            ASSERT_NEAR(sparse.delta_e[static_cast<size_t>(r) * n + i], de[i],
                        tol * (1.0 + std::abs(de[i])))
                << "replica " << r << " spin " << i;
        }
        const double e = hostEnergy(h, c.dense, s, n);
        EXPECT_NEAR(sparse.energies[r], e, tol * (1.0 + std::abs(e))) << "replica " << r;
    }
}

/// Ferromagnetic ring of @p n spins (J = −1) with a weak alternating field.
struct RingProblem {
    std::vector<float> h;
    std::vector<int> row_offsets, col_indices;
    std::vector<float> values;
};

RingProblem makeRing(int n) {
    RingProblem p;
    p.h.resize(n);
    p.row_offsets.push_back(0);
    for (int i = 0; i < n; ++i) {
        p.h[i] = (i % 2 == 0) ? 0.05f : -0.05f;
        int a = (i + n - 1) % n;
        int b = (i + 1) % n;
        if (a > b)
            std::swap(a, b);
        p.col_indices.push_back(a);
        p.col_indices.push_back(b);
        p.values.push_back(-1.0f);
        p.values.push_back(-1.0f);
        p.row_offsets.push_back(static_cast<int>(p.col_indices.size()));
    }
    return p;
}

/// Host energy of @p s for a ring problem, in double precision.
double ringEnergy(const RingProblem& p, const int8_t* s) {
    const int n = static_cast<int>(p.h.size());
    double e = 0.0;
    for (int i = 0; i < n; ++i) {
        e += static_cast<double>(p.h[i]) * s[i];
        for (int k = p.row_offsets[i]; k < p.row_offsets[i + 1]; ++k) {
            const int j = p.col_indices[k];
            if (i < j)
                e += static_cast<double>(p.values[k]) * s[i] * s[j];
        }
    }
    return e;
}

}  // namespace

TEST(DAEngineTest, SampleReturnsSpinsAndEnergy) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    float h[2] = {0.0f, 0.0f};
    float J[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float beta_schedule[1] = {1.0f};
    int8_t samples[2] = {0, 0};
    float energies[1] = {0.0f};

    ASSERT_NO_THROW(digitalannealer::da_sample_gpu<float>(
        h, J, beta_schedule,
        /*n_spins=*/2, /*num_sweeps=*/1, /*num_reads=*/1,
        /*offset_delta=*/0.0f, /*seed=*/1234, samples, energies));

    EXPECT_TRUE(samples[0] == 1 || samples[0] == -1);
    EXPECT_TRUE(samples[1] == 1 || samples[1] == -1);
    EXPECT_FLOAT_EQ(0.0f, energies[0]);
}

TEST(DAEngineTest, VRAMEstimateExceedsAvailableForLargeProblem) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    // 200,000 spins with dense matrix would require ~149GB for J alone (exceeds any single GPU)
    int n_spins = 200000;
    int num_reads = 1;
    int num_sweeps = 1000;

    size_t required = digitalannealer::estimateVramDenseDA<float>(n_spins, num_reads, num_sweeps);
    size_t free_mem, total_mem;
    digitalannealer::getCudaMemInfoChecked(&free_mem, &total_mem);
    EXPECT_GT(required, free_mem);
}

TEST(DAEngineTest, VRAMEstimateAccountsForScheduleSize) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    // Use a problem size that is guaranteed to exceed any practical GPU VRAM.
    int n_spins = 1000000;
    int num_reads = 1;
    int num_sweeps_large = 1000000;

    size_t required =
        digitalannealer::estimateVramDenseDA<float>(n_spins, num_reads, num_sweeps_large);
    size_t free_mem, total_mem;
    digitalannealer::getCudaMemInfoChecked(&free_mem, &total_mem);
    // J alone is ~4TB, should always exceed available VRAM.
    EXPECT_GT(required, free_mem);
}

TEST(DAEngineTest, SparseVRAMEstimateExceedsAvailableForLargeProblem) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    // Use a sparse configuration with massive per-replica buffers.
    int n_spins = 5000000;
    int nnz = 2000000000;  // 2B non-zeros → ~16GB for col_indices + values alone
    int num_reads = 2048;
    int num_sweeps = 1000000;

    size_t required =
        digitalannealer::estimateVramSparseDA<float>(n_spins, nnz, num_reads, num_sweeps);
    size_t free_mem, total_mem;
    digitalannealer::getCudaMemInfoChecked(&free_mem, &total_mem);
    EXPECT_GT(required, free_mem);
}

TEST(DAEngineTest, DenseUpdateIsDeterministicForSameSeed) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    // Acceptance draws and candidate selection are both stateless Philox
    // streams, so re-running the same launches with the same seed must give
    // identical spins.  Covers the register-resident (reg_k=1) and generic
    // (reg_k=0) update kernels.
    constexpr int n_spins = 4;
    constexpr int n_replicas = 1;
    constexpr int num_sweeps = 10;
    constexpr uint64_t seed = 1234;

    int8_t* d_spins = nullptr;
    float *d_delta_e = nullptr, *d_h = nullptr, *d_J = nullptr, *d_betas = nullptr;

    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_spins, n_replicas * n_spins * sizeof(int8_t)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_delta_e, n_replicas * n_spins * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_h, n_spins * sizeof(float)));
    ASSERT_EQ(cudaSuccess,
              cudaMalloc(&d_J, static_cast<size_t>(n_spins) * n_spins * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_betas, num_sweeps * sizeof(float)));

    // Zero fields and couplings, uniform betas
    ASSERT_EQ(cudaSuccess, cudaMemset(d_h, 0, n_spins * sizeof(float)));
    ASSERT_EQ(cudaSuccess,
              cudaMemset(d_J, 0, static_cast<size_t>(n_spins) * n_spins * sizeof(float)));
    std::vector<float> betas_host(num_sweeps, 1.0f);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_betas, betas_host.data(), num_sweeps * sizeof(float),
                                      cudaMemcpyHostToDevice));

    DenseUpdateParams<float> update;
    update.spins = d_spins;
    update.delta_e = d_delta_e;
    update.J = d_J;
    update.betas = d_betas;
    update.n_spins = n_spins;
    update.num_sweeps = num_sweeps;
    update.rng_seed = seed;

    for (int reg_k : {1, 0}) {
        int8_t spins_runs[2][n_spins] = {};
        for (auto& spins_run : spins_runs) {
            initSpinsKernel<<<n_replicas, 32>>>(d_spins, n_spins, n_replicas, seed);
            digitalannealer::launchInitialDeltaE<float>(d_spins, d_h, d_J, d_delta_e, n_spins,
                                                        n_replicas, nullptr);
            digitalannealer::launchDenseUpdate<float>(update, n_replicas, /*threads=*/32, reg_k,
                                                      nullptr);
            ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
            ASSERT_EQ(cudaSuccess, cudaMemcpy(spins_run, d_spins, n_spins * sizeof(int8_t),
                                              cudaMemcpyDeviceToHost));
        }
        for (int i = 0; i < n_spins; ++i) {
            EXPECT_EQ(spins_runs[0][i], spins_runs[1][i])
                << "Determinism violation at spin " << i << " (reg_k=" << reg_k << ")";
        }
    }

    cudaFree(d_spins);
    cudaFree(d_delta_e);
    cudaFree(d_h);
    cudaFree(d_J);
    cudaFree(d_betas);
}

TEST(DAEngineTest, DenseUpdateMatchesParallelTrialTransitionProbabilities) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    // One sweep of the Digital Annealer (Aramon et al. 2019) from a fixed state:
    // spin i is accepted with p_i = min(1, exp(-beta (dE_i - E_off))), then one
    // accepted spin is flipped uniformly at random.  Exact probabilities:
    //   P(no flip) = prod_i (1 - p_i)
    //   P(flip j)  = sum_{A contains j} P(A) / |A|
    // Many replicas start from the same state with independent Philox streams;
    // their outcome histogram is compared to the exact distribution.
    constexpr int N = 5;
    constexpr int M = 200000;
    const float h[N] = {0.3f, -0.2f, 0.5f, 0.1f, -0.4f};
    float J[N * N] = {};
    const float upper[N][N] = {{0.0f, 0.4f, -0.3f, 0.2f, 0.1f},
                               {0.0f, 0.0f, 0.25f, -0.15f, 0.3f},
                               {0.0f, 0.0f, 0.0f, 0.35f, -0.2f},
                               {0.0f, 0.0f, 0.0f, 0.0f, 0.15f},
                               {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            J[i * N + j] = upper[i][j];
            J[j * N + i] = upper[i][j];
        }
    }
    // A local minimum (every ΔE_i > 0), so "no flip" has non-zero probability.
    const int8_t s0[N] = {1, -1, 1, -1, 1};
    const float beta = 1.2f;
    const float e_off = 0.3f;
    const float offset_delta = 0.25f;

    // Host-side ΔE, energy and exact outcome distribution
    double dE[N];
    double e0 = 0.0;
    for (int i = 0; i < N; ++i) {
        double field = h[i];
        for (int j = 0; j < N; ++j) {
            if (j != i)
                field += static_cast<double>(J[i * N + j]) * s0[j];
        }
        dE[i] = -2.0 * s0[i] * field;
        e0 += h[i] * s0[i];
        for (int j = i + 1; j < N; ++j)
            e0 += static_cast<double>(J[i * N + j]) * s0[i] * s0[j];
    }
    double p_acc[N];
    int intermediate = 0;
    for (int i = 0; i < N; ++i) {
        p_acc[i] = std::min(1.0, std::exp(-static_cast<double>(beta) * (dE[i] - e_off)));
        if (p_acc[i] > 0.05 && p_acc[i] < 0.95)
            ++intermediate;
    }
    ASSERT_GE(intermediate, 2) << "Test problem should have non-trivial acceptance probabilities";
    double expected[N + 1] = {};  // [0..N-1] flip j, [N] no flip
    for (int mask = 0; mask < (1 << N); ++mask) {
        double p_set = 1.0;
        int size = 0;
        for (int i = 0; i < N; ++i) {
            const bool in = (mask >> i) & 1;
            p_set *= in ? p_acc[i] : (1.0 - p_acc[i]);
            size += in ? 1 : 0;
        }
        if (size == 0) {
            expected[N] += p_set;
            continue;
        }
        for (int i = 0; i < N; ++i) {
            if ((mask >> i) & 1)
                expected[i] += p_set / size;
        }
    }

    std::vector<int8_t> spins_host(static_cast<size_t>(M) * N);
    for (int r = 0; r < M; ++r)
        std::copy(s0, s0 + N, spins_host.begin() + static_cast<size_t>(r) * N);
    const std::vector<float> offsets_host(M, e_off);
    const std::vector<float> energies_host(M, static_cast<float>(e0));

    int8_t* d_spins = nullptr;
    float *d_delta_e = nullptr, *d_h = nullptr, *d_J = nullptr, *d_betas = nullptr;
    float *d_offsets = nullptr, *d_energies = nullptr;
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_spins, spins_host.size()));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_delta_e, spins_host.size() * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_h, N * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_J, N * N * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_betas, sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_offsets, M * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_energies, M * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_h, h, N * sizeof(float), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_J, J, N * N * sizeof(float), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_betas, &beta, sizeof(float), cudaMemcpyHostToDevice));

    DenseUpdateParams<float> update;
    update.spins = d_spins;
    update.delta_e = d_delta_e;
    update.J = d_J;
    update.betas = d_betas;
    update.offset_delta = offset_delta;
    update.n_spins = N;
    update.num_sweeps = 1;
    update.rng_seed = 20240607;
    update.energies = d_energies;
    update.offsets = d_offsets;

    for (int reg_k : {1, 0}) {
        SCOPED_TRACE(reg_k == 0 ? "generic kernel" : "register-resident kernel");
        ASSERT_EQ(cudaSuccess, cudaMemcpy(d_spins, spins_host.data(), spins_host.size(),
                                          cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(d_offsets, offsets_host.data(), M * sizeof(float),
                                          cudaMemcpyHostToDevice));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(d_energies, energies_host.data(), M * sizeof(float),
                                          cudaMemcpyHostToDevice));
        digitalannealer::launchInitialDeltaE<float>(d_spins, d_h, d_J, d_delta_e, N, M, nullptr);
        digitalannealer::launchDenseUpdate<float>(update, M, /*threads=*/32, reg_k, nullptr);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

        std::vector<int8_t> spins_out(spins_host.size());
        std::vector<float> offsets_out(M), energies_out(M);
        ASSERT_EQ(cudaSuccess,
                  cudaMemcpy(spins_out.data(), d_spins, spins_out.size(), cudaMemcpyDeviceToHost));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(offsets_out.data(), d_offsets, M * sizeof(float),
                                          cudaMemcpyDeviceToHost));
        ASSERT_EQ(cudaSuccess, cudaMemcpy(energies_out.data(), d_energies, M * sizeof(float),
                                          cudaMemcpyDeviceToHost));

        long long observed[N + 1] = {};
        for (int r = 0; r < M; ++r) {
            int flipped = -1;
            int n_flipped = 0;
            for (int i = 0; i < N; ++i) {
                if (spins_out[static_cast<size_t>(r) * N + i] != s0[i]) {
                    flipped = i;
                    ++n_flipped;
                }
            }
            ASSERT_LE(n_flipped, 1) << "A sweep flips at most one spin (replica " << r << ")";
            if (flipped < 0) {
                ++observed[N];
                ASSERT_FLOAT_EQ(offsets_out[r], e_off + offset_delta) << "replica " << r;
                ASSERT_FLOAT_EQ(energies_out[r], static_cast<float>(e0)) << "replica " << r;
            } else {
                ++observed[flipped];
                ASSERT_FLOAT_EQ(offsets_out[r], 0.0f) << "replica " << r;
                ASSERT_NEAR(energies_out[r], e0 + dE[flipped], 1e-5) << "replica " << r;
            }
        }

        double chi2 = 0.0;
        for (int b = 0; b <= N; ++b) {
            const double exp_count = expected[b] * M;
            ASSERT_GT(exp_count, 5.0) << "bin " << b << " too small for a chi-square test";
            chi2 += (observed[b] - exp_count) * (observed[b] - exp_count) / exp_count;
        }
        // df = N = 5; the 1e-4 upper quantile is about 25.7.
        EXPECT_LT(chi2, 25.7) << "Outcome histogram deviates from the exact transition "
                                 "probabilities";
    }

    cudaFree(d_spins);
    cudaFree(d_delta_e);
    cudaFree(d_h);
    cudaFree(d_J);
    cudaFree(d_betas);
    cudaFree(d_offsets);
    cudaFree(d_energies);
}

TEST(DAEngineTest, EveryDenseKernelVariantMatchesTransitionProbabilities) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    // Covers prefetched and fused draws, sweep-major and spin-major caches,
    // every K at exact fit (all register slots valid) and the generic kernel.
    uint64_t seed = 7001;
    for (const DenseVariant& v : allDenseVariants<float>(/*exact_fit=*/true)) {
        SCOPED_TRACE(variantName<float>(v));
        checkOneSweepTransition<float>(v, seed++);
    }
    for (const DenseVariant& v : allDenseVariants<double>(/*exact_fit=*/true)) {
        SCOPED_TRACE(variantName<double>(v));
        checkOneSweepTransition<double>(v, seed++);
    }
}

TEST(DAEngineTest, SplitDenseLaunchesMatchSingleLaunch) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    uint64_t seed = 9001;
    for (bool exact_fit : {false, true}) {
        for (const DenseVariant& v : allDenseVariants<float>(exact_fit)) {
            SCOPED_TRACE(variantName<float>(v));
            checkSplitLaunchConsistency<float>(v, seed++);
        }
        for (const DenseVariant& v : allDenseVariants<double>(exact_fit)) {
            SCOPED_TRACE(variantName<double>(v));
            checkSplitLaunchConsistency<double>(v, seed++);
        }
    }
}

TEST(DAEngineTest, DenseUpdateLauncherRejectsInvalidLaunchShapes) {
    // Validation happens before any launch, so no device buffers are needed.
    DenseUpdateParams<float> update;
    update.n_spins = 100;
    using digitalannealer::launchDenseUpdate;
    EXPECT_THROW(launchDenseUpdate<float>(update, 1, /*threads=*/48, 4, nullptr),
                 std::invalid_argument);
    EXPECT_THROW(launchDenseUpdate<float>(update, 1, /*threads=*/0, 0, nullptr),
                 std::invalid_argument);
    EXPECT_THROW(launchDenseUpdate<float>(update, 1, /*threads=*/2048, 0, nullptr),
                 std::invalid_argument);
    // 2 × 32 = 64 < 100 spins: the register kernel would leave spins untouched.
    EXPECT_THROW(launchDenseUpdate<float>(update, 1, /*threads=*/32, 2, nullptr),
                 std::invalid_argument);
    EXPECT_THROW(launchDenseUpdate<float>(update, 1, /*threads=*/64, 3, nullptr),
                 std::invalid_argument);

    DenseUpdateParams<double> update_d;
    update_d.n_spins = 100;
    // double has no K=16 instantiation.
    EXPECT_THROW(launchDenseUpdate<double>(update_d, 1, /*threads=*/32, 16, nullptr),
                 std::invalid_argument);
}

TEST(DAEngineTest, SparseUpdateMatchesDenseGenericKernel) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    // Sizes below one warp, not a multiple of the block, and several spins per thread.
    struct Case {
        int n;
        int threads;
        double density;
    };
    const Case cases[] = {{5, 32, 0.6}, {100, 32, 0.1}, {777, 256, 0.02}, {3000, 1024, 0.003}};
    uint64_t seed = 12001;
    for (const Case& c : cases) {
        SCOPED_TRACE("N=" + std::to_string(c.n) + " threads=" + std::to_string(c.threads));
        {
            SCOPED_TRACE("float");
            checkSparseMatchesDenseGeneric<float>(c.n, c.threads, c.density, seed++);
        }
        {
            SCOPED_TRACE("double");
            checkSparseMatchesDenseGeneric<double>(c.n, c.threads, c.density, seed++);
        }
    }
}

TEST(DAEngineTest, SparseUpdateLauncherRejectsInvalidBlockSizes) {
    // Validation happens before any launch, so no device buffers are needed.
    SparseUpdateParams<float> update;
    update.n_spins = 100;
    using digitalannealer::launchSparseUpdate;
    EXPECT_THROW(launchSparseUpdate<float>(update, 1, /*threads=*/48, nullptr),
                 std::invalid_argument);
    EXPECT_THROW(launchSparseUpdate<float>(update, 1, /*threads=*/0, nullptr),
                 std::invalid_argument);
    EXPECT_THROW(launchSparseUpdate<float>(update, 1, /*threads=*/2048, nullptr),
                 std::invalid_argument);
}

TEST(SeedConstantsTest, ResolveSeedReturnsSeedForNonNegative) {
    EXPECT_EQ(digitalannealer::resolve_seed(0), 0u);
    EXPECT_EQ(digitalannealer::resolve_seed(42), 42u);
    EXPECT_EQ(digitalannealer::resolve_seed(1234567890LL), 1234567890u);
}

TEST(CudaHelpersTest, SelectPowerOfTwoThreadsClampsToLargestPowerOfTwoWithinMax) {
    // When max_threads is a power of two, results should be exact.
    EXPECT_EQ(digitalannealer::select_power_of_two_threads(64, 256), 64);
    EXPECT_EQ(digitalannealer::select_power_of_two_threads(256, 256), 256);
    EXPECT_EQ(digitalannealer::select_power_of_two_threads(300, 256), 256);
    // When max_threads is NOT a power of two, the result must never exceed it.
    EXPECT_EQ(digitalannealer::select_power_of_two_threads(180, 192), 128);
    EXPECT_EQ(digitalannealer::select_power_of_two_threads(1, 192), 1);
    EXPECT_EQ(digitalannealer::select_power_of_two_threads(200, 192), 128);
}

TEST(CudaHelpersTest, ChooseThreadsFor1DClampsToDeviceLimits) {
    cudaDeviceProp prop{};
    prop.maxThreadsPerBlock = 384;
    prop.maxThreadsDim[0] = 256;

    EXPECT_EQ(digitalannealer::choose_threads_for_1d(prop, 512), 256);
    EXPECT_EQ(digitalannealer::choose_threads_for_1d(prop, 64), 64);
    EXPECT_EQ(digitalannealer::choose_threads_for_1d(prop, 0), 1);
}

TEST(CudaHelpersTest, ChooseThreadsForSpinKernelsUsesSpinCountAndDeviceLimits) {
    cudaDeviceProp prop{};
    prop.maxThreadsPerBlock = 1024;
    prop.maxThreadsDim[0] = 512;

    EXPECT_EQ(digitalannealer::choose_threads_for_spin_kernels(prop, 128), 128);
    EXPECT_EQ(digitalannealer::choose_threads_for_spin_kernels(prop, 4096), 512);
    EXPECT_EQ(digitalannealer::choose_threads_for_spin_kernels(prop, 0), 1);
}

TEST(DAEngineSizeMathTest, DenseInteractionBytesUsesSizeTPromotion) {
    const uint32_t n_spins = 50000;
    const size_t overflow_prone_bytes = n_spins * n_spins * static_cast<uint32_t>(sizeof(float));
    const size_t safe_bytes =
        static_cast<size_t>(n_spins) * static_cast<size_t>(n_spins) * sizeof(float);

    EXPECT_NE(overflow_prone_bytes, safe_bytes);
    EXPECT_EQ(safe_bytes, 10000000000ULL);
}

TEST(SeedConstantsTest, ResolveSeedAvoidsDeterministicCastForNegative) {
    // Negative seed is intended to use a non-deterministic path and must not behave like
    // the deterministic casting used for non-negative seeds. In particular, resolve_seed(-1)
    // should not be equal to static_cast<uint64_t>(-1).
    const uint64_t v1 = digitalannealer::resolve_seed(-1);
    EXPECT_NE(v1, static_cast<uint64_t>(-1));
}

TEST(PTEngineTest, NegativeSeedMixesReadIntoEntropy) {
    const uint64_t entropy = 123456789ULL;
    const auto seed_read0 = digitalannealer::generate_pt_actual_seed(-1, 0, entropy);
    const auto seed_read1 = digitalannealer::generate_pt_actual_seed(-1, 1, entropy);
    EXPECT_NE(seed_read0, seed_read1);
    EXPECT_EQ(digitalannealer::generate_pt_actual_seed(5, 0, entropy), 5u);
    EXPECT_EQ(digitalannealer::generate_pt_actual_seed(5, 2, entropy), 7u);
}

TEST(PTEngineTest, ExchangeSeedAvoidsCollisionsAcrossReads) {
    const uint64_t entropy = 987654321ULL;
    const int64_t base_seed = 10;
    const auto read0_main = digitalannealer::generate_pt_actual_seed(base_seed, 0, entropy);
    const auto read1_main = digitalannealer::generate_pt_actual_seed(base_seed, 1, entropy);
    const auto read0_exchange = digitalannealer::generate_pt_exchange_seed(base_seed, 0, entropy);
    const auto read1_exchange = digitalannealer::generate_pt_exchange_seed(base_seed, 1, entropy);

    EXPECT_NE(read0_exchange, read0_main);
    EXPECT_NE(read0_exchange, read1_main);
    EXPECT_NE(read1_exchange, read1_main);
    EXPECT_NE(read1_exchange, read0_main);

    // Negative seed path should also avoid collisions and differ across reads
    const int64_t random_seed = -1;
    const auto neg_read0_main = digitalannealer::generate_pt_actual_seed(random_seed, 0, entropy);
    const auto neg_read1_main = digitalannealer::generate_pt_actual_seed(random_seed, 1, entropy);
    const auto neg_read0_exchange =
        digitalannealer::generate_pt_exchange_seed(random_seed, 0, entropy);
    const auto neg_read1_exchange =
        digitalannealer::generate_pt_exchange_seed(random_seed, 1, entropy);

    EXPECT_NE(neg_read0_exchange, neg_read0_main);
    EXPECT_NE(neg_read0_exchange, neg_read1_main);
    EXPECT_NE(neg_read1_exchange, neg_read1_main);
    EXPECT_NE(neg_read1_exchange, neg_read0_main);
    EXPECT_NE(neg_read0_exchange, neg_read1_exchange);
}

TEST(PTEngineTest, ExchangeRngUsesTemperatureIndex) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int num_replicas = 3;
    constexpr uint64_t seed = 2025;

    curandState *d_states = nullptr, *d_expected = nullptr;
    float *d_betas = nullptr, *d_energies = nullptr;
    int* d_replica_map = nullptr;
    float* d_outputs = nullptr;

    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_states, num_replicas * sizeof(curandState)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_expected, num_replicas * sizeof(curandState)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_betas, num_replicas * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_energies, num_replicas * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_replica_map, num_replicas * sizeof(int)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_outputs, 4 * sizeof(float)));

    float betas_host[num_replicas] = {0.0f, 0.5f, 1.0f};
    // Chosen so both parity passes must evaluate probabilistic acceptance (delta > 0),
    // ensuring rng_state[0] and rng_state[1] each consume one draw.
    float energies_host[num_replicas] = {3.0f, 2.0f, 1.0f};
    int replica_map_host[num_replicas] = {0, 1, 2};

    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_betas, betas_host, num_replicas * sizeof(float),
                                      cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_energies, energies_host, num_replicas * sizeof(float),
                                      cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_replica_map, replica_map_host, num_replicas * sizeof(int),
                                      cudaMemcpyHostToDevice));

    initRngStates<<<1, num_replicas>>>(d_states, num_replicas, seed);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_expected, d_states, num_replicas * sizeof(curandState),
                                      cudaMemcpyDeviceToDevice));

    digitalannealer::launchPtExchangeRound<float>(d_replica_map, d_energies, d_betas, d_states,
                                                  num_replicas, /*num_batches=*/1, nullptr);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    consumeUniformIdx<<<1, 1>>>(d_expected, 0, 1);
    consumeUniformIdx<<<1, 1>>>(d_expected, 1, 1);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    nextUniformIdx<<<1, 1>>>(d_states, d_outputs, 0, 0);
    nextUniformIdx<<<1, 1>>>(d_states, d_outputs, 1, 1);
    nextUniformIdx<<<1, 1>>>(d_expected, d_outputs, 0, 2);
    nextUniformIdx<<<1, 1>>>(d_expected, d_outputs, 1, 3);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    float outputs[4] = {};
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(outputs, d_outputs, 4 * sizeof(float), cudaMemcpyDeviceToHost));

    EXPECT_FLOAT_EQ(outputs[0], outputs[2]);
    EXPECT_FLOAT_EQ(outputs[1], outputs[3]);

    cudaFree(d_states);
    cudaFree(d_expected);
    cudaFree(d_betas);
    cudaFree(d_energies);
    cudaFree(d_replica_map);
    cudaFree(d_outputs);
}

TEST(PTEngineTest, SampleReturnsSpinsAndEnergy) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    float h[2] = {0.0f, 0.0f};
    float J[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float betas[2] = {0.5f, 1.0f};
    int8_t samples[2] = {0, 0};
    float energies[1] = {0.0f};

    ASSERT_NO_THROW(digitalannealer::pt_sample_gpu<float>(
        h, J, betas,
        /*n_spins=*/2, /*num_replicas=*/2, /*num_sweeps=*/2,
        /*num_reads=*/1, /*exchange_interval=*/1,
        /*offset_delta=*/0.0f, /*seed=*/4321, samples, energies));

    EXPECT_TRUE(samples[0] == 1 || samples[0] == -1);
    EXPECT_TRUE(samples[1] == 1 || samples[1] == -1);
    EXPECT_FLOAT_EQ(0.0f, energies[0]);
}

TEST(PTEngineTest, PTVRAMCheckThrowsForExcessiveMemory) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    // Use small dummy host buffers because the function is expected to fail
    // at the VRAM check stage before accessing the actual data.
    float h_dummy[1] = {0.0f};
    float J_dummy[1] = {0.0f};
    float betas_dummy[1] = {1.0f};
    int8_t samples_dummy[1] = {0};
    float energies_dummy[1] = {0.0f};

    // With Philox RNG (no per-spin curandState), VRAM budget is dominated by J.
    // Use n_spins=200,000 so J alone is 200,000² × 4 = 160 GB, exceeding any GPU.
    EXPECT_THROW(
        {
            digitalannealer::pt_sample_gpu<float>(h_dummy, J_dummy, betas_dummy,
                                                  /*n_spins=*/200000, /*num_replicas=*/2,
                                                  /*num_sweeps=*/10, /*num_reads=*/1,
                                                  /*exchange_interval=*/5,
                                                  /*offset_delta=*/0.0f, /*seed=*/42, samples_dummy,
                                                  energies_dummy);
        },
        std::runtime_error);
}

// =============================================================================
// Double-precision (float64) tests
// =============================================================================

TEST(DAEngineDoubleTest, SampleReturnsSpinsAndEnergy) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    double h[2] = {0.0, 0.0};
    double J[4] = {0.0, 0.0, 0.0, 0.0};
    double beta_schedule[1] = {1.0};
    int8_t samples[2] = {0, 0};
    double energies[1] = {0.0};

    ASSERT_NO_THROW(digitalannealer::da_sample_gpu<double>(
        h, J, beta_schedule,
        /*n_spins=*/2, /*num_sweeps=*/1, /*num_reads=*/1,
        /*offset_delta=*/0.0, /*seed=*/1234, samples, energies));

    EXPECT_TRUE(samples[0] == 1 || samples[0] == -1);
    EXPECT_TRUE(samples[1] == 1 || samples[1] == -1);
    EXPECT_DOUBLE_EQ(0.0, energies[0]);
}

TEST(PTEngineDoubleTest, SampleReturnsSpinsAndEnergy) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    double h[2] = {0.0, 0.0};
    double J[4] = {0.0, 0.0, 0.0, 0.0};
    double betas[2] = {0.5, 1.0};
    int8_t samples[2] = {0, 0};
    double energies[1] = {0.0};

    ASSERT_NO_THROW(digitalannealer::pt_sample_gpu<double>(
        h, J, betas,
        /*n_spins=*/2, /*num_replicas=*/2, /*num_sweeps=*/2,
        /*num_reads=*/1, /*exchange_interval=*/1,
        /*offset_delta=*/0.0, /*seed=*/4321, samples, energies));

    EXPECT_TRUE(samples[0] == 1 || samples[0] == -1);
    EXPECT_TRUE(samples[1] == 1 || samples[1] == -1);
    EXPECT_DOUBLE_EQ(0.0, energies[0]);
}

// =============================================================================
// Returned energy consistency — DA
// =============================================================================

TEST(DAEngineTest, ReturnedEnergyMatchesCpuRecomputation) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    // Small problem with non-trivial h and J
    constexpr int N = 3;
    float h[N] = {0.5f, -0.3f, 0.1f};
    float J[N * N] = {0.0f, -1.0f, 0.5f, -1.0f, 0.0f, -0.7f, 0.5f, -0.7f, 0.0f};
    float beta_schedule[10];
    for (int i = 0; i < 10; ++i)
        beta_schedule[i] = 1.0f + 0.1f * i;

    int8_t samples[N];
    float energies[1];

    digitalannealer::da_sample_gpu<float>(h, J, beta_schedule, N, /*num_sweeps=*/10,
                                          /*num_reads=*/1,
                                          /*offset_delta=*/0.0f, /*seed=*/42, samples, energies);

    // CPU recomputation: E = sum_i h_i s_i + sum_{i<j} J_{ij} s_i s_j
    float cpu_energy = 0.0f;
    for (int i = 0; i < N; ++i) {
        cpu_energy += h[i] * samples[i];
        for (int j = i + 1; j < N; ++j) {
            cpu_energy += J[i * N + j] * samples[i] * samples[j];
        }
    }
    EXPECT_NEAR(cpu_energy, energies[0], 1e-4f);
}

TEST(PTEngineTest, ReturnedEnergyMatchesCpuRecomputation) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 3;
    float h[N] = {0.5f, -0.3f, 0.1f};
    float J[N * N] = {0.0f, -1.0f, 0.5f, -1.0f, 0.0f, -0.7f, 0.5f, -0.7f, 0.0f};
    float betas[2] = {0.5f, 1.5f};

    int8_t samples[N];
    float energies[1];

    digitalannealer::pt_sample_gpu<float>(h, J, betas, N, /*num_replicas=*/2, /*num_sweeps=*/10,
                                          /*num_reads=*/1, /*exchange_interval=*/3,
                                          /*offset_delta=*/0.0f, /*seed=*/42, samples, energies);

    float cpu_energy = 0.0f;
    for (int i = 0; i < N; ++i) {
        cpu_energy += h[i] * samples[i];
        for (int j = i + 1; j < N; ++j) {
            cpu_energy += J[i * N + j] * samples[i] * samples[j];
        }
    }
    EXPECT_NEAR(cpu_energy, energies[0], 1e-4f);
}

// =============================================================================
// API-level reproducibility — same seed produces same result
// =============================================================================

TEST(DAEngineTest, SameSeedProducesSameResult) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 4;
    float h[N] = {0.1f, -0.2f, 0.3f, -0.4f};
    float J[N * N] = {};
    J[0 * N + 1] = -1.0f;
    J[1 * N + 0] = -1.0f;
    J[2 * N + 3] = 0.5f;
    J[3 * N + 2] = 0.5f;
    float betas[5];
    for (int i = 0; i < 5; ++i)
        betas[i] = 1.0f;

    int8_t samples1[N], samples2[N];
    float energies1[1], energies2[1];

    digitalannealer::da_sample_gpu<float>(h, J, betas, N, 5, 1, 0.0f, 777, samples1, energies1);
    digitalannealer::da_sample_gpu<float>(h, J, betas, N, 5, 1, 0.0f, 777, samples2, energies2);

    for (int i = 0; i < N; ++i) {
        EXPECT_EQ(samples1[i], samples2[i]) << "DA determinism violated at spin " << i;
    }
    EXPECT_FLOAT_EQ(energies1[0], energies2[0]);
}

TEST(DAEngineTest, DifferentSeedProducesDifferentResult) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 8;
    constexpr int num_reads = 4;
    float h[N];
    for (int i = 0; i < N; ++i)
        h[i] = 0.0f;
    float J[N * N] = {};
    // Fully connected anti-ferromagnetic couplings to maximise solution diversity
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j) {
            J[i * N + j] = -1.0f;
            J[j * N + i] = -1.0f;
        }
    float betas[20];
    for (int i = 0; i < 20; ++i)
        betas[i] = 0.5f + 0.1f * i;

    int8_t samples1[num_reads * N], samples2[num_reads * N];
    float energies1[num_reads], energies2[num_reads];

    digitalannealer::da_sample_gpu<float>(h, J, betas, N, 20, num_reads, 0.0f, 100, samples1,
                                          energies1);
    digitalannealer::da_sample_gpu<float>(h, J, betas, N, 20, num_reads, 0.0f, 999, samples2,
                                          energies2);

    // At least one read should differ (overwhelmingly likely with different seeds)
    bool any_differ = false;
    for (int r = 0; r < num_reads && !any_differ; ++r) {
        for (int i = 0; i < N; ++i) {
            if (samples1[r * N + i] != samples2[r * N + i]) {
                any_differ = true;
                break;
            }
        }
    }
    EXPECT_TRUE(any_differ) << "Different seeds produced identical results across all reads";
}

TEST(PTEngineTest, SameSeedProducesSameResult) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 4;
    float h[N] = {0.1f, -0.2f, 0.3f, -0.4f};
    float J[N * N] = {};
    J[0 * N + 1] = -1.0f;
    J[1 * N + 0] = -1.0f;
    J[2 * N + 3] = 0.5f;
    J[3 * N + 2] = 0.5f;
    float betas[3] = {0.5f, 1.0f, 2.0f};

    int8_t samples1[N], samples2[N];
    float energies1[1], energies2[1];

    digitalannealer::pt_sample_gpu<float>(h, J, betas, N, 3, 6, 1, 2, 0.0f, 555, samples1,
                                          energies1);
    digitalannealer::pt_sample_gpu<float>(h, J, betas, N, 3, 6, 1, 2, 0.0f, 555, samples2,
                                          energies2);

    for (int i = 0; i < N; ++i) {
        EXPECT_EQ(samples1[i], samples2[i]) << "PT determinism violated at spin " << i;
    }
    EXPECT_FLOAT_EQ(energies1[0], energies2[0]);
}

TEST(PTEngineTest, DifferentSeedProducesDifferentResult) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 8;
    constexpr int num_reads = 4;
    float h[N] = {};
    float J[N * N] = {};
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j) {
            J[i * N + j] = -1.0f;
            J[j * N + i] = -1.0f;
        }
    float betas[3] = {0.5f, 1.0f, 2.0f};

    int8_t samples1[num_reads * N], samples2[num_reads * N];
    float energies1[num_reads], energies2[num_reads];

    digitalannealer::pt_sample_gpu<float>(h, J, betas, N, 3, 20, num_reads, 5, 0.0f, 100, samples1,
                                          energies1);
    digitalannealer::pt_sample_gpu<float>(h, J, betas, N, 3, 20, num_reads, 5, 0.0f, 999, samples2,
                                          energies2);

    bool any_differ = false;
    for (int r = 0; r < num_reads && !any_differ; ++r) {
        for (int i = 0; i < N; ++i) {
            if (samples1[r * N + i] != samples2[r * N + i]) {
                any_differ = true;
                break;
            }
        }
    }
    EXPECT_TRUE(any_differ) << "Different seeds produced identical PT results across all reads";
}

// =============================================================================
// Dense PT launch modes and read batching
// =============================================================================

// Random symmetric dense Ising problem with a cheap generator (N up to ~10^4).
template <typename FloatT>
struct DensePTProblem {
    int n;
    std::vector<FloatT> h, J, betas;

    DensePTProblem(int n_spins, int num_replicas, uint32_t seed)
        : n(n_spins),
          h(n_spins),
          J(static_cast<size_t>(n_spins) * n_spins, FloatT(0)),
          betas(num_replicas) {
        uint32_t state = seed;
        auto next = [&state]() {  // uniform in [-1, 1)
            state = state * 1664525u + 1013904223u;
            return static_cast<FloatT>(static_cast<int32_t>(state)) / FloatT(2147483648.0);
        };
        for (int i = 0; i < n; ++i) {
            h[i] = next();
            for (int j = i + 1; j < n; ++j) {
                J[static_cast<size_t>(i) * n + j] = J[static_cast<size_t>(j) * n + i] = next();
            }
        }
        for (int r = 0; r < num_replicas; ++r)
            betas[r] = static_cast<FloatT>(0.05 + 2.5 * r / (num_replicas - 1));
    }

    int replicas() const { return static_cast<int>(betas.size()); }

    std::pair<std::vector<int8_t>, std::vector<FloatT>> sample(
        int num_sweeps, int num_reads, int exchange_interval, int64_t seed,
        digitalannealer::PtRunOptions options = {}) const {
        std::vector<int8_t> samples(static_cast<size_t>(num_reads) * n);
        std::vector<FloatT> energies(num_reads);
        digitalannealer::detail::pt_sample_gpu<FloatT>(
            h.data(), J.data(), betas.data(), n, replicas(), num_sweeps, num_reads,
            exchange_interval, FloatT(0.05), seed, samples.data(), energies.data(), options);
        return {samples, energies};
    }

    std::vector<FloatT> stats(int num_sweeps, int num_reads, int exchange_interval, int64_t seed,
                              digitalannealer::PtRunOptions options = {}) const {
        std::vector<FloatT> acceptance(replicas() - 1);
        digitalannealer::detail::pt_exchange_stats_gpu<FloatT>(
            h.data(), J.data(), betas.data(), n, replicas(), num_sweeps, num_reads,
            exchange_interval, FloatT(0.05), seed, acceptance.data(), options);
        return acceptance;
    }
};

digitalannealer::PtRunOptions withMode(digitalannealer::PtLaunchMode mode, int max_batch = 0) {
    digitalannealer::PtRunOptions options;
    options.mode = mode;
    options.max_batch_reads = max_batch;
    return options;
}

// The persistent kernel moves temperatures between resident replicas while the
// per-round path moves replicas between temperature blocks: the same chain, so
// samples and energies must match bit for bit for every register-resident K,
// with exchange intervals of 1, a non-divisor of num_sweeps, and num_sweeps.
template <typename FloatT>
void expectPersistentMatchesMultiLaunch(int n, int expected_k) {
    using digitalannealer::PtLaunchMode;
    const cudaDeviceProp& prop = digitalannealer::getCachedDeviceProperties();
    ASSERT_EQ(digitalannealer::makeDenseKernelLaunchConfig<FloatT>(prop, n).reg_k, expected_k)
        << "N=" << n << " no longer selects K=" << expected_k;

    const DensePTProblem<FloatT> problem(n, /*num_replicas=*/5, /*seed=*/n);
    constexpr int kSweeps = 37;
    constexpr int kReads = 3;
    for (int ei : {1, 4, kSweeps}) {
        const auto multi =
            problem.sample(kSweeps, kReads, ei, 2024, withMode(PtLaunchMode::MultiLaunch));
        const auto persistent =
            problem.sample(kSweeps, kReads, ei, 2024, withMode(PtLaunchMode::Persistent));
        EXPECT_EQ(multi.first, persistent.first)
            << "N=" << n << " K=" << expected_k << " EI=" << ei;
        EXPECT_EQ(multi.second, persistent.second)
            << "N=" << n << " K=" << expected_k << " EI=" << ei;
    }
}

TEST(PTEngineTest, PersistentMatchesMultiLaunch) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    expectPersistentMatchesMultiLaunch<float>(200, 1);
    expectPersistentMatchesMultiLaunch<float>(400, 2);
    expectPersistentMatchesMultiLaunch<float>(900, 4);
    expectPersistentMatchesMultiLaunch<float>(5000, 8);
    expectPersistentMatchesMultiLaunch<float>(9000, 16);
}

TEST(PTEngineDoubleTest, PersistentMatchesMultiLaunch) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    expectPersistentMatchesMultiLaunch<double>(200, 1);
    expectPersistentMatchesMultiLaunch<double>(400, 2);
    expectPersistentMatchesMultiLaunch<double>(3000, 4);
    expectPersistentMatchesMultiLaunch<double>(6000, 8);
}

// Reads keep their own seeds (seed + read), so read r of a batched run equals a
// single-read run with seed + r whatever the batch size or launch mode.
TEST(PTEngineTest, BatchedReadsMatchSingleReads) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    using digitalannealer::PtLaunchMode;
    const DensePTProblem<float> problem(300, /*num_replicas=*/4, /*seed=*/7);
    constexpr int kReads = 5;
    constexpr int kSweeps = 50;
    constexpr int kInterval = 6;
    constexpr int64_t kSeed = 100;

    for (const auto& options :
         {withMode(PtLaunchMode::Auto), withMode(PtLaunchMode::Auto, /*max_batch=*/2),
          withMode(PtLaunchMode::MultiLaunch), withMode(PtLaunchMode::MultiLaunch, 2)}) {
        const auto batched = problem.sample(kSweeps, kReads, kInterval, kSeed, options);
        for (int read = 0; read < kReads; ++read) {
            const auto single = problem.sample(kSweeps, 1, kInterval, kSeed + read, options);
            const std::vector<int8_t> read_spins(batched.first.begin() + read * problem.n,
                                                 batched.first.begin() + (read + 1) * problem.n);
            EXPECT_EQ(read_spins, single.first)
                << "read " << read << ", max batch " << options.max_batch_reads;
            EXPECT_EQ(batched.second[read], single.second[0]) << "read " << read;
        }
    }
}

TEST(PTEngineTest, ExchangeStatsMatchAcrossLaunchModes) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    using digitalannealer::PtLaunchMode;
    const DensePTProblem<float> problem(256, /*num_replicas=*/6, /*seed=*/11);
    const auto multi = problem.stats(300, 4, 7, 31, withMode(PtLaunchMode::MultiLaunch));
    const auto persistent = problem.stats(300, 4, 7, 31, withMode(PtLaunchMode::Persistent));
    const auto one_read_batches = problem.stats(300, 4, 7, 31, withMode(PtLaunchMode::Auto, 1));
    EXPECT_EQ(multi, persistent);
    EXPECT_EQ(multi, one_read_batches);
    EXPECT_TRUE(std::any_of(multi.begin(), multi.end(), [](float a) { return a > 0.0f; }))
        << "no exchange was accepted; the comparison would be vacuous";
}

TEST(PTEngineTest, ZeroSweepsRunInEveryLaunchMode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    using digitalannealer::PtLaunchMode;
    const DensePTProblem<float> problem(64, /*num_replicas=*/4, /*seed=*/9);
    const auto multi = problem.sample(0, 2, 3, 17, withMode(PtLaunchMode::MultiLaunch));
    const auto persistent = problem.sample(0, 2, 3, 17, withMode(PtLaunchMode::Persistent));
    EXPECT_EQ(multi.first, persistent.first);
    EXPECT_EQ(multi.second, persistent.second);
}

// More reads than one launch can batch along grid y (65535): each read must
// still match its single-read run.
TEST(PTEngineTest, ReadsBeyondGridLimitMatchSingleReads) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    using digitalannealer::PtLaunchMode;
    const DensePTProblem<float> problem(8, /*num_replicas=*/2, /*seed=*/21);
    constexpr int kReads = 70000;
    for (PtLaunchMode mode : {PtLaunchMode::Auto, PtLaunchMode::MultiLaunch}) {
        const auto batched = problem.sample(4, kReads, 2, 0, withMode(mode));
        for (int read : {0, 65535, kReads - 1}) {
            const auto single = problem.sample(4, 1, 2, read, withMode(mode));
            const std::vector<int8_t> read_spins(batched.first.begin() + read * problem.n,
                                                 batched.first.begin() + (read + 1) * problem.n);
            EXPECT_EQ(read_spins, single.first) << "read " << read;
            EXPECT_EQ(batched.second[read], single.second[0]) << "read " << read;
        }
    }
}

TEST(PTEngineTest, LaddersBeyondPersistentLimitsUsePerRoundLaunches) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }
    // 1000 replicas need more shared memory for their exchange RNG states than
    // the persistent kernel takes, so forcing it fails and Auto falls back.
    const DensePTProblem<float> problem(16, /*num_replicas=*/1000, /*seed=*/3);
    EXPECT_THROW(problem.sample(4, 1, 2, 0, withMode(digitalannealer::PtLaunchMode::Persistent)),
                 std::runtime_error);
    const auto automatic = problem.sample(4, 1, 2, 0);
    const auto multi =
        problem.sample(4, 1, 2, 0, withMode(digitalannealer::PtLaunchMode::MultiLaunch));
    EXPECT_EQ(automatic.first, multi.first);
    EXPECT_EQ(automatic.second, multi.second);
}

// =============================================================================
// PT invariant — replica_map is always a valid permutation of 0..R-1
// =============================================================================

TEST(PTEngineTest, ReplicaMapIsPermutationAfterExchange_EvenReplicas) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int num_replicas = 4;  // even
    constexpr uint64_t seed = 12345;

    curandState* d_states = nullptr;
    float *d_betas = nullptr, *d_energies = nullptr;
    int* d_replica_map = nullptr;

    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_states, num_replicas * sizeof(curandState)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_betas, num_replicas * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_energies, num_replicas * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_replica_map, num_replicas * sizeof(int)));

    // Monotonically decreasing energies to make exchanges likely
    float betas_host[num_replicas] = {0.1f, 0.5f, 1.0f, 2.0f};
    float energies_host[num_replicas] = {4.0f, 3.0f, 2.0f, 1.0f};
    int replica_map_host[num_replicas] = {0, 1, 2, 3};

    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(d_betas, betas_host, sizeof(betas_host), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(d_energies, energies_host, sizeof(energies_host), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_replica_map, replica_map_host, sizeof(replica_map_host),
                                      cudaMemcpyHostToDevice));

    digitalannealer::initRngStates<<<1, num_replicas>>>(d_states, num_replicas, seed);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    // Multiple exchange rounds
    for (int round = 0; round < 10; ++round) {
        digitalannealer::launchPtExchangeRound<float>(d_replica_map, d_energies, d_betas, d_states,
                                                      num_replicas,
                                                      /*num_batches=*/1, nullptr);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

        int map[num_replicas];
        ASSERT_EQ(cudaSuccess, cudaMemcpy(map, d_replica_map, sizeof(map), cudaMemcpyDeviceToHost));

        std::set<int> seen(map, map + num_replicas);
        EXPECT_EQ(seen.size(), static_cast<size_t>(num_replicas))
            << "replica_map has duplicates at round " << round;
        for (int r = 0; r < num_replicas; ++r) {
            EXPECT_GE(map[r], 0);
            EXPECT_LT(map[r], num_replicas);
        }
    }

    cudaFree(d_states);
    cudaFree(d_betas);
    cudaFree(d_energies);
    cudaFree(d_replica_map);
}

TEST(PTEngineTest, ReplicaMapIsPermutationAfterExchange_OddReplicas) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int num_replicas = 5;  // odd
    constexpr uint64_t seed = 54321;

    curandState* d_states = nullptr;
    float *d_betas = nullptr, *d_energies = nullptr;
    int* d_replica_map = nullptr;

    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_states, num_replicas * sizeof(curandState)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_betas, num_replicas * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_energies, num_replicas * sizeof(float)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&d_replica_map, num_replicas * sizeof(int)));

    float betas_host[num_replicas] = {0.1f, 0.3f, 0.6f, 1.0f, 2.0f};
    float energies_host[num_replicas] = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
    int replica_map_host[num_replicas] = {0, 1, 2, 3, 4};

    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(d_betas, betas_host, sizeof(betas_host), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(d_energies, energies_host, sizeof(energies_host), cudaMemcpyHostToDevice));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(d_replica_map, replica_map_host, sizeof(replica_map_host),
                                      cudaMemcpyHostToDevice));

    digitalannealer::initRngStates<<<1, num_replicas>>>(d_states, num_replicas, seed);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

    for (int round = 0; round < 10; ++round) {
        digitalannealer::launchPtExchangeRound<float>(d_replica_map, d_energies, d_betas, d_states,
                                                      num_replicas,
                                                      /*num_batches=*/1, nullptr);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

        int map[num_replicas];
        ASSERT_EQ(cudaSuccess, cudaMemcpy(map, d_replica_map, sizeof(map), cudaMemcpyDeviceToHost));

        std::set<int> seen(map, map + num_replicas);
        EXPECT_EQ(seen.size(), static_cast<size_t>(num_replicas))
            << "replica_map has duplicates at round " << round;
        for (int r = 0; r < num_replicas; ++r) {
            EXPECT_GE(map[r], 0);
            EXPECT_LT(map[r], num_replicas);
        }
    }

    cudaFree(d_states);
    cudaFree(d_betas);
    cudaFree(d_energies);
    cudaFree(d_replica_map);
}

// =============================================================================
// Partial schedule boundary — num_sweeps not multiple of exchange_interval
// =============================================================================

TEST(PTEngineTest, PartialScheduleBoundaryDoesNotCrash) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 2;
    float h[N] = {0.0f, 0.0f};
    float J[N * N] = {0.0f, -1.0f, -1.0f, 0.0f};
    float betas[2] = {0.5f, 1.5f};

    // num_sweeps=7, exchange_interval=3 -> rounds of 3, 3, 1
    int8_t samples[N];
    float energies[1];

    ASSERT_NO_THROW(digitalannealer::pt_sample_gpu<float>(h, J, betas, N, 2, /*num_sweeps=*/7,
                                                          /*num_reads=*/1, /*exchange_interval=*/3,
                                                          /*offset_delta=*/0.0f, /*seed=*/42,
                                                          samples, energies));

    EXPECT_TRUE(samples[0] == 1 || samples[0] == -1);
    EXPECT_TRUE(samples[1] == 1 || samples[1] == -1);
}

TEST(PTEngineTest, PartialScheduleBoundaryEnergyIsConsistent) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 3;
    float h[N] = {0.2f, -0.1f, 0.3f};
    float J[N * N] = {0.0f, -1.0f, 0.5f, -1.0f, 0.0f, -0.7f, 0.5f, -0.7f, 0.0f};
    float betas[3] = {0.5f, 1.0f, 2.0f};

    // num_sweeps=11, exchange_interval=4 -> rounds of 4, 4, 3
    int8_t samples[N];
    float energies[1];

    digitalannealer::pt_sample_gpu<float>(h, J, betas, N, 3, /*num_sweeps=*/11,
                                          /*num_reads=*/1, /*exchange_interval=*/4,
                                          /*offset_delta=*/0.0f, /*seed=*/123, samples, energies);

    float cpu_energy = 0.0f;
    for (int i = 0; i < N; ++i) {
        cpu_energy += h[i] * samples[i];
        for (int j = i + 1; j < N; ++j) {
            cpu_energy += J[i * N + j] * samples[i] * samples[j];
        }
    }
    EXPECT_NEAR(cpu_energy, energies[0], 1e-4f);
}

// =============================================================================
// Minimal configuration — n_spins=1
// =============================================================================

TEST(DAEngineTest, MinimalConfigurationNSpins1) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    float h[1] = {0.5f};
    float J[1] = {0.0f};
    float betas[1] = {1.0f};
    int8_t samples[1] = {0};
    float energies[1] = {0.0f};

    ASSERT_NO_THROW(digitalannealer::da_sample_gpu<float>(
        h, J, betas, /*n_spins=*/1, /*num_sweeps=*/1,
        /*num_reads=*/1, /*offset_delta=*/0.0f, /*seed=*/42, samples, energies));
    EXPECT_TRUE(samples[0] == 1 || samples[0] == -1);
}

TEST(PTEngineTest, MinimalConfigurationNSpins1) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    float h[1] = {0.5f};
    float J[1] = {0.0f};
    float betas[2] = {0.5f, 1.0f};
    int8_t samples[1] = {0};
    float energies[1] = {0.0f};

    ASSERT_NO_THROW(
        digitalannealer::pt_sample_gpu<float>(h, J, betas, /*n_spins=*/1, /*num_replicas=*/2,
                                              /*num_sweeps=*/1, /*num_reads=*/1,
                                              /*exchange_interval=*/1, /*offset_delta=*/0.0f,
                                              /*seed=*/42, samples, energies));
    EXPECT_TRUE(samples[0] == 1 || samples[0] == -1);
}

// =============================================================================
// VRAM estimate monotonicity
// =============================================================================

TEST(MemoryStrategyTest, DenseDAVramMonotonicInNumSweeps) {
    const size_t v1 = digitalannealer::estimateVramDenseDA<float>(100, 4, 100);
    const size_t v2 = digitalannealer::estimateVramDenseDA<float>(100, 4, 200);
    EXPECT_LE(v1, v2);
}

TEST(MemoryStrategyTest, DenseDAVramMonotonicInNumReads) {
    const size_t v1 = digitalannealer::estimateVramDenseDA<float>(100, 4, 100);
    const size_t v2 = digitalannealer::estimateVramDenseDA<float>(100, 8, 100);
    EXPECT_LE(v1, v2);
}

TEST(MemoryStrategyTest, SparseDAVramMonotonicInNnz) {
    const size_t v1 = digitalannealer::estimateVramSparseDA<float>(100, 500, 4, 100);
    const size_t v2 = digitalannealer::estimateVramSparseDA<float>(100, 1000, 4, 100);
    EXPECT_LE(v1, v2);
}

TEST(MemoryStrategyTest, SparseDAVramMonotonicInNumSweeps) {
    const size_t v1 = digitalannealer::estimateVramSparseDA<float>(100, 500, 4, 100);
    const size_t v2 = digitalannealer::estimateVramSparseDA<float>(100, 500, 4, 200);
    EXPECT_LE(v1, v2);
}

TEST(MemoryStrategyTest, SparseDAVramMonotonicInNumReads) {
    const size_t v1 = digitalannealer::estimateVramSparseDA<float>(100, 500, 2, 100);
    const size_t v2 = digitalannealer::estimateVramSparseDA<float>(100, 500, 8, 100);
    EXPECT_LE(v1, v2);
}

TEST(MemoryStrategyTest, DensePTVramMonotonicInExchangeInterval) {
    const size_t v1 = digitalannealer::estimateVramDensePT<float>(100, 4, 5);
    const size_t v2 = digitalannealer::estimateVramDensePT<float>(100, 4, 10);
    EXPECT_LE(v1, v2);
}

TEST(MemoryStrategyTest, DensePTVramSharesModelAcrossBatches) {
    const size_t fixed = digitalannealer::estimateVramDensePT<float>(100, 4, 5, 0);
    const size_t one = digitalannealer::estimateVramDensePT<float>(100, 4, 5, 1);
    const size_t three = digitalannealer::estimateVramDensePT<float>(100, 4, 5, 3);
    EXPECT_GE(fixed, 100u * 100u * sizeof(float));  // J is shared
    EXPECT_EQ(three - fixed, 3 * (one - fixed));    // replica state scales with reads
}

TEST(MemoryStrategyTest, RoundBatchReadsFillSMsWithinGridLimit) {
    using digitalannealer::kDensePTMaxBatchReads;
    using digitalannealer::kDensePTRoundSlotsPerSM;
    using digitalannealer::maxRoundBatchReads;
    EXPECT_EQ(maxRoundBatchReads(10, 108), kDensePTRoundSlotsPerSM * 108 / 10);
    EXPECT_EQ(maxRoundBatchReads(100000, 108), 1);  // a ladder larger than the GPU
    EXPECT_LE(maxRoundBatchReads(1, 1 << 20), kDensePTMaxBatchReads);
}

TEST(MemoryStrategyTest, PersistentPTPreferredExceptLongRoundsAtSpillK) {
    using digitalannealer::kDensePTPersistentMaxIntervalAtSpillK;
    using digitalannealer::kDensePTPersistentSpillK;
    using digitalannealer::preferPersistentDensePT;
    EXPECT_FALSE(preferPersistentDensePT(0, 1));  // generic kernel
    EXPECT_TRUE(preferPersistentDensePT(kDensePTPersistentSpillK / 2, 1000));
    EXPECT_TRUE(
        preferPersistentDensePT(kDensePTPersistentSpillK, kDensePTPersistentMaxIntervalAtSpillK));
    EXPECT_FALSE(preferPersistentDensePT(kDensePTPersistentSpillK,
                                         kDensePTPersistentMaxIntervalAtSpillK + 1));
}

TEST(MemoryStrategyTest, SparsePTVramMonotonicInNnz) {
    const size_t v1 = digitalannealer::estimateVramSparsePT<float>(100, 500, 4, 5);
    const size_t v2 = digitalannealer::estimateVramSparsePT<float>(100, 1000, 4, 5);
    EXPECT_LE(v1, v2);
}

// =============================================================================
// Sparse problems far beyond the old shared-memory limit (~5,400 float spins)
// =============================================================================

TEST(DAEngineTest, SparseRunsProblemsBeyondSharedMemory) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 100000;
    constexpr int kReads = 2;
    constexpr int kSweeps = 2000;
    const RingProblem ring = makeRing(N);
    std::vector<float> betas(kSweeps);
    for (int s = 0; s < kSweeps; ++s)
        betas[s] = 0.5f + 4.5f * s / (kSweeps - 1);
    std::vector<int8_t> samples(static_cast<size_t>(kReads) * N);
    std::vector<float> energies(kReads);

    digitalannealer::da_sample_sparse_gpu<float>(
        ring.h.data(), ring.row_offsets.data(), ring.col_indices.data(), ring.values.data(),
        betas.data(), N, static_cast<int>(ring.values.size()), kSweeps, kReads,
        /*offset_delta=*/0.5f, /*seed=*/42, samples.data(), energies.data());

    for (int r = 0; r < kReads; ++r) {
        const int8_t* s = samples.data() + static_cast<size_t>(r) * N;
        EXPECT_NEAR(energies[r], ringEnergy(ring, s), 1e-2) << "read " << r;
        // A random state has energy ≈ 0; 2000 flips must lower it.
        EXPECT_LT(energies[r], -1000.0f) << "read " << r;
    }
}

TEST(PTEngineTest, SparseRunsProblemsBeyondSharedMemory) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device not available";
    }

    constexpr int N = 100000;
    constexpr int kReplicas = 4;
    constexpr int kReads = 2;
    const RingProblem ring = makeRing(N);
    const float betas[kReplicas] = {0.5f, 1.0f, 2.0f, 4.0f};
    std::vector<int8_t> samples(static_cast<size_t>(kReads) * N);
    std::vector<float> energies(kReads);

    digitalannealer::pt_sample_sparse_gpu<float>(
        ring.h.data(), ring.row_offsets.data(), ring.col_indices.data(), ring.values.data(), betas,
        N, static_cast<int>(ring.values.size()), kReplicas, /*num_sweeps=*/2000, kReads,
        /*exchange_interval=*/50, /*offset_delta=*/0.5f, /*seed=*/42, samples.data(),
        energies.data());

    for (int r = 0; r < kReads; ++r) {
        const int8_t* s = samples.data() + static_cast<size_t>(r) * N;
        EXPECT_NEAR(energies[r], ringEnergy(ring, s), 1e-2) << "read " << r;
        EXPECT_LT(energies[r], -1000.0f) << "read " << r;
    }
}
