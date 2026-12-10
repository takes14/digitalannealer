/**
 * @file rng.cuh
 * @brief Stateless Philox-based random number generation for CUDA kernels.
 *
 * Replaces per-spin curandState (48 bytes each in global memory, read/written
 * every sweep) with a stateless counter-based approach that requires ZERO
 * persistent device memory.
 *
 * The Philox 4×32-10 generator produces 4 uint32s from a (counter, key) pair,
 * with the user-provided or resolved base seed as the key.  Two addressing
 * schemes are used:
 *
 * 1. philox_uniform() (spin initialization, sparse kernels) goes through
 *    cuRAND's state API with
 *      subsequence = {domain (1 bit), replica (31 bits), spin (32 bits)}
 *      offset      = sweep
 *    so every (domain, replica, spin, sweep) address has its own stream.
 *    Initialization and acceptance use disjoint subsequence ranges.
 *
 * 2. philox4_block() (dense update kernels) calls the Philox round function
 *    directly on a counter {x, y, z, w} and uses all four outputs.  The top
 *    byte of y holds a PhiloxTag, which keeps the dense acceptance and
 *    selection streams apart from each other; the remaining words address
 *    (sweep or sweep block, element group, thread, replica) for acceptance
 *    draws and (sweep, replica) for the candidate-selection word.
 *
 * Neither scheme stores RNG state in global memory.
 *
 * Reference: Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3",
 * Proc. 2011 Int. Conf. High Performance Computing, Networking, Storage and Analysis.
 */

#pragma once

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cstdint>
#include <type_traits>

namespace digitalannealer {

// Replica indices are non-negative ints, so subsequence bit 63 is free.
enum class PhiloxDomain : uint64_t {
    Acceptance = 0,
    Initialization = 1ULL << 63,
};

/**
 * @brief Generate a uniform value in (0, 1] using Philox counter-based RNG.
 *
 * The Philox4x32-10 generator is invoked inline — no persistent state needed.
 * This replaces the per-spin curandState load/store that previously dominated
 * global memory bandwidth in the inner sweep loop.
 *
 * Template parameter FloatT selects single (float) or double precision.
 * For float:  uses curand_uniform()        → (0, 1]
 * For double: uses curand_uniform_double() → (0, 1]
 *
 * @tparam FloatT  float or double
 * @param seed    64-bit base seed (from user or auto-generated)
 * @param replica Replica index (blockIdx.x physical mapping)
 * @param spin    Spin index within the replica
 * @param sweep   Current sweep number (unsigned to avoid signed overflow UB)
 * @param domain  Initialization or acceptance subsequence range
 * @return Uniform value in (0.0, 1.0]
 */
template <typename FloatT>
__device__ __forceinline__ FloatT philox_uniform(uint64_t seed, int replica, int spin,
                                                 unsigned int sweep,
                                                 PhiloxDomain domain = PhiloxDomain::Acceptance) {
    // Set up Philox 4x32 state on the fly.
    // curand_Philox4x32_10 is available in cuRAND device API.
    // We use the curand device API's Philox type directly.
    curandStatePhilox4_32_10_t state;
    // Keep the acceptance address unchanged, including replay within a sweep
    // and sweep offsets across PT intervals. Initialization sets the unused
    // high bit so it cannot overlap any acceptance subsequence.
    const unsigned long long subsequence =
        static_cast<unsigned long long>(domain) | (static_cast<unsigned long long>(replica) << 32) |
        static_cast<unsigned long long>(static_cast<unsigned int>(spin));
    curand_init(seed, subsequence, static_cast<unsigned long long>(sweep), &state);
    // curand_uniform / curand_uniform_double returns (0, 1] for Philox
    if constexpr (std::is_same_v<FloatT, double>) {
        return curand_uniform_double(&state);
    } else {
        return curand_uniform(&state);
    }
}

// ----------------------------------------------------------------------------
// Direct Philox block generation (dense DA hot path)
// ----------------------------------------------------------------------------

/**
 * @brief Counter-word tags for the direct Philox addressing used by the dense kernels.
 *
 * The tag occupies bits 24..31 of counter word y.  philox_uniform() leaves y at
 * zero for every sweep below 2^34 (y holds the high half of sweep / 4), so tagged
 * counters never coincide with the Initialization or Acceptance addresses it uses.
 */
enum class PhiloxTag : unsigned int {
    DenseAcceptance = 1u << 24,           ///< {sweep, tag | group, thread, replica}
    DenseSelection = 2u << 24,            ///< {sweep, tag, 0, replica}
    DenseAcceptanceSweepMajor = 3u << 24  ///< {sweep / values_per_block, tag | k, thread, replica}
};

/**
 * @brief Evaluate one Philox4x32-10 block for the counter {x, y, z, w}.
 *
 * Calls the cuRAND bijection directly, skipping curand_init's skipahead
 * arithmetic.  The four 32-bit outputs are independent uniform words.
 */
__device__ __forceinline__ uint4 philox4_block(uint64_t seed, unsigned int x, unsigned int y,
                                               unsigned int z, unsigned int w) {
    const uint2 key =
        make_uint2(static_cast<unsigned int>(seed), static_cast<unsigned int>(seed >> 32));
    return curand_Philox4x32_10(make_uint4(x, y, z, w), key);
}

/// Map a 32-bit word to (0, 1] with cuRAND's float formula.
__device__ __forceinline__ float philox_word_to_uniform(unsigned int x) {
    return static_cast<float>(x) * CURAND_2POW32_INV + (CURAND_2POW32_INV / 2.0f);
}

/// Map two 32-bit words to (0, 1] with cuRAND's 53-bit double formula.
__device__ __forceinline__ double philox_words_to_uniform_double(unsigned int x, unsigned int y) {
    const unsigned long long z =
        static_cast<unsigned long long>(x) ^ (static_cast<unsigned long long>(y) << (53 - 32));
    return static_cast<double>(z) * CURAND_2POW53_INV_DOUBLE + (CURAND_2POW53_INV_DOUBLE / 2.0);
}

/// Uniform values produced by one Philox block: 4 floats or 2 doubles.
template <typename FloatT>
inline constexpr int kPhiloxValuesPerBlock = std::is_same_v<FloatT, double> ? 2 : 4;

/**
 * @brief Return -ln(u) for the @p j-th uniform value of a Philox block.
 *
 * @p j must be below kPhiloxValuesPerBlock<FloatT>.  Callers use constant
 * @p j values so the selection folds away at compile time.
 */
template <typename FloatT>
__device__ __forceinline__ FloatT philox_neg_log(const uint4& block, int j) {
    if constexpr (std::is_same_v<FloatT, double>) {
        const double u = (j == 0) ? philox_words_to_uniform_double(block.x, block.y)
                                  : philox_words_to_uniform_double(block.z, block.w);
        return -log(u);
    } else {
        const unsigned int word = (j == 0)   ? block.x
                                  : (j == 1) ? block.y
                                  : (j == 2) ? block.z
                                             : block.w;
        return -__logf(philox_word_to_uniform(word));
    }
}

/**
 * @brief Draw an index uniformly from [0, total) with a 32-bit multiply-high.
 *
 * The bias is at most total / 2^32, smaller than truncating a 24-bit float.
 */
__device__ __forceinline__ int philox_uniform_index(unsigned int word, int total) {
    return static_cast<int>(
        (static_cast<unsigned long long>(word) * static_cast<unsigned long long>(total)) >> 32);
}

}  // namespace digitalannealer
