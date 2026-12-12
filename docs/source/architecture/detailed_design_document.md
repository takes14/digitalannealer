# Detailed Design Document (DDD)

**Project Name:** `digitalannealer`  
**Document Scope:** `digitalannealer/` and `src/`

## 1. End-to-End Architecture (Current)

The project is a Python API + PyBind11 + C++/CUDA backend stack:

1. **Python samplers** (`digitalannealer/samplers/*.py`) validate input, normalize data layout, build schedules, optionally adapt PT betas, and call the C++ extension.
2. **PyBind11 bindings** (`src/bindings/main.cpp`) perform shape/CSR checks, dtype-based template dispatch (`float32`/`float64`), allocate output arrays, release the GIL, and invoke engine entry points.
3. **C++ engines** (`src/engine/*.cu`) manage VRAM pre-checks, memory-pool allocations, async copies, kernel launch sequencing, and host-side finalization.
4. **CUDA kernels** (`src/kernels/*.cu`) perform spin initialization, ΔE setup, annealing updates, PT exchanges, and energy calculations.

---

## 2. Python Layer Responsibilities

## 2.1 Input validation and normalization

- `BaseSampler._validate_and_prepare_inputs()` uses:
    - `validate_ising_input()` for structural/value checks.
    - `validate_dtype()` (supports `np.float32` and `np.float64`).
    - per-call seed resolution.
- Normalization utilities:
    - `normalize_ising_to_dense()` returns dense symmetric `h`, `J`, and `var_labels`. An array `J` that is already symmetric (for example from `qubo_to_ising`) is copied rather than averaged again.
    - `normalize_ising_to_sparse()` returns `h`, CSR (`row_offsets`, `col_indices`, `values`), and `var_labels`. Its CSR satisfies every invariant in 3.2 and holds at most `2**31 - 1` entries (`ValueError` otherwise), so the samplers pass `check_csr=False` to the backend.
- CSR-specific Python validation helper exists (`validate_csr_structure`) for CSR built outside the normalizer; it applies the same checks and messages as the bindings (3.2) and also runs without the extension.

## 2.2 DA schedule construction

- `DASampler.sample_ising()` builds a **geometric** beta schedule:
    - `beta_schedule = np.geomspace(beta_min, beta_max, num_sweeps, dtype=dtype)`.
- Dense vs sparse backend is selected by the `sparse` boolean argument (no automatic mode switching in Python).

## 2.3 PT schedule construction and optional adaptation

- `PTDASampler.sample_ising()` builds initial replica betas with:
    - `betas = np.linspace(beta_min, beta_max, num_replicas, dtype=dtype)`.
- With the extension available, the problem is validated and uploaded once as a GPU-resident model (`pt_dense_model` / `pt_sparse_model`, see 4.3). If `adapt_betas=True` and `num_replicas > 2`, every adaptation round calls `model.exchange_stats(...)`, then the main run calls `model.sample(...)` on the same model. The sampler calls `model.release()` in a `finally` block, so a failed run frees the model's GPU memory before the exception reaches the caller instead of when its traceback is dropped.
- Without the extension, adaptation and sampling both run on the CPU on a dense model (sparse mode included).
- Adaptation updates run in linear-β space, scaling each pair gap by acceptance/mean-acceptance (`p_m/c` style) and then renormalizing deltas so the endpoints stay fixed (`beta_min`/`beta_max`).

## 2.4 Backend invocation contract

- Python passes backend kwargs through `_build_backend_kwargs()`:
    - `seed=None` is converted to backend sentinel `-1`.
    - scalar values are coerced to backend dtype.
- On successful backend run, samplers return a `dimod.SampleSet` (SPIN vartype) with metadata (`dtype`; PT also includes `betas`, `beta_adaptation_used`, and optional `beta_adaptation_history`).
- If `_core` cannot be imported, CPU fallback implementations are used for development/testing.

---

## 3. Binding Layer (`src/bindings/main.cpp`)

## 3.1 Dense validation and dispatch

- Dense calls validate:
    - `h` is 1D,
    - `J` is 2D,
    - `J.shape == (n_spins, n_spins)`.
- Template dispatch uses `h.dtype()`:
    - `double` path when `h` is float64,
    - otherwise float32 path.

## 3.2 Sparse CSR validation

Before sparse GPU entry, bindings enforce:

- `row_offsets[0] == 0`,
- `row_offsets[n_spins] == nnz`, monotonic row offsets,
- column index bounds,
- no diagonal entries,
- no duplicate columns per row,
- strict symmetry: every `(i,j,v)` must have `(j,i,v)` with equal `v`.

This is a hard precondition for sparse kernel correctness. `da_sample_ising_sparse` and `pt_sparse_model` accept `check_csr=False` to skip this O(nnz) pass for CSR built by `normalize_ising_to_sparse`, which already guarantees it; the shape checks always run. The one-shot PT entry points always check.

## 3.3 Exposed backend API

Bindings export:

- `da_sample_ising`, `da_sample_ising_sparse`,
- `pt_dense_model`, `pt_sparse_model`: upload a PT model once and return a handle (`PtDenseModelFloat32/64`, `PtSparseModelFloat32/64`) with `sample(...)`, `exchange_stats(...)` and `release()` (frees the device buffers at once; later calls raise `RuntimeError`, and a call already running on another thread keeps the buffers until it returns),
- `pt_sample_ising`, `pt_sample_ising_sparse`, `pt_exchange_stats`, `pt_exchange_stats_sparse`: one-shot calls that build a model for that call only,
- `check_vram_dense_da` (dense DA estimator check only; shares `checkedDenseDAPoolBytes` with `da_sample_gpu`).

All heavy calls run under `py::gil_scoped_release`.

---

## 4. Engine Data Flow and Launch Model

## 4.1 DA dense engine (`da_sample_gpu`)

Per call:

1. Cache device properties.
2. Select dense strategy (`selectDenseDAStrategy`): pool size estimate.
3. Apply alignment overhead (`addPoolAlignmentOverhead`) and validate VRAM (`validateAvailableVram`).
4. Allocate a single `DeviceMemoryPool`.
5. Async-copy `h`, `J`, `beta_schedule` to device.
6. Initialize spins (`initSpinsKernel`, Philox).
7. Compute initial `delta_e` (`launchInitialDeltaE`).
8. Launch **one** dense update (`launchDenseUpdate`) for the full DA schedule (`num_sweeps`); `makeDenseKernelLaunchConfig` picks the register-resident or generic kernel (section 5.2).
9. Compute final energies (`launchDenseEnergy`).
10. Async-copy samples/energies back, then one stream sync.

## 4.2 DA sparse engine (`da_sample_sparse_gpu`)

Flow mirrors dense DA but uses CSR arrays and sparse kernels:

- needs no shared-memory check: spins and `delta_e` stay in global memory, so only VRAM bounds N,
- launches **one** `daUpdateSparseKernel` (via `launchSparseUpdate`, block size from `sparseUpdateThreads`) over full `num_sweeps`,
- computes energies with `computeEnergySparseKernel`.

## 4.3 PT engines (`pt_sample_gpu`, `pt_sample_sparse_gpu`)

`PtDenseModel` (`h`, `J`) and `PtSparseModel` (`h` and CSR) hold the problem on the device in their own pool, checked against free VRAM when built. Every engine entry point has an overload that takes a model; the host-pointer overloads build a model for the call. Run pools below therefore hold only run and replica state.

### Dense (`runDensePT`, shared by `pt_sample_gpu` and `pt_exchange_stats_gpu`)

1. Choose the launch mode and batch size B:
    - `preferPersistentDensePT(reg_k, exchange_interval)` decides whether Auto tries the persistent kernel: always for register-resident K < 16, and for K = 16 (float) only while `exchange_interval ≤ 10`. That variant spills under the 64-register cap and its sweep costs ~7% more; on an A800 per-round launches win from about 10 sweeps per round.
    - `densePTPersistentMaxBatches` returns how many reads of `num_replicas` blocks can be co-resident (occupancy × SMs). It returns 0 in four cases: the generic kernel; no cooperative-launch support; kernel code generated for compute capability < 6.0 (no grid sync); and a read whose exchange RNG states and map exceed the 32 KB dynamic shared-memory budget (about 630 replicas).
    - B = min(`num_reads`, 65535 (grid y), reads that fit in VRAM, persistent capacity). On the per-round path the persistent capacity is replaced by `maxRoundBatchReads`: 8 replica slots per SM. Beyond that every SM already has blocks queued, so a larger B would only hold more VRAM. `estimateVramDensePT(n, R, EI, B)` counts the shared model buffers once and the replica state B times. If one read does not fit, the existing "insufficient GPU memory" error is raised.
2. Allocate one run pool: shared run buffers (`betas`, `d_pt_schedule`), then `[B × R]` replica state (`spins`, `delta_e`, `energies`, `offsets`, 2× `energy_exchange`, `replica_map`, exchange RNG), plus per-read seeds.
3. For each batch of B reads (read b owns replica slots `[b·R, (b+1)·R)`):
    - upload per-read seeds (`generate_pt_actual_seed` / `generate_pt_exchange_seed` of the read index),
    - seed exchange RNG state t of read b with `curand_init(seed_b, t, 0)`, reset each map to identity, initialize spins per read seed, compute initial `delta_e` and energies over all B·R slots, zero offsets,
    - **persistent**: one `launchDensePTPersistent` runs all `num_sweeps` (section 5.2),
    - **per-round** (otherwise, or if the cooperative launch is refused): `launchDenseUpdate(..., num_batches = B)` for `min(exchange_interval, remaining)` sweeps, then `launchPtExchangeRound` for all B reads. The schedule is re-uploaded whenever the round length changes,
    - sampling: recompute energies from the final spins, sync, then copy each read's lowest-energy replica.
4. Random streams are keyed by (read seed, read-local physical index), so every read returns the same sample whatever B or the launch mode.

### Sparse (`runSparsePT`, shared by `pt_sample_sparse_gpu` and `pt_exchange_stats_sparse_gpu`)

Host-orchestrated in rounds, one read at a time:

1. Allocate replica state buffers (`spins`, `delta_e`, `energies`, `replica_map`, RNG states, `d_pt_schedule`, persistent `d_offsets`).
2. Track the round length the device schedule `d_pt_schedule` is laid out for. The update kernel reads it as `betas[temp_idx * sweeps_this_round + s]`, so the constant per-replica block (shape `[num_replicas * sweeps_this_round]`) is uploaded before any round whose length differs from the current layout: the first round, a shorter final round, and the first round of the next read.
3. For each read:
    - initialize exchange RNG states,
    - reset `replica_map` to identity,
    - initialize spins and initial `delta_e`,
    - compute initial energies once,
    - zero persistent offsets.
4. While `sweeps_done < num_sweeps`:
    - run DA update kernel for `sweeps_this_round = min(exchange_interval, remaining)`,
    - attempt exchanges (`launchPtExchangeRound`: even parity then odd parity) if more sweeps remain.
5. End of read (GPU path): recompute every replica energy from its final spins (the incrementally tracked values accumulate rounding error), sync, copy replica energies to host, pick lowest-energy replica, copy only that sample to output. CPU fallback PT returns the final coldest-replica state.

## 4.4 PT exchange statistics engines

`pt_exchange_stats_gpu` (dense, batched as in 4.3) and `pt_exchange_stats_sparse_gpu` (sparse, as in 4.3) run the same PT rounds as sampling and collect per-pair attempt/accept counts on device instead of selecting samples.

- Warmup exchange cycles are skipped from counting (`computeAdaptWarmupExchangeCycles`).
- Final output is acceptance rate per adjacent pair: `accepts / attempts`.

---

## 5. Kernel-Level Algorithm Details

## 5.1 Common initialization kernels

- `initRngStates`: initializes small per-replica `curandState` arrays (sparse PT exchange RNG). Dense PT seeds each read's exchange states with `launchInitExchangeRngStates`.
- `initSpinsBatchedKernel` (via `launchInitSpinsBatched`): `initSpinsKernel` for reads batched along grid y, one seed per read.
- `initSpinsKernel`: stateless Philox-based spin initialization (`±1`).
- `computeInitialDeltaEKernel` (via `launchInitialDeltaE`): one warp per row reads `J[i][·]` contiguously and reduces with shuffles, looping over replicas so the row is reused from cache.
- `computeEnergyKernel` (via `launchDenseEnergy`): one block per replica, one warp per row over the upper triangle, reduced in a fixed order (deterministic).

## 5.2 Dense DA update (`launchDenseUpdate`)

- Grid mapping: one block per temperature index (`blockIdx.x`); thread `tid` owns spins `i = tid + k * blockDim.x`.
- Two kernels implement the same transition:
    - **`daUpdateDenseRegKernel<FloatT, K>`** (N ≤ K_max × 1024; K_max = 16 for float, 8 for double): ΔE, spin signs (a bitmask), the dynamic offset and the running energy live in registers. `selectDenseRegK` prefers blocks of at most 256 threads with K ≤ 4 (float) / 2 (double), otherwise the smallest K that fits 1024 threads.
    - **`daUpdateDenseKernel<FloatT>`** (larger N): spins + `delta_e` in global memory. A shared-memory-resident layout would need at least 5 bytes per spin, which exceeds the 48 KB per-block limit at every size that reaches this kernel.
- Per sweep:
    1. Compute candidates where `delta_e - offset <= -log(r)/beta` (`r` from stateless Philox; one Philox block serves 4 float / 2 double draws).
    2. Block exclusive scan of per-thread candidate counts with a single barrier (warp shuffles; every warp rescans the warp totals).
    3. If candidates exist, select one uniformly: `target = floor(x * total / 2^32)` with `x` a Philox word in a separate selection stream (precomputed by thread 0 one sweep ahead). The thread whose prefix range contains `target` locates its candidate (register bitmask, or a replay of its own draws in the generic kernel) and flips it.
    4. After a second barrier, every thread:
        - resets offset to 0,
        - updates running energy when tracking is enabled,
        - applies the differential `delta_e` update from row `J[selected]`.
    5. If no flip, increase offset by `offset_delta` (the sweep costs one barrier).
- No RNG state is stored; candidate enumeration order does not affect the uniform choice, so the transition probabilities equal the parallel-trial DA of Aramon et al. (2019).
- Optional PT-specific state:
    - `replica_map` maps temperature slot to read-local physical replica,
    - `sweep_offset` preserves Philox counter continuity across relaunches,
    - `offsets` persists dynamic offsets across relaunches,
    - `energies` tracks running energies incrementally,
    - `read_seeds` gives each read batched along grid y its own seed (block `(t, b)` uses replica slots of read b).
- **Persistent PT variant** (`daUpdateDenseRegKernel<FloatT, K, true>`, `launchDensePTPersistent`, cooperative launch):
    - Block `(p, b)` is physical replica p of read b for the whole run, so ΔE, spins, offset and energy stay in registers.
    - Every `exchange_interval` sweeps: thread 0 publishes the energy to `energy_exchange[step & 1]` (two halves, because a block may publish step s + 1 while a slower one still reads step s). Then comes one `grid.sync()`. Warp 0 of **every** block then replays the read's exchange step on its own shared-memory copy of the replica map and exchange RNG states. All copies see the same inputs, so they reach the same map, and the block reads its new β from it. Block 0 of each read counts statistics and writes the map and RNG states back at the end.
    - Moving temperatures rather than replica state is the same permutation as the per-round path's map, and each replica's state, random streams and β are unchanged. Both paths therefore produce bit-identical samples, energies and statistics. `PTEngineTest.PersistentMatchesMultiLaunch` checks samples and energies for every K; `PTEngineTest.ExchangeStatsMatchAcrossLaunchModes` checks statistics at K = 1.

## 5.3 Sparse DA update (`daUpdateSparseKernel`)

- Spins and `delta_e` stay in global memory; thread `tid` owns spins `i = tid + k * blockDim.x` (coalesced reads).
- Per sweep it runs the dense generic kernel's steps 1–3 with the same helpers (`da_sweep_common.cuh`): Philox acceptance draws addressed by (sweep, element group, thread, replica), a single-barrier block scan of candidate counts, and a uniform choice by the `DenseSelection` word; the owning thread replays its draws to locate and flip the candidate.
- The differential update visits only the CSR row of the selected spin (threads stride over its neighbours) with the same update term as dense mode. Neighbours belong to other threads, so an accepted sweep ends with a third barrier before the next count (a rejected sweep costs one).
- Hence the transition probabilities equal the parallel-trial DA of Aramon et al. (2019), and from the same state, seed and block size the sparse kernel flips the same spins as the dense generic kernel (`DAEngineTest.SparseUpdateMatchesDenseGenericKernel` checks bit-identical spins, ΔE, energies and offsets).
- Same PT extension points as dense (`replica_map`, `sweep_offset`, persistent `offsets`, incremental `energies`).

## 5.4 PT exchange step (`ptExchangePair`, `launchPtExchangeRound`)

- Uses `replica_map` indirection (zero-copy exchange).
- For adjacent pair `(k, k+1)` (`ptExchangePair`, shared by every exchange path):
    - physical replicas `r1=replica_map[k]`, `r2=replica_map[k+1]`,
    - acceptance with `delta=(beta[k+1]-beta[k])*(E[r1]-E[r2])`,
    - accept if `delta <= 0` or by an equivalent log-domain test `log(u) <= -delta` (`u∈(0,1]`, from the RNG state of slot k), i.e. Metropolis `min(1, exp(-delta))`.
- One exchange step (`ptExchangeStep`) handles all even pairs, synchronizes, then handles all odd pairs against the updated map. `launchPtExchangeRound` runs it with one block per read; the persistent kernel runs it on warp 0.
- Accepting exchange swaps only `replica_map` entries.
- Stats arrays (`attempt_counts`, `accept_counts`) are optional and used during adaptation stat collection; they are summed over reads with atomics.

## 5.5 Parallelism mapping

- **Replica/Read axis**: `blockIdx.x` (dense PT: replica within a read, with reads batched along `blockIdx.y`).
- **Spin axis inside replica**: `threadIdx.x` with strided loops.
- **Time axis**:
    - DA: inside one kernel launch.
    - Dense PT (persistent): inside one cooperative launch, with a grid barrier per exchange step.
    - PT otherwise: partitioned into host-controlled rounds of up to `exchange_interval` sweeps.

---

## 6. Dense/Sparse Handling and Limits

- Python chooses dense vs sparse via `sparse` argument.
- Dense kernels auto-select the register-resident kernel by problem size (`selectDenseRegK`); larger problems use the generic global-memory kernel. `launchDenseUpdate` rejects a block size that is not a multiple of 32 in [32, 1024] or a register K that does not cover N.
- Sparse kernels keep per-spin state in global memory, so the problem size is bounded only by VRAM (`estimateVramSparseDA/PT`). Block size comes from `sparseUpdateThreads`; `launchSparseUpdate` rejects one that is not a multiple of 32 in [32, 1024].
    - There is **no automatic GPU dense fallback** when sparse mode runs out of VRAM.
- Sparse CSR input must satisfy strict symmetry and structural invariants at binding boundary.

---

## 7. Memory, Streams, Seeds, and Error Handling

## 7.1 Device memory strategy

- `DeviceMemoryPool`: one contiguous `cudaMalloc`, sub-allocations aligned to 256 bytes.
- VRAM estimators in `memory_strategy.h`:
    - `estimateVramDenseDA`, `estimateVramSparseDA`,
    - `estimateVramDensePT`, `estimateVramSparsePT`.
- Alignment overhead is added conservatively with per-mode allocation-count constants.
- Safety check uses `kVramSafetyMargin = 0.9` against free VRAM.

## 7.2 Stream model

- Engines use one RAII `CudaStream` per call.
- H2D copies, kernel launches, and D2H copies are issued asynchronously on that stream and execute in stream order.
- A single `cudaStreamSynchronize` is used at completion boundaries.

## 7.3 RNG seed handling

- `resolve_seed(seed)`:
    - non-negative seed: deterministic,
    - negative seed: high-resolution time entropy.
- PT per-read seeds:
    - `generate_pt_actual_seed(seed, read, ...)`,
    - `generate_pt_exchange_seed(seed, read, ...)`.
- Dense and sparse update kernels draw the selection from the `actual_seed` Philox key under a separate counter tag (`PhiloxTag::DenseSelection`).

## 7.4 CUDA error propagation

- `CUDA_CHECK(...)` wraps API calls and throws `std::runtime_error` on failure.
- `CUDA_CHECK_LAST_ERROR()` validates kernel launch/runtime status.
- `getCudaMemInfoChecked()` clears stale async errors before `cudaMemGetInfo`.

---

## 8. Current Module Map

| Layer                   | Files                                                                              | Current responsibility                                                                                                    |
| ----------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Python samplers         | `digitalannealer/samplers/da_sampler.py`, `ptda_sampler.py`, `base_sampler.py`     | User API, validation invocation, schedule construction, beta adaptation orchestration, backend call, SampleSet packaging  |
| Python model/validation | `digitalannealer/models/converters.py`, `digitalannealer/utils/*.py`               | QUBO/Ising conversion, dense/CSR normalization, dtype/input checks, CSR validation, CPU fallback energy utilities         |
| Bindings                | `src/bindings/main.cpp`                                                            | Array-shape/CSR validation, dtype dispatch, GIL release, Python ↔ C++ bridge                                              |
| Engines                 | `src/engine/da_engine.cu`, `pt_engine.cu`, `memory_strategy.h`, `seed_constants.h` | Memory planning, stream/memory orchestration, schedule upload policy, launch sequencing, host-side best-replica selection |
| Kernels                 | `src/kernels/da_update_dense.cu`, `da_update_sparse.cu`, `da_sweep_common.cuh`, `pt_exchange.cu` | Spin init, ΔE init, annealing updates, exchange, energy kernels                                                           |
| C++ utils               | `src/utils/*.cuh`                                                                  | CUDA checks, stream RAII, device pool, cached device props, launch helper declarations, Philox helper                     |
