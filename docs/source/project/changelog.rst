Changelog
=========

0.2.0
-------------------

- Dense DA: register-resident update kernel selected by problem size, with a
  generic global-memory kernel for larger problems.
- Dense PT: reads are batched, and register-resident sizes run every sweep and
  exchange step in one cooperative kernel launch.
- Sparse DA/PT: spins and ΔE stay in global memory and candidates are selected
  with a block scan, so problem size is bounded only by VRAM.
- PT: the problem is uploaded once (``pt_dense_model`` / ``pt_sparse_model``)
  and shared by beta adaptation and sampling.
- Sparse: the backend CSR re-check is skipped for CSR built by the normalizer
  (``check_csr=False``).
- Normalization copies an already symmetric dense ``J`` instead of averaging it.
- Fix: PT beta schedules and reported energies are correct across reads.
- Fix: spin initialization and acceptance draws use separate RNG streams.
- Build: the CUDA build is portable across host compilers and GPUs.

0.1.0
-------------------

- Initial release.
- DASampler with dense and sparse GPU backends.
- PTDASampler with parallel tempering and replica exchange.
- QUBO ↔ Ising conversion utilities.
- CPU fallback for development/testing without a GPU.
