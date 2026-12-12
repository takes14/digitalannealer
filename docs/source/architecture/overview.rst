Architecture Overview
=====================

This section summarises the high-level architecture of the Digital Annealer
library.  For the full design documents see the source-tree files listed below.
The research background papers used for this implementation are listed in
:doc:`/project/references`.

System Structure
----------------

The system follows a **Core Engine + Python Binding** split:

1. **Python Frontend** — validates and normalises user input
   (``digitalannealer.utils``), builds the annealing schedule, and returns
   ``dimod.SampleSet`` results.
2. **PyBind11 Bindings** — convert Python/NumPy objects to C++ types and
   release the GIL so the GPU work can proceed without blocking the
   interpreter.
3. **C++ Engine** — orchestrates the annealing schedule, manages device
   memory, and launches CUDA kernels.
4. **CUDA Kernels** — execute spin updates, parallel trial selection,
   dynamic offset adjustment, and replica exchange entirely on the GPU.

Execution Model
---------------

The host builds a geometric ``beta`` schedule once per ``sample_ising``
call, uploads it to VRAM, and launches a **single monolithic kernel** for
the full ``num_sweeps`` loop.  There are no per-sweep kernel launches from
Python.  Parallel Tempering is orchestrated by the C++ engine instead (see
below).

Parallel Tempering
------------------

Parallel Tempering runs multiple replicas at different inverse temperatures.
Replica exchange uses **zero-copy swaps** via an index map — spin buffers
are never moved.  Exchange decisions are made on the GPU: dense PT with
register-resident sizes runs every sweep and exchange step in one cooperative
launch, and other paths launch one DA update plus one exchange kernel per
``exchange_interval`` sweeps from the C++ engine.

Dense vs Sparse Kernels
-----------------------

- **Dense** — full :math:`N \times N` interaction matrix; best for
  fully-connected or near-fully-connected graphs.
- **Sparse** — CSR format with spins and :math:`\Delta E` in global
  memory; a flip updates only the flipped spin's neighbours, so memory grows
  with :math:`N + \mathrm{nnz}` instead of :math:`N^2`.  Efficient for large
  graphs where the number of interactions is much smaller than :math:`N^2`.

Reference Documents
-------------------

The following design documents are maintained alongside this documentation:

- :doc:`basic_design_document` — high-level architecture
- :doc:`detailed_design_document` — component-level design
- :doc:`requirements_definition_document` — requirements and scope
