# VULCAN3 notes

What is true about the solver (package `vulcan3`, folder `VULCAN-JAX`) and why, by
topic. A run is recorded by its result and its name; git history is the log. Open work
is in `todo.md`; retrieval-side studies are in vulcan-retrieval's `notes.md`.
[M] measured, [E] estimated, [I] inferred. Upstream citations (`op.py:NNN`,
`build_atm.py:NNN`) are the pinned clone exoclime@80f75b9 in
`VULCAN_Project/.oracles/vulcan2_ncho`, or vm_branch@84d010d where marked. A study
name in parentheses is the entry of that name here or in vulcan-retrieval's notes.

## Current state

- 0.21.0 (on `main`, not released): 0.20.0 with these breaking changes. A config file states every key (`load_config`
  refuses one that omits a key, and a derived key set to null), the new `use_atom_conservation` and `atom_reservoirs`
  included; `diff_esc` acts without `use_topflux` (C38); a reverse rate whose K_eq underflows is refused; a network needs its `NASA9/` folder beside it;
  `audit_adjoint_scope` and `runstate_from_store` take the run's config; `kzz_profile_jax` needs the parameters its
  profile reads. Layers with a pinned species are repaired, and the element budget judges columns with pins or
  condensation ("Stage repair and element budget"); this moves K2-18b and Jupiter. Surface pins are held inside the step (C39), which moves Earth. 0.20.0 (`eb13008`, tag `v0.20.0`, on TestPyPI): 0.19.0 plus the seed functions taking the run config,
  `sequestered_frac` in place of `O_sequestered_frac`, the bottom-up equilibrium seed and the C35 boundary rows. 0.19.0
  (`32c6a95`, tag `v0.19.0`): the public names the consumers import, the step-control and electron-balance fixes and
  the open-column refusal. Tags `v0.17.0`, `v0.18.0` (`760d96c`, the rename plus the W39b baseline merge),
  `w39b-baseline-v2`. Releases before 0.18.0 were `vulcan-jax`. Releases are on TestPyPI, not on PyPI [I].
- vulcan-forward and vulcan-retrieval floor `vulcan3>=0.21.0`; jwst-transit-authority floors 0.19.0 and pins its own
  commit. The eight private aliases 0.19.0 kept for consumers released on 0.18.0 are gone in 0.20.0. Production: vulcan-retrieval's WASP-39b on NAS GH200s (2025 SNCHO file, ni 93; v5
  ran the 2021 file, ni 89; `ffi`, grouped RHS).
- Step-count gates (`tests/test_step_count_gates.py`, full tier): HD189 1495, HD209 1206, W39b 1084 on x86-64 and
  on arm64 [M] ("Parity ledger", below table A). HD189_vulcan3 is not in that test: with `hybrid_central_steps` 6000
  (why: "Differences from VULCAN master") it certifies at 6516 steps, longdy 0.059, flip at 2047; 10000 gives the same
  run bit for bit [M, daw, one core each, `03810b1`]. HD209, W39b and HD189_vulcan3 give the same counts at `14cc0de`,
  and HD189 at `97a26ed` [M, daw, one core each].
- `oracle.yml` is `workflow_dispatch` only; last green dispatch at `eb13008` (the oracle job 10 min, each step-count job under 14, the three full-tier
  shards 29-53 min) [M]. At `ff73d93` the runner's step counts were HD189 1580 / 1495, HD209 1211 / 1206, W39b 1082 / 1084. At `ae17ec8` the full tier
  with the pinned clone gives 518 passed, 38 skipped on daw (x86-64, CPU) and 519 passed, 37 skipped on arm64 [M]; every
  skip is a GPU or arm64 case on daw and a CUDA case on arm64.
- Normal tier at `14cc0de`: 747 passed, 106 skipped on daw (x86-64, CPU, six workers, about 6 min) [M], two of them
  in a rerun: with `TMPDIR` inside the repo, the two tests that need a folder with no git checkout fail.
- Oracle clones (revisions in `tests/science_sources.yaml`, path in the header above) are clean on daw with `core.fileMode false`.
- Fixtures: the tracked `FIXTURES.json` is the arm64 manifest of a laptop rebuild at the C30 code (each record
  names its commit); its recorded config hashes differ from the current configs (todo.md). daw's `tests/data` is an
  x86-64 rebuild at `d771ac5`, whose recorded config hashes differ from the current configs by the two live-plot keys,
  the two atom-conservation keys, comments, and HD209's emptied `diff_esc` list (inert there, C38); `--all` and `--verify` use the
  gitignored `FIXTURES.x86_64.json` there. Against the previous daw rebuild (`331ed75`) the photo fixtures are bitwise
  equal, and over mixing ratios above 1e-12 the W39b adjoint state moved at most 2.6e-7 dex, the HD209 state 1.3e-5 dex
  (1206 steps) and the HD189 adjoint state 0.065 dex [M]. A manifest record names the run that made that file, so
  `--all` over present files changes no record and checks each. `--verify` and `--all` never compare a record's config
  hashes with the current configs (provenance only).
- Run folders named below as `scratch/<name>/` or `output/<name>/` and no longer in place are in
  `scratch/_archive/scratch_archive.tar.zst` on daw (`archive_manifest.txt` beside it lists the files), or were on the
  laptop.

## Cleanup proofs

Baselines for a cleanup go under `scratch/` (gitignored). Lowered-program hashes (HLO) are stable across
processes and hash seeds [M], on HD189, HD189_vulcan3, a condensation column, the same with `fix_species`, and `ffi` with the
grouped RHS. The setup state differs at the last bit between 4 and 6 CPUs in the process's affinity [M], so a bitwise
comparison needs the same CPU count on both sides. Swapping the operands of a comparison moves HLO, which is why the Yoda rule
stays off [M]. Ruff's unnecessary-lambda fix would have removed fresh-trace closures (`ini_abun._seed_controls`, some tests).

Refusing `ffi` reverse mode removes its transpose from every `ffi` program: the lowered text changes, the optimised CPU program of `runner` is equal once instruction names are stripped, and a 30-step carry is bitwise [M]. On a GH200 the rebuilt kernel loads and the kernel test job passes at `05db2db` (34 passed, 14 skipped, after a rebuild of the node's stale `tests/data`) [M].
Inlining `body_fn`'s helpers at the same point in the step leaves the lowered text equal, so the tracing order is what HLO sees [M].

mypy is a pre-commit hook and a CI step, at zero: the config names the five unannotated JAX functions it cannot type (13 calls), and each `type: ignore` says why.

## Efficiency program

GH200 rows are the v2 production shape (W39b SNCHO, nz 62, ni 89); other rows name their host. Batched runs are not
bitwise equal to solo runs (maintainer decision); the parity gates are solo runs and every change kept them. How far apart [M, GH200, 20 warm W39b
survey jobs, vulcan-retrieval notes "Pipeline speed"]: a change of carry width moves step counts and the converged
column as much as a pure roundoff patch of the step (4-5 of 20 counts equal, median 2% in some cell, no certificate
flips); the same width twice is bitwise.

| Mechanism | Default | Results | Measured gain |
|---|---|---|---|
| `fast` solver: `solver.py` scans in `lax.custom_linear_solve`; tangent `A dx = db - dA x` on the primal factors | on | primal bitwise vs `reference`; tangent 1.4e-9..1.3e-6 vs AD through LU | one step's jvp 1.8x (CPU) |
| `ffi` solver: C++ / CUDA block-Thomas through XLA FFI | opt-in; production GH200 | roundoff, residual-matched; gates kept; reverse mode unsupported | GPU rows below |
| Gauss-Jordan factor + reciprocal-pivot solve, `d992314` (the LU fallback is removed: CUDA `ffi` takes ni <= 96, else `fast`) | on under `ffi` | layer 0 bitwise, same permutation; dlogL median 9e-8 | 1.24x per step, 75.2 -> 60.7 ms/iter at 396 lanes |
| REDUX pivot search, `bt_div_by_rcp`, cp.async solve loader, `a5b1215` | on under `ffi` (sm_80+) | bitwise | factor 29.1 -> 23.1 ms, solve 5.3 -> 4.6 ms at 792 lanes; pass 1 343.8 -> 300.6 s |
| Solve guard: divide when a layer's pivot leaves [2^-1000, 2^1000], `2e947dc` | on under `ffi`; kept at its cost (the maintainer decided) | bitwise vs `bd97791` at 792 lanes (lu, perm, x, xs; W39b ni 89 and random blocks; NAS jobs; the A/B script `tools/ab_cuda_solve.py` is in git at `770af2e`); a 2^-1030 pivot solves exactly (old kernel: nan, inf) [M] | solve +6.6% W39b (11.14 -> 11.87 ms), +8.1% random (4.52 -> 4.88 ms), two jobs within 0.1 ms [M]; ~1% of a v4 batch [E]. The trees also differ by `2216219` (NB 4 variant removed; NB 3 registers 76/79 -> 80/80, no spills) |
| One shared buffer per kernel, `a6e8498` (`VULCAN3_BT_BUFFERS`) | chosen per call | bitwise | shared memory at ni 89 127.7 -> 64.4 kB, so 3 blocks/SM on GH200; daw factor 1.22x, solve 1.83x lanes/ms |
| Solve substitution vector in registers, `0261b4a` | on under `ffi` | bitwise | daw primal lane-step 1.11-1.48x, tangent solve 2.59-2.64x |
| 792 lanes (vulcan-retrieval `FFI_BLOCKS_PER_SM = 3`) | run config | n/a | ms/iter 264:25.8 396:40.0 528:49.7 792:67.2 1188:104.4; queue throughput 2.03x stock-396 |
| Column-layout analytical Jacobian (`chem_jac_entries`), `3154d6d` | always | vs the per-layer form vmapped (since deleted; the measurement stands) [M, CPU]: HD189 bitwise; W39b 39 of 1.19M entries 1 ulp apart, all <= 7e-19 of their layer's peak (same with an 8-lane vmap) | with the grouped RHS 58.9 -> 54.6 ms at 396 lanes |
| Grouped chemistry RHS (`VULCAN3_CHEM_RHS=grouped`), `3154d6d` | opt-in; production uses it | bitwise on GH200. CPU [M]: the RHS alone is bitwise vs codegen at the HD189 and W39b pre-loop states, solo and 8-lane vmap; HD189 solo + 8-lane vmap is pinned by `test_chem_rhs_codegen.py::test_grouped_rhs_is_bitwise_codegen` (passes on x86-64: daw, CI). On Apple Silicon (arm64 macOS) it is roundoff only, and the test bounds it there at 16 eps of the cell's gross rate (a 1e-13 relative error in the grouped RHS fails it) [M, `7856663`, jax 0.6.2]: grouped vs codegen is at most 3.3e-16 of the cell's gross rate (solo 1.8e-16; against each species' net peak 1.1e-15 on the perturbed lanes and 3.9e-2 at the unperturbed state, where the net cancels), and each is as close to the NumPy oracle. With `XLA_FLAGS=--xla_backend_optimization_level=0` grouped, codegen and the oracle are bitwise equal, so the compiler's optimisation is the whole difference. In the codegen it is FMA contraction: the oracle with the forward chain of each `v = forward - reverse` fused matches 9263 of 10350 codegen entries bit for bit (2705 unfused). That the grouped form's is FMA too is [I]: no one-chain pattern reproduces it (at most 4411). Full HD189 CLI runs there, grouped vs codegen (two codegen runs are bitwise equal in y, t and dt): 1495 steps and 37 delta rejections each, final t 4e-8 apart, abundances within 1.8e-6 above a mixing ratio of 1e-20 and 1.3e-2 below it, so not bitwise; the commit's CPU last-bit differences (1.3e-14 per cell, two 1e-12 tests) come from inside full runs and were not re-checked | as above (GH200, from the commit) |
| Freeze without whole-carry ring copies; photolysis cond spans the step, `309cca9` | on | bitwise except `budget_drift` (<= 4e-5 relative; no certification changed) | 75.0 -> 58.9 ms/iter at 396 lanes |
| y ring written after that cond (`body_fn(defer_ring=True)`), `dba59fd`: a cond returning the written ring made XLA:GPU build the scatter out of place and copy it back, two 18.8 GB passes per 528-lane tick | on (batched) | bitwise: CPU A/B (refill, compaction, wraparound, evolution, hybrid), GH200 at 528 and 132 lanes, a 4-batch v5 run (per-draw steps, nautilus points and log L) | v5 shape, GH200: 110.9 -> 90.4 ms/tick at 528 lanes, 35.9 -> 30.8 at 132; v5 warm batch 848 -> 768 s |
| Solo body reads the written y ring for the convergence lookback (`body_fn` without `defer_ring`): a read of the pre-write ring after the in-place write made XLA:CPU copy the (500, 150, 69) ring twice an iteration (optimized HLO) | solo runners (CLI, `runner`, `run_jvp`) | bitwise (same values); HD189 / HD209 / W39b-paper CLI runs bitwise (daw) | fresh HD189 CLI 74.2 -> 67.2 s, 1.10x (daw, one core, 3-run medians) |
| Tail compaction (`queue_compact`), `01f1558`, `d7021cb` | off (`queue_compact: []`) | bitwise per job in tests; the retry pass at width 320 is roundoff-level | pass 1 520 -> 344 s |
| Compacted tail loops run the main body, `eeb4873` | with compaction | bitwise (2376-job batch) | removes a 5.6 GB/tick ring copy at 264 lanes; with vulcan-retrieval's speed2 changes pass 1 344.0 -> 287.3 s |
| Matrix-free stage operator (`jax_ros2_step(matrix_free=True)`) | forward mode; reverse mode and the never-differentiated CLI chunk runner pass `False` | primal bitwise on x86-64 CPU, on arm64 for HD189 (arm64 W39b 2025 fixture under `jvp`: 1.1e-11..2.6e-9, the maintainer chose an arm64 bar of 1e-8); tangent within 8.5e-5 of dense; the chunk runner's dense operator is bitwise (the primal never runs it) | CPU gradient step 4.49x -> 1.58x the primal; GH200 1.21-1.27x; the VJP is 1.9-3.2x slower, hence off in reverse; tracing the matrix-free RHS jvp cost each CLI run 5.6 s (11.1 -> 5.5 s, daw) |
| Batched `while_loop` above `vmap(axis_name="lane")`, conds on a `psum` predicate | `run_batch`, `run_queue` | lanes bitwise independent of width; batch vs solo differs (HD189 1337 vs 1495 steps, composition 5.4e-5) | photolysis no longer runs on every lane each iteration (a vmapped `lax.cond` lowers to `select_n`) |
| `run_queue` lane refill | API | bitwise `run_batch` if `n_lanes >= n_jobs`; else 5.1e-13 photo off, 7.0e-4 on | see the lane-count row |
| `_QUEUE_STOP_FIELDS` (stop gradient of certificate-only lane fields) | on | bitwise | XLA:CPU temp 588 -> 330 MiB at 2 lanes |
| `run_jvp` direction axis | on | D=6 primal bitwise; stacked vs single 1.9e-16 | retrieval cold gradient 2.74x the primal at 132 lanes (op-count floor ~1.5x) |
| Atom projection on the Jacobian entry table (`chem.chem_jac_projected`): left-to-right chains per (atom, column), reservoir rows appended, one gather; replaces two dense einsums and a scatter-add. Zero atom counts and zero inverse counts stay in the chains, so a non-finite entry reaches the same reservoir cells as the dense product (`test_hd209_jacobian_projection_uses_same_reservoir_rows`) | with the projection | summation order only: gates kept on `fast` and `reference`; W39b short job y within 2.9e-5 of the dense form (`fast` vs `ffi` 6.2e-5); 512 perturbed W39b jobs all certify, one +1 accept (231092 -> 231093); HD189_vulcan3 ends at the hybrid phase-1 budget, 4280 steps, longdy 0.998, against 7801 certified with the dense form on the same tree [M, daw, one core] | daw RTX 6000 Ada `ffi`, 256 lanes: kernel time 239.0 -> 215.5 ms/tick (1.11x), peak 24.4 -> 22.4 GB; CPU HD189 CLI 65.1 -> 57.0 s (one run each) [M]; GH200, W39b survey spec, 528 lanes, warm, a-b-b-a, `fbd780a` -> `03810b1`: 90.2 -> 86.9 ms/tick (1.04x), peak 44.1 -> 42.1 GB [M] |
| Gather-table analytical Jacobian (`chem._jac_gather_tables`, `_left_to_right_sum_axis1`) | on | bitwise vs the old chunked scatter on every case measured (not a general identity) | assembly 2.3-2.5x, primal step 1.3x (CPU); GH200 primal 1.13x, gradient 1.03x; temp buffers halved |
| Jacobian powers only on the stoich >= 2 slots, a stoich-1 factor is y (`chem._jac_pow_tables`) | always | CPU bitwise: HD189 / HD209 / W39b-paper CLI runs (daw), the HD189 photo-off and W39b converged fixtures byte-identical (arm64), J with its jvp and vjp at 2%-zeroed cells, a 4-lane vmap and the step's jvp (daw); the J vjp's k-cotangent was 1 ulp off in <= 7 of 131850 entries at perturbed states; GPU unmeasured (not tracked, the maintainer decided) | Jacobian 4.4x (daw, HD189 converged, 7.54 -> 1.71 ms); with the chunk-runner change, fresh HD189 CLI 93.6 -> 74.2 s, 1.26x (daw, one core, 3-run medians) |
| Repair tridiagonal as rolled pivoted scans (`jax_step._tridiagonal_solve`, unroll 8) | on | LAPACK dgtsv to roundoff; bitwise on the gates | GH200 `ffi` gradient 343.0 -> 151.8 ms/step at 132 lanes |
| Photolysis depth and two-stream flux as one Pallas-Triton kernel (`photo_pallas`, 32 bins a program, one warp), the tangent from the XLA pair through `custom_jvp` | `ffi` on a CUDA device | roundoff vs the XLA pair (`tests/test_photo_pallas.py`, gpu; per column, over HD189 converged and a T-dependent cross-section case, solo, vmap and jvp): tau 4.4e-16, sflux 3.0e-16, aflux 2.8e-12, dflux_u 1.0e-8, k_arr 3.5e-13, aflux_change 1.5e-14, tangents equal but aflux_change; CPU branch lowers to the same program; gates kept on `fast` and `reference` [M, daw]. Reciprocal divides (`18476c3`; one `1/chi` for the down sweep's three divides, the flux unit as a product): the bars hold at the same values; against the column without them [M, daw, W39b]: 256 short jobs move y by 3.6e-5 with the same accepts, 512 perturbed jobs keep every step count, per-job max relative y median 4.7e-5, max 6.0e-4; repeat runs bitwise. In-place gate (`a80a284`): in a batch the kernel writes a lane's tau, sflux, aflux and dflux_u over the old ones (aliased), only if the lane takes photolysis this tick and the tick does not hold it, with `aflux_change` from per-bin maxima in the kernel and the k_arr photolysis and photoionization rows gated; the freeze passes those fields through, k_arr only without condensation. Gated form against the XLA path's `where` [M, daw]: the same bars, lanes that do not take bitwise, tangents equal, also on a synthesized photoionization network (2 ion rows); CPU batch, solo and chunk runners compile to the same program; against main, 256 short and 512 perturbed W39b jobs bitwise in every saved field, `aflux_change` and the certificate included, peak 22.4 -> 20.0 GB at 256 lanes. A lane gone non-finite on a photolysis tick keeps that tick's photolysis fields (its pre-step `k_arr` with condensation on, not run on a GPU [I]) and the rest of its pre-step carry; a lane held on that tick keeps its whole carry (gpu test; dropping the hold-out fails it at k_arr). The same gate with the stock freeze, which selects the fields back, ran no faster than the column (daw) [M]: the in-place write is the gain. A `jax.jvp` through the gated batched runner on a GPU (two lanes, 31 accepts) equals the same kernel on the `where` path: primal bitwise, tangents bitwise but `aflux_change` 4.5e-16 [M]; the gain below is the primal run's | daw RTX 6000 Ada, 256 lanes, W39b short job, runtime prototype of the same kernel: 238.4 -> 213.0 ms/tick (1.12x), 1.30x with the entry-table projection [M]; GH200, W39b survey spec (`ffi`, grouped RHS), 528 lanes, warm, a-b-b-a against `03810b1`: 86.9 -> 74.0 ms/tick (1.17x), warm wall 1.21x, peak 42.1 -> 40.9 GB [M, `a7b6cc0` src]; a forward-mode tangent runs both forms. Reciprocal divides: daw 1.036x per tick with the prototype gate on both sides [M]; GH200, same spec, a-b-b-a against `a7b6cc0`: 1.006x per tick but on another trajectory of the copied job (550 -> 588 ticks, 535 -> 566 accepts, warm wall 40.7 -> 43.3 s), so not resolved [M]. In-place gate: GH200, same spec, a-b-b-a against `22bf646`: 73.62 -> 69.65 ms/tick (1.057x), the same 588 ticks and 566 accepts, warm wall 43.3 -> 41.0 s, peak 40.9 -> 36.4 GB [M, `a80a284` src] |
| Two-stream sweeps as `lax.associative_scan` | on | 1.9e-16 vs the sequential sweep; on 96 perturbed W39b lanes aflux 5e-13 of each column's maximum, 8e-9 per cell | not recorded |
| ExoGibbs EQ seed per lane (`custom_vmap` + `lax.map`) | on | lane bitwise independent of batch width | CPU batched seeding 1.0-1.5x slower (accepted) |

Kernel limit [M]: the factor is latency-bound on the serial pivot chain (89 steps per layer x 62 layers): ~7% of FP64
peak (2.4 of 33.5 TFLOP/s), occupancy 25%, barrier stalls 42%; a pivot step ~1500 cycles before `a5b1215`, 838 after,
against a column-chain floor of 623. Blocked, panel and tensor-core variants were not faster (bgj8sf 29.3 ms, bgj8s
33.7, bgjl8 76.5; DMMA alone reaches 64 TFLOP/s). ~60% of the remaining factor time is the pivot chain [E]: further
gains need fewer serial steps. At nz 100 (`a420570`, GH200, nsys of a vulcan-retrieval job) the factor runs 3.0 TFLOP/s
at 528 and 264 lanes, 2.5 at 396 (2 blocks/SM: a half-empty 2nd wave), 1.8 at 132 [E].

Steps to certification (HD189) [M]: 1054 of 1495 steps are model time at the 3.775e4 s
plateau, ~441 the ramp from dttry 1e-10 plus five dt collapses on photolysis refreshes.
The live levers are the photolysis cadence and the certificate window (a science decision).

Batch sweep [M] (one GH200, `05db2db`, the default `fast` path, HD189 with photochemistry off, nz 150, one
`run_batch` call with its compile): 77.6 s at batch 1 and 144.7 s at 256, so 0.013 -> 1.77 profiles/s (137x); every
lane certifies in 611 steps; peak device memory 26.6 GB at 256.

Mixed-lane batch sweep [M] (one GH200 per job, `61d49b6`, same case; lanes from a 16 x 16 grid of metallicity (C, N, O
scaled together) and a uniform multiplier on the file Kzz, compile timed apart, loop ticks from `run_queue` at
`n_lanes = n_jobs`): the cost of one tick is the same for mixed and identical lanes (0.050 s at 1 lane, 0.11 at 2-16,
0.167 at 256, so 256 lanes cost 3.3x one per tick); compile 44-73 s. A `run_batch` call runs until its slowest lane
stops, rejected trials included: on Z 0.3-30x, Kzz x0.3-3 with `count_max` 5000 it ran 8577 ticks at 64-256 lanes
against 641 for identical lanes, and only 28-31% of lane-ticks were accepted steps. The slow lanes are low Kzz and high
Z: on CPU solo runs Kzz x0.35-0.65 hold dt near 1e3 s (1.1e5 s at x1) and certify after 10,363-19,323 steps at longdy
0.010, x0.3 at 18,081 (the trace-cell drain of vulcan-retrieval notes "Low-Kzz hole"); in a 64-lane refill queue over the same 256 lanes (`count_max` 30000) the 96 lanes at
Kzz <= x0.65 take a median 15,705 steps, 4 hit the cap, and Z 10-30x at Kzz >= x1 needs up to 10,016. On Z 0.3-10x, Kzz
x1-10 every lane of 256 certifies in at most 1141 steps: 1.09 converged profiles/s at 256 with compile, against 1.70
for identical lanes on the same code (0.64x); the same Kzz range with Z to 30x leaves 2 of 256 lanes at the 5000 cap.

## Grid resolution

A real VULCAN discretization effect, not a port bug.

- At 62 layers (6.2/decade over 1e-9..7.6 bar) the grid smears a narrow SO2 depletion below a sharp OH front (~2e-4 bar)
  and over-produces SO2 by up to ~1 dex at 1e-4..3e-3 bar. Only SO2 and SO change; convergence order p = 2.09 [M].
- Unmodified numpy VULCAN master (exoclime c870b1a) reproduces it on three posterior draws: SO2 column (1e-4..1e-1 bar)
  master minus vulcan3 <= 0.002-0.005 dex at every nz; 62 -> 300 layers moves draw 117 by -1.713 dex in both codes, draw
  301 by -0.072 in both, draw 345 -0.878 (master) vs -0.914 (vulcan3). Master's own shipped W39b example is already
  converged (75 vs 600 layers: <= 0.03 dex). (vulcan2_xcheck)
- Low-Kzz "bistability" is a 62-layer grid artifact: vulcan-retrieval notes "Low-Kzz hole" (bistable_policy).
- At nz 150 the vertical scheme is sound [M]: a manufactured tracer on a 15x-stretched grid gives eddy order 1.95-1.99,
  central moldiff 2.00 (upwind 1.00); HD189 nz 150 vs 597: CH4 5.5e-2, NH3 1.7e-2, ~1% at p95 at observable pressures.

## Differences from VULCAN master

Every place vulcan3 departs from the pinned VULCAN 2, with its recorded reason.
Upstream errors corrected in the port are in "Parity ledger". The provenance
audit covered only batch A (e46234a..7eda1af, 60 commits); the later 328 commits
(batches B-D) are not audited and not owed. The maintainer keeps every departure
below ("Decided by the maintainer, not to be re-opened"), including those marked
"provenance not recorded". Lines at `93896f6`.

Convergence and certificate
- Geometry term C21 (`geom_conv_tol` 1e-3; `default.yaml:176`, `W39b.yaml:170`;
  added in `001082e`, 0.7.0). Reason: upstream stops on chemistry and flux alone
  (`op.py:1060-1069`) with mu/dz refreshed every `update_frq` (100) steps
  (`op.py:904`); HD209 photo-off certified with mu 26.3% off ("Certificates").
- Element-budget term C23 (`element_budget_tol` 1e-2; `default.yaml:180`,
  `W39b.yaml:171`; added in `46313d1`, 0.9.0). Reason: `loss_eps` bounds only the
  per-step change of the atom sum (`op.py:2480-2495`), so a slow drain passes it; a
  W39b column certified having lost 21% of its sulfur ("Stage repair and element budget").
- Column-drift term C37 (`drift_tol`, off by default; `drift_mix_floor` 1e-8). Reason: the long-dy look-back spans
  at most `conv_step` states, so a slow trend passes it; the water-world K2-18b column certified while its DMS column
  still rose 12%. DMS (5e-10) is below the default floor: a run that needs it watched sets the floor at or below
  5e-10 ("Certificates").
- Tangent term C22 (`OuterLoop.run_jvp` only). Reason: `jax.jvp(runner)` from a
  warm start stops at `count_min` with the tangent unrelaxed (AD/FD corr 0.33).
- `conver_ignore`: parity configs ship `[]`, as upstream's HD189 example
  (`cfg_examples/vulcan_cfg_HD189.py:148`); HD189_vulcan3 ships `['HC3N']`, as
  upstream's `vulcan_cfg.py:153`; equivalent on the gates. `mtol_conv` 1e-20
  equals that example (:139). Against master's W39b example (exoclime c870b1a,
  not on daw) the NAS audit lists "HC3N not ignored" and `mtol_conv` 1e-20 as stricter.
- The loose branch (`yconv_min` 0.1 with `slope_min`, `op.py:1027-1067`, `_convergence._branches`) is VULCAN 2's
  and certifies every shipped run; Tsai et al. 2017 state only the tight one (`yconv_cri` 0.01), 10x stricter in
  `longdy` [I, read]. Its effect on the converged abundances is unmeasured.
- Removed JAX-only rules: the stall rule and the Gustafsson controller ("Superseded
  designs"), c957288's accept test on the adapted rtol, bf01cd6's W39b default with
  `wall_clock_max` 1800 s, 9c2bb75's `conver_ignore` (now `[]`), `use_vm_mol` true in W39b.

Integrator
- HD189_vulcan3's central-phase budget `hybrid_central_steps` 6000 (`HD189_vulcan3.yaml`), against the 2000
  vm_branch hard-codes (`op.py:1108`). Reason: after the upwind phase converges the central phase needs about
  4500-4700 steps to certify ("Certificates", Hybrid), so at 2000 the preset ended uncertified whenever the flip
  came early (4047-4660 steps, longdy 0.58-1.0); vm_branch itself ends uncertified. The other configs keep 2000.
- Atom-conservation projection of the chemistry RHS and Jacobian onto the
  `atom_reservoirs` species (H2, H2O, CO, N2, H2S; Jupiter: CH4 for C):
  `jax_step._project_chem_rhs` / `chem.chem_jac_projected` (tables
  `jax_step._CHEM_JAC_PROJECTION`); switched by `use_atom_conservation`, on in
  every shipped config. Reason: XLA
  FMA reordering leaves a per-layer atom residual (~5e-13 per step). Effect:
  HD189 median difference to upstream 7.3e-6 with it, 3.9e-4 without. From
  ccc40f7; provenance not recorded.
- Ros2 stage repair C19 (`jax_step._repair_stage`; switched with the projection
  by `use_atom_conservation`) and `config.DT_MAX_S` 1e15 (upstream `runtime*1e-5` =
  1e17). Reason: stage vectors leak element content at large dt; pinned upstream
  fails the same column (S +32%). From later, unaudited commits.
- Retry cap with force-accept (`batch_max_retries` 110, C11): inert and refused otherwise; a second force-accept at
  `dt_min` stops the run (C29).
- `dt_min` 1e-15 against master's 1e-14, which C29 turned from a soft floor into a hard one. Before C30 counted M as a
  collision partner, S4 + M -> S2 + S2 + M had a lifetime 1/L of 4e-14 to 8e-14 s at the hot bottom of a frozen WASP-39 b
  column, 600 times under the next one on the two draws checked [M]. C30 now holds it to at least 1/(K_COLL M); with that
  pair alone capped, the frozen draw certified in 542 steps [M], and the full extension was not run on the draws. `dt_min`
  stays for C33's reason, which holds for any fast species. For S4 at f times
  below balance the estimate is (g - 1/2)(f-1)z^2 / ((1+gz)^2 + (f-1)z(1+g^2 z)), z = L dt, g = 1+1/sqrt 2 (within 12 % on the 14 of 16 draws with S4 above `atol` [M]), so large f passes only with z < 0.047 at rtol 0.05. Shipped runs reach neither floor, 6 of 6 `.vul` bitwise [M]. Taking the failed trial at the floor cures the same draws but gives up the estimate there. Evidence: vulcan-retrieval notes "Design records".
- Step control C29: master's rules let a wrong step through or accept a rejected
  composition ("Parity ledger"). Every finite negative is zeroed and counted, as master does; the one departure is that
  a trial driving a populated gas (pre-step ymix >= `mtol`, y >= `atol`) negative is rejected, since the error estimate
  skips negative cells. The former absolute `nega_cut` (-1e4 cm^-3, a removed key) rejected any value below it: it froze
  K2-18b's condensate and cost survey draws steps and certificates ("Earth and K2-18b"; vulcan-retrieval notes
  "Pipeline speed"). Only a real accept is a certificate candidate: a held (force-accepted) step is not.
- `default.yaml` rtol 0.2, use_adapt_rtol false, count_max 1e4 (from 3938cf9): [M] rtol and
  count_max equal upstream's HD189 example (`vulcan_cfg_HD189.py:151`, `:136`), not its root
  `vulcan_cfg.py` (0.25, adaptive, `['HC3N']`, 3e4); that example has no `use_adapt_rtol` line
  and `op.py:836` reads it unconditionally. `rtol_min` is upstream's root 0.02 and `rtol_max` 1 (root 2.5); both
  are read only under `use_adapt_rtol`. With no floor, 200 adaptive steps of a default column with H2O pinned at
  3x its seed left rtol 3.9e-4 and t 0.056 s, against 0.02 and 10.9 s at the floor [M, laptop]; HD189 bitwise.
  The adaptive decrease `adapt_rtol_dec` is 0.5, the VULCAN 3 vm branch's (`op.py:839` there); the pinned VULCAN 2
  clones use 0.75 (`op.py:839`). It acts only under `use_adapt_rtol`: K2-18b and HD189_vulcan3 among shipped configs.
  `use_ini_cold_trap` and `use_sat_surfaceH2O` default false (root true), kept: upstream's Earth and Jupiter examples
  set the second false and vulcan-forward refuses it under `use_condense`; the first would move the JWST tool's S8 runs.
- `default.yaml` also follows that example, not the root `vulcan_cfg.py`, in `nz` 150 (root 120, `:72`), `diff_esc: []`
  (root `['H']`, `:101`) and an `atom_list` without He (root `:6` lists it) [M, read].
- NH3 pin level C34 (`_loop_body.activate_fix_species`): for NH3 under `use_relax`, the `fix_species` pin takes
  `nh3_conden_top`, the saturation minimum the NH3 relaxation already condenses up to (`op.py:1377`), when NH3 is
  saturated anywhere; upstream takes the saturation minimum among the layers that pass `y >= n_0 * sat_mix` at the one
  step the pin fires (`op.py:882-889`). Reason: the relaxation holds that layer within a few percent of saturation, so
  upstream's test lands on either side and the column has two certified states ("Earth and K2-18b", the Jupiter entry).
  Every other pinned gas keeps upstream's test. `Jupiter.yaml` is the only shipped config on this path, and it shipped
  after the change; no other shipped number moves [M, grep of `configs/*.yaml` for `fix_species` and `use_relax`]. `tests/test_fix_species_level.py`.

Transport
- Diffusion-limited escape C38: applies whenever `diff_esc` is set, in the RHS and on the matrix diagonal of every
  scheme, outward only and capped at `max_flux` ("Parity ledger"). Upstream adds the flux to the RHS only under
  `use_topflux` (`op.py:1487-1490`) and its Jacobian entry in three of its seven builders, without `1/dzi`
  (`op.py:2106`, `:2226`, `:2430`). Escape needs `use_moldiff`, refuses a species also in the top-flux file, and opens the budget.
- Surface pins C39 (`_loop_body._held_cells`): the cells `use_fix_sp_bot` and `use_fix_H2He` fix are held inside the
  Ros2 stages, as `fix_species` cells are; upstream only resets them after the step (`op.py:2945-2946`). Reason: at
  the long dt of a converging run the reset gives a wrong steady state ("Parity ledger"). `Earth.yaml` is the only
  shipped config with a surface pin.
- Molecular-diffusion boundary rows C35 (`jax_step.compute_diff_grav`): the bottom row's `y[1]` coefficient takes
  `g[1]` and the top row's `y[nz-2]` coefficient `g[-2]`, as the interior rows weigh each cell with its own gravity;
  upstream uses the boundary cell's gravity for both (`op.py:1549-1558`). Reason: upstream's rows do not conserve the
  column, and a trace element drifts by 16% over 1e15 s ("Stage repair and element budget"). Central gravity mode
  only; the upwind rows already conserve.
- `use_vm_mol` drift: interface-centred, shape (nz-1, ni), refreshed in-loop, as upstream's VULCAN 3 branch ("Molecular
  diffusion and the hybrid scheme"). VULCAN 2 builds it once at cell centres, shape (nz, ni), with the top temperature
  difference wrapped by `np.roll` (`build_atm.py:737-744`). It reaches HD189_vulcan3 and K2-18b; the saved `vm` is one
  row shorter. Size on K2-18b [M, daw CPU, one run per code on vulcan3's input files, `output/timing_k2_2026-12-07/`
  there]: VULCAN 2's top cell takes T[0] - T[-1] = +1563 K where the difference is -6 K, and its top interface is
  seen with `vm[nz-2]` from below and `vm[nz-1]` from above (He -1.26 against -98 cm/s, H +7.6 against +64), so the
  top rows create H and destroy He: He misses the upwind zero-flux balance by 1.99 in ln at that interface, top-layer
  H is 0.79 against 0.093, mu is off by 39%, and the run certifies at 7866 steps and t 2.3e8 s. vulcan3 and vm_branch
  (pure upwind) agree in the top-interface `vm` to 3e-4 and in He to 4 digits, meet that balance to 6e-3 at the top
  and 3.1e-2 at the cloud base, and certify at 1956 and 1966 steps (t 7.16e9 and 6.66e9 s) with a median difference
  of 1.2% over cells above 1e-12 (quenched CO and CO2 2.1%; S `atom_loss` -9.0e-4 against +2.9e-3). The CO and CO2
  gap is not stopping slack: vulcan3 run on to t 7.4e10 s (`yconv_cri` and `yconv_min` 1e-3, 7165 steps, longdy
  9.4e-4) moves by 0.16% in the median and under 0.1% in CO and CO2 (H2S 7.5% aloft; S `atom_loss` +5.3e-3), and
  stays 2.1% from vm_branch. The collision limit C30 is not its cause: with `apply_collision_limit` bypassed at run
  time (1956 steps, t 7.11e9 s) CO and CO2 move by 0.1-0.3% and stay 2.1% from vm_branch. C30 does carry most of the
  rest: against vm_branch the median falls from 1.2% to 0.30%, the maximum from 99% (C, NCO, HNCO, CN near 1e-7 bar)
  to 6.2%, H2O from 7.1% to 2.2% and CH4 from 3.8% to 0.9%. The CO and CO2 offset has no measured cause.
- The thermal-diffusion factors and the CO2-base Dzz fit are VULCAN 2's (`build_atm.py:692`, `:713`), which differ
  from Tsai et al. 2021 appendix A in the factors' signs and coverage and in the CO2 fit (2.15e17 T^0.750 against the
  paper's 7.51e16 T^0.759) [I, read]. No shipped config uses a CO2 base.
- `high_temp_cut` treats the bottom pressure the opposite way from upstream's VULCAN 3 branch (`_tp_kzz.py:352`,
  `_transport_setup.py:251`) [I, read]; off by default and in every shipped config. After a cut, the analytical T-P
  takes `Pb` from the re-gridded `pco[0]` (`_tp_kzz.py:351`) where that branch keeps the config's `P_b`
  (`build_atm.py:556` there) [M, read]; VULCAN 2 has no cut. Resolve both before shipping the cut on by default.

Inputs and data
- `thermo/solar_element_abundances.dat` replaced in ccc40f7, still the default:
  He and S changed, P/Si/Ti/V/Cl/K/Na/Mg/F/Ca/Fe at -3.0: the networks have no Mg/Si/Fe
  species, and upstream FastChem's SiO and Fe(OH)2 hold 17.3% of the O (W39b, 10x, rocky
  10x) [M]; the ExoGibbs seed sees network elements only. Upstream's file is kept as
  `..._lodders2009.dat` with the P/S rows corrected (C12). For W39b the config's
  `<X>_H` override the file (`ini_abun._base_vector`), so only He comes from it.
- EQ seed: ExoGibbs on the port's NASA-9 data, not FastChem (one dataset with the
  reverse rates; no aarch64 FastChem). On identical inputs it matches upstream FastChem
  to ~1e-6 dex (HO2 aside); seeded from either, HD189 and W39b keep 1495 / 1202 steps
  and agree to <= 3e-3 dex, median 4e-5 [M]. The gap is upstream's input rounding. It
  converges 225-6000 K; below, it breaks down (NaN residual, not the cap) at scattered T
  on every network, where FastChem converges 150-300 K, fails at 100 K [M].
- EQ seed, the warm start runs from the hot bottom up (`ini_abun._SEED_METHOD`, ExoGibbs's `scan_hot_from_top`: its
  names assume top-first arrays). Run from the cold top, as it was up to `d356d6b`, a layer near or below 225 K
  handed on a depleted state and the hot layers kept it with `converged` true [M, laptop CPU]: Jupiter's bottom
  layer (2020 K, 5000 bar) had CO 5.0e-54 and N2 8.7e-22 against 1.5e-6 and 2.1e-5 alone; a synthetic 2000 K column
  was NaN with a 110-200 K top and 130 and 36 dex off in its hot layers with a 215 and a 230 K top. From the bottom
  up every such column is finite and its layers at 400 K or more match the layer alone to 4e-9 dex
  (`test_hot_layers_do_not_depend_on_the_cold_layers_above`). Effect of the change [M, daw CPU, one core,
  `d356d6b` plus the change]: HD189, HD209 and W39b keep 1495, 1206 and 1084 steps (seeds 4e-9 dex apart);
  K2-18b keeps 1876 and its converged column moves by at most 0.0075 dex, its warm layers above the 210 K minimum
  agreeing to 7e-11; HD189_vulcan3 then certified (4660 uncertified before; current count in "Current state"). Jupiter's
  column also moves, but not because of the seed alone ("Earth and K2-18b").
- EQ seed, cold layers are not settled, 249 K included (known limit; 225 K is where the solve breaks down, not where it becomes right) [M, laptop CPU]: there the bottom-up scan and a
  per-layer cold start (`vmap_cold`) differ by up to 29 dex above 1e-20 on Jupiter (249 K: N2 7.9e-14 against
  2.4e-17) and 0.70 dex on K2-18b, and the per-layer solve is not finite on 35 Jupiter layers (109-212 K). A layer
  depends on the layers below it, so a warm layer above a cold minimum follows the cold ones; K2-18b's do not move.
- Data corrections: C1 (= e841d77, SNCHO reaction 949 k0 1e-20 -> 1e-29, which
  upstream also fixed), C4, C5, C6, C7, C12, C14 (networks renumbered), C20 (both
  sides), P18, C25-C28 (low-T reverse rows, HNCO + M, N(2D), sulfur masses; the
  oracle copy gets the same files, `tests/oracle.py::ORACLE_DATA_DELTAS`), C31, C32
  and C36 (the HNO3 and CH3SCH2 NASA-9 files; the oracle copy gets the same files), C40.
- Collision limit C30: rate fits extrapolated far from their range give
  super-collisional rates ("Parity ledger").
- Gravity is `G Mp / Rp^2`; no `gs` knob. `HD189*.yaml` ship the VULCAN 2
  gs-matched `Mp` (`2140.0*Rp**2/G`, Tsai et al. 2017 sec 3.1).

Refused or not ported (no physics change)
- Not ported (scope: master's live Ros2 physics): `chem_funs.symjac` /
  `neg_symjac`, exact `make_bins_read_cross` (replaced by
  `photo_setup._build_photo_static_dense`), non-Ros2 solvers, byte-identical
  pickles, gradients through raw readers, FastChem internals, in-process network
  hot-swap, `use_print_delta`, `fix_species_time`, `gs`, `wall_clock_max`.
- Not ported, output: the `.vul` keeps every field `plot_py/` reads, but `cross_J` lacks the branch keys of
  T-dependent species, `aflux_change` is absent with photochemistry off, `conden_min_lev` is empty, `conden_status`,
  `min_sat`, `sflux_raw` and `fix_e_indx` are not written, and `ion_wavelen` is empty. The saved config is `key =
  repr(value)` plus a YAML file, and a VULCAN 2 `.py` config cannot be read. Display-only keys (`config._IGNORED_KEYS`,
  `output_humanread` among them, which writes a text dump in VULCAN 2) warn and are dropped. `diagnose.py` is
  `vulcan3.diagnose.reaction_rates`; `tools/make_mix_table.py`, `print_actinic_flux.py` and the spectrum converters
  are not ported (they reformat what the `.vul` holds).
- Stricter than VULCAN 2, on values it runs with [M, make_config and setup probes at `e9cee8b`]: `humidity` above 1
  (VULCAN 2 multiplies it into the saturation, `build_atm.py:226`), `fix_species` with condensation off (inert there,
  `op.py:2896`, `:2922`), a stellar file with non-increasing wavelengths or negative flux (`interp1d` sorts it,
  `build_atm.py:632`), an atm file with Kzz below 0 or under 2 rows, and a network element the EQ abundance preset
  lacks (VULCAN 2 seeds it at 0 with a print, `build_atm.py:160-163`). VULCAN 2's root `vulcan_cfg.py` and its Earth
  and Jupiter examples carry 7 refused keys (`gs`, `ode_solver`, `nega_cut`, `gibbs_text`, `fastchem_met_scale`,
  `use_print_delta`, `fix_species_time`; the last is never read by VULCAN 2) and 13 display-only keys, of which
  `use_live_plot` and `live_plot_frq` are read (the CLI's live mixing-ratio window) and the other 11 warn and are dropped.
- Networks no config selects, kept for a caller to pick by path (`network:`): NCHO_earth (O2-rich air, no sulfur), PHO_full
  (the only one with phosphorus), CHO_thermo, NCHO_lowT, SNCHO_2024 (before 2025: no H2CS, so no S + CH3 sink, and CH4
  at 0.35 mbar on W39b is 5.9 dex above the 2025 network's). NCHO_earth lacks CH3CN, which `atm/BC_bot_Earth.txt`
  names: drop that row. PHO needs `P_H`; the solar table's phosphorus is 1e6 too low for it. Against the pinned VULCAN 2
  on the same file, worst gas above 1e-10 [M]: CHO_thermo 0.009 dex, NCHO_lowT 7e-5 dex (HD189), SNCHO_2024 0.004 dex
  (W39b), PHO 0.05 dex at pressures above 1e-6 bar (HD189; its two runs start from mixtures with 11% different He).
- Not vendored: VULCAN 2's oxidising network (CH3OOH has no loss row: in O2-rich air it fills 78% of the column [M]) and
  its Venus network (its photolysis block does not parse; the newer upstream file has no SO or SO2 photolysis and no
  chlorine); atm files (Venus, wasp63b, Teq_500, HD189_ter, Mars BCs), six stellar spectra, the NASA-9 files and cross
  sections of species no vendored network carries. NASA-9 data is read beside the network file, so a network path into
  a VULCAN 2 tree sets up [M].
- NCHO_full in O2-rich air is unphysical: CH3O2 has no sink there and reaches 28% of the gas [M, dry Earth column]. Use
  NCHO_earth or SNCHO_full.
- Non-network elements: upstream's `use_other_ele` + `fastchem_met_scale` (gas-only FastChem, then the species outside
  the network dropped layer by layer) is not ported. The opt-in `sequestered_frac` (e.g. `{O: 0.2, S: 0.1}`, default `{}`)
  removes a fixed fraction of a network element from the EQ seed's elemental vector instead: silicates take O, FeS takes
  S in cool planets. Conserved and differentiable; it reaches vulcan-forward's per-run seed.
- Not adopted from upstream's VULCAN 3 branch: its C4 NASA-9 fit (`thermo/NASA9/C4.txt`) and four C4H2 photolysis
  branches, which need branch data the branch lacks.
- NASA-9 data is required only for species in reversible rows (`rates_jax.py:516-545`); VULCAN 2 loads it for every
  species. No result changes.
- Refused where upstream is silent or fails late: an unknown condensate (a silent no-op upstream), `dbin_12trans`
  outside the bin range (C15b), duplicate reactions, unparsable or radiative network rows, an `atom_list` element no
  species carries (C13), a non-network `const_mix` key, a `conver_ignore` or `diff_esc` name the network lacks, a
  `fix_species` entry with no saturation curve under a cold-trap pin (it pinned no layer; upstream raises on all three),
  a `remove_list` id outside 1..nr (upstream's rate table is a dict, so it adds a stray key: `store.py:26`,
  `op.py:314-316`), an `out_name` without the `.vul` suffix the cfg snapshot strips or with a folder part (the
  snapshot and the `.vul` are written after the run, and only `output_dir` is made), a `print_prog_num` or
  `save_evo_frq` below 1, and a `vulcan_ini` file whose layer count is not `nz` (a broadcast error upstream). A
  missing `vul_ini` file is refused at validation when `atm_type` or `ini_mix` reads it (`vulcan_ini`, `table`).
  Stellar-flux bins that do not overlap the `sflux_file` range at all are refused (upstream raises an `IndexError`
  or runs on a wrapped index, `build_atm.py:641-649`); a partial overlap still warns and zero-fills
  (the energy log counts only the overlap).
  Settings a run would misread without a word are refused too, with the key and value: `st_factor` outside (0, 1)
  (at 1 or more the look-back slot is the one before the newest, so any run reads as converged; upstream does the
  same, `op.py:1031`), a list knob (including `atom_list`, `loss_ex` and `const_mix`) given as a bare string (read letter by
  letter), null or holding a YAML boolean (an unquoted `NO`), `use_fix_sp_bot` or `const_mix` that is not a mapping, a
  `dt_max` above `DT_MAX_S` (also refused in `OuterLoop`), a `dttry` above `dt_max` (the first trial would skip the
  step cap; one below `dt_min` is a short first step, as upstream), a non-integer `remove_list` id (the photolysis row map and
  the rate table compared it differently),
  a negative `const_Kzz` or `K_max`, `K_p_lev` <= 0, an `atom_list` without H, a non-integer `nz`, `count_max: .inf`,
  `orbit_radius`, `r_star` or `edd` <= 0 under photolysis, a counter given as a string or a boolean, a null or
  non-numeric bound, `adapt_rtol_dec_period` or `adapt_rtol_inc_period` below 1 under `use_adapt_rtol`, a
  boundary-flux row that is short or not finite (upstream indexes it bare,
  `build_atm.py:756-770`; an indented `#` line is still no comment there or here), and `run_queue(chunk=)`,
  `n_solves` and `reaction_rates(top=)` below 1.
  Condensation settings upstream accepts and ignores: a condensate outside `non_gas_sp` (it diffuses as a gas), a
  `remove_list` id on a live condensation row (the rate update rewrites it), a `condense_sp` entry nothing acts on.
  A `use_relax` gas whose condensate the network lacks is refused too: it was a bare `KeyError` at setup.
- Refused as VULCAN 2 refuses them (VULCAN 3 had accepted them silently): a rate row with missing or non-numeric
  coefficients, an unknown special reaction, a network with no reverse-stops line, a reaction repeated in reverse or
  across sections (VULCAN 2 warns), `2*M` or `M + M`, a photolysis or ionisation row without its species and branch
  columns, a branch-number gap or a branch number two rows claim (VULCAN 2 keeps the later, `op.py:245`), an ion
  branch missing from its ratio file, a `T_cross_sp` species with no
  T-dependent files or no photolysis row, `conv_step` below 2 (a one-slot history passes the test against itself), a
  `use_relax` gas outside `condense_sp`, a settling `non_gas_sp` name the network lacks, a `use_fix_sp_bot` species
  the network lacks, and a species listed twice in a boundary file (`BC_bot_Earth.txt`'s dead H2SO4 7e8 row, which
  both codes overwrote with the later 0 row, is deleted; the flux arrays are bitwise unchanged [M]).
- Flags given as 0 or 1 load as booleans, as VULCAN 2 reads them (`== True`); any other non-bool flag is refused.
  A condensation row written without spaces round the arrow is inert in both codes (VULCAN 2 matches
  `'H2O -> H2O_l_s'` exactly, `op.py:1119`); validation reports it as doing nothing.
  A photolysis-only species is left out of the equilibrium seed when `use_photo` is off, so it stays at 0 as in
  VULCAN 2, which drops it from the network (`make_chem_funs.py:74`); the species list keeps it (38 against 36 on
  `CHO_photo_network_lowT`), because the list is fixed at import.
- The command exits 1 when a run ends without converging, after saving it (upstream ends normally). The resolved
  config it writes omits a derived key that follows from the others, so an edit to `runtime` or `para_warm` takes effect.

Retrieval per-run settings (vulcan-retrieval's sulfur survey, each planet's `data/survey/<planet>/<planet>_survey.yaml`,
vs master's W39b example): fixed rtol 0.2 (master 0.05 adaptive; the WASP-39b v5 runs used 0.05), cap-and-reject at
10000 accepted steps (master stops at 1e4-2e4 and saves the unconverged state), dt_max 1e11 (1e17), photolysis every
step, keyed to ticks, `update_frq` 1 (100; vulcan-retrieval notes "Pipeline speed"), nz 100 over 1e-8..100 bar
(master: 150 over 5e-9..50 bar).

Referee verdicts. An outside review (at `93896f6`) and a second referee checked the
departures above; their numbers are their own [M]. Their measurements are optional.
- Atom-conservation projection: keep. On x86 the worst normalised defect went 8.7e-14 ->
  4.4e-16, but 126 of 360 individual residuals got worse.
- Ros2 stage repair: keep. A 50%-of-carrier correction is inside the designed cap
  (`_REPAIR_MAX_CELL_FRAC` 1.0). On/off and a swapped reservoir on real columns: "Stage repair and element budget".
- `DT_MAX_S` 1e15: keep; a `dt_max` sweep 1e11..1e17 on difficult columns is optional.
- Geometry and element-budget terms: both referees keep both. Each fixes a measured defect
  ("Certificates", "Stage repair and element budget"); the budget term polices the
  corrections the stage repair drops (`c6fdf4e`), and a certifying W39b photo-off column
  still drifts 2.16e-3, so it can bind. On W39b, relaxing the budget rescued nothing
  (vulcan-retrieval notes "Runs", failure_diag); geometry incidence is unmeasured
  (vulcan-forward's `ConvDiag` carries no geometry field). Both are extra stopping rules
  that can open likelihood holes, sized by their incidence at the first
  chemistry-qualified candidate on a saved W39b batch.
- Photolysis cadence: W39b 5/5; batched runs key it on the shared attempted tick and
  give a refilled lane one initial update. Effect unmeasured.
- Abundance file: keep. He is 13.5% below upstream's Lodders 2009 file, but upstream's
  root `vulcan_cfg.py:34` declares `He_H` 0.0838; this file makes the declared and the
  seeded He agree.
- Rate fixes: keep. Reaction 949's k0 1e-29 matches eight other networks in the
  80f75b9 clone; the Troe width in log10 is Visscher & Moses 2011 eq. 14.
- ExoGibbs seed (zero tangent by design), the `K_eq` exponent clip, gravity
  `G Mp / Rp^2`, the gather Jacobian: keep.

## Parity numbers

Default NCHO network, 69 species, 872 reactions.

| layer | max rel error | test |
|---|---|---|
| forward rates (436) / reverse rates (Gibbs) | 4.460e-16 / 5.705e-14 | `test_gibbs` |
| atmosphere (`pco`, `Tco`, `Kzz`, `M`) | bit-exact | `test_default_master_parity` |
| EQ seed | 7.9e-3 dex worst / 5.8e-5 median (HD189), 7.7e-3 / 9.1e-5 (W39b) | `test_eq_seed`, bar 2.4e-2 dex |
| chemistry RHS | ~2e-13 worst cell, ~1e-16 bulk | `test_chem_rhs_codegen` |
| analytical Jacobian vs `jacrev` | 2.8e-15 | `test_chem_jac_sparse` |
| diffusion operator / upwind `vm` operator | ~1e-5 (cancellation) / ~2.7e-6 | `test_diffusion` |
| block-Thomas: small case vs `np.linalg.solve` / VULCAN shape vs LAPACK banded (`_oracles.banded_solve`) / one Ros2 step | 1.8e-14 / 1.8e-15 [M] / 1.6e-9 | `test_block_thomas`, `test_ros2_step` |
| photo tau / flux / J | 7e-16 / 1.2e-11 / 6.8e-12 | `test_photo` |

- Matched steps: 20 steps 3e-9 over every cell, 200 steps 9e-8. Converged median fractional VMR difference [M, 0.18.0,
  matched inputs, W39b on the archived 2021 sulfur network, `output/exogibbs_paper_regen/compare.csv`]: each code on its
  own seed HD189 2.6e-5, HD209 2.7e-4, W39b 1.9e-4 (worst cell above VMR 1e-10: 1.1e-3, 1.4e-3, 1.1e-3); both on one
  ExoGibbs seed 1.5e-5, 2.4e-4, 6.8e-11. vm_branch vs `HD189_vulcan3`:
  100 steps 3e-9, 200 steps 2.4e-5 (vm_branch itself does not converge there).
- Atomic N at the top of HD189 [M, `97a26ed`, converged, cells above VMR 1e-10]: against VULCAN 2 with its own N(2D)
  data the worst cell is N at 1e-8 bar, 1100x higher here. The N(2D) data (C27) is the whole of it: vulcan3 with the
  old file is within 3.1e-2 of VULCAN 2, VULCAN 2 with the new file within 3.1e-2 of vulcan3, and VULCAN 2 with every
  oracle correction within 9.1e-5 (median 2.1e-5). The old fit puts K(N -> N(2D)) 1.6e3 (298 K) to 1.5e4 (3000 K) above
  the Boltzmann value; the new one is on it. The fix moves N, N(2D), NH, NO, N2, CN and C2 by over 10 %, all above 4e-8 bar.
- Static-vs-dynamic audit: the in-loop refresh (mu, g, Hp/dz/zco/dzi/Hpi, escape
  flux) matches to 4.4e-16 per refresh; statics (Kzz, Dzz, alpha, ms, vz, vs, M,
  Tco, pico, sat tables, cross sections) have no in-loop writer on either side.
  Not covered: non-empty `T_cross_sp` or `ion_sp` runs.
- Bars: the EQ seed bar is 3x the worst (both maxima HO2, whose FastChem row is older;
  otherwise one NASA-9 dataset; floor ~4.3e-5 dex FastChem convergence); W39b bulk species
  get a 1e-5 RHS bar because a ~1e-4 floor once let the converged state drift
  0.25-0.49 dex; the HD209 projection cases assert the residual within 1e-12 of
  the summed magnitude of the terms it cancels (the raw residual is a compiler
  property: 3e9-1.2e10 with FMA on arm64, 197.4 on x86-64). `fastchem_newton_tol`
  1e-12 (1e-14 does not converge); `fastchem_newton_max_iter` 450 is 2.1x the
  worst layer.
- Effective EQ He/H 0.08379150674 on all five presets.
- Rate-range extrapolation (P16): a one-sided `min(T, hi)` clamp moves W39b SO2
  +1.5% and HD189 NH3 up to +24.3%; the both-sided clamp's "-77% SO2" is an
  artifact. The manuscript quotes the one-sided W39b number, which has no recorded
  definition. Re-measured [M] (`rates_jax._arrhenius` patched, k0 and k_inf, 345 rates;
  W39b CLI, CPU): SO2 +0.72% at its peak (3.1e-5 bar), +0.22% in the column, 0.077 dex
  in one layer (1.5e-5 bar); CH4 up to 2.9 dex above 1e-6 bar.

## Parity ledger

"master" = the pinned VULCAN 2 clone; upstream lines are 80f75b9; "fixed
upstream" is against the VULCAN 3 line at a68d7151. "declared" = machine-checked
(`tests/science_sources.yaml intentional_divergences`,
`tools/audit_master_parity.py`, `tests/oracle.py::ORACLE_CODE_DELTAS` and `ORACLE_CODE_DELTAS_REPEATED`); "silent" =
notes only. None affects the default gas-only HD189 result unless stated. C8-C10
have no surviving record.

A. Upstream errors corrected in the port

| id | defect | upstream | port | size | fixed upstream |
|---|---|---|---|---|---|
| C1 | CH2CN + H + M k0 typo `1.00E-20` (DMS file swaps k0/k_inf) | `thermo/SNCHO_photo_network.txt:520` | `1.00E-29` (= e841d77, reaction 949); `KNOWN_THERMO_DIVERGENCES`, declared | unmeasured (trace nitrile) | bb9255b1 |
| C2 | S2 / S8 condensate molar masses 45.019 / 360.152 | `op.py:1203`, `:1249` | 64.12 / 256.48, `conden.GAS_MASS_G_PER_MOL`; silent | rates 0.702x / 1.404x; 0 shipped | no |
| C3 | H2O saturation = 0 at exactly 273 K | `build_atm.py:809` | `atm_setup.sat_p_jax` `where(T_C < 0, ice, liquid)`; silent | one grid point | no |
| C4 | eps Eri spectrum low by R*^4 (3.4265x) | `atm/make_spectra_in_nm.py:25` | rebuilt file, `KNOWN_SFLUX_RESCALES`; declared | 3.43x on the eps Eri drive (JWST tool's WASP-107 b) | no |
| C5 | duplicated `CH2_1` NASA-9 rows | `fastchem_vulcan/input/nasa9_logK_SNCHOTi.dat:19,421` | retired with the FastChem tree | 0 (rows identical) | 8970337 |
| C6 | H2S saturation constant 0.001333, 10x low | `build_atm.py:857` | `_saturation._CMHG_TO_BAR` 0.01333; declared | 10x on H2S p_sat; 0 shipped | yes, `c870b1a5` |
| C7 | `NH3_l_s` mass is NH2's 16.023 | `thermo/all_compose.txt:167` | 17.031; declared | mean mass, moldiff only | no |
| C12 | FastChem P/S row order vs hard-coded C++ slots (S molecules used P's polynomial) | `mass_action_constant.cpp:388-389` + `.dat` rows | rows reordered, `test_abundance_presets_keep_fastchem_slot_order`; declared | atomic S 2.6-3.1 dex, molecules <= 0.004 dex (initial state only) | no (8970337 inert) |
| C13 | Earth example: `Ar` in `atom_list`, no Ar species | `cfg_examples/vulcan_cfg_Earth.py:6,39` | `runtime_validation` refuses carrier-less elements and non-network `const_mix` keys; silent | 0 shipped | 436cf3c6 |
| C14 | network id column rewritten by the code, then read back | `make_chem_funs.py:109`, `op.py:243` | positional indexing, `Network.stale_ids`, `legacy_io._warn_stale_reaction_ids`; silent | 5 of 11 vendored networks stale, 3 silently wrong | no |
| C15b | `make_bins_read_cross` drops a bin when `dbin_12trans` is out of range | `op.py:583-585` | `photo_setup._make_bins` raises; silent | unreachable shipped | no |
| C19 | Ros2 stage vectors leak element content at large dt (only guard `loss_eps`) | `op.py:2914,2929`; `:2490`; `vulcan_cfg.py:136` | `jax_step._repair_stage` (layers with pins included, `composition.conserved_combinations`) + `config.DT_MAX_S` (a larger `dt_max` raises); cap declared, repair silent | upstream fails the same column (S +32%); gates unchanged | no |
| C20 | `OH + CH3 + M` Troe width in ln, not log10 | `op.py:204-205` | `rates_jax._troe_OH_CH3`; both sides via `ORACLE_CODE_DELTAS`; `test_troe_oh_ch3_is_visscher_moses_eq14` | rate 1.19-1.21x at Pr 0.1; max 0.111 ln VMR (HD189 CH4); gates unchanged | no |
| C25 | low-T reverse rates above the collision limit: NH3 + CH removed; NCO + HCN and S + CN rewritten in the exothermic direction (CN + HNCO 2.50E-11, Tsang 1992; N + CS 3.80E-11 (T/300)^0.5 exp(-1160/T), UMIST RATE22); CH + M and C2H + M first removed, then kept under C30 (removing them moved up to 1.9 dex in hot gas) | NCHO, CHO, SNCHO, TiSNCHO network rows | `low_t_reverse_rates`; declared (`KNOWN_THERMO_DIVERGENCES`, `ORACLE_DATA_DELTAS`) | reverse at 300 K, 1 bar up to 2e5x collision; NH3 + CH alone moves no scored gas in maxichem's 395,114-row 0-D yardstick; on the sulfur survey's nominal columns (cold solves, daw CPU, `ae17ec8`, each rewrite against upstream's row) the N + CS rewrite moves HCN by up to 1.8 dex above 1e-4 bar and the R = 100 transit depth by 0.10 ppm (W39b) and 7.5 ppm at 3.03 um (W107b); the CN + HNCO rewrite moves the depth by at most 0.014 ppm [M] | NH3 + CH only (39f1906) |
| C26 | (was P8) `HNCO + M -> H + NCO` carries M on the reactant side only | 9 network files; also `SNCHO_full_photo_network.txt` (Earth) and `SNCHO_DMS_photo_network_2025.txt` (K2-18b, with `CH3SCH2 + M -> H2CS + CH3`) | product M added (as a68d7151); declared (`one_sided_m`) | 1.3e-5 / 5.0e-5 / 6.0e-4 ln VMR on the gates (P8's measurement); Earth and K2-18b owed | a68d7151, 6 files; a9b238d |
| C27 | (was the first P10) N(2D) NASA-9 thermo is a molecule's (Cp/R near 4, S 69.8 J/mol/K above N) | `thermo/NASA9/N_2D.txt` | rebuilt from N: Cp 2.5 R, H(N) + 230.017 kJ/mol, S(N) + R ln(10/4); `n2d_thermo`, declared | K_eq 1.6e3-1.5e4x; HD209 1211 -> 1206 (the first P10's measurement) | no |
| C28 | CS, CS2, COS, first HCS masses inconsistent with the file's own atomic masses | `thermo/all_compose.txt:133-136` | 44.071 / 76.131 / 60.071 / 45.079; `sulfur_compose_masses`, declared | mean mass, moldiff only | no |
| C30 | no rate may exceed collision rates: a rate fit extrapolated far from its range (the reverse of CH + M -> C + H + M is ~6e-5 cm3/s at 300 K, 1 bar), or a dissociation reverse from K_eq (S4 + M -> S2 + S2 + M 8.6e-7 cm3/s at 2620 K) | `rates_jax.build_rate_array` | `apply_collision_limit`: each thermal pair scaled by c = min(1, 1e-9 cm3/s / q), q the larger direction's bimolecular-equivalent rate k M^three-body M^(molecules - 2), counted where molecules + three-body >= 2 (M is a collision partner, so q = k for A + M); a first-order direction (s^-1) does not count; `remove_list` is applied first, so a removed slot does not scale its partner (master's `rev_rate` zeroes a removed reverse before the oracle copy's limit); both directions scaled, so K_eq and the equilibrium are kept; `tests/test_collision_limit.py` (value, tangent and removal order) and the oracle copy through `ORACLE_CODE_DELTAS`, whose agreement `test_gibbs` checks on the slots its HD189 column caps | two-body: in NCHO the CH + M and C2H + M reverses (CH below ~560-650 K, C2H below ~900 K at 1 bar, ~1830 K at 100 bar), NH + M (<= 4x, <= 351 K), the forward fits of NCO + NH2 (<= 2x, >= 1880 K) and CN + C2H6 (<= 1.2x, >= 2890 K); SNCHO adds SH + O2 and S + CS + M, TiSNCHO C + SH and Ti + CN. Dissociations, 4-9 slots per network on a 300-3500 K, 1e-4-100 bar grid: S4 + M from ~1100 K (2.3e3x at 3500 K), C4H3 + M in CHO_photo_network_lowT from ~1100 K (6.5e4x), and above ~2000 K the reverses of C2H2 + C4H3, C3H3 + C3H3, CH2 + C2H2, C2H2 + C2H3, H + C2H4, CH3 + SH, S4 + S4 (up to 5e4x at 3500 K, 1e-4 bar). Gates HD189 / HD209 / W39b keep 1495 / 1206 / 1084 on `fast` and `reference`; y moves at most 4.8e-7 / 4.8e-5 / 3.0e-6 relative above 1 cm^-3 (HD209 at its 2754 K bottom, hydrocarbons up to 2.4e-5 above vmr 1e-12) [M]; the limit 1e-9 is a regularization ceiling, not a measured rate | no |
| C31 | `C2H + C -> C3H + H` does not balance hydrogen (SNCHO_photo_network_C3 only) | `thermo/SNCHO_photo_network_C3.txt` row 861 | written `C2H + C -> C3 + H` (Hickson et al. 2016, the row's reference) | the file had no consumer that checks balance | no |
| C32 | HNO3 NASA-9 file holds three sets (below 200 K, 200-1000 K, 1000-6000 K); the readers take the first two as the T < 1000 / T >= 1000 K fits | `thermo/NASA9/HNO3.txt` | the below-200 K set dropped; `hno3_thermo`, declared | Cp/R at 500 K 19.8 -> 8.67; HNO3 K_eq against FastChem +7.6 dex at 999 K, -0.42 at 3000 K before, within 0.03 dex after (maxichem's end-to-end tests); NCHO_full_photo and SNCHO_DMS only; no column rerun | no (the three pinned clones carry the same file) |
| C29 | Ros2 step control: the error estimate masks on the pre-step ymix only, so a species the step creates escapes it; the clip zeroes every negative, so the negativity test never fires; a retry keeps the rejected ymix; the dt_min force-accept keeps the rejected solve's ymix and the rebalance accepts that composition | `op.py:2949`, `:2459`, `:2524-2531`, `:2515-2520` | `_make_delta_ratio_fn` masks where the old and the pre-clip trial ymix are both < mtol; `_clip_prologue` zeroes every finite negative and counts it in `nega_y` (master's rule; Ros2 undershoots an empty cell by an amount that grows as dt^3 and with the layer density, so no absolute cut fits: K2-18b, "Earth and K2-18b"); `populated_negative` rejects a trial that drives a gas the estimate weighs below zero; -inf and NaN fail `all_nonneg`; only a real accept is a certificate candidate (a held step wrote copies of one state into the window, longdy 0, and certified a column that never stepped, `tests/test_dt_min_frozen.py::test_held_steps_never_certify_a_column`); `ymix_next` / `atom_loss_next` on accept only; force-accept keeps `s.ymix`, and its condensation relax runs over `dt_min`, as master's does (`test_a_held_step_relaxes_condensation_over_dt_min`), so a second force-accept at exactly `dt_min` with no real accept between ends the run (reason 4; `DtMinFrozenError`, or `raise_if_frozen` after an outer jit; `tests/test_dt_min_frozen.py`). Six shipped runs: 0 force-accepts [M]. 16 cold W39b draws at rtol 0.05 and `dt_min` 1e-14: 5 froze, all in stage 2 from its first step; one force-accepted once and recovered; none recovered after two or more [M]. Exact only between refreshes: a photolysis or geometry refresh can change a mid-run trial (none seen frozen mid-run), and dt held just above the floor (h in (1, 2), so adaptive rtol or a failure outside the estimate) never counts and idles to the cap as before. A column holding none of a conserved atom would read a NaN loss, so `MissingAtomError` refuses it at setup unless the atom is in `loss_ex`; a non-finite gas sum stays non-finite in the condensing clip; `_adjoint_core._clip_dead_mask` matches; `tests/test_step_control.py`; silent | a 0-D VULCAN run with these rules froze a 0.66-dex CH4 error (maxichem notes) | no |
| C33 | a fixed step floor above the step the error estimate accepts on a fast species: once a force-accept keeps the state (C29), a trial failing there can only repeat | `vulcan_cfg.py:135` `dt_min` 1e-14 | `default.yaml` `dt_min` 1e-15; declared in `tools/audit_master_parity.py`; `tests/test_dt_min_frozen.py` | 5 of 16 cold W39b draws froze at rtol 0.05, measured before C30 counted M as a collision partner ("Differences from VULCAN master"); 6 of 6 shipped `.vul` bitwise [M] | no |
| C35 | molecular-diffusion boundary rows weigh the neighbour cell with the boundary cell's gravity, so the first and last interface fluxes differ between their two sides and the column is not conserved (was P9) | `op.py:1549-1558` and the same rows in `diffdf_settling` and four Jacobian builders | `compute_diff_grav`: `g[1]` in the bottom row's `y[1]` coefficient, `g[-2]` in the top row's `y[nz-2]` coefficient; `test_closed_transport_conserves_the_weighted_column`; the oracle copy through `ORACLE_CODE_DELTAS_REPEATED` | closed trace-H Earth H/N +16% at 1.3e15 s -> -0.3% at 1.6e18 s; shipped columns <= 0.019 dex, gate counts unchanged ("Stage repair and element budget") | no |
| C36 | CH3SCH2 NASA-9 file holds the ethylthiyl isomer CH3CH2S (the raw Burcat entry `C2H5S ethyl thio radical CH3CH2S*`, Hf298 23.324 kcal/mol; the table has no CH3SCH2 entry) | `thermo/NASA9/CH3SCH2.txt` | rebuilt as a NASA-9 fit of the RMG-database SulfurLibrary table for CH3-S-CH2 (Hf298 33.53 kcal/mol, S298 71.55 cal/mol/K, Cp at 300-1500 K) by `tools/ch3sch2_thermo/make_nasa9_file.py`; `ch3sch2_thermo`, declared | G +9.5 to +8.8 kcal/mol at 200-400 K; K2-18b 1876 -> 1956 steps; the two DMS networks only; sizes in "Earth and K2-18b" | no (the three pinned clones carry the same file) |
| C38 | diffusion-limited escape: the RHS adds the flux only under `use_topflux` (Earth and HD209 listed escape that did nothing), the upwind Jacobians add `top_flux/y` with no RHS term and too large by `dzi[-1]`, the central ones none, and a heavy species could get an inward flux | `op.py:1487-1490`, `:1686-1689`, `:2102-2107`, `:2426-2431`; refresh `op.py:989-993` | escape applies whenever `diff_esc` is set; `atm_refresh.update_phi_esc_jax` clips the flux to [-max_flux, 0] and runs on every accepted step; `_ros2_stages` puts `top_flux/(y_top dzi)` on the diagonal of every scheme and scales the stage-2 flux by `yk2`; a listed species opens the column (`_validate_open_column`); `test_escape_is_a_first_order_loss_at_the_top`; no oracle case exercises escape (`test_default_master_parity` case 2 dropped its inert H escape) | none shipped: Earth and HD209 now ship `diff_esc: []`, which their inert lists equalled; real escape on either is a science change not made | no |
| C39 | surface values (`use_fix_sp_bot`, the H2/He pin) are reset after each step only: the implicit solve lets the cell drain, and once dt nears the time transport takes to empty the bottom layer the column above is solved against the drained cell, then certifies | `op.py:2935-2956`; the row's error is dropped there (`delta[0] = 0`) | `_loop_body._held_cells` puts the cells in the step's `fix_mask`, and `_adjoint_core._make_body_map` holds the same cells and pins before the balance, one runner step to round-off; the reset after the step stays; `test_surface_pin_held.py`; the oracle copy is unchanged, since no oracle case pins the surface | shipped Earth 0.003 dex median, 0.15 at most (H2O_l_s in layer 1), 11156 -> 11179 steps; Earth with CH4 and CO fixed at the surface +25% and +42% in their columns ("Earth and K2-18b") [M] | no |
| C40 | (T/298)^n fits written without the 298^-n factor: CH3 + O2 + M (k0 2.6e7 low) and OH + OH + M (75x low at 300 K; its NIST record divides twice [I]); HO2 + HO2 as one falloff row where its two paths add (4x low at 298 K, 1 atm); in PHO, PH3 + M about 1e11 times the measured 1500 K rate and H + PH + M, neither as in Lee et al. (2024) | `NCHO_earth_photo_network.txt`, `PHO_full_photo_network.txt`; CH3 + O2 + M and OH + OH + M also in `NCHO_full_photo_network.txt` and `SNCHO_full_photo_network.txt` | corrected in NCHO_earth and PHO_full only; `earth_peroxy_rates`, `pho_lee2024_rates`, declared; NCHO_full and SNCHO_full keep upstream's rows | NCHO_earth in the Earth column: O3 column +0.8%, H2O2 up to 5 dex above 1 mbar; PHO on HD189: PH3 -2.7 dex at 0.02 bar, 806 -> 736 steps; CH3 + O2 + M alone in SNCHO_full moves shipped Earth's CH3NH2 by -6.8 dex (3e-10 to 5e-17) and other gases above 1e-10 by at most 0.16 dex, 11204 -> 8794 steps [M] | OH + OH + M added to NCHO_earth, 8.2020 |
| L1 | `diffdf_settling_vm` drops the `vm` drift at the bottom interface | `op.py:1845-1848` | consistent; `test_diffusion`; silent | one cell, `use_settling` only | no |
| L2 | vm_branch setup `vm` rolls a 2-D array without `axis=0` | `vulcan3_vm_branch/build_atm.py:803` | `axis=0`; silent | 5e-10 at step 2 | no |
| P18 | `sflux-GJ1214.txt` pads 133.75-181.55 nm with 464 zero rows | `atm/stellar_flux/sflux-GJ1214.txt` | upstream's regenerated file, `gj1214_upstream_regenerated`; declared | 0 shipped; regeneration lowers every flux 1.392x | bb9255b1 |

C12 was drafted as a report to upstream; whether it was sent is not recorded.

Gate counts by fix [M], daw CPU, one change at a time on `e91db66`, where HD189 / HD209 /
W39b read the old pins 1495 / 1211 / 1260. Networks alone (C25, C26): W39b 1083, the others
unchanged. N(2D) alone (C27): HD209 1206, the others unchanged. Masses alone (C28): no count
moves. C29's code alone: all three bitwise. All of `e32dc86`: 1495 / 1206 / 1083. C30's
commit `8b30242`: W39b 1084, HD189's bits move and its count does not. C32: bitwise.

The counts do not follow the machine: 1, 2 and 6 CPUs and `--xla_cpu_max_isa=SSE4_2` (no
FMA) change the `.vul` hash on all three and leave every count and the exit longdy to about
1e-6 (0.0910, 0.0303, 0.0955 against 0.1) [M]. The gates read no fixture, and `oracle.yml`
runs them on x86-64, so they are pinned at daw's.

Port defects fixed back to parity, and JAX-only additions

| id | kind | upstream | port | size |
|---|---|---|---|---|
| C11 | JAX-only | give-up is a dt floor, `op.py:2515-2516` | `batch_max_retries` 110 + force-accept (`_decide_step`); `runtime_validation` refuses any other value, and any `dt_var_min`, `dt_min`, `dt_max` whose reject chain would outlast it | inert and now held so: at 1e-15 the 100th reject reaches the floor (87th from 1e11). Kept because removing it moves `run_jvp` on HD189 photo on [M] ("Approaches tried") |
| C16 | port defect (= P6) | `step_ok` binds `rtol` at import (`op.py:2489,2495`); writes reach only `step_size` (`:3111`) | `_Statics.rtol_accept` | 1058 of 2893 decisions on HD189_vulcan3 |
| C17 | port defect | bottom pins before delta and clip (`op.py:2945-2953`; `use_fix_H2He` `:2935-2941`) | pins before the rebalance; `test_use_fix_H2He` | 7.7e-3 on HD189 with `{'H2O': 0.5 EQ}` |
| C18 | port defect | photo-frequency switch waits for `trun_min` / `count_min` (`op.py:1069`, `:819`) | `switch_to_final` gate | HD189 switches after step 121 on both |
| - | port defects | all-NaN state raises (`op.py:1055`) | `longdy=+inf` (`test_nonfinite_never_converges.py`); clip on post-solve `ymix` | NaN once scored converged |
| C21 | JAX-only | refresh only at `count % update_frq == 0` (`op.py:904`); `stop()` on chemistry (`op.py:1056-1085`) | "Certificate candidate" block + `real_terminate` | see "Certificates" |
| C22 | JAX-only | none | `OuterLoop.run_jvp` (`_make_runner_jvp`); vulcan-forward `converged_y_jvp` | see "Certificates" |
| C23 | JAX-only | unweighted per-step loss only (`op.py:2485-2490`) | `budget_ok_next` + `real_terminate`, on `composition.budget_columns`; `test_element_budget_certificate.py`; vulcan-forward seeds `budget_ref`/`budget_err` per theta | see "Stage repair and element budget" |
| C24 | port defect | `fix_y` snapshot before the relaxation (`op.py:871-873` before `:898-902`) | `activate_fix_species` before the `conden_branch` cond; `test_conden_fix_species_pin_matches_master` | H2O_l_s column max cell relerr 1.0 -> 5.2e-15; 0 shipped |
| C34 | JAX-only | NH3 pin level from the one-step test `y >= n_0 * sat_mix` (`op.py:882-889`) | `activate_fix_species`: `nh3_conden_top` for NH3 under `use_relax`; `test_fix_species_level.py` | Jupiter NH3 at 0.097 bar 0.77 dex between two certified states -> one; `Jupiter.yaml` only |
| C37 | JAX-only | `stop()` on chemistry and flux only (`op.py:1056-1085`) | `drift_proj` in `_loop_body`, read by `_certified` and `certificate_failures`; `test_column_drift_certificate.py`; off at `drift_tol: .inf` (not traced) | none by default (HD189 bitwise); see "Certificates" |

B. Found in upstream, kept at parity

| id | defect | upstream | port | size | fixed upstream |
|---|---|---|---|---|---|
| P1 | unweighted atom-conservation diagnostic feeds `step_ok` and the adaptive rtol | `op.py:2472-2487` | `body_fn` `atom_loss_new` | unmeasured; a fix re-baselines | no |
| P2 | two-stream pole `ll = -w0/(1/mu^2 - (1-w0)/edd^2)`; the clip is dead code | `op.py:2652`, clip `:2666` | `photo.compute_flux_jax` | 0.1-0.5% of cells, diffuse flux only; kept: only cells within 1e-9 of the pole move, and one exactly on it fails as a non-finite flux | no |
| P3 | condensate mass in the gas mean molecular weight | `build_atm.py:520-525` | `atm_setup.compute_mean_mass` callers | condensation only (0.13% of mu on Jupiter); kept: hydrostatics wants the total loading, so only the moldiff term is off | no |
| P4 | `atm_type='table'` stale `pico` for `dz` | `vulcan.py:118` -> `build_atm.py:406,530,554` | same | `dzi` up to 12%; not live | no |
| P5 | `const_lowT` sum omits NH3, He as remainder | `build_atm.py:48`, `:213` | `ini_abun._load_const_lowT_y` | He/H 0.83% low at 10x N; not live | no |
| P7 | photolysis quadrature skips the bin-grid join interval | `op.py:2771-2780` | `photo.compute_J_jax_flat` | HO2 J 0.06% (W39b) / 0.32% (HD189), others <= 0.05% | no |
| P11 | C2H4O, CH3NO2 listed twice with different masses (HCS's two rows agree since C28) | `all_compose.txt:76/158, 118/161` | `composition._PARITY_DUPLICATES` (first row kept; it excuses the mass only, an atom or charge count that disagrees is refused, and the projection reads the same first rows) | moldiff 7e-5 | no |
| P12 | H2SO4 mass inconsistent with the S row (the CS family corrected by C28) | `all_compose.txt:143` | same | ~0.2% on trace masses | no |
| P13 | `CH3SH_branch.csv` grid non-monotonic at the tail | `thermo/photo_cross/CH3SH/CH3SH_branch.csv:142-143` | same | unmeasured | no |
| P14 | TiSNCHO ships three reactions twice | `thermo/TiSNCHO_photo_network.txt:537-542` | `parse_network(duplicates_ok=True)` | 0 (unselected) | yes |
| P15 | SNCHO_C3 ships `C2H2 + C -> C3 + H2` twice, different rates | `thermo/SNCHO_photo_network_C3.txt:474,479` | same | 0 (unselectable) | file renamed away |
| P16 | rate fits evaluated outside their stated T range | `op.py:166,170` | same (`rates_jax`; no advisory) | see "Parity numbers" | no |
| P17 | `diffdf` and `lhs_jac_tot` build `ysum` from different predicates | `op.py:1505` vs `:1981` | matches the derivative of `diffdf`; `tests/test_diffusion.py` tolerance | LHS only, a few S8 diagonal cells | no |
| P19 | arithmetic layer-mean actinic flux | `op.py:2709` | `photo.compute_flux_jax` `ave_dir_flux` | see "Photolysis decisions" | no |

Master-only defects, already better here (do not "restore parity")
- Optical depth vs single-scattering albedo: master's `compute_tau` sums `photo_sp
  U ion_sp` with T-dependent cross sections while `compute_flux`'s `w0` uses the
  T-independent table (`op.py` ~2621-2672); the port builds both from one
  `PhotoData`. 0 shipped; with `T_cross_sp = [SO2, H2S, H2O, CO2]` column J moves
  up to 24.6%; on HD189 with `T_cross_sp = [CO2, H2O, NH3]` J differs by up to 93% in some bins [M, port audit at
  `e9cee8b`]: quote no parity result for such a run.
- Not inherited: FastChem's shared I/O filenames (`build_atm.py:128,131,153,169`);
  `np.nanmax` on an empty selection for a dark column (`op.py:2737`); `S4` absent
  from `sat_sp_list` (`build_atm.py:787` vs `:832`); kinetic NH3 condensation
  looking for `NH3_l` (`op.py:1151`, a silent no-op); `check_conserv` byte-string
  names under NumPy < 2 (`make_chem_funs.py:719-725`); example configs that cannot
  start (`op.py:836,840,848`); the `fix_species` cold-trap tie (`op.py:888`
  raises); `use_relax` truthiness (`op.py:1121`, `:1153`; the port gates per
  species in `conden`).

## Known bugs, all repos

Do not trim this list in a cleanup; an entry changes only when its bug is fixed or re-measured. Detail is in "Parity
ledger" or the named repo's notes.

- vulcan3, inherited from upstream and kept: P1 unweighted atom-conservation diagnostic; P2 two-stream pole; P3
  condensate mass in the gas mean molecular weight; P5 `const_lowT` initializer; P7 photolysis bin-grid join interval;
  P19 arithmetic layer-mean actinic flux.
- vulcan3, steady-state adjoint audit (`audit_adjoint_scope`): fixed with the C29 rule change; the clip mask again
  excludes every finite negative, and the runner rejects only a populated gas going negative, which the scan covers.
- vulcan3, measured nil: the tangent of a reverse rate with K_eq > ~1e154 reads 0 (JAX's `kf / K` tangent holds K**-2,
  which underflows); those rates are below 1e-150 cm3/s (1e-166 to 1e-232 at 250 K on HD189's column).
- vulcan3, inherited from upstream, P4 (`atm_type='table'`): the table replaces the pressure centres after the
  interfaces were built, and the interfaces are not rebuilt (upstream the same order: `vulcan.py:118`, then
  `build_atm.py:406`); `dzi` up to 12%. Every shipped config, W39b included, reads `atm_type: file`. A fix is owed
  before a table route is used for science.
- vulcan3, both codes, no shipped effect: the He thermal-diffusion factor 0.145 is overwritten by the >4 amu loop's
  0.25 (`atm_setup`).
- vulcan3, measured unreachable: `K_eq_array` clips only the exp() argument (`rates_jax._EXP_ARG_MAX` 709), not log K;
  the largest delta_n < 0 log K over 100-6000 K is 433.6; NCHO and SNCHO overflow only below 58 K. Fix only if a
  config below ~60 K ships (clip the whole log K, re-run the gates).
- vulcan3, refused, no shipped effect: K_eq underflows to 0 only below 80 K (every shipped network; smallest K
  at 100 K is 1e-226) [M, a 50-6000 K sweep at code state 61d49b6; the 50 K case is `test_an_underflowed_equilibrium_constant_is_refused`]; there k_fwd / K has no finite value
  (master divides, `op.py:304`), so `fill_reverse_k` writes NaN and `setup_var_k` raises. The coldest shipped column
  is Jupiter's 108.7 K.
- vulcan3, K2-18b inputs kept as received: the CH3SO NASA-9 file holds another isomer's data (CH3SCH2's did, until
  C36), CH3SCH2 is destroyed only by its own decomposition and the reverses of the rows that form it, and the
  network lacks an O3 formation row and O3 photolysis; the config is a numerics case
  ("Earth and K2-18b").
- vulcan3, both codes [I for upstream], Jupiter: the `fix_species` pin freezes each condensate through the whole
  column at its value at the pin step, so the trace ice above the cloud top (NH3 ice below 2e-8 at layers 58 to 60,
  against 1.2e-4 in the cloud) is a snapshot of a transient: about 1 dex between machines and between pin times.
  The gases and the cloud body are not affected ("Earth and K2-18b", the Jupiter entry).
- vulcan3, the EQ seed below about 225 K: no column method is settled there ("Differences from VULCAN master",
  Inputs and data); layers at 400 K or more are checked against the layer alone.
- vulcan-forward: the photolysis-cadence switch ignores a profile's `yconv_min` override (timing only).
- jwst-transit-authority: the mixed-segment bin.

## Operational

- The JAX persistent compile cache key ignores `XLA_PYTHON_CLIENT_MEM_FRACTION`. Job 93577 loaded entries compiled at
  fraction 0.04 and produced wrong pass-1 results (6114 ticks / 1679 unconverged vs 7658 / 237). Any process at a
  fraction other than 0.90 needs a private cache dir.
- The cache was write-only while `photo_sp` was a set (the hash seed permuted `cross_J` rows); `sorted(photo_sp)` /
  `sorted(ion_sp)` fixed it (`2fdc66b`; HD189 `count_max=3` 30.0 -> 1.6 s warm). Localize a miss with
  `JAX_DEBUG_LOG_MODULES=jax._src.cache_key` and `PYTHONHASHSEED=0`. `dt_max` is not in the model cache key: compare two
  values in two processes.
- daw's RTX 6000 Ada (FP64 at 1/64) is a development device: bitwise
  reproducible, W39b 207-213 s against 101 s on one CPU core.
- On daw an HD189 CLI run given 12 cores stalls: over 10 min at 12 busy threads against 67 s on one core, with either
  seed direction [M]; HD209 and W39b do not. Three full-tier HD189 subprocess tests timed out that way under `-n 6` on
  12 cores. With `OMP_NUM_THREADS=1` and `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false
  intra_op_parallelism_threads=1"` the gate and matched-step tests pass in 10 min. Cause not found.
- With multi-threaded Eigen on daw the vmapped Ros2 step's `sol` is bitwise the single step's, and `yk2` differs by
  one ulp of `sol` at one HD189 cell (layer 149, species 2), the same cell on every run, where the single step's delta
  is an exact 0; single-threaded both are bitwise [M]. `tests/test_vmap_step.py` holds delta on the scale of `sol`.
- The `use_print_prog` progress block (`legacy_io.Output.print_prog`) goes through `logging` at INFO. The CLI configures
  logging to stdout, so it still prints there; a Python-API caller sees it only with a handler at INFO.

## Evidence behind the numerical rules

Rules whose evidence has no section of its own.

- float64: "Approaches tried", float32 in the step.
- Analytical Jacobian vs jitted `jacrev`: agrees to 2.8e-15 (NCHO), 15.7x (NCHO ni 69) / 18.4x (SNCHO ni 89) faster with
  the old chunked scatter, more with the gather form. Jit both sides (un-jitted `jacrev` inflates NCHO to ~35x).
- Where-zeroed numerator, denominator 1: a NaN batched tangent on TOI-7169 b (jwst-transit-authority 0.51.0) was `0 *
  inf` from sub-atol cells (S8 at 6e-150 cm^-3) under `jnp.max`'s JVP, a rewrite XLA does only unbatched. Repro
  `max(stack([x[0], sqrt(x[1]) * 0]))` at [1, 0]: plain tangent 1.0, vmap NaN. Guard in
  `test_nonfinite_never_converges.py`.
- Fixture arrays as jit arguments: closed over, the HD189 tangent of `chem_jac_analytical(y) @ x` read 1e42 against 1e23
  eager; as arguments it agrees to 1e-15.
- Clip on the post-solve `ymix`: fed the pre-step `ymix`, 267 / 204 / 204
  negatives survived at dt 1e4 / 1e8 / 1e12 and steps master accepts were rejected.
- `conver_ignore`: before C20, HD189 `[]` and `['HC3N']` both took 1495 steps (atomic C controls); a 13-hydrocarbon list
  from a hand-patched master copy gave 1296 by shrinking the metric. Every shipped run converges on the loose branch
  (`longdy < yconv_min` 0.1 with `longdydt < slope_min`, `op.py:1056`; `slope_min_*` keys).
- `vm` in-loop: freezing it at setup put He 0.43 dex and CH4 1.7 dex off at `const_Kzz=1e7`, photo off (<= 0.16 dex
  after). The scheme matters only at low Kzz: HD189 (Kzz 1e10) central vs hybrid <= 0.008 dex, at `const_Kzz=1e7` up to
  2.7 dex in CO/H2O. Steps, central / upwind-then-central: HD189 vm_branch 1590 / 2201, vulcan3 1495 / 2102; W39b both
  codes 1202 / 1301.
- Gravity from `Mp`/`Rp`: `default.yaml` once shipped a different `Mp` from
  `HD189.yaml` (gs 2139.7705 vs 2140, per-layer J up to 7%).
- Condensation not differentiable: the pinned S8 tangent vs FD has relative error ~0.91.
- Abundance file before a cross-code number: HD189, both converged, floor 1e-12: upstream defaults 2.0e-1 median / 8.8e1
  max; network AND composition matched 3.8e-6 / 4.5e-2.
- Batched vs solo: at one step they differ only in `mu` (1 ulp; the einsum in `update_mu_dz_jax` sums in another order
  under vmap); the dt controller amplifies that to 1e-2 in y within 150 steps on a marginal column. The EQ seed,
  vmapped, summed in another order (4.1e-15), hence `custom_vmap` + `lax.map`.
- Wall-time ratios need `user+sys ~ real`: `tools/bench_table1.sh` enforces it, HD189 only. Its VULCAN 2 runs the clone's root `vulcan_cfg.py`
  (HD189's inputs, but nz 120 and adaptive rtol 0.25), so its step count is not the shipped case's. Its copy carries the declared code and data deltas and runs at
  `PYTHONHASHSEED=0`, so both codes read the same network and thermo; no Table 1 count is measured under that protocol.
- Step counts against VULCAN 2 (oracle.md "Step counts") [M], free convergence, daw x86-64 CPU, vulcan3 at `9ee5df8`,
  exoclime@80f75b9 with the declared code and data deltas, `PYTHONHASHSEED=0`: VULCAN 2 / vulcan3 HD189 1590 / 1495
  (0.940; VULCAN 2 repeated 1590), HD209 1211 / 1206 (0.996), W39b 1082 / 1084 (1.002).
  `test_step_count_within_10_percent_of_vulcan2` holds it, 6-9 min a planet on two cores. The maintainer decided it runs
  in the release gate, in `oracle.yml`'s `step-counts` job, one planet per job beside the full tier: inside the
  full-tier step it took the tier past its 90 minutes on the runner [M, one dispatch at `ae21fef`]. VULCAN 2's cfg:
  upstream's HD189 example under the shipped config, except `INTENTIONAL_JAX_DELTAS` (`dt_max`, `dt_min`, `nega_cut`, BC
  files) at upstream's values; the config's network (W39b: the vendored 2025 file over the clone's older one),
  atmosphere and flux are copied in. The seeds differ: FastChem lacks H2CS, CH3CCH, CH2CCH2.
- CI: unpinned, it resolved jax 0.11.0 with 3 failures of 258; `test_vmap_photo_batch`'s bit identity breaks from jax
  0.10. The 16 GB runner was killed in two of six runs at four workers (~15.8 GB); conftest clears JAX caches per module
  and CI runs three workers (two if it is killed again). jax floor 0.5.3: older versions lack `optimization_barrier`
  batching or AD rules. `photo_pallas` is written in Pallas `load`, `store` and the Triton backend. jax 0.9.0 removed the
  first two, and the kernel refuses a jax without them [M, the refusal on the 0.9.0 and 0.12.1 wheels]; Triton is deprecated
  from 0.11.0 [I, JAX's Pallas changelog]. The kernel itself is measured only at 0.6.2.
- `oracle.yml` runs one process per slow test: in one process the runner was shut down
  during the W39b tangent certificate (12.6 GB of a 16 GB runner) twice. It rebuilds the
  fixtures at HEAD: the tracked arm64 fixtures passed both tests that failed there.

## Solver conditioning

The factorized matrix is `I/(gamma*dt) - J`; on a converged HD189 state its blocks reach cond ~1.4e18 at the run's dt
(3.8e4 s) and ~6.7e23 at dt 1e11. Synthetic diagonally dominant blocks (cond ~4e2) pass anything. Block-Thomas pivots
only within a block, so on imposed large dt its relative residual blows up where banded LU does not (dt 1e11: 2.8e3 W39b
/ 8.5 HD189 vs 9.5e-13 / 7.4e-15). No run reaches those dt (every solve instrumented):

| run | steps | max dt | max residual | solves > 1e-6 |
|---|---|---|---|---|
| HD189 / W39b CLI gates | 1495 / 1202 | 3.8e4 / 8.7e5 | 1.7e-11 / 8.4e-12 | 0 |
| 6 production prior draws (nz 62, cold) | 19161 | 5.7e6 | 9.8e-11 | 0 of 38322 |
| 9 production warm proposals | 41251 | 9.5e5 | 2.7e-10 | 0 of 82502 |

- Block-local pivoting can fail where banded LU does not: the outside review's
  generic 2x2 counterexample ([[0,1],[1,1]]) gives NaN. No physical W39b matrix has
  been shown to fail; `check_real_blocks` holds real stage blocks at the run's dt, 1e6 and dt_max to LAPACK `gbsv`'s residual, on HD189 and W39b fixture states only.
- Reverse mode through the block solve is componentwise backward stable (Oettli-Prager 3.8e-14..2.4e-12 at dt 1e11)
  although a normwise residual against a random rhs reaches 1e23. The cotangent is the transpose of the primal sweep on
  the same factors; a fresh factorisation of A^T for `ffi` failed the W39b sensitivity regression (top pair 876/875
  instead of 1/2), so reverse mode through `ffi` is refused (`test_ffi_refuses_reverse_mode`).
- `test_solver_fast.py` bars: `cand <= max(2 x cur, 10 x gbsv)` against LAPACK `gbsv`; GPU batched cuSOLVER LU differs
  from unbatched by up to 1.3e-3, so the vmapped `fast` solve is judged by residual; `ffi` tangent bar 5e-2 (`fast`
  1e-5; a wrong tangent reads ~0.66). A direction scaling every operand by one factor has an exact tangent of zero: test
  along a dt-shift-plus-noise direction.
- These numbers are 0.6.0-anchored; `tests/data/adj_state_*.npz` are conditioning inputs, not chemistry validation.

## The dt controller has no headroom

- `_step_size` is an I-controller with `h_factor = 1` at `delta = safety^2 * rtol`; measured median `delta/rtol` 0.81 on
  HD189 and HD209; the largest acceptable step is 1.23x the one taken. Upstream's is identical (`op.py:3105-3124`): any
  change breaks bit-parity with both oracles.
- One trace cell sets the step (C3H2 at layer 133, just above `atol`); masking to
  cells above 1e-6 VMR still gives delta 0.27-0.30: the ceiling is physics.
- dt -> inf IS Newton (k1 identical to 10 digits at dt 1e15 / 1e30). At the converged state `max|f(y*)| = 1.4e21`
  against production/loss ~1e28: a fixed point of the step map, not a zero of f.
- The convergence window is not a step window: `lookback_index` takes the ring slot closest in time to `t * st_factor`
  (0.5); `conv_step` 500 is only a floor. An uncapped dt band certifies cleanly and is 43% wrong on H2O.
- The one clean step-count lever is the photolysis cadence: 100/5 -> 1/1 takes HD189 1495 -> 940 steps, within 9.6e-5 of
  a long reference. Not a measured wall win; the parity configs keep 100/5 and 5/5.

## Stage repair and element budget

- The leak: on the JWST tool's WASP-39 b photo-off column (nz 100) at `dt_max=1e11` the operator-weighted O/H ratio runs
  0.769 -> 0.543 and S/H 0.872 -> 0.022 by the certified exit (5040 steps), no step rejected. With transport off the
  worst-layer |dS/S| per step is 5.6e-6 at dt 1e8, 5.8e-4 at 1e11, 0.44 at 1e15: the conserved directions of
  `I/(gamma*dt) - J` are its near-null ones. Photo-on columns step at 1e5-1e7 s and conserve to 0.01%.
- The repair restores `c0 a^T k - a^T T k = a^T b_tr` per layer after each stage solve by adding the defect to a FIXED
  reservoir (a switching one would couple two rows). In a layer with pinned species see the next bullet. Per-step O change at dt 1e11
  / 1e13 / 1e15: +6.1e-5 / -1.3e-3 / -1.7e-3 unrepaired, +5.5e-7 / +5.5e-5 / +5.5e-3 repaired; cost 26.4 -> 26.9 ms per
  step. At dt 1e17 the correction is as singular as the system, hence `DT_MAX_S` 1e15. The float64 step itself is
  unusable well below that (HD189 median species error 5.2e-4 at 1e11, 53 at 1e15); consumers cap their own `dt_max`
  (shipped Jupiter reaches the 1e15 s cap [M]). A large-dt NaN needs rate x dt above about 5e15; real transport rates sit
  at <= 1e-3 /s, and a NaN trial is rejected [M, an outside review's case].
- Pinned layers. A pinned row is dropped, so its layer gains or loses whole molecules of the pinned species that the
  stage vector does not show. Some element combinations do not change with them (for water C, N, S and H - 2 O); the
  exact solution keeps those, so the repair restores them (`composition.conserved_combinations`). The floor acts on
  the combination, not on its elements: with H under its floor and O above, water made or used would read as a defect.
  A pinned condensate whose condensation rate is off hides no exchange, and there every element is repaired. Up to
  `821f044` such layers were skipped, which after `stop_conden_time` meant the whole column, as the condensate is
  pinned in every layer. K2-18b at constant Kzz 1e10 and 1e11 [M, daw CPU, `scratch/pinned_leak/`], element columns
  against the start: before, S -61% and -58%, C -11% and -18%, N +5.7% and +3.7%, both certified; after, C, N and S
  -0.48% each and -0.78 to -0.82% (H -0.47% and -0.84%: the renormalisation's common mode), at steps to 1e12 s, and
  the column within 1.2% of the runs capped at `dt_max` 1e8 s for every species above 1e-10. Correcting only the
  elements the pin does not carry is not enough: H2 still leaked, the hydrostatic rebalance refilled the layers, and
  C, N and S rose together by 13% and 24%.
- Jupiter leaked too: its inert He column ended 4.4% above its start (H -0.85%) at 2.3e17 s; with the pinned layers
  repaired it moves by 5e-6 [M, same setup]. It needs its main carriers as reservoirs: on CO and N2, traces there
  (CO about 1e-9 to 1e-8), the corrections are as large as the cells once dt passes 1e9 s, and the run stalls at 1.6e10 s
  (10000-step cap, longdy 0.33). C on CH4 cures it; N on NH3 does not, and N2 is the better choice: NH3 holds under 1% of
  the N in 82 of 150 layers, N2 in 8.
- K2-18b's extra steps are the price of the pinned layers' repair [M, same setup]. Above 2.5e-6 bar photolysis leaves
  H2S under 0.1% of the sulfur, so a sulfur correction there is large for the H2S cell and the error estimate holds dt
  at 1e6 to 7e6 s instead of 1.3e7 s; the budget term costs nothing (2927 steps with it on or off), nor does C on CH4
  (2922) or N on NH3 as well (2939). Dropping corrections where the carrier holds under 1% of its element gives back the
  old count (1956) and the old column. Not adopted, for that column is the worse one: at `dt_max` 1e6 s, where the leak
  is small, the code with and without the pinned layers' repair agrees to 4e-5 dex (2921 steps, longdy 0.097), and
  against it the shipped column is off by 0.11 dex at worst (HCS at 1e-7 bar, median 3.8e-3), the unrepaired by 0.35
  (median 1.6e-2).
- `_tridiagonal_solve` is LAPACK dgtsv's partial pivoting as two rolled scans: `c0 - T_rho` is not diagonally dominant
  (-0.37 by column on HD189) and 0.7% of its sub-diagonal entries have the wrong sign, so an unpivoted sweep can hit a
  zero pivot (3x3 counterexample: rows (2,-2,0), (-1,1,-3), (0,2,4)).
- Floors and guard, re-baseline knobs: `_DEFECT_FLOOR` 1e-13 of the identity's own terms (without it the repair moved
  roundoff onto reservoirs and broke 20-step parity); `config.REPAIR_ABS_FLOOR` 1e-11 of the layer density, absolute
  because a relative floor never fires near steady state (it stalled the JWST tool's HD 189733 b Guillot preset at 30000
  steps against 1506 unrepaired); `_REPAIR_MAX_CELL_FRAC` 1.0 drops a correction larger than its carrier cell (W39b
  negative H2S band 12 -> 0 at dt 1e11 on the 2021 network, 49 -> 0 at 1e8 on the 2025 one; inert on the gates), but
  only where the reservoir holds under `_REPAIR_TRACE_SHARE` 1e-2 of the layer's element, so a main carrier keeps its
  correction (the hot-bottom columns below). Real leaks sit at >= 1e-7 of the layer, roundoff at <= 1e-10. Stage
  identity after the repair: 1e-13 at dt <= 1e11, up to 1e-11 at the cap, so its bar is 1e-10; a dropped correction
  leaves its layer's defect (8.2-8.7e-5 at dt 1e11 in an outside review's case [M]).
- The repair fixes element totals, not each species equation: the stage's species residual lands on the reservoir
  (backward error 0.017-0.029 on H2O at dt 1e6, 0.975 on N2H at 1e11, in an outside review's cases [M]; those trials fail
  the error test, estimate 0.26 and 0.30 against 0.2). The projection's roundoff can flip a minority species' tendency
  only with rates 2^55 apart; on real states it moves tendencies by <= 7e-7 relative with no sign flip [M].
- The electron, pinned in every layer under `use_ion`, carries no conserved atom, so its pin changes nothing in the
  repair. Every network row must
  conserve each element and the charge at load (`composition.refuse_unbalanced_rows`, VULCAN 2's
  `make_chem_funs.py:727-747`): an unbalanced row would otherwise load and the projection would hide it. All
  loadable vendored networks balance [M]. Gates unchanged on `fast` and `reference` [M].
- Reservoir choice and the species split [M, daw CPU, one core, `776ca9b`, `scratch/repair_split/` there; the
  projection kept on H2S, the repair's sulfur reservoir swapped, `element_budget_tol: .inf`, each run at its own
  certified exit; worst |dlog10 VMR| over cells above 1e-12]. W39b config, photo off, against an unrepaired run at
  `dt_max` 1e6 (509 steps; its own refinement error against `dt_max` 1e7 is 3e-4 dex): unrepaired at 1e11 loses 7.2%
  of S/H and is off by 0.066 dex (sulfur carriers 0.033-0.065); repaired on H2S at 1e11 S/H +8.6e-6 and 0.004 dex
  (sulfur carriers <= 0.0013, H2S 6e-5), at the 1e15 cap 0.03 dex (HNCO at the top; sulfur carriers <= 4e-4); on
  atomic S 0.008 dex, in S itself, every other carrier <= 1.2e-4; on SO2 0.0012 dex, SO2 itself 5e-4. The JWST tool's
  WASP-39 b photo-off column (nz 100, 459-step reference, refinement error 4e-4): H2S at 1e11 / 1e13 0.008 / 0.009
  dex (SO2 at 7.6 bar; H2S <= 2e-4); atomic S 0.035 dex in S, others <= 1e-4; SO2 0.015 dex in SO2, others <= 5e-5.
  Photo on (1084 steps), against the unrepaired run at the same steps: H2S 1.6e-6 dex, atomic S 4.8e-5 (in S); the
  SO2 run takes another path (1540 steps) and ends 0.11 dex off in SO2 at 7.6 bar, inside the 0.19 dex by which two
  unrepaired photo-on runs (`dt_max` 1e5 against the default) differ there. Reading: the bias lands on the reservoir
  species and is largest where that species is a trace, so the main carrier is the right reservoir; with H2S the
  split holds to 0.01 dex where the unrepaired step is 0.07 off. The swapped runs do not test large steps: with a
  trace reservoir the step stays small (atomic S and SO2 certify at 5e8 and 4e8 s in 206 and 1047 steps, whatever the
  cap; H2S reaches 2e12 s in 121).
- The repaired column does not depend on the step size where the unrepaired one loses all its sulfur [M, same
  setup, W39b photo off, the stopping test held off, every run integrated to 1e13 s]: unrepaired at `dt_max` 1e9
  S/H falls by 100% (10285 steps; sulfur carriers 8.6-17 dex low), at 1e11 by 15% (202 steps; 0.07-0.15 dex).
  Repaired on H2S at 1e9, 1e10, 1e11 and 1e12 (11171, 1368, 202 and 115 steps) S/H ends +3.7e-5 to +4.1e-5, and
  against the 1e9 run the others differ by at most 0.0014, 0.0015 and 0.0023 dex over all species (sulfur carriers
  <= 0.0015, H2S <= 6e-5). Not covered: a count of applied and dropped corrections by layer, photo on at large
  steps (it steps at 1e5-1e7 s).
- Other planets [M, daw CPU, one core each, `d52b662`, `scratch/conserve_planets/` there; HD189 and HD209, photo
  off, on their own network and on the 2025 sulfur network; X/H of the dz-weighted column against the run's own
  start]. That large-step test cannot be repeated on them with the error control on: the step settles at 1.13e5 s
  (HD189), 1.18e5 s (HD209) and 3.2e3 s (HD189 with sulfur) whatever `dt_max` is ("The dt controller has no
  headroom"), so the leak regime (1e8 s and up) is not reached. At those steps, 20000 of them with the stopping test
  held off: repaired, the worst element drift is 4.8e-6 (HD189, N/H), 2.4e-6 (HD209, N/H) and 2.8e-5 (HD209 with
  sulfur, S/H); unrepaired 1.1e-4 (HD189, C/H), 3.0e-3 (HD209, C/H) and 3.2e-3 (HD209 with sulfur, S/H), and the
  unrepaired column is 0.001, 0.012 and 0.006 dex from the repaired one. HD189 with sulfur stays at 3.3e-7 either
  way (it reaches only 6.2e7 s). With the error control switched off (`rtol` 1e6, steps forced to `dt_max` 1e9 or
  1e11 s, to 1e13 s) neither run is usable and the repair does not hold the budget: repaired HD189 ends with O/H
  +2.4% and C/H +5.2% at 1e11 and +110% and +240% at 1e9, HD209 -6% and -12% at 1e11, with 317 to 700 trials
  rejected for a negative; unrepaired, HD209 loses every element at 1e9. Reading: on these planets the repair is
  what keeps the budget at the steps they take (20 to 1000 times better), and it is not a substitute for the error
  control; where the extra atoms come from in the forced runs was not traced (the clip of negatives is the first
  suspect [I]).
- Open-column configs [M, daw CPU, one core each, single-thread XLA, `9f514c5`, `scratch/conserve_planets/` there].
  Closed variants (boundary fluxes, bottom pins, escape, condensation and the `fix_species` pin off; 12000 steps with
  the stopping test held off; operator-weighted column against the run's own start). K2-18b (X/H, steps to 1.4e7 s):
  repaired 1.2e-7 at worst (S), unrepaired S +9.7e-3, C +7.9e-4, O +8.1e-5. Jupiter (X/H, steps to 2e6 s, 3.7e8 s
  reached, not converged): 2.7e-8 repaired, 4.5e-7 unrepaired; its shipped 1e15 s tail has no closed check. Earth
  (X/N: hydrogen is a trace, H2O 1e-6, and sulfur is SO2 at 2e-10): to 1.3e15 s with steps to 4e12 s, H/N +16%, S/N
  +4.1%, C/N +0.39%, O/N -6.7e-4, the same with the repair off and with the projection off as well. That drift is the
  molecular-diffusion boundary rows (P9), not the stage leak: with `use_moldiff` off the same run, to 3.2e18 s at the
  1e15 s cap, ends at H/N +6.3e-6, C/N -2.5e-6, S/N +1.6e-4. With molecular diffusion on it grows with steps and
  time, not with the step size: at 1.1e11 s it is 1.2e-6 in 475 default-cap steps and -2.3e-3 in 12000 steps capped
  at 1e7 s; at 1.1e13 s, +1.3e-3 in 494 steps. As shipped, repair on against off (worst cell above 1e-12): Earth
  2.3e-6 dex (11216 steps both), K2-18b 9e-4 dex (1876 both), Jupiter 0.1 dex in NH3 ice at 1 bar with the gases
  closer (7246 and 7241 steps). A shipped open column has no closed total, so only that comparison reads there.
  Reading: P9 is negligible for a bulk element and reaches 16% for a trace element over 1e15 s; shipped Earth stops
  at 1.4e11 s.
- P9, cause and fix (C35) [M, daw, same setup, `4e20488`, measured with the fix as a patch in the scratch driver;
  an outside review computed the same result on three atmospheres]. The gravity-mode interior rows weigh each cell's
  density with that cell's own `g`; upstream's bottom row uses `g[0]` on `y[1]` and its top row `g[-1]` on `y[-2]`
  (`op.py:1549-1558`; `compute_diff_grav` did the same before C35), so the first and last interface fluxes differ
  between their two sides. With `g[1]` and `g[-2]` in those two off-diagonal coefficients the weighted column
  telescopes on a fixed grid. The upwind drift (`use_vm_mol`), the settling velocity and the advection terms already
  did; central diffusion with settling carries the same gravity rows and is corrected with them. Closed Earth with the patch: H/N -3.0e-3, S/N
  +7.2e-4, C/N +2.1e-4 at 1.6e18 s (unpatched +16%, +4.1%, +0.39% at 1.3e15 s); the remainder was not traced. Shipped
  configs with the patch, against without (worst cell above 1e-12): HD189 0.014 dex (O(1D), top layer), HD209 8e-4,
  W39b 2e-5, with the counts unchanged at 1495, 1206 and 1084; K2-18b bit for bit (upwind); Earth 0.019 dex and
  11216 -> 11148 steps; Jupiter 7246 -> 7162 with the frozen ice moved. Adopted as C35: the oracle copy takes the same
  correction, and the numpy reference and the fixtures follow.
- Not fixed by the repair, and corrected since (C35): the moldiff boundary rows (P9, +6.6e-19 to +7.9e-18 /s
  of column gain); they set C23's tolerance floor.
- C23 accumulates each accepted step's operator-weighted column change (`ini_abun.column_atoms`;
  `operator_column_weights`: `w_0 = dzi[0]`, `w_j = 0.5*(dzi[j-1]+dzi[j])`, `w_last = dzi[-1]`, so a zero-flux update
  telescopes) on that step's own grid over the fixed t=0 column, RELATIVE TO H. The absolute column carries the
  renormalisation's common mode (-1.04e-2 on every element on the planner's WASP-107 b column; as X/H 2.1e-6). Tolerance
  1e-2: 370x headroom on the worst photo-on gate, 4.6x on a photo-off column. Eight knobs open the column (`use_topflux`, `diff_esc`,
  `use_botflux`/`v_dep`, `use_fix_sp_bot`, `use_fix_H2He`, the `fix_species` pin, `use_sat_surfaceH2O`,
  `use_condense`: the hydrostatic rebalance scales the gas only and the condensate is clipped at zero). A flux file
  opens every element. The others move whole molecules, so the budget sums the combinations those leave unchanged
  (`composition.budget_columns`) and judges them against H, or against the first closed element where H is open; K2-18b
  ships 1e-2 on C, N, S and H - 2 O. Setup refuses a finite tolerance with fewer than two closed columns (shipped
  Earth and Jupiter: `.inf`). A mostly-steam column has little H - 2 O, so its budget is noisy [I]. A `loss_ex`
  containing H is refused. Precedent: KPP's invariant-preserving Rosenbrock, CVODE
  projection, Sandu 2001 (doi:10.1006/jcph.2001.6750).
- The "strong-Kzz top boundary collapse" of W39b domain extensions was this leak in a 3000-3500 K bottom: since 0.6.0
  the 50 bar -> 5e-9 bar column converges in 885 steps, every element within 5.4e-5; pinned upstream hits its 3000-step
  cap with S +32%, and its Kzz-capped twin "converges" at 5965 steps with S -21.5% (C23 rejects it 21x over). No shipped
  config has a >= 3000 K bottom cell.
- The survey's 100 bar bottom reaches that regime (vulcan-retrieval notes "Design records", the chemistry bottom): a
  TrES-4b column at Tint 700 K, Kzz 1e9 (4000-4432 K at 65-100 bar) ends at the 10000-step cap with S budget drift
  +3.43 and bottom S/H 4.5x its start [M, daw CPU, `bc718ef`, `scratch/hot_columns/`]. The stage solves leave a
  per-layer S defect of 1-54% of the layer's S at block condition numbers 8e17-9e19 (sparse LU and one refinement step
  alike); the repair's H2S correction there reaches 3.6x the cell, H2S holding 16-27% of the sulfur, so the plain
  cap dropped it and a step gained up to 22% of column S. Without the cap the same column certifies at 2757 steps with
  the budget within 2.4e-8; with the cap limited to trace reservoirs (`_REPAIR_TRACE_SHARE`) at 2157 steps, budget
  within 8.1e-9, longdy 0.098 [M, daw CPU, `49d6d75` plus the rule, `scratch/hot_columns_r2/`]. Not adopted: a second
  pass putting a dropped correction on the main carrier (more code for the same result).
- HD189_vulcan3 is a marginal count: its top moves with any bit-level change (2607 / 2702 / 2803 / 2603 / 3242 across
  such changes). With `photo_switch_longdy_thresh` pinned at 1.0 (it is derived as `yconv_min * 10`, so pin it in any
  photo-on convergence study) a tolerance ladder runs 2776 -> 8715 steps and the shipped column sits 5.3e-3 (top-decile
  median |d ln VMR|) from the 8715-step reference. The end message names `count_max`, not the `count_max_dyn` it hit
  (cosmetic).

## Certificates

C21 (geometry), C22 (tangent) and C37 (column drift); C23 is in "Stage repair and element budget".

- C21: HD209 photo-off certifies at 192 steps with mu 26.30% off what its ymix implies; tightening the chemistry alone
  leaves 6.6%. With the term: tol 1e-4 303 steps / 5.0e-5 from a cadence-1 reference, 1e-3 297 / 3.1e-3, 1e-2 252 /
  2.0e-2. On HD189_vulcan3 1e-4 never certifies. The norm is mu/g/Hp/dzi/Hpi only. Never below `count_min`, so
  matched-step parity is bit-identical.
- C22: `run_jvp` applies the primal's reduction to the tangent (`_longdy_reduce(..., diff=dy - dy_lookback)`), per cell
  and absolute, so the direction is read in FD-step units. HD209 photo-off d/d ln Kzz certifies at 297 steps, 6.1e-4
  from central FD; W39b photo-on at 1536 accepted steps (primal 1202), 6.7e-3 from FD above 1e-4 VMR (corr 0.99982).
  `run_jvp`'s tangent is bit-identical to `jax.jvp(runner)`'s at equal step counts.
- The AD-build `dt_max` 1e5 s cap lives in jwst-transit-authority's `AD_BUILD_OVERRIDES`: on the planner's WASP-39 b
  eclipse column caps 1e4..3e6 certify at corr 0.9976 against FD and agree to >= 0.999995; uncapped it does not certify.
  A cap on the cold solve (W39b 1363 -> 2487 steps, spectrum up to 6.23 ppm) was decided against.
- C37: the largest |N_now - N_lookback| / N_now * t / (t - t_lookback) over gas columns N holding at least
  `drift_mix_floor` of the gas column (outside `conver_ignore`), against the long-dy look-back slot: the change if the
  run went on as long again. On the end states of the shipped runs at `drift_tol` 0.05, floor 1e-8 [M, daw, look-back
  slot, `scratch/drift_cert/`]: HD189, HD209, W39b, K2-18b and Earth below 1%, Jupiter about 2% (N2, CO, HCN, C2H6).
  Rerun with the term on, all six end on the certificate at their shipped step counts (Jupiter 0.023 at the end,
  C2H4). Without the floor, trace radicals trip 1%: Earth
  CH3NH2 +100% (3e-10), CH2NH +144% (1e-14); W39b C3H2 -6.5% (5e-18). The water-world K2-18b column would fail at
  its certificate (69,780 steps: C3H4 +128%, C6H6 +70%, CH4 -7%; DMS +59% at 5e-10, counted with a floor <= 5e-10)
  and still at 104,698 steps (C3H4 +82%, CH4 +12%, DMS +29%) [I, from the saved rings; not run with the term
  on]. The projection matched a continued run: +17% DMS predicted over 1.6e13 s, +12% measured. Other
  horizons fail: a full-column mixing time is too short to catch the water world, and a boundary gas's column over
  its influx gives 4.5e21 s for Jupiter's H2O. Off by default.

## Adjoint record

- Every route that linearizes `df/dy` or iterates the bare body map fails on conditioning (`||f(y*)|| = 1.56e21` against
  production/loss ~1e28; >= 8 eigenvalues outside the unit circle). The shipped route needs log-abundance coordinates,
  QR deflation of the atom-count left-null vectors and LGMRES on the renormalised Ros2 solver map
  (`steady_state_grad.SOLVER_MAP = "renorm"`, the only map: HD189 CH4 6.6% -> 0.7%, HD209 r121 35% -> 1.1%).
- `body_dt` is the run's final time step, `float(final.dt)`, required (the old default 1e7 failed the audit on three of
  four cases). It is the controller's next proposal: 5.8e-7 (HD189) and 4.3e-6 (W39b) relative from the last step taken
  [M]. The post-step rebalance rescales the top layer by 41% per 2e6 s step on W39b, so the fixed point moves with the
  step. Worst cell defect at the final time step, then at 1e7 (error above 0.3) [M]: HD189 (3.8e4 s) 4e-6, 1.9; HD209
  (1.9e5) 8e-4, 0.90; W39b (2.0e6) 6e-3, 0.35; K2-18b (1.8e6) 0.08, 0.19. HD189 CH4 at layer 75 vs re-converged runs:
  under 1% on four rates at the final time step; at 1e7 NH3 photolysis 17%, H + H + M 5% [M]. Photo-off r13 vs FD
  -0.565: -0.567 at the final time step (1.1e5), -0.568 at 1e6, -0.582 at 1e7, -0.596 at 1e8 [M]; an older build
  diverged at 1e6 and read 27.6% off at 3e6.
- `photo_recompute_k`: W39b `OH + H2 -> H2O + H` frozen-J error 11.2-13.0% -> 0.2%. `None` (the default) means no
  feedback and raises on active photolysis rows (`None` is accepted photo-off for the JWST tool's `adjoint_diag.py`).
  `make_photo_recompute_k` takes the runner's mixing ratio, over the gas species when `non_gas_sp` is set; the audit's
  `_clip_dead_mask` and its scan floor (`ymix >= _AUDIT_MIN_YMIX`) do under condensation only (with `non_gas_sp` and settling alone, `make_body_terms` passes no
  gas mask, so they divide by every species and the runner by the gases: left, "Decided by the maintainer, not to be
  re-opened"). The total-species sum they used moved J at roundoff only, since the single-scattering albedo is a
  ratio within a layer: 245 cells, up to 9.7e-12 relative, on a 60-layer test column with a cloud of a sixth of each
  layer, against the photo branch fed the clip's ratio [M]. The carried ymix at a converged condensing state is not
  exactly y over its gas sum (condensates skip the rebalance, the relax kernels rescale); that gap is not measured.
  On the saved W39b and HD189 states the recompute, its VJP and the clip mask are bitwise unchanged [M].
- HD189 calibration (n_solves 3, inner_m 250, cycles 8): mean r13 5.0% from FD, top-6 exact, `null_quality` 2.2e-5, ~27
  min warm. On the x86-64 fixture rebuilt at `2fef3c1` `null_quality` reads 7.2e-2 (r13 1.23% from FD), hence the slow
  regression's bar 0.2; on the rebuild at `d771ac5` it is not measured. `pair_antisym` ~1 does not mean wrong. W39b needs the exact-zero mask `where(y_star > 0,
  1/y_star, 0)`.
- The JWST tool's tabulated W39b state is refused by `audit_adjoint_scope`
  (atomic N at layer 93 in the clamped top); the forward path is the route.
- A condensing photo-on column after the pin (K2-18b): 1.3-4.9% from re-converged runs on four rate directions, 17% on
  a fifth ("Earth and K2-18b").

## Forward mode

- Full-integration HD189 (photo off, nz 150), uniform Kzz-scale JVP against
  re-converged central FD, top 1% response cells: median relative error 1.27e-4,
  max 1.71e-4 with the adaptive timestep differentiated; with its gradient
  stopped, median 0.388 with identical primals. `test_forward_jvp_integration`
  runs that map: median 3.6e-4, max 4.5e-4 at C32 (2:35 on two daw cores) [M]; single-step and reverse-mode checks do not cover this tangent.
- HD189 photo off and `nega_cut` [M]: near the top the gas is atomic H, so CO (m/mu 24) falls out faster than one layer resolves
  (cell Peclet near 2). The central drift (`jax_step.compute_diff_grav`, `op.py:1580`) then takes CO out of layer 148 (1.2e-8 bar,
  n 1.45e10 cm^-3) in proportion to what layer 147 holds, so a layer holding 0 falls at 0.115 cm^-3/s, and its worst trial on the way
  to the fixed point is -1075 cm^-3, CO alone. VULCAN 2's clip hides it. Under C29 the first cut of -1 stopped this column on
  its step cap at dt 14 s, and -1e3 missed by under 10% (at -1e3 only CO@148 fell below the cut: 371 of 371 first trials). The cut
  was -1e4 for this (Parity ledger C29; superseded: such an empty-cell undershoot is now zeroed, as master does): `default` photo off certifies with no negativity rejection, 793 steps at
  `yconv` 1e-3 and 609 at the shipped tolerances; HD189_vulcan3 photo off 632 at the shipped tolerances (at 1e-3 it ends on its
  step cap, with no negativity rejection). The state is bitwise the `-inf` state the fixture and the JVP test were built on.
  The operator's flaw remains: CO stays 0 at layer 148 against 3.6e-7 at nz 600 (no stall and no C<0 cell there; moldiff off
  certifies in 641), HD189 photo on holds the same zero cell behind a rate 7 orders smaller, and the clip adds mass there. Upper-cell
  drift: "Ideas not adopted". Against -1 the shipped runs keep every array bit for bit with their step counts (1495, 1206, 1084,
  HD189_vulcan3 7801 on one CPU); only `parameter/nega_y` moves (HD189 17 to 6.7e4, W39b unchanged), a running sum of clipped negatives that
  includes trials the estimate rejects. That holds on shipped configs only [M]: HD189 at T x0.90, Kzz x0.3 goes from a stall (10001 steps,
  long dy 0.86) to certified at 3265, HD189_vulcan3 photo off from 2437 to 632, and vulcan-retrieval's smoke truth moves log L by 0.919.
  The runner's lowered program differs in that one constant. The 0-D case behind C29 (VULCAN-0D,
  300 K, 35.5 bar, atomic-H start, CH4 0.66 dex) did not reproduce to its end on this code: on the current NCHO network CH4 ends at
  3.40e-7 under VULCAN 2's step control and under every cut from -1 to -1e8, so there is no error left to catch; on its own 53-species
  network the corrected estimate idles at `dt_min`. Its first trials there reach CH4 -5.5e13 to -1.56e5 (dt 1.2e-14 s, just before
  the stored run's exact 0), all past -1e4. Every one also fails the estimate, and -1 and -1e4 decide all 1038 trials compared alike.
  So -1e4 keeps the guard by inference [I], not by a rerun. An absolute cut is at most 8.3e-7 of any shipped layer [M] but not density-independent: near n 1e6 cm^-3 it would accept large errors [I]. The planner's photo-off path certifies too: WASP-39 b, HD 209458 b, HD 189733 b and WASP-107 b,
  moldiff on and off, its 2025 and sulfur-free networks, 16 of 16 in 121-181 steps (nz 100).
- End-to-end `jvp` on HD189 photo-on vs re-converged FD: better than 0.1% on
  responding levels, correlation > 0.9999.
- Photo-off W39b (retrieval `config.WIDE`) was a primal problem: a marginally
  stable fixed point from uncapped `dt_max=1e17`, the stage leak and hybrid
  moldiff. Converging recipe (121 steps): `use_vm_mol=False`, `dt_max=1e11`,
  `conver_ignore` += S/S2/S3/S4/S8/S2O/HS2/CS2, `mtol_conv=1e-15`.

## Earth and K2-18b

- Shipped [M, daw CPU, one core, the pinned-layer repair]: `vulcan3 -c Earth` certifies in 11179 steps (t 1.51e11 s,
  longdy 0.100; 11156 before its surface pins were held inside the step, C39), `vulcan3 -c K2-18b` in 2927 (t 6.05e9 s, longdy 0.0886) and
  `vulcan3 -c Jupiter` in 7375 (t 9.10e14 s, longdy 0.0055); before it K2-18b took 1956 and Jupiter 7246. K2-18b's
  stopping slack: run on with `yconv_cri` 1e-3 and `yconv_min` 1e-2 (t 3.6e10 s) it moves by at most 9.5e-3 dex above
  1e-12 (median 4.6e-4). It is 0.24 dex from the 1956-step column at worst; the size of its step error and why it needs
  more steps: "Stage repair and element budget", K2-18b's extra steps.
  Other counts below belong to the code state they name: Earth was 11216 before C35, and K2-18b 1961 before the
  CH3SCH2 + M correction (`a9b238d`) and 1876 before the CH3SCH2 thermo file (C36).
  `Earth.yaml` is VULCAN 2's example with O2 pinned at 0.2 (the cure below), the example's own network, atm and
  NASA-9 files; `K2-18b.yaml` is the external user's case with upwind molecular diffusion (the hybrid central phase
  does not certify in either code, below), its network and atm file as received and the C2H5SH inputs built as
  described below (`tools/c2h5sh_inputs/`). Benchmark timing [M, daw, one core, cpu/wall >= 0.999, median of 3,
  vulcan3 `6698920`, `output/timing_earth_k2_2026-11-18/`]: Earth 581.45 s (11216 steps) against VULCAN 2's 4174.34 s
  (12482 steps), 7.18x, with the oracle corrections in VULCAN 2; on the paper table's VULCAN 2 code (no
  collision-limit patch) the same example takes 2530 s (7669 steps, `output/timing_earth_v2table_2026-12-03/`), 4.35x.
  HD189 66.96 s, as the table's 67.8 s. K2-18b [M, same protocol, vulcan3 `f3e82fd`]: 142.67 s
  (1961 steps; repeats 142.57-143.40 s). Both codes at `9f75015` on `d1ee6bd` inputs [M, `output/timing_k2_2026-12-07/`]:
  vulcan3 148.2 s (1956), vm_branch 845 s (1966), 5.7x. With the pinned layers repaired (`067284d`, same protocol, load 16,
  repeats 190.0-193.5 s, HD189 control 65.44 s, `output/timing_k2_pinned_repair/`): 193.0 s (2927), 4.4x [M]; 80f75b9 2794 s (7866) on another column ("Differences from
  VULCAN master", Transport).
- Surface pins held inside the step, C39 [M, daw CPU, one core each, `scratch/surface_pin/`]. Shipped Earth moves by
  0.003 dex in the median above 1e-12 and by 0.15 at most, in H2O_l_s one layer above the surface; H2O moves by 0.032
  there. With CH4 (1.8e-6) and CO (1e-7) fixed at the surface in place of their fluxes, the reset alone certifies
  with columns 20% and 30% below the held ones (12484 steps against 11221). On a linear 30-layer column with diffusion
  and a loss, the reset gives 0.98, 0.82, 0.30 and 0.004 of the exact column at dt of 1, 10, 100 and 1e4 times the bottom
  layer's transport time; the held cells give it to 1e-6 at all four.
- K2-18b with constant Kzz from 1e8 to 1e12 cm^2/s [M, daw CPU, one core each, `95df486`, `scratch/k2_kzz_sweep/`]. At
  1 mbar CO goes from 3.8e-3 to 2.1e-2 and HCN from 2.1e-7 to 7.4e-6, CH4 from 4.7e-2 to 2.6e-2, CO2 from 8.0e-4 to
  1.3e-3, NH3 stays at 8.1-8.3e-4: a stronger Kzz quenches CO and HCN deeper, where it is hotter. These are from runs
  capped at `dt_max` 1e8 s with `drift_tol` 0.01 and at least 1e9 s; the 1e10 and 1e11 columns as shipped then lost
  61% and 58% of their sulfur and still certified, and now match the capped ones ("Stage repair and element budget",
  Pinned layers; 3463 and 2056 steps). H2O above the cold trap is not a result at Kzz >= 1e9: it sits 37 to 370 times above
  saturation, and at 1e9 pinning at 1e6 s instead of 1e5 s raises it tenfold (CH4, CO, CO2, NH3, HCN move under 7 %).
  At 1e12 the step stays near 3 s while H2O condenses, so that run pins at 2e4 s.
History of the two cases: an external user reports both converge upstream. Their two YAMLs and the K2-18b network and atm
file are in hand. The Earth network was not sent: the runs use upstream master's own (`c870b1a`; the pinned vm_branch
clone's `SNCHO_full_photo_network_2025.txt` differs in 4 rows). Its atm file and six NASA-9 files are in the pinned clones.
- Earth on main [M] (`c61fd34`, CPU): vulcan3 hits the 20000-step cap at longdy
  0.040 (below `yconv_min` 0.1); with `element_budget_tol: 1e9` it certifies at
  11411 (longdy 0.0999): the budget term is the only blocker. Upstream (clone copy,
  C13 fix, four missing keys to start) certifies at 13331; the two columns agree to
  median 3.3e-4 dex, bulk species <= 2e-3 dex (worst CH3NH2 0.056). Inputs: the
  clone's network, atm file and four NASA-9 files. `atom_loss[H] = 2.98e3` is not
  a leak (`use_fix_sp_bot` pins H2O). At `7856663` (laptop CPU, `.inf`, current `nega_cut`
  and `dt_min`) it certifies at 11405 steps, longdy 0.09999, t 1.42e11 s [M].
- The external user's YAMLs on main [M] (`caf7c29`, laptop CPU): neither loads as sent (11-12 removed keys), and
  both pin old defaults: `nega_cut: -1` (it rejects steps since C29) and `fastchem_newton_max_iter: 50` (the K2-18b
  seed fails at 7 of 130 layers; 450 passes). With the keys removed and `element_budget_tol: .inf`: Earth ends at the
  cap, longdy 0.78; K2-18b without its two `C2H5SH` rows ends at the cap, longdy 0.155, dt held at 0.34 s. Not found why.
- Earth cause [M, `7856663`, laptop CPU]: the column has no O2 source, so the bottom fluxes burn O2 at a steady
  4.0e11 cm^-2 s^-1 (5.1e11 would oxidise the CH4 and CO fluxes of `BC_bot_Earth.txt` in full) and it is gone at
  1.115e13 s; O3 then falls 7 orders, and the stall is that collapse. The VULCAN 2 example drains at 3.6e11 and
  certifies at 1.42e11 s with O2 down 1%. Cure: O2 in `use_fix_sp_bot` at 0.2. The user's file then certifies with no
  step cap, central moldiff at 2657 steps and upwind hybrid at 3790, both at O3 199 DU. The VULCAN 2 example with the
  same pin certifies in both codes [M, daw CPU, `ae17ec8`; upstream is the pinned clone with the oracle deltas and no
  Ar]: vulcan3 in 11216 steps (1.43e11 s), upstream in 12482 (3.81e10 s), 10.1% apart, both at longdy 0.09998-0.09999.
  Unpinned, `dt_max: 1e8`
  certifies it and `dt_max: 3e8`, central moldiff, `rtol` 1.0 and `post_conden_rtol` 0.05 do not, one at a time.
- Upstream on master's 2025 Earth example (pinned vm_branch code) [M]: the upwind phase certifies at step 17875
  (longdy 0.067, t about 2.1e11 s), then 2000 central steps end at longdy 0.94. vulcan3 agrees to 1% in t up to the
  `fix_species` pin (step 1740; equal pin levels and thermal rates), then its dt grows to 5e9 s where upstream holds
  4e6 s, and it reaches the O2 collapse by step 7000. Upstream's step is held by noise: after the pin its C3H3 and
  C2H2 at layer 1 flip between 0 and 1e-3..4e-2 cm^-3 from step to step, the clipped negative total grows from 7 to
  49 cm^-3 in 400 steps, and benzene builds to 6-9 cm^-3 there (mixing ratio 3e-19, above `mtol`), where it and
  top-layer C set the error estimate. vulcan3's same species stay smooth and below `mtol` (benzene 1e-17 cm^-3 at
  9e9 s). Not the cause: upstream's thermo, the collision limit, the state. Why vulcan3 stays smooth: not found.
- Upwind and the escape Jacobian entry [M]: the VULCAN 2 example with `use_vm_mol` and hybrid ends at the cap,
  longdy 1.00 from top-layer H from step 6000 on; the pinned vm_branch clone as pure upwind has longdy 488 from
  top-layer H at step 4500 (vulcan3 1090). The entry was -10.9 s^-1 for H against -8.5e-5 true, with no RHS term while
  `use_topflux` is off; vulcan3 replaced it with a consistent escape term (C38). Upstream master calls a hybrid run at the cap "completed".
- K2-18b re-add: the `C2H5SH` NASA-9 sets are in the pinned clones' `thermo/NASA9/new_nasa9.TXT` (Burcat G3B3; cut
  as `CH3SCH3.txt` is, byte for byte [M]). Its cross sections are in no clone, branch or repository of the upstream
  author; upstream's threshold is 270 nm. The MPI-Mainz atlas (Keller-Rudek et al. 2013) holds Bridges et al. 1972
  (185-270 nm) and Clark & Simpson 1965 (162-249 nm); in their overlap they agree within 32% from 200 nm up and
  differ by a factor 4 at 190 nm [M]. With a file built from the two in the layout of `CH3SCH3_cross.csv` (quantum
  yield 1 and no ionisation: assumptions, upstream's file is unseen) the user's full 101-species network sets up
  [M]. Then check `remove_list` by equation (C14; as sent it resolved by position to `NH3 + CH` and `SH + NO2`),
  hash-pin inputs, run to end_case 1.
- K2-18b stall, cause [M, daw CPU, the user's network with those `C2H5SH` files, `scratch/k2_stall/`]: the step held at
  6.42 s because liquid water three layers below the cloud base (layers 37-39) trialled negative past `nega_cut`, and
  each such step was rejected. The trial equals Ros2 on the condensate's linear transport alone to 7 digits (eddy
  diffusion alone gives it; settling only doubles it) and grows as dt^3: -777, -6,210, -49,595 cm^-3 at dt 1.6, 3.2 and
  6.4 s, in layers of 6.5e18 cm^-3. A larger absolute cut does not cure it: at -1e6 the step stalls at 17.7 s, at -1e8
  2,042 steps are rejected. VULCAN 2 zeroes every negative and never sees it. Fix: the condensates' finite negatives
  are zeroed and counted (Parity ledger, C29). With it and `use_hybrid_vm_mol: false` the column certifies in 1961
  steps, longdy 0.0255, t 7.23e9 s, `nega_y` 2.7e13 cm^-3 summed over the run against a water-ice column of 1.7e17.
- K2-18b hybrid [M]: the central phase does not reconverge within its 2000 steps in either code, so the column has no
  hybrid certificate: vulcan3 with the fix ends at the cap, step 3962, longdy 2.25; the pinned vm_branch clone on the
  same inputs flips at 1846 and ends at 3846 at longdy 1.50-1.71. Its next-step estimate there is set by top-layer
  S8, C6H5, CH3CCH and C2H3CN, not by the condensate.

- K2-18b and the one-sided `CH3SCH2 + M -> H2CS + CH3` row (C26 class, corrected in `a9b238d`) [M, daw CPU, one
  core, `32c6a95` against `de7d98f`, `scratch/k2_mrow/` there]: the row alone moves the column (the HNCO row alone
  <= 0.004 dex, same 1961 steps). Old row: the association H2CS + CH3 (+M) ran slow by exactly M (3.6e11 to 2.1e21
  cm^-3 over the column; (kf M / k_rev,eff) / K_c = M, against 1.000 with the product M), as both codes multiply M per
  side as written and build K_eq from non-M species (`make_chem_funs.py:228-256`, `:569-580`; `network.py:473-474`).
  Corrected: 1876 steps; at layer 115 H2CS 3.2e-5 -> 1.0e-11, CS 1.3e-5 -> 5.4e-9 (H2CS was lost 99.7% to photolysis,
  now 100% to the association); the sulfur moves into CH3SCH2 (2.0e-5 at layer 115, 7.9e-5 at layer 90); DMS 5.4e-18
  -> 2.5e-11 at layer 30, made 100% by H2 + CH3SCH2 -> CH3SCH3 + H. From layer 60 up the association ran at the
  collision ceiling until C36: the old file's reaction enthalpy (163-166 kJ/mol) lay above E_inf (138 kJ/mol), an
  activation energy near -3000 K (the wrong-isomer file, next entry). CH3SCH2 has no attack by H, O or O2 and no
  photolysis in the network. The row's k0 (2.16e-16, no T dependence) acts only at the bottom layer; kinf = 4.4e13
  exp(-16600/T) s^-1.
- `thermo/NASA9/CH3SCH2.txt`, rebuilt (C36): the three pinned clones' file is Burcat's ethylthiyl radical CH3CH2S,
  not CH3SCH2. Its 200-1000 K block is the `C2H5S ethyl thio radical CH3CH2S* HF298=23.324 kcal` entry of the clones'
  `new_nasa9.TXT` (97.6 kJ/mol) [M, read], and the Burcat table has no CH3SCH2 entry, so every reverse rate through
  CH3SCH2 (its decomposition and the H-abstraction rows that make DMS from it) rested on the wrong isomer. Sources
  for CH3SCH2: the RMG-database `SulfurLibrary` entry `CH3SCH2j` (structure CH3-S-CH2 [M, read]; CBS-QB3: Hf298 33.53
  kcal/mol, S298 71.55 cal/mol/K, Cp at 300-1500 K, file last changed at revision `6521cc6`; no licence file on
  that repository, numbers only are taken); 32.7
  +- 1.4 kcal/mol measured (Jefferson, Nicovich & Wine, NASA NTRS 19980015258); 137.9 +- 1.4 kJ/mol from ATcT
  [unverified: the page refuses automated reads]. The file is a NASA-9 fit of the library table
  (`tools/ch3sch2_thermo/make_nasa9_file.py`: largest Cp residual 0.145 cal/mol/K; the library's ethylthiyl table,
  fitted the same way, differs from Burcat's file by 0.7 kcal/mol in Hf298 and at most 0.7 cal/mol/K in Cp, the two
  sources' difference included) and lies 9.5 to 8.8 kcal/mol above the old file in G at 200-400 K [M]. Outside
  300-1500 K it is a Wilhoit extrapolation (Cp tops the classical 21 R by 0.6% near 5600 K), and S298 has no
  independent check: the library's DMS S298 is 1.3 cal/mol/K above the vendored Burcat DMS file's. With it
  `CH3SCH2 + M -> H2CS + CH3 + M` is endothermic by 121.3 kJ/mol, below the row's E_inf of 138.0 (164.0 before), and
  the C-H bond of DMS is 94.1 kcal/mol (83.9 before; measured 93.7 +- 1.4, same report; `test_ch3sch2_thermo.py`).
  `K2-18b` certifies in 1956 steps: DMS 4.7e-11 -> 3.0e-9 at 1.7e-5 bar, 7.4e-11 -> 4.8e-10 at 9.5e-4 bar, 2.5e-11
  -> 9.7e-13 at 1.6 bar; CH3SCH2 down by up to 11.6 dex. The water-world 1x column (below) certifies in 69,780 steps;
  against the old file's column (69,570 steps, daw CPU) DMS is within 0.010 dex where its mixing ratio is above
  1e-15 and within 0.08 dex elsewhere. 10x stalls as before (median dt 1.06e4 s at step 12,000) [M, laptop CPU,
  `9f75015` with the new file].
  A one-off scan of the 126 NASA-9 files for the same error [M, scripts in the git-ignored `scratch/k2_thermo/`]:
  the 25 cut from the Burcat table by label (only CH3SCH2 and CH3SO name another molecule), 79 against photochem's
  `zahnle_earth.yaml` by Hf298 and S298 (none beyond 8 kJ/mol or 8 J/mol/K that is another molecule; C4H3 is the n-
  isomer here and 52 kJ/mol above photochem's, CH3O 8.6 and N2H2 9.9 kJ/mol off, older values); the other 22 were
  compared with no source. Kept as found: `TiH.txt` (TiSNCHO network only, no config) has Cp -193 J/mol/K at 300 K;
  `NH3_l_s.txt` and `S8_l_s.txt` hold the gas data, unread by any rate (`rates_jax.py:202` and `:341` keep
  condensation rows out of the forward and reverse rates). Cross sections and compositions were not checked.
  `thermo/NASA9/CH3SO.txt` is the HOCH2S isomer too (Hf298 -33.85 kJ/mol; methylsulfinyl is -69.9, Resende & Ornellas
  2002), as in the pinned clones; it feeds the reverses of CH3SO's three formation rows, and CH3SO holds 6e-12 of the
  sulfur on the shipped column [M, daw, `f3e82fd`]. The network keeps O3 only in `CH3SO + O3 -> CH3S + O2 + O2`, and
  NO3 and HNO3 only in `CH3SCH3 + NO3 -> HNO3 + CH3SCH2`, so those rows have no other source of O3 or NO3 than their own reverses; upstream's Tsai 2024 file carries
  O3 formation and photolysis.
- Jupiter (VULCAN 2's example, shipped as `Jupiter.yaml` with the example's seed: the Lodders 2009 table and
  `sequestered_frac: {O: 0.357}`): `vulcan3 -c Jupiter` certifies in 7156 steps on the laptop (t 1.93e17 s, longdy
  0.080) and on daw in 8835 (longdy 0.0998) with XLA's default threading on one core and 7246 with single-thread
  XLA [M, `8cbc28a` plus the seed keys; `9f514c5`]. Against the pinned clone
  (5746 steps) every gas above 1e-12 agrees to 0.04 dex on daw and 0.09 on the laptop (H2O at layer 40, the water
  cloud base); the frozen ice at the cloud edges does not (NH3 ice 0.73 dex at layer 47 on daw and 1.17 at layer 59 on
  the laptop, water ice 1.05 at layer 39 on the laptop; "Known bugs, all repos"). With the default seed the count
  was 7251 and 7380, and deep H2O 0.19 dex, CO2 0.37 and water ice 1.52 from the clone (the seed difference, below).
  Step count, cause [M, every trial of both codes traced: laptop for vulcan3, daw for the clone;
  `scratch/jupiter_pin/trace_an.py`]: C29. Accepted steps to 1e3, 1e4, 1e5, 1e6, 1e7 and 1e8 s: the clone 170, 191,
  1547, 1323, 569, 549 (4349); vulcan3 173, 785, 2234, 1630, 612, 527 (5961); vulcan3 with C29's two rules switched
  back in a scratch driver (the estimate masked on the pre-step ymix alone, and no rejection for a populated gas
  driven negative) 169, 212, 1523, 1321, 612, 527 (4364). vulcan3 rejects 681 trials whose error is under `rtol`,
  the clone none; rejections on the error are 1723 against 2059 over the whole run. Why a rejection costs so much here: in both codes
  about a third of those steps (34% and 30%) sit at an error of 0.0398 set by benzene in the top 20 layers, which
  does not fall with dt, so dt regrows by 0.9% a step (`0.9 * sqrt(0.05 / 0.0398)`) and one halving costs up to 79
  steps. After 1e8 s vulcan3 is not slower: 958 steps to 1e10 s against the clone's 941, then 45 to 8.5e14 s against
  456. The clone stops there (7.7e14 s); vulcan3 does not certify yet (the actinic-flux term, below) and adds a tail at
  the `DT_MAX_S` cap whose length follows how marginal the certificate is: 192, 309 and 1508 steps in three laptop
  runs (plain, one rule back, both back). The spread between machines and thread settings is this tail [I]. The count therefore follows the rounding (the machine and the thread settings) and is not gated, and it is
  25% to 54% above the clone's: outside the 10% bar of `oracle.md`, under its exception for a declared
  step-control correction measured to be the cause (the maintainer decided; C29 stays). Before C34 the ammonia cloud had two certified states, and the level the `fix_species` pin takes for NH3
  picked one (measured, end of this entry). Same code (`d24dc50`, the bottom-up seed, the draft config) [M, one core on daw; the laptop arm64]: daw
  certifies in 7380 steps (t 2.28e17 s, longdy 0.097), the laptop in 9146 (t 1.94e18 s, longdy 0.086), and the two
  columns differ by 0.77 dex in NH3 at 0.07 bar, 1.18 in NH3 ice, 1.21 in N2H4, 0.67 in NH2 and 0.27 in H, with H2O
  and its ice within 0.02. With the top-down seed daw gave the laptop's state (9141 steps), so the seed moved the
  choice but does not decide it. Against the pinned clone (5746 steps, t 8.41e14 s, longdy 0.085; the oracle deltas,
  the corrected network and the four keys its example lacks: `conver_ignore` [], `use_adapt_rtol` false, `rtol_min`,
  `S_H`): daw's state has NH3 0.06 dex, NH3 ice 0.07, N2H4 0.08; the laptop's 0.82, 1.1 and 1.27. In both, deep H2O
  is 0.19 dex high and water ice 1.52 at 4.3 bar, the declared seed difference: deep H2O 5.20e-4 against 3.35e-4
  (FastChem holds 36% of the O in species the network drops) and He 0.144 against 0.163 (the seed file's He). With
  `sequestered_frac: {O: 0.357}` and the Lodders 2009 seed file daw certifies in 8835 steps and every gas agrees to
  0.07 dex (H2O 0.011, NH3 0.019, water ice 0.03), NH3 ice 0.73 off at 1.0 bar. Counts: vulcan3 falls behind before
  1e9 s (t 1.0e6 s at step 5000 against VULCAN 2's 1.8e9 s) with 1743 steps rejected on delta and 703 zeroed
  negatives, C29's step control [I]; capped at step 7200 the matched-seed run stops on the actinic-flux term alone,
  0.103 against 0.1 (VULCAN 2 exits at 0.087). Cause [M, laptop and one core on daw, `d86fb9b`]: the cold-trap
  level of the pin. It is the saturation minimum among layers with `y >= n_0 * sat_mix`, read once from the solved
  state at the first accepted step past `stop_conden_time`, before that step's relaxation (`activate_fix_species`,
  upstream `op.py:876-893`). The NH3 saturation minimum is layer 58 (0.140 bar), and the relaxation holds that layer
  within a few percent of saturation, so the test there goes either way: at the pin the ratio was 1.0256 on daw (step
  6085, level 58) and 0.9984 on the laptop (step 6051, level 57). The laptop run with the level forced to 58 gives
  daw's gas column (layer 57 at 1.007 of saturation, layer 58 at 0.144; 7251 steps; NH3 at 0.097 bar 0.03 dex from the
  pinned clone), and forced to 57 it repeats the plain run. Laptop runs with `stop_conden_time` 5e7, 8e7, 9e7, 1.1e8,
  1.2e8 and 2e8 s took levels 58, 57, 57, 57, 57, 57 with layer-58 ratios 0.9967 to 1.0004, and the 5e7 run alone
  matches the pinned clone (NH3 0.02 dex); 1e9 s did not certify in 10000 steps. The pinned clone's own run printed
  0.140 bar, level 58. So the two states are a snapshot of a cloud top that has not settled, on a step sequence that
  differs by platform, and not round-off at the test. Second effect: NH3 ice is frozen through the whole column at its
  value at the pin, and at layers 58 to 60 it spreads by about 1 dex across these runs (layer 58: 1.2e-9 on daw,
  3.5e-9 to 1.3e-8 on the laptop) while the cloud body (layers 50 to 56, up to 1.2e-4) agrees to 1%; a fixed level
  does not remove this. VULCAN 2 has the same code path, so the same sensitivity [I]; a perturbed VULCAN 2 run that
  shows its second state is owed (about 10 minutes). Fixed by C34 ("Differences from VULCAN master", Integrator): the NH3 level is the relaxation's condensation top.
  With it the laptop takes level 58 at `stop_conden_time` 5e7, 8e7, 1e8, 1.2e8 and 2e8 s, certifies each (8621, 7261,
  7251, 7246, 9211 steps) and gives NH3 at 0.097 bar within 0.03 dex of the pinned clone in all five [M, laptop]. daw at 5e7, 1e8 and 2e8 s also takes level 58 and
  certifies (7336, 7380, 7341 steps), 0.03 dex from the clone [M, one core each, `f61808b`]. The
  ice spread above the cloud top stays. Runs and the driver: `scratch/jupiter_pin/`.
  The config's atm, top-flux and network files are the pinned clones' and are hash-pinned.
- K2-18b, decided: the network and thermo files stay as received (they equal the pinned clones' and the external
  user's), except the CH3SCH2 file, rebuilt on the maintainer's decision (C36), and the config ships as a numerics
  case (condensation, upwind diffusion). Its sulfur partitioning and DMS are not results and are quoted nowhere
  outside this section; the config header and `tests/science_sources.yaml` say so. Not done: a correct-isomer CH3SO
  file (an enthalpy only is published, above), added CH3SCH2 sinks or O3 chemistry (no sourced rates). Telling the
  network's author is the maintainer's call.
- K2-18b reaction-rate adjoint, made before C36 on the ethylthiyl file and not rerun [M, laptop CPU, `9f75015`,
  `scratch/k2_adjoint/`]: the column certifies in 1876 steps
  (t 9.70e9 s, longdy 0.0198, 50 s); no boundary fluxes, so its DMS is photochemical. Loss ln VMR at layer 69 (9.5e-4
  bar), with `make_body_terms` (fix_species regime) and `make_photo_recompute_k`. `audit_adjoint_scope` passes for DMS,
  CH4, CO2 and NH3 (worst defect 0.10, O2 at layer 105, ymix 1e-14; DMS footprint 4.1e-3); `null_quality` 1.6e-2,
  above its 1e-3 warning (the pins open the column). One solve per species: 69-231 s, 500-600 matvecs. Against central
  re-converged runs (rows x1.1 and /1.1 from the start, so the water reservoir moves too), DMS: `H2 + CH3SCH2 ->
  CH3SCH3 + H` 2.1%, `CH3SCH2 + M -> H2CS + CH3 + M` 2.1%, `CH3SCH3 + H -> CH3 + CH3SH` 1.3%, the `H + CH4` pair 4.9%
  (its two runs differ, 0.67 and 0.57), the row `H + CH4 -> CH3 + H2` alone 17% (its runs agree to 1e-4, so the error
  is the adjoint's; the held reservoir is the likely cause [I]); signs 5 of 5. Pair sums (rate at fixed K_eq): CH4 at
  most 0.007, NH3 0.002, CO2 0.12, so these three are set by the deep thermochemistry and the elements [I]; DMS
  `CH3SCH3 + H <-> H2 + CH3SCH2` +0.96, `H + CH4` +0.59, `CH3SCH2 + M` -0.34. Enthalpy of formation (d ln VMR /
  d(dH/RT), summed over the species' reverse rows): on DMS, CH3SCH3 -0.98, CH3SCH2 +0.49, H2CS +0.48, CH3SO 0.00; on
  CH4, CO2 and NH3 all 0.00. So 1 kJ/mol on the CH3SCH2 file moves DMS by 24% at 280 K, and the wrong-isomer enthalpy
  above lies far outside that linear range [I].
- Water-world K2-18b and the DMS flux [M, code `9f75015`, Tsai 2024 network, `scratch/k2_hycean/`]: Wogan et al. (2024)
  model 2 (column, star, C-N boundary) with the sulfur boundary of Tsai et al. (2024) Table A3; the DMS, CH3SH, CS2 and
  COS fluxes scale together. S8 must condense (`condense_sp`, `fix_species`), or it builds up 1e8 times supersaturated
  (that run's output not kept). 1x certifies [daw CPU]: 69,570 steps, t 5.37e13 s, longdy 0.100; surface DMS 1.0e-9
  (Tsai: 1-30 ppb at the modern flux), CH4 5.5e-3. 10x, 20x and 30x end at the 150,000-step cap (t 1.6e9 to 1.05e10 s),
  the DMS column still growing at 40-69% of its flux: past `stop_conden_time` (5e8 s) the step holds near 1e4 s, and CH4
  builds up over about 1e13 s [E]. Upstream on the same inputs (plain copies of the pinned clones, this network and
  data, 10x) holds the same step: model time per 1,000 steps past the stop is 1.28e7 s in VULCAN 2, 1.23e7 in upstream
  VULCAN 3, 1.23e7 in vulcan3 and 1.15e7 in vulcan3 with both C29 rules off (3,050 to 19,000 steps each); S4 and S8 set
  longdy in all four. So the stall comes with the set-up, not the port. C29 costs only the start: the codes agree at
  step 50 (t 318 s, dt 62.6 s), then vulcan3 rejects 389 trials for a populated gas going negative in 600 steps
  (upstream VULCAN 3 none; both upstream codes zero every negative before their rejection test, since the clip zeroes
  `y < 0` wherever `ymix < mtol` and a negative density has a negative ymix, VULCAN 2 `op.py:2456-2459`, `:2500`;
  VULCAN 2 prints no count) and passes the stop between steps 8,000 and 8,500, against
  950 (upstream VULCAN 3) and 2,050 (VULCAN 2). With both rules off it reaches 1.2e7 s by step 500 (upstream 5-7e6);
  either rule alone does not.
  Cause at 10x [M, laptop CPU, per-trial trace, before C36]: past the stop S4 at layers 19-23 sets the step error in
  2,953 of 3,635 trials (median dt 1.1e4 s, error 0.040, 99% accepted); at 1x it is DMS at layer 17 and C6H6 at
  layers 58-59, dt near 1e9 s. The sulfur there swings between S and S2, with S3 and S4 following. On the C36 file,
  at step 12,000 (t 5.66e8 s, median dt 1.06e4 s) and layer 20 (16 mbar), S2 spans 0.58 dex over the ring and S4
  1.13 dex, S in antiphase, period near 5.9e5 s or 43 steps (`scratch/k2_hycean/ring_wave.py`). The controller resolves
  it, and the radiative feedback does not drive it: with every photolysis rate frozen from the stop it stays (S4 1.26
  dex, period 5.9e5 s, dt 1.10e4 s), and photolysis every step leaves the step at 9.5e3 s. In the whole-column-pin
  run at t 1.36e9 s it sits at layers 22-27 with S4 spanning 2.1 dex.
  Sulfur-chain rates at 10x [M, laptop CPU, C36 file, scratch copies of the network in `scratch/k2_s3photo/`, 12,000
  steps unless stated; photochem is its `zahnle_earth.yaml`, after Zahnle et al. 2016]. At 215 K the network's
  low-pressure rate constant of S2 + S2 + M -> S4 is 8,200 times that of S + S2 + M -> S3 (the Du et al. 2011 row); in
  photochem the ratio is 0.9, and photochem photolyses S3. (a) `S3 -> S2 + S` added with photochem's `S3.h5` table
  (350-475 nm, peak 5.87e-17 cm^2; Billmers & Smith 1991, yield assumed, by its `metadata.yaml`): J 0.034 s^-1 at 16
  mbar at step 300, against 0.028 s^-1 for S + S3 there (8e-11 [S], baseline ring mean); t 7.9e8 s, dt 1.24e4 s, the
  wave moves to layers 22-25. (b) (a) with S2 + S2 + M at photochem's 9.0e-26 T^-2: t 4.3e9 s, dt 2.4e4 s, wave at
  layers 24-27. (c) `S + S4 -> S2 + S3` with no barrier alone (the row's tag reads `withEa0moreStable`): the wave
  goes, and the run certifies falsely at step 17,497 (t 1.94e10 s; CH4 column growing at 105% of its flux, DMS at
  55%), SO2 at layer 65 setting the error in 3,605 of 5,177 trials past 1e10 s, dt 1.4e5 s. (d) S + S2 + M at
  photochem's 9.9e-26 T^-2 alone: the wave goes, t 1.78e10 s, dt 3.8e5 s, DMS column still growing at 52% of its flux.
  (e) photochem's whole allotrope set (both photolysis rows with S4 split evenly, S + S2 + M, S2 + S2 + M, S4 + S4 +
  M, S + S3, S3 + O, S4 + O; no HS4 chemistry): no wave, t 1.78e12 s and dt 1.1e8 s at step 12,000, 100 times (d);
  40,000 steps reach t 5.03e12 s, the DMS column grows at 2.7e-7 of its flux (surface DMS 7.2e-9) and CH4 at 181% of
  its flux, longdy 0.64 at the cap. (f) (e) without the `S4 -> S3 + S` row: no wave, but t is 1.46e10 s and dt 2.0e5 s
  at step 12,000, the DMS column growing at 61% of its flux. That channel needs 286 kJ/mol by the vendored NASA-9
  files at 298 K (418 nm; 438 nm in Krasnopolsky 2013 by a reviewer's reading, not read here), so it is closed over
  all or nearly all of the S4 table (425-575 nm). `S3 -> S2 + S` needs 261 kJ/mol (458 nm); a 458 nm threshold line
  left J(S3) and the run unchanged to the printed digits, so that cut is untested. So the speed of (e) rests on a
  channel that is closed or nearly so. Without it ((d), (f)) the wave goes and the photolysis refresh sets the step
  (`ini_update_photo_frq` 100). Traced in (f): the step reaches 5.35e8 s by step 9,199, and the refresh steps 8,500,
  8,700, 9,000, 9,200 and 9,500 each open a run of 9 to 42 rejected trials that takes it down to between 3e-5 and 3e3
  s, the error set by OH, H and O_1 at layers 11 to 28 and not falling with the step; (c) has 8 of its 13 such runs on
  refresh steps. After step 9,500 the step stays at 2-4e5 s, SO2 at layer 65 (2.2e-15, between cells at 0) the largest
  error cell in 1,661 of 2,501 trials. With the refresh dropped once the pin starts (rates frozen, not a physical
  state) (f) reaches t 2.18e12 s at step 12,000, median dt 4.9e8 s. With photolysis every step (`ini_update_photo_frq`
  and `final_update_photo_frq` 1) it reaches t 2.33e12 s, median dt 1.2e8 s, with no such run after the pin starts and
  CH3SCH3 at layers 54 to 56 the largest error cell; continued, it certifies falsely at step 25,290 (t 4.11e12 s, ring
  span 2.0e7 s at dt 3.99e4 s; CH4 column growing at 22% of its flux, DMS column 7.5e22 cm^-2), with SO2 at 6.6e-9,
  1.5e-11, 0, 5.5e-16, 0, 1.8e-20, 0 over layers 63 to 69. With upwind molecular diffusion as well (`use_vm_mol`) SO2
  falls smoothly and 182 cells are 0 against 1,137, but the run ends on a 60,000-step cap at t 6.7e12 s, dt 1.37e8 s,
  the DMS column (9.4e22 cm^-2) growing at 17% of its flux. The shipped rates with photolysis every step keep the wave
  (t 5.6e8 s, dt 9.7e3 s, S4 1.53 dex at layer 21). [I] A refresh after large steps moves the balance of the fast
  radicals, and the first-order solution of the error estimate keeps 1 - 1/gamma = 0.41 of a stiff cell's displacement
  at any step size, so trials fail until the step nears the radical's lifetime. The shipped network is unchanged.
  Where the steps go at 1x [M, laptop CPU, C36 file, every trial traced, `scratch/k2_s3photo/`]. The certified run
  takes 69,780 steps (t 5.40e13 s). The first 10,000 (to t 7.6e11 s) hold all 7,174 rejected trials; 5,881 of them
  pass the error test and fail on a populated cell going negative, the first such cell being CO2 (2,141), N2 (1,090),
  O2 (827), CO (784) or NO (439) at layers 70 to 99. The centred drift gives the cell below a negative weight where
  the cell Peclet number passes 2 (`compute_diff_grav`, `C_grav_int`): on the converged column in 2,233 of 9,405 gas
  cells and for 76 of 95 gas species, from layer 57 (S8), 64 (C6H6), 66 (SO2, CH3SCH3), 69 (CO2) and 77 (CO), and for
  every gas species of mass 25 (C2H) or more and none of mass 24 (C2) or less. The converged column holds 1,240 cells
  at exactly 0 and 927 non-zero cells between two zeros; all but 7 of those are below `atol` and do not enter the
  error. From step 20,000 the step stays at 9.2-9.6e8 s with no rejection. NH at layer 17 (0.5 to 1.2 cm^-3) is the
  largest error cell in 48,329 of the 69,780 steps, but only by a margin: at step 20,001 the trial changes the gas
  total of a layer by +2.2% (layer 2), -2.2% (8), -4.8% (12), -6.4% (16), -6.6% (17), -5.7% (28), -4.4% (45), -2.7%
  (60) and -1.4% (80), H2, CH4, CO2 and NH alike (H2O too above the pin, 0 below it), and the error ratio of H2 is
  0.012, 0.012, 0.025, 0.033, 0.033, 0.027, 0.018, 0.008 and 0.001 there (NH 0.0405 at layer 17; the limit is 0.0405).
  The state at the start of the step is hydrostatic to 1e-16, and the rebalance after an accepted step (`y_next = n_0
  * ymix`, `_loop_body`) takes the shift out again: over the last 500 states no live cell changes by more than 1e-3 a
  step. Repeating a trial at other step sizes (steps 20,001 to 22,099, on and off refresh steps) gives a largest error
  of 0.03 at 1e-6 of the step (O at layers 16 to 19), 0.23 at 1e-4 (S3, S4 at layers 19 and 20), 0.14 at 1e-2 (S8 at
  layers 20 and 21), 0.0405 at the step taken and 0.17 at 100 times it (S8 at layer 21): the estimate does not fall
  with the step. [I] So the error estimate at 1x measures a shift of whole layers that the rebalance discards; its
  sign (gas moving down) fits eddy mixing of the other gases along the H2O gradient that the pin holds (0.1 at the
  surface, 2e-3 at layer 17), which is not tested. In scratch, with the first-order solution scaled to the gas total
  of the second-order one before the difference (the error of the mixing ratios), the run certifies at 37,601 steps (t
  6.99e13 s, median dt 8.9e8 s), but its column is not the certified one: DMS +31%, C6H6 +52%, CH4 +7%, CO -7%, S8
  -16%; which of the two is nearer steady state is not established (inconclusive). At equal model time (5.40e13 s,
  certificate unable to stop the run) the mixing-ratio estimate gives DMS +7.7%, CH4 +14.8%, C2H6 +84% in 20,151 steps
  [M, daw]. The certified column is itself still moving [M, daw]: continued to 6.99e13 s (104,698 steps, longdy
  0.029) DMS +11.9%, CH3SH +9.2%, C6H6 +10.9%, CH4 -3.3%, CO +1.7%. It is not step-converged either: `dt_max` 4.5e8 s
  at equal time (128,677 steps) gives DMS -7.5%, CH4 -5.8%, C6H6 -17.9%, C2H6 -21.4%. The daw rerun of the certified
  case agrees with the laptop to 0.6% except S8 (22%), the noise floor. Exponentially fitted (Scharfetter-Gummel)
  transport, scratch: equal time 60,800 steps, DMS -4.3%, C2H6 +34%, zero gas cells 192 against 1,194; certifies at
  64,395 steps; with the mixing-ratio estimate 11,499 steps at equal time but DMS +5.2%, CH4 +22%; at 10x without the
  wave it certifies falsely (22,931 steps, CH4 column growing at 73% of its flux) [M, daw, `scratch/k2_s3photo/`].
  A DMS column of 1.4e7 s of its flux makes growth against flux a weak test for
  DMS. Photolysis every step certifies at 71,093 steps with the DMS column 0.9% lower and CH4 1.0% higher. Upwind
  molecular diffusion ends on a 100,000-step cap at t 1.6e13 s, the CH4 column growing at 34% of its flux.
  The pin (`fix_pfix_idx`) holds H2O and S8 below layer 18 (0.024 bar); above it S8 gas is supersaturated (1.6e-10
  against 3e-14 at layer 18). Once the pin starts, neither code updates or clears the condensation rows of `k`:
  they keep their last value (`_loop_body` `fire_conden`; VULCAN 2 and 3 `op.py:856`, and nothing in the three later
  `fix_species_start` blocks) [M, read]. The 1x certificate holds on a stricter test: over its ring the DMS column
  grows at 1.5e-7 of its flux and CH4 falls at 1.8% of its flux. `fix_species_from_coldtrap_lev: false` at 1x also
  certifies (84,905 steps), with surface DMS 6.2e-10 and a DMS column of 2.90e16 cm^-2 against 5.78e16; at 10x with
  `stop_conden_time` 5e9 it passes the certificate at t 2.6e10 s while the DMS column grows at 39% of its flux.

## Design records

### Charter, configs, API

- Standalone port of exoclime VULCAN (from vm_branch @ 362cfa2): vendored data, only what a
  config, test or consumer reads (`25eca7d`). `exogibbs>=0.6.0,<0.7` installs `--no-deps` plus
  `pandas`: its declared pyfastchem has no aarch64 wheel.
- The named configs stay inside the package (a pip install needs them there);
  `vulcan3 --config <path>.yaml` runs a config file from anywhere (the maintainer
  decided).
- `OuterLoop` reads its config at construction and at the first runner build; a
  changed config means a new `OuterLoop`. Cfg-derived toggles are read from
  `self._cfg` at their use sites, so the runner and
  `steady_state_grad.make_body_terms` cannot disagree. Nothing writes run results
  back into cfg. `integ(rs)` refuses a RunState with `params.count > 0`: a
  RunState does not carry the certificate ring, the element budget or the hybrid phase.
- Frozen knobs (`docs/settings.md`): on a cfg that differs (`state._frozen_mismatch`; a byte-identical
  file copy matches, a network copy only with the same `NASA9/` files, since the EQ seed reads the import-time folder) `with_pre_loop_setup` raises; the CLI's re-exec guard is `$VULCAN3_CLI_RELAUNCHED`.
  A variable that replaces what a loaded config file names logs a WARNING (a log line: consumers' pytest errors on warnings).
- The CLI writes the cfg snapshot and the resolved YAML just before the `.vul`, and the `.vul` goes through a
  `.partial` file renamed over the old one, so a run that ends early or dies in the dump leaves the earlier output whole
  and matched.
- A config file is complete: it states every key of `default.yaml`, and `load_config` refuses a file that omits one
  (only the three `config._DERIVED` keys may be left out). `default.yaml` is the HD 189733 b case, the template and
  the key list; `HD189.yaml` states the same values.
  `<X>_H` is accepted for any symbol of the composition table. Validation resolves assets
  with `resolve_data_path` (cwd first, then package data), as the run does.
- `runner_chunk` is the runner's while_loop with `& (accept_count < target)`, target a
  jit argument (`tests/test_save_evolution.py`). The CLI always runs chunked at
  `print_prog_num` (its gcd with `live_plot_frq` under `use_live_plot`); Ctrl+C opens a shell on
  `integ.interrupted_runstate`, then exits 130. One loop cannot be interrupted:
  SIGINT reaches Python only when XLA returns.

- Refusals for a setting the run would ignore or a solve that did not finish: `ini_mix: const_lowT` raises when its
  Newton loop exits above `fastchem_newton_tol` (the loop's own exit norm is tested; no shipped config uses that
  start); `use_vm_mol` or `use_settling` with `use_moldiff` off, and `use_hybrid_vm_mol` without `use_vm_mol`, are
  refused by `validate_runtime_config` (in VULCAN 2 these leave the evolved column unchanged, though it still builds
  the settling velocity). `dump_config` writes the loaded solver and RHS form as a first-line comment: both are
  process settings, not config keys, and a reader sets them itself.

### Code contracts not obvious from the modules

- `jax_step.py` is a W-method (`docs/method.md`): contractivity comes from the post-step
  rebalance.
- Batched: `prepare_runstate` checks `nbin`/`din12_indx`/`bins`/`sflux_top`; a
  mixed `CondenStatic` batch uses the first profile's cfg fields; the NH3
  cold-trap `argmin` is frozen at setup. `CondenStatic` as a jit argument breaks:
  close over it and splice arrays with `_replace`. `run_queue` takes its array
  fields from `_ATM_STATIC_BATCH_AXES`.
- Condensation: a new quantity touches `CondenProfile`, the `ProfileVars c_*`
  threading and `_make_conden_branch`. H2S is saturation-only: `compute_sat_p` knows it and
  `conden.GAS_TO_CONDENSATE` does not, so `condense_sp=['H2S']` caps and cold-traps with no conden reaction.
- `high_temp_cut` is a host-side re-grid (raises `P_b`), not a T-clip.
- Setup never writes config knobs (`state._cfg_overlay` drops the write): the
  `use_sat_surfaceH2O` bottom pin is built in `_build_statics.build_statics` from `sat_mix`.
- The codegen RHS source is emitted in every process and held in a per-process memo keyed on network content +
  `inspect.getsource` of both emitters; emit 2.7 to 3.6 ms on 86 to 93 species [M]. No file is written.
- The public seed functions (`eq_seed`, `element_vector`, `ratio_indices`, `seed_elements`) take the run config:
  a consumer traces them after setup's config overlay is gone, so a process default would win (`use_photo`,
  `sequestered_frac`). `validate_overrides` returns the overrides with 0/1 flags as bools; a consumer applies that copy.
- `parse_network` raises on within-section, reversed and cross-section duplicates (`duplicates_ok=True`
  warns) and on any non-comment row that fails to parse; `composition.py` raises
  on a species with no `all_compose.txt` row and on disagreeing duplicates except
  `_PARITY_DUPLICATES` (P11).
- `fast` vs `ffi`: `solve` is `lax.custom_linear_solve(matvec, b, solve,
  transpose_solve)` because a hand-written `custom_jvp` cannot be transposed (jax
  0.6.2 `_scan_transpose` asserts); `transpose_solve` is the
  `jax.vjp` of the reference sweep on the factors, under `fast`; `ffi` leaves it out, which refuses reverse mode. Each built
  library embeds the sha256 of its sources; a stale one is refused.

### Oracle policy

- Never cite a hand-patched VULCAN-master copy for what upstream ships. The one
  that existed carried this port's stall detector, a 13-species `conver_ignore`,
  `wall_clock_max` and the C6/C7/C12 patches; citing it produced the paper's
  "HD189 1296 matches exactly" and W39b "1202 in both codes" (`eebc8a5`).
  `audit_master_parity.py` refuses a checkout with vulcan3 identifiers and has no
  default `--master`; a master child process imports nothing from the port.
- `exoclime/VULCAN` redirects to the VULCAN 3 line (its `vulcan_cfg.py` is
  byte-identical to `vulcan3_vm_branch`): the pinned clones are the only VULCAN 2
  reference.
- Master's 20-step trajectory depends on the hash seed, so oracle subprocesses and `bench_table1.sh` pin
  `PYTHONHASHSEED=0`.
- Upstream changed `NCHO_photo_network.txt`, `SNCHO_photo_network.txt`,
  `all_compose.txt` and the HD189 / HD209 Kzz files after 80f75b9; the port keeps
  the pinned versions. The pin can move only within VULCAN 2 history, and a move
  re-baselines every oracle family and gate. Exception (the maintainer's): the 2025
  SNCHO file is upstream's a68d715 one (`tests/science_sources.yaml`), `oracle: null`.

### Molecular diffusion and the hybrid scheme

- `use_vm_mol`: interface-centred drift recomputed in-loop every `update_frq`
  (`atm_refresh.recompute_vm_jax`); `compute_mol_diff` reproduces vm_branch's
  `update_mu_dz` bit for bit.
- Hybrid (`use_hybrid_vm_mol`, only `HD189_vulcan3.yaml`): carry `hybrid_use_vm`
  flips 1 -> 0 in-loop on `_convergence_ok` alone; phase 0 cannot end a run; flip
  priority convergence, runtime, step count (upstream's `stop()`); phase-1 budget
  `count + hybrid_central_steps` (2000, convergence), `count + hybrid_central_steps_capped` (1000) + `runtime * 1.1`
  (runtime), `count + hybrid_central_steps_capped` (count).
- Zhang+2013 Eq. 1 benchmark (`git show
  fe17de5:benchmarks/zhang2013_moldiff_benchmark.py`): central goes negative
  between cell Peclet 1.55 and 1.88; upwind stays positive.
- Post-flip steps to a certificate, budget 50000 [M, daw CPU, one core, `de7d98f`, `scratch/hybrid_inv/` there]:
  HD189_vulcan3 flips at 2659 and certifies at 7326 (+4667; trace C2H2 at layer 142 settles slowly, cell Peclet
  0.15); Earth with `use_vm_mol` + hybrid never converges upwind (top-layer H cycles 3.3e8 / 3e5 / 57 cm^-3 from
  step ~5000), flips at the 20000 cap and certifies at 24775 (+4774); with `diff_esc: []` it converges upwind at
  12764 and certifies at 17840 (+5076): the escape Jacobian entry (top_flux / y, about -10 s^-1 for H at 57 cm^-3,
  no RHS term with `use_topflux` off; replaced by C38) drove the upwind stall. K2-18b + hybrid flips at 1876 and certifies at 16669
  (+14793) on the slope test alone, dt held near 3.2e3 s by S8 at layer 111 alternating between zero and 1e-14..1e-17
  (central odd-even at cell Peclet 2.2-2.5); pure central certifies the same way at 12043. HD189 at `const_Kzz` 1e7
  flips at 986, oscillates ~21000 steps (C2H2, C3H2, O2, HCN at layers 116-123, Peclet above 1.55), settles to
  longdy 1e-5 and ends at the cap on the element budget (C/H 0.0133 against 0.01, lost in ~600 steps beside a
  4.6e19 cm^-3 clipped-negative event; not traced). Upstream vm_branch on HD189_vulcan3 (declared deltas) does not
  converge upwind in 20000 steps and ends its 1000 central steps uncertified at longdy 0.19. The look-back history
  is not reset at the flip, in either code; it inflated post-flip longdy (Earth 1.9-62 against 0.09-0.23) but
  changed no outcome.

### Differentiability

- A quantity is differentiable when it reaches the runtime as a JAX array
  (`rates_jax` T -> k, `atm_setup.mu_dz_g_jax`, `atm_jax.mol_diff`,
  `kzz_profile_jax`, `sat_p_jax`, `settling_velocity_jax`; coefficients via
  `build_rate_array(..., rate_coeffs=, nasa9_coeffs=)`). [M/H] and C/O are `y0`
  tangents: the published `d ln SO2 / d ln Z = 2.6` for W39b.
- Blocked: `d/dT_irr` through Heng+14 (`expn` forward mode is pathologically
  slow; differentiate `Tco`), stellar flux (closure-baked), the cross-section T
  rebake, `alpha` and `pref_indx` (discrete), condensation `r_p` / `rho_p`. The
  EQ seed has a zero tangent.
- Reverse mode is the steady-state adjoint of the body map (`ros2_step` +
  renormalization + photochemistry + optional `make_body_terms`); clipping, ion
  charge balance and the geometry refresh (`atm_refresh_feedback`) are outside it.
  `_guard_unmodeled_processes` raises on condensation without terms and on ion
  states. The solve linearizes the renormalized map (`SOLVER_MAP`), as the HD189 fixture's polish iterates.
  No production Hessian; the recipe is in
  `jax_paper/scripts/hessian_demo/hessian_lib.py`.

### Condensation contract (F1-F5)

Upstream `master_pin` integrates a condensation window, snapshots the reservoir at
the first accepted step after `stop_conden_time` and pins it with `fix_species`.
Not differentiable as a whole (the snapshot rides the accepted-step sequence;
`max(0, y - y_sat)` and the cold trap switch discretely); the kernels are. Forward
runs, jit/vmap and jvp on a fixed smooth branch are supported; the reaction
adjoint after the pin is conditional on the frozen reservoir. F1
`steady_state_input_sensitivity` refuses `conden_static`, `fix_mask` or the
`*_l_s` fingerprint; F2 the `conditional_on_fixed_reservoir` label; F3
`validate_runtime_config` under `use_condense` refuses `use_moldiff=False`, an
empty `condense_sp` and `stop_conden_time < start_conden_time`; F4 docs; F5
vulcan-retrieval gates on the resolved `chem.conden_spec`.

### Photolysis decisions

Both kept for parity.

- P19, the layer-mean actinic flux: inside a layer the beam is `F_top *
  exp(-dtau/mu)`, whose exact mean is the logarithmic mean; the code (and
  upstream) uses the arithmetic mean, ratio `(x/2)coth(x/2)` (converged HD189:
  median 1.000000, p99 2.23, max 215). The exact mean on the direct beam only:
  1495 -> 1500 steps; |dlnVMR| CH4 1.5e-2, NH3 3.0e-2, H2O 4.1e-1 (top microbar
  layers). The diffuse streams need their own layer mean, not derived. Maintainer:
  kept for parity; the observable impact is unmeasured, not shown harmless.
- The >240 nm grid (`dbin2: 2.0`) point-samples ~0.1 nm data: TOA J errors OH
  +24.8% (HD189), W39b SH +47.6%; at 1e-5..1 bar the worst J is NH3 0.6%. The shipped configs keep it, with P19, as
  VULCAN 2's grid. On the sulfur network the column moves more than those J errors suggest, through SH's lines at 315-345 nm
  (averaging SH alone over its bins takes the CH4 error from 1.44 to 0.24 dex; OH alone changes nothing). A survey
  WASP-39b case against 0.05 nm everywhere, largest change in dex at VMR above 1e-9 and pressures above 1e-5 bar [M]:
  2 nm above 240 nm CH4 +1.44, CS2 +1.24, CS +0.78, SO -0.55, S2 -0.35, SO2 -0.25, NH3 -0.14, H2S +0.12; `dbin2` 0.5
  CH4 +0.24, and -0.49 with the grid shifted, so not converged; `dbin_12trans` 330 still +1.52; `dbin_12trans` 360
  within 0.03 for every species. That is the setting for a sulfur run (`test_photolysis_grid.py`; vulcan-retrieval's survey
  cases and jwst-transit-authority use it): 3727 bins against 2587, 1.1-1.2 times the time per step on a CPU core and
  1.18 times the compiled memory per lane. What it leaves in thin rates: HCO 6-9% low, whose lines lie past 360 nm, every
  other species within 5%. The effect on a retrieval is in vulcan-retrieval notes "Physics assumptions and limitations".
- The window `photo_lambda_min` / `photo_lambda_max` (2 / 700 nm, VULCAN 2 `store.py:79-80`). The upper edge binds
  on no shipped case: the photolysis grid ends at 654 nm, the default networks' highest threshold, and opening the
  window to 0.2-1000 nm leaves HD189's grid as it is (2.00-654 nm, 2588 bins). The lower edge binds on HD209 (the grid
  would reach 0.5 nm) and on W39b, whose stellar file starts at 0.05 nm and cross sections at 0.06 nm (grid 0.06-654
  nm, 2608 bins) [M, daw CPU, `RunState.with_pre_loop_setup`]. Thresholds above
  700 nm exist only outside the default networks: NO3 at 703 nm in `NCHO_full_photo_network.txt`, O3 at 900 nm there
  and in `SNCHO_DMS_photo_network_Tsai2024.txt` [M, read]. W39b converged (CLI, daw CPU, `76b837a`; the 2.06 nm run
  at `4a56666`, which changes only validation), all 1084 steps, longdy 0.0955-0.0959, relative VMR differences over
  species above 1e-12 [M]: the data below 2 nm (0.05 against 2.06 nm, one bin alignment) max 2.6e-7 (S2O at VMR
  5e-12, 7.6 bar), SO2 1.3e-7, median 2.4e-9; the 0.1 nm grid shifted by 0.06 nm (2.06 against 2) max 1.5e-2 (O_1
  at VMR 9e-12, 1.1e-7 bar), SO2 6.7e-3 at 1.9e-5 bar, median 7.9e-6. Opening the edge moves `bin_min` and so
  realigns the whole grid below 240 nm: the bin phase, not the cut data, carries the change. Both are above W39b's
  converged median against VULCAN 2 from one seed (6.8e-11, "Parity numbers"); HD209 is not measured. The 2 nm edge stays (the
  maintainer's decision): it is VULCAN 2's value, and the data it cuts moves the column less than the realignment.

### Decided by the maintainer, not to be re-opened

The atom-conservation projection, the Ros2 stage repair, `DT_MAX_S`, the solar
abundance file and the retry cap stay (both referees keep them); batches B-D of
the provenance audit are not owed. The geometry and element-budget certificate
terms stay (both referees recommended it): the rule "keep VULCAN's original
convergence criteria" keeps every VULCAN 2 test and allows extra tests that fix a
confirmed defect; a relaxation of VULCAN's gate is never adopted.

The parity audit's three ion-mode / low-T items stay at parity; P4, P5, P7 stay (P9 is corrected as C35, by the maintainer's decision); every
confirmed data and step-control defect is corrected (C25-C29, which replace P8, the first P10
and the old "NH3 and CH stay" decision); the C20 report is not filed upstream; the
tangent-stall early stop is not built; the step control and the certificate count every cell VULCAN 2 counts, at its `atol` and `mtol`, so a column whose step is set by trace species near the model top is not a reason to change either (vulcan-retrieval notes "Low-Kzz hole"); `test_vmap_photo_batch`'s ymix assertion is the scale
ratio `max|lane - solo| / max|soloA - soloB|` (`SCALE_TOL` 1e-3 since C29: 1.6e-4 measured, a
closure leak gives ~1); the photo-on batched deviation (13 of 87 carry leaves at the last bit)
is accepted as roundoff; the AD-build `dt_max` cap stays off the cold solve. A change at the last bit lands as roundoff even when it perturbs every row of a survey batch and flips certificates near the cap both ways (the entry-table projection: 16 lost and 18 gained of 1538 rows, GH200 [M]; ordering the batch flipped 1 of the 51 rows it perturbed). The reciprocal divides in the GPU photolysis kernel are roundoff ("Efficiency program"). Under `ffi` on a GPU a batched lane gone non-finite on a photolysis tick keeps that tick's `tau`, `aflux`, `sflux` and `dflux_u`, and `k_arr` too unless condensation is on, computed from its last finite state, and the rest of its pre-step carry; the XLA path keeps the pre-step ones. Writing them in place is the in-place gate's gain ("Efficiency program"). The JAX paper
quotes 0.6.0, the version its data came from. The CUDA solve guard stays at its ~7% solve cost
("Efficiency program"). Upstream's rocky seed (`use_other_ele` + `fastchem_met_scale`:
FastChem holds O in species the network drops) is not ported: the seed is ExoGibbs over the
network's elements. The oracle copy keeps the C30 limit through `ORACLE_CODE_DELTAS`: it is
the declared-defect mechanism, and `test_gibbs` at 1e-8 is the check that the copy's
arithmetic and `apply_collision_limit` agree.
Fixed numbers: the loose-branch slope threshold (`slope_min_*`) and the photolysis window are config keys at VULCAN
2's values; `ag0`, the thermal-diffusion factors, the Dzz fits, `K_COLL`, `_ATOM_RESERVOIRS`,
`_LOWT_SENTINEL` and the 1 bar `Rp` anchor stay fixed, each with its reason in the code; the NASA-9 200-6000 K
range warns only. A `$VULCAN3_*` value that replaces what a loaded config file names logs a warning (not at the
packaged default's load) and is never refused.

- The maintainer decided: the C30 collision limit also caps a termolecular row that has `k0` and no `k_inf`, whose
  bare `k0 M` master lets grow with M; the cap acts as an implicit `k_inf` of `K_COLL`. It stays: it binds only in
  deep hot layers near equilibrium, which barely touch the quench levels and the 3-5 um spectrum. Whether a row of
  this kind binds on the survey grid is not measured.
- The maintainer decided: `tools/compare_vul.py` exits 1 and names the species when most of its cells above
  `--floor` in REF are at or below it in TEST, because the masked dex alone passed a species that fell from 1e-4 to
  1e-20 with 0 dex over the one cell left (`tests/test_compare_vul.py`). Any single crossing is not refused, so a
  species near the floor does not fail a healthy pair. The VULCAN 2 / vulcan3 pairs for HD189, HD209 and W39b print
  the same table and exit 0 before and after; none has a cell that crosses the floor in either direction [M].
- The maintainer decided: `tools/bench_table1.sh` applies `oracle.apply_data_deltas` beside `apply_code_deltas` and
  runs VULCAN 2 at `PYTHONHASHSEED=0`, because it timed VULCAN 2 on upstream's network and thermo files against
  vulcan3 on the corrected ones, and with an unpinned seed its step count could change between runs. A dry copy
  of the pinned clone with both deltas holds the vendored `NCHO_photo_network.txt`, `all_compose.txt`, `N_2D` and
  `HNO3` byte for byte [M]. The benchmark has not been rerun on the new protocol ("Evidence behind the numerical rules").
- The maintainer decided: a settling-only column (`non_gas_sp` set, `use_condense` off) keeps the adjoint body map
  and the audit's `_clip_dead_mask` dividing by every species while the runner divides by the gases, because no
  shipped config is one: every config with `use_settling` on also has `use_condense` on (Earth, Jupiter, K2-18b) [M].
  The fix, if ever wanted, is the gas mask from `_build_statics.gas_mask` whenever `non_gas_sp` is set ("Adjoint record").
- The maintainer decided: `oracle.md` "Inputs are pinned" covers the inputs the shipped configs name, not every
  vendored file, because `tests/science_sources.yaml` pins 34 of the 349 files under `thermo/` and `atm/` (unpinned:
  117 NASA-9 files, most photo cross sections, seven networks) and the pin test and `audit_master_parity.py` read
  only those 34. Every file a shipped config names is pinned; K2-18b's `sflux-GJ436.txt`, the last one added, is
  byte-identical to the `vulcan2_ncho` oracle's [M].

## Known and deliberately untracked

- `photo_setup._load_thresholds` reads `thresholds.txt` twice, with a different `skip_header` for the labels and the
  wavelengths, as upstream does (`op.py:512-513`): a custom file with no header row pairs each label with the next
  row's wavelength. The shipped file has a header.
- Two solo runs on one `OuterLoop` with condensation and `use_sat_surfaceH2O` reuse the first profile's surface H2O
  pin: the runner is built once (`outer_loop.ensure_runner`). Batches and queues of several profiles refuse it; build
  a new `OuterLoop` per T-P profile.
- `vulcan3` is unclaimed on PyPI while the README installs put TestPyPI first, so a TestPyPI package can shadow its
  PyPI namesake (the maintainer decided not to track it).
- Never run (no shipped claim rests on them): HPC chunked-Jacobian peak at 512
  lanes, untiled-vs-tiled throughput, GPU parity, exhaustive config-combination
  oracle sweeps, long oracles for every vendored example, the nonsense-value
  config space, whether the `update_frq` refresh cadence costs convergence.
- The `run_queue` refill defaults (`_QUEUE_REFILL_CHUNK` 8, `_QUEUE_REFILL_EVERY` 100)
  are untuned; the `save_evolution` buffer is sized from the static `count_max`.
- Pin configs only: `make_body_terms` does not dedupe pin indices.
- `analytical_TP_H14`'s `expn` is slow on arrays mixing arguments below and above
  1 (nz 50 `load_TPK` 4:14 on one core); no shipped config uses it.
- `tools/bench_table1.sh` writes under the system temp dir unless `BENCH_OUT` is set.
- Batched geometry and `vm` refresh [I, read]: `run_batch` and `run_queue` key the cadence to the iteration tick and
  refresh only on an accepted step (`_loop_body.py:351-352`), so a trial rejected on a multiple of `update_frq` puts
  the refresh off to the next multiple or the next certificate candidate; the solo runner refreshes on the retry.
- `steady_state_grad`, `HD189.yaml` and `VULCAN3_SOLVER=reference` stay.
- Validation refuses `slope_min_cap` above 1e-7 and `slope_min_floor` above 1e-9 s^-1 (10x the shipped values; no
  bound follows from the code, since the slope test turns vacuous only at yconv_min / dt_lookback, a run-time value).
  `slope_cri`, `yconv_cri`, `yconv_min` and `flux_cri` have no upper bound and no finite check, though a large one
  empties its term the same way: tests set `slope_cri` / `yconv_cri` to 1e3 to switch the tight branch off, and the
  JWST tool exposes `yconv_min`.
- Per-step costs left (daw, HD189, one core): block solve 17.5 of a 24.9 ms step, mostly
  the factor's explicit inverse (no bitwise-equal cheaper form [I]); photolysis ~17 ms a
  call x 115; `compute_diff_grav` 0.17 ms a step; a 3.1 MB photo-array copy an iteration.
- Settling is Stokes with no Cunningham slip and the upper cell's viscosity, as upstream (`settling_velocity_jax`;
  `build_atm.py:601-613`). The slip factor is 1.2 at Earth's H2SO4_l peak (1 um, 0.28 bar) and 1.2-2.1 over 5-95% of
  its column, 1.06-1.14 for K2-18b's H2O_l_s, and passes 10 only above 8e-3 bar; the interface-mean viscosity moves
  vs by at most 2.5% [M, saved runs at `caf7c29`].
- `SNCHO_full_photo_network.txt` (Earth) keeps upstream's endothermic `S + CN -> N + CS` and `NCO + HCN -> HNCO + CN`
  (C25 not applied). The collision limit holds N + CS at 1e-9 cm3/s, 534x to 10,600x the C25 rate over 372-200 K;
  Earth's CS peaks at vmr 1.7e-22 [M, daw, `6698920`].
- `thermo/NASA9/TiH.txt`'s 200-1000 K block is corrupt (Cp/R -24.8 at 298 K), as in the pinned clones; g/RT, the only
  quantity read, jumps 0.07 at 1000 K, and no shipped config uses TiSNCHO [M].
- `photo_cross/C6H6/C6H6_branch.csv` gives 0.99 and 0.15 at 155-157 nm (sum 1.14, 1.0 from 193 nm), as upstream;
  Tsai et al. (2021, arXiv:2108.01790, p. 8) assign 15% to C3H3 on purpose, so the 0.99 is the likely slip (0.85).
  Each branch forms its own J, so benzene loss runs 3.4% (solar), 4.8% (HD189), 5.9% (GJ436) high, unattenuated [M].
  Kept for parity: a fix moves the default-network gates; upstream is not told (the maintainer decided).
- `photo_cross/N2O/N2O_branch.csv` row 4 reads `2.099e+0` for 209.9 nm, as upstream; inert, every ratio is 1 [M].
- The XLA photolysis pair's tangent is non-finite in 537 bins (30-166 nm) of `tests/data/adj_state_hd189.npz`, whose y keeps
  finite negatives (down to -444 cm^-3); with them zeroed, as the loop's clip does, every tangent cell is finite [M, daw CPU].
- No CPU test reaches the Gauss-Jordan kernel's division fallback since `2216219`
  removed the `tiny` case (row 3 scaled by 2^-975) from `tests/test_solver_fast.py`;
  the GPU A/B solved a subnormal pivot exactly ("Efficiency program").

## Superseded designs

- Jacobian assembly: `jacrev` -> flat scatter (OOM'd a 96 GB GH200 at batch 512)
  -> chunked scatter (`_JAC_CHUNK_REACTIONS` 128, 1.3-1.9x slower than flat) ->
  gather tables (`764c1ba`, 0.16.5). `git revert 764c1ba` undoes it alone (move
  vulcan-retrieval's HPC pin with it).
- FastChem EQ seed and tree: replaced by ExoGibbs in 0.15.0.
- Stall fallback (`use_conv_stall`, 89b5962/9c2bb75): removed `c009555`, before
  the fixedmass and v2 production runs; it never fired on a shipped case.
- Gustafsson PI controller: removed `cf993e2` (11-17% more steps; HD189 1296 ->
  1475, W39b 1202 -> 1444 at the time). If re-ported, sanitize
  `(delta_prev/delta)**(beta/2)` to 1.0 at the no-history sentinel.
- The 0.5.1 repair dt gate (repair only above 1e7 s): replaced by the absolute
  floor in 0.6.0 (HD209 carbon leaked 2.5e-4 under it, now 8e-6).
- `solver_map="bare"` and its W39b adjoint gate: removed `d966010`.
- Route B (opt-in smooth rainout: one-sided C1-hinge S8 sink, deep sulfur supply,
  flux ledger, implicit derivative): NO-GO at B0C (no steady state in 15000 cold
  steps; closure_frac 0.264; unrolled jvp off FD by 6-9 orders). The code survives only in a local backup bundle (tag a092d9e deleted); Route A (exact-endpoint pin, ~1-1.5 weeks [E]) not asked for.
- `ffi_twisted` (two-ended block-Thomas): built, not merged (maintainer: no large
  architecture-specific code; net 649 lines; daw 1.9-2.0x up to 71 lanes,
  1.00-1.02x once the GPU is full). The patches survive only in a local backup. Built again as an opt-in sharing the
  one-sided kernels' code (`4aec3c2`, net +508 lines; GH200 tick at width 1 18.7 -> 11.2 ms, 1.67x; at 528 lanes 70.3
  -> 71.1 ms; meeting layer within 1e-4 on 6 of 14 survey planets at shifted dt, up to 7e-4 on the rest) and reverted
  (`d261e6a`): the maintainer decided against it, as it may fail in parameter space no test covers.

## Ideas not adopted

- A speculative dt/2 retry in idle queue lanes [M CPU prototype `scratch/retry_lanes/`, E at the production shape]:
  the retry is fixed before the dt trial's verdict, so it is exact per lane, but only with a per-lane clock for the
  photolysis, refresh and refill cadences, and under refill a job's result then needs a rule for its entry clock (a
  maintainer's choice). Modelled on a GH200 warm batch: 8-16% fewer ticks at depth 1 (up to 18%), 5-12% less wall,
  before the cost of dephased photolysis (its branch fired on 1.6-1.8x as many ticks on CPU); the ten longest lanes
  lose 17-19% of their ticks. CPU prototype: 5-15% fewer ticks, bitwise to stock in 5 of 6 same-schedule runs. About
  200-300 src lines. Most of its saving is on narrow-width tail ticks.
- A positivity-preserving time step for relaxation-only condensates (backward Euler on the condensate transport), in
  place of zeroing their negatives: it bounds the condensate error where zeroing does not, but departs from VULCAN 2's
  Ros2 and needs its first-order accuracy measured; zeroing (master's rule) was chosen.
- Upper-cell drift where the central stencil turns non-positive (cell Peclet above 0.75), for HD189's CO at layer 148: certifies
  photo off at a cut of -1 in 813 steps, CO 2.92e-7 at 1.185e-8 bar against 3.56e-7 at nz 600, HD189 photo on 1495 steps; the layers
  beside it stay about 0.5 dex off, and it departs from VULCAN 2's operator with its tangent unmeasured [M, runtime patch, HD189
  only]. Rejected for now by the maintainer in favour of the looser `nega_cut`.
- Cross-step Jacobian / LU reuse (legal in a W-method): LU+J k=5 gives 3.2-4.3x
  fewer factorizations but +8.7 / +29.3 / +37.9% steps and W39b parity 1.1e-9 ->
  1e-3..6e-3. Rejected by the maintainer; re-open only with a measured net GPU
  gain at a parity cost the maintainer accepts.
- Kernel rewrites designed, not started: (a) the six-direction tangent solve in
  one kernel pass (tangent block solves are ~51% of the gradient step)
  with a finished-lane mask for the straggler tail; (b) the chemistry RHS in the
  gather form (a new summation order moves step counts: needs a parity call).
  A fourth lane per SM at ni 89 needs ~10 rows in registers.
- A bin-averaged >240 nm grid with rectangle weights (segment median error 5.25%
  -> 0.068% at no extra bins).
- Non-uniform pressure grid support (a 284-layer non-uniform grid matched uniform
  600 to <= 0.06 sigma at ~55 h; vulcan-retrieval); a 12-line pco-file patch to
  `state.py` was prototyped and not kept.
- A whole-loop command buffer for `ffi` (GH200 host syncs are GPU waits, 82% of
  API time) and caching the transport coefficients (XLA fusions 12% of primal
  kernel time): declined by the maintainer.
## Approaches tried

- A config file that states only what differs from `default.yaml`, with the loader filling the rest: a case that omitted a key ran with HD 189733 b's value and no message, and only the three star keys were checked by a consumer. The change to complete files left all 14 resolved configs (8 shipped, 6 of the sulfur survey) equal, key by key and type by type [M, laptop].
- Water-world K2-18b at 10x, set-up changes to reach steady state (numbers in "Earth and K2-18b"): `fix_species_from_coldtrap_lev: false` (ends at the cap, 100,001 steps, t 1.37e9 s, and moves the 1x answer); the same with `stop_conden_time` 5e9 (the sulfur wave is gone, but dt stays at 2.1e5 s and the certificate passes at t 2.6e10 s with CH4 growing at 122% of its flux); photolysis every step (dt 9.5e3 s against 1.1e4); `rtol` 0.05 from the start (5.0e5 s in 12,000 steps, against 5e8 s at step 8,470); S3 photolysis added alone (the wave moves up, dt 1.24e4 s); `S + S4 -> S2 + S3` with no barrier alone (false certificate at 1.94e10 s) [M].
- Water-world K2-18b at 1x, to shorten the slow approach to steady state: a restart from a saved column (the table start skips the cold trap, H2O 8.7e-3 at 1e-3 bar against 2.4e-3, and it reaches only 1.2e9 s in 20,000 steps) or a CH4-seeded start (stalls near 3e7 s at the top) [M]. A restart that carries the pin (t past `stop_conden_time`, the certified H2O and S8 below layer 18) certifies from the certified column in 5,820 steps (DMS -3%), but from a perturbed one keeps the perturbation: CH4 x1.1 and x2 end with 0.99 and 1.00 of it left, a smooth 2x on all gases with CH4 +79%, DMS -59% [M, laptop, `scratch/k2_s3photo/warm_test.py`]; a learned start would become the answer.
- Water-world K2-18b at 1x, to cut the 69,780 steps (numbers in "Earth and K2-18b"): photolysis every step (71,093 steps, same column to 1%) and upwind molecular diffusion (`use_vm_mol`: 100,000-step cap at t 1.6e13 s, uncertified).
- Removing `retry_exhausted` from `_decide_step`: primals stay bitwise, but `run_jvp` on HD189 photo on moves (tangent_longdy 0.00184703606 in the 9th digit, |change in dy|/y at most 9.5e-12 above ymix 1e-14) [M]; any change to the step's program can do this to a tangent.
- A host callback to raise `DtMinFrozenError` under an outer jit: the program never enters JAX's persistent cache [M, CPU, jit(eval_batch) at 1 lane: compile 80-83 s on every process, no file; without it 147 s writing 1.39 GB, then a hit in 31 s].
- A looser absolute `nega_cut` for a condensate's cloud-edge undershoot: at -1e6 K2-18b still stalls at dt 17.7 s, at -1e8 it rejects 2,042 steps [M]; the undershoot grows as dt^3.
- `nega_cut` as a share of the layer (`y < -1e-6 n`; its evidence came from trials that also failed the error estimate, so it never isolated the cut's benefit; superseded by the populated-gas rule): it certifies HD189 photo off, but it is -8.6e14 cm^-3 at the 0-D atomic-H start's
  n, past every CH4 trial of that start (-5.5e13 to -1.56e5) [M]. An absolute -1e3 ends on the step cap, -1100 clears HD189's -1075 by 2%.
One line each, with the measured reason.

Adjoint and tangents
- Residual-IFT adjoint of `df/dy`: singular, cond ~1e28; gradient +876 vs FD -0.565 although every component was correct.
- LSQR pseudoinverse of `J^T` (`istop=7`, gradient ~0); a raw Neumann fixed-point adjoint (body map not a contraction, |lambda| 2.66).
- Restarted GMRES(300), un-restarted GMRES(2500), GCROT, LSMR: oscillate, break down, blow up, FP-dead.
- A left preconditioner or `reg` tuning instead of the solver map (cond(M) ~3e20); orthogonal deflation of slow modes (biases); one-sided eigendeflation (resid 21, non-normal).
- A fixed `body_dt` (1e7), or settling the state at it: 60 steps leave a 0.3-0.4 defect on HD189 and HD209.
  >= 3e8: garbage; 1e11 (now refused): resid 1e57.
- Tightening `yconv` for adjoint accuracy (7.0 / 6.3 / 8.4% at 1e-2 / 1e-3 / 1e-4; the bare map was the cause); `renorm_td` (0.7% -> 2.5%); reading `pair_antisym` ~1 as "gradient wrong".
- A tangent restarted from zero at the exit dt, or the fixed-point IFT solve, instead of path-following `run_jvp`: 50-500x off re-converged FD.
- Stop-gradient on the adaptive timestep: full-integration Kzz error 1.27e-4 -> 0.388 with identical primals.
- Reading the tangent at the chemistry certificate through a C21 veto continuation (eclipse lnZ corr -0.09), or a step floor on a differentiated map: certify the tangent (C22).
- A tangent-settling metric normalised by the largest sensitivity: hides small unsettled cells; a decaying tangent never certifies under a relative rule.
- Photolysis cadence as the eclipse tangent cure (a frozen field still grows; more refreshes is worse); certifying the observable instead of the state (depth-row rms 6.6e-5 -> 789); an implicit derivative at the uncapped eclipse state (never a fixed point); `aflux_change` in the dt controller (no threshold separates the regimes; HD189 freezes at dt 1e-10). The cap stays in the consumer.
- Photo-off Fisher/FD on the default W39b profile without the convergence recipe, or FD across non-comparable states (rows miss by 23-400x).
- Weakening `audit_adjoint_scope` to certify the JWST tool's tabulated W39b state.
- Reading a NaN batched tangent as a vmap or solver bug: it was `0 * inf` in the delta/longdy reductions.

Steady state and the dt controller
- Loosening the controller to cut steps (Gustafsson PI +10-17%, damped Shampine/RODAS estimate -26%, looser `mtol` -28%, upstream's `rtol=0.25` -26%): all "converge" 11-102% off the converged column from 8.7e-2 bar down; the filtered estimate on a WASP-39b survey column (rtol 0.2, nz 100 from 100 bar) takes 4-5x larger steps and ends on the 10000-step cap, against 1698 steps unfiltered [M, `scratch/bottleneck/`]; `rtol=0.5` and `safety=1.0` never converge.
- Under-relaxed photolysis (the J of each refresh taken from `aflux_old + 0.5 (aflux_new - aflux_old)`; the fixed point unchanged): on 12 hard survey solves (rtol 0.2, nz 100 from 100 bar, cap 10000) 62,349 accepted steps against 63,102 (-1.2%), single rows from -62% to +117%; the column that caps on the actinic-flux term alone still caps, with the same rejections and the same H2S cell (3.7e-13 of the gas, layer 71) reversing on 67% of steps, so its oscillation is not the lagged photolysis [M, daw CPU, `scratch/fewer_steps/`].
- Raising `dt_var_max` 2 -> 10 or `update_frq` 100 -> 1: HD189 stays at exactly 1495 steps.
- Damped Newton or pseudo-transient continuation: dt -> inf already is Newton; relaxing rtol drives C/N/O drift to 0.3-2.1, then non-finite.
- March-then-Newton: diverges in 11-19 steps even from 0.1% off converged.
- Anderson acceleration on the step map: never beats Picard at equal evaluations; deeper is worse (5.2e-6 / 1.4e-5 / 1.2e-4).
- Cross-step LU+J reuse as a production policy (see "Ideas not adopted").
- Interpolated warm starts (|dlogL| up to 3 at rtol 0.2), tangent starts (1.13x), a dt kick (lost certifications).

Linear solver and precision
- Inverse carry in block-Thomas: 2.0x under jvp, 569x worse residual at dt 1e11.
- Equilibration or iterative refinement for the large-dt block-Thomas residual: no run reaches it; equilibration costs +16% steps on HD189 and does not reduce the stage element defect.
- An unpivoted Thomas sweep for the repair tridiagonal (no structural guarantee); parallel cyclic reduction (backward error 1.4e-5 at 1e15, cannot pivot); the sweep fully unrolled (jvp compile past 574 s at 7.9 GB).
- Parallel-in-layer block solvers (BCR 89 ms vs 39 ms at 396 lanes, OOM at 1188); explicit-inverse solves (forward error ~600x); a 4-rung compaction ladder (not bitwise; rungs 66 and 33 replay at 1.03x of a v5 batch, vulcan-retrieval notes "Pipeline speed").
- Other cures for the per-tick y-ring copy: the pre-write lookback alone (bitwise; one copy of 15 gone, tick unchanged), `--xla_gpu_memory_limit_slop_factor=200` (remats 6066 -> 3430; copies and time unchanged), `CONDITIONAL` in the command-buffer list (no change). A sequential `lax.scan` for the two-stream sweeps is not faster than the associative scan on GH200.
- Float32 in the step: float32 factors (forward error 1-4e2 at dt 1e2, refinement diverges), float32 tangent solves with float64 refinement (diverge at dt >= 1e11), the whole step (non-finite); float32 Jacobian terms with float64 sums are accurate but touch ~12% of GPU kernel time.
- AMF or block-Jacobi preconditioned GMRES/Richardson on the stage system: 14-81 iterations at the run's dt, > 300 at 1e6, cells O(1) off.
- Kernel restructurings (one-barrier owner-warp LU 0.89-1.03x, batched rank-1 update 0.90-1.04x, register-resident inverse at 253 registers, DMMA not bitwise, TMA): the factor gains only from more lanes per SM.
- Summing the gather-table Jacobian with a `reduce`: XLA orders a reduce per program, so batch and queue disagreed by one accepted step (122 vs 121).
- Fusing the step's two sign reductions into one `jnp.min`: a NaN plus a negative reclassifies a rejected step.
- Skipping the photolysis select at `_loop_body` line 93: it is fused with the freeze, so no pass goes, and it is wrong
  on retrying lanes: the flux reads the previous `dflux_u`, so 256 of 512 staggered jobs moved (y up to 1.3e-4).
- Bitwise per-step rewrites not worth a change (daw, HD189, one core): the Jacobian projection's scatter-add as a `where` (Jacobian + projection 3.22 -> 2.98 ms of a 21 ms step), the dense placement from the transposed entries (no gain; also none on the daw GPU at 256 lanes: XLA picks layouts from the consumers), `(1 - w0) ** 0.5` as `sqrt` in the two-stream flux (0.32 vs 0.34 ms).
- Fusing the Ros2 step work outside the factor, solves and photolysis [E from a GH200 kernel ledger of the pre-projection
  code, 528 lanes; M on daw]: that work is about 19 of the 74 ms tick, so perfect fusion caps at about 1.29x; XLA-level
  rewrites give about 1.00-1.02x, a CUDA Jacobian-assembly kernel 1.04-1.09x for 400-800 GPU-only lines, a whole-step
  kernel at most 1.3x for thousands. At width 1 (the warm tail) factor and solves are 16.3 of the 19.4 ms tick, so no
  fusion exceeds 1.19x there. The skinny atom-count GEMMs as left-to-right chains: roundoff (equal accepts on 512
  jobs), 0.98-1.00x per tick. Files: `scratch/fusion/round4/`.
- Shorter per-lane chains for the block-tridiagonal factor and solve, other than the two-sided sweep (NumPy on real
  HAT-P-30b survey blocks, nz 111) [M]: block cyclic reduction departs from block-Thomas like a different elimination
  order (gbsv level, up to O(10) y at dt 1e11); partitions of 8 or more chunks reach 0.1 y at dt 1e6; 4 chunks keep
  the accuracy but cost about 3x the arithmetic [E]. A two-sided sweep that meets within about 10 layers of the deep
  end, or a fully reversed one, departs at gbsv level too. Files: `scratch/tail_solve/`.

Stage repair and certificates
- The repair at dt >= 1e17 or `dt_max` uncapped: the correction tridiagonal is as singular as the stage system.
- Judging the stage identity against `c0 |a^T y|` (roundoff of cancelling terms); a 1e-12 bar at dt 1e15 (conditioning, not roundoff).
- No defect floor (stalls the HD 189733 b Guillot column at 30000 steps), a dt gate, or a floor on the layer's largest element scale (never drops at steady state): only an absolute floor works.
- A cell-wise identity pin on the second Ros2 stage: two dropped stage-1 corrections reach 9421 of 10350 cells.
- Escape flux in the geometry norm (HD209 variants ran to a 3001-step cap); `count_min = 1000` or photolysis cadence 1 as the stale-geometry fix; a refresh-only geometry rewrite at return time.
- An element-budget tolerance of 1e-3 (a certifying W39b photo-off column sits at 2.16e-3 from the boundary rows); normalising C23 by a running reference (dilutes a drift through a refresh stretch).
- A `dz`-weighted `atom_loss` in step acceptance without a full re-baseline.
- Adding species to `conver_ignore` to make a case converge (that is what 1296 was; sulfur allotropes hide the large-dt leak): gate the element budget.

Parity and data
- Citing a hand-patched VULCAN-master copy for what upstream ships.
- HD189 (Kzz 1e10) as evidence the upwind scheme matters (0.000-0.008 dex); freezing `vm` at setup (1.7 dex).
- A both-sided rate-range clamp (the "-77% SO2" artifact).
- A strictly-increasing stellar-wavelength check (C4's file has duplicate wavelengths).
- "Fixing" the S8 diagonal cells to match upstream, or patching the TiSNCHO / SNCHO_C3 duplicates or `CH3SH_branch.csv`: breaks bit-parity or touches unconsumed data.
- Matched-step parity past ~step 145 at rtol >= 0.25 (FP amplification): compare converged states.
- A higher-order vertical transport scheme: the shipped eddy and central moldiff kernels measure second order (1.95-2.00) on a 15x-stretched grid, and nz 150 is converged to about 1% at observable pressures.
- Bit-moving refactors: folding atm_setup's mu/dz scans into `atm_refresh.hydrostatic_column` (1-2 ulp eager) or `update_mu_dz_jax` onto `atm_setup.mu_dz_g_jax` (`zco` 1 ulp on W39b under jit), one bin-weight contraction in `photo.compute_J_jax_flat`, the shared transport-kernel helpers (`c756201`, reverted `f3dfdf7`: vulcan-forward's `test_queue_is_differentiable` tangent 3.0e-4 -> 1.6e-2, then inside that test's bit-level noise [I], its notes "Batched routes (`converged_y_batch`, `converged_y_queue`)"). Transport-kernel refactors need that full-tier test.
- ExoGibbs's bundled FastChem 3.1.3 tables as the seed's data (a second dataset, no excited states); exogibbs with its declared dependencies; the seed's warm start from the cold top (`scan_hot_from_bottom`: it spoils the hot layers of a column with a layer near or below 225 K, "Differences from VULCAN master").
- Deselecting the `oracle.yml` HD209 codegen cases or pinning their arm64 FMA residual: they assert the platform-independent invariant since `ebcb780`.

Process and environment
- `pytest.importorskip` / conftest tricks that reorder the import-frozen network; `CondenStatic` as a jit argument; a pre-import CLI launcher in the package; in-process network hot-swap.
- Route B smooth rainout or its middle paths, or a `custom_jvp` wrapper on `_runner` (see "Superseded designs").
- Lifting the `use_sat_surfaceH2O` refusal into core (retrieval-specific).
- Regenerating `.npz` fixtures when `AtmStatic` grows: splice a default in the loader.
- Trusting a `.vul` byte comparison across runs made before the branch-key ordering fix (`2fdc66b`).
- `vulture` or grep as a dead-code proof on master-facing facades (`op.py:951` calls `.mean_mass()`; vulcan-forward calls `naming_solver`).
- `k_arr = 1e-15` as "near-zero chemistry" in a synthetic test: three-body rates carry M = 1e15; use 1e-30.
- Quoting a wall time without cpu/wall.
- Earth and K2-18b cures already falsified: `use_lowT_limit_rates`, `P_t: 1.0`, conden/settling off, `high_temp_cut`, the stall fallback, and for Earth the upstream example's condensation block, its settings in full and `diff_esc: []`; the Gibbs T-range warning is a red herring.
