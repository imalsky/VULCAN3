# Settings

Run settings are config keys: `configs/default.yaml` lists them, and `config.py`, `runtime_validation.py` and `_validate_numbers.py` hold the refusals.
A config file is complete, as VULCAN 2's `vulcan_cfg.py` is: it states every key, and `load_config` refuses a file that omits one.
No key has a default value. For a new case, copy `default.yaml` (the HD 189733 b case) and change what differs. Three keys
are functions of others and may be left out: `dt_max` (`runtime` times 1e-5, at most 1e15 s), `photo_switch_longdy_thresh`
(10 times `yconv_min`) and `para_anaTP` (`para_warm`). A derived key stated as null is refused.
A flag (a key whose `default.yaml` value is true or false) also takes 0 or 1, as VULCAN 2's `== True` reads it, and loads as a
bool; any other value is refused.
These environment variables are read once in the process, and a bad value is refused. The first five must be set before the
first `import vulcan3`; `cli_main` re-execs once to match a config, the Python API does not. When one of them
replaces a value that the loaded config file names (any config but the packaged `default`, loaded by name), `load_config` logs a WARNING
naming both values; the run uses the variable's.

| Variable | Values | Default | Meaning |
|---|---|---|---|
| `VULCAN3_NETWORK` | path under the package or absolute | the config's `network` | reaction network |
| `VULCAN3_ATOM_LIST` | comma-separated elements | the config's `atom_list` | elements of the network |
| `VULCAN3_COM_FILE` | path | the config's `com_file` | composition table |
| `VULCAN3_ATOM_CONSERVATION` | `1`, `0` | the config's `use_atom_conservation` | atom-conservation projection and stage repair |
| `VULCAN3_ATOM_RESERVOIRS` | `H:H2,O:H2O,...` | the config's `atom_reservoirs` | reservoir species per element |
| `VULCAN3_SOLVER` | `fast`, `ffi`, `reference` | `fast` | block solve, read when `jax_step` first loads. `ffi` is the kernel, `reference` the plain pair |
| `VULCAN3_CHEM_RHS` | `codegen`, `grouped` | `codegen` | chemistry RHS |
| `VULCAN3_BT_BUFFERS` | `1`, `2` | per call | the CUDA solve's one- or two-buffer choice, read once by the kernel library |

Build tools read `CXX`, `NVCC` and `NVCC_ARCH` in `solver_fast.build`. The CLI uses `JAX_COMPILATION_CACHE_DIR`, by default
`~/.cache/vulcan3`. A variable with the old `VULCAN_JAX_` prefix raises at import.
The command sets `VULCAN3_CLI_RELAUNCHED` on its own re-exec, so that a second mismatch raises and does not loop. It is not a user setting.

Negative trial values: every finite negative is zeroed and counted in `nega_y`, as VULCAN 2 does. A trial that drives a populated
gas (pre-step mixing ratio at least `mtol` and density at least `atol`) negative is rejected, because the error estimate skips
negative cells; -inf and NaN fail the step (notes "Parity ledger", C29).
The former `nega_cut` key is refused with this remedy.

`diff_esc` lists species with diffusion-limited escape at the top, whether or not `use_topflux` is on (VULCAN 2 applies it
only with `use_topflux`). The flux `-Dzz y (1/Hp - m g / (N_A k_B T))` of the top layer, in `[-max_flux, 0]`, is refreshed
on every accepted step; its loss rate goes on the matrix diagonal of every transport scheme, so a strong escape cannot
drive the top cell negative. Escape opens the column for the element budget (`element_budget_tol`, below). No shipped
config lists a species (notes "Parity ledger", C38).

`use_atom_conservation` (on in every shipped config, not in VULCAN 2) projects the chemistry RHS and Jacobian so every
reaction conserves each `atom_list` element, and repairs each Ros2 stage so its element change matches transport and the
boundary fluxes. Both put the numerical residual on the element's reservoir species in `atom_reservoirs` (element to species;
`{H: H2, O: H2O, C: CO, N: N2, S: H2S}` in every shipped config but Jupiter, whose C is on CH4). Pick the main carrier of
each element, such as CO2 for C in an Earth-like atmosphere or CH4 in a cold hydrogen one, where a run with C on the trace CO
can stall at its step cap: an oversized correction on a reservoir holding under 1 % of its element in a layer is dropped.
Refused at load: an `atom_list` element with no entry, a species outside the network or one that does not carry its element,
and a choice whose count matrix is singular (one species named for two elements). Entries outside `atom_list` are unused.
Both keys are import-frozen, as `atom_list`, so every lane of a batch shares them. Switching it off gives VULCAN 2's step; a
closed column then drifts in its element totals, which the element-budget term of the certificate still judges. Either key
changes results (notes "Stage repair and element budget").

`element_budget_tol` (1e-2; not in VULCAN 2) ends a run only if the column kept its elements: each element's column, relative
to H, must be within the tolerance of its value at t = 0. A species that condenses, is pinned (`fix_species`,
`use_fix_sp_bot`, `use_fix_H2He`) or escapes changes the column by whole molecules, so the budget reads what those molecules
cannot change. With condensing water that is C, N, S and the hydrogen outside water, H - 2 O. Where H itself is open the
first closed element of `atom_list` is the reference. A loss of the element a pin or condensation takes shows only through
the combination: at O/H 0.05, H - 2 O passes a loss of up to 9 % of the O, and with S8 condensing S is not judged at all.
Boundary-flux files open every element. With fewer than two closed columns there is nothing to compare, and setup asks for
`.inf`, which switches the term off (the shipped Earth and Jupiter). An atmosphere that is mostly steam holds little hydrogen
outside water, so its budget is noisy there.

`use_fix_sp_bot` (species to mixing ratio) fixes gases in the bottom layer, and `use_fix_H2He` does the same for H2 and He
at their values once the run passes `hycean_pin_time`. The cells are held inside the implicit step, so the column above
is solved against them at any step length. VULCAN 2 resets them after each step instead, which leaves the column low once the
step is longer than the time mixing takes to empty the bottom layer (notes "Parity ledger", C39). The hydrostatic rebalance
after the step rescales the whole layer, so the value held and saved can sit slightly off the one asked for (0.7 % on Earth).

Photolysis grid: `dbin1` (0.1 nm) is the bin width below `dbin_12trans` and `dbin2` (2 nm) the width above it. The shipped
configs end the fine bins at 240 nm, as VULCAN 2 does. With the sulfur networks set `dbin_12trans: 360.0`: SH's lines at
315-345 nm are narrower than 2 nm, and the 240 nm grid makes its photolysis about 1.5 times too fast on WASP-39b, which
moves CH4, CS2 and CS by up to 1.4 dex near 3 mbar. It costs 44 % more bins and 10-20 % more time per step
(notes "Photolysis decisions").

`use_live_plot` (off in every shipped config) redraws a window of `plot_spec`'s mixing ratios against pressure every
`live_plot_frq` accepted steps, as VULCAN 2's `plot_update` does, with each condensing species' saturation mixing ratio
dashed under `use_condense`. It draws between the compiled chunks of a chunked run (the CLI, or `integ(rs, chunk=N)`),
so the solution is unchanged; a single-loop `integ(rs)` never draws. It needs matplotlib, the `plot` extra. VULCAN 2's
flux window, movies and height axis are not ported: their keys warn and are dropped.

`use_hybrid_vm_mol` runs the upwind scheme first, then flips to central differences. After the flip the run gets
`hybrid_central_steps` (2000 in `default.yaml`) more accepted steps if the upwind phase converged, and
`hybrid_central_steps_capped` (1000 in `default.yaml`) if it hit `runtime` or `count_max`, as VULCAN 3's vm_branch does; both must be positive integers. A runtime
flip also raises `runtime` by 10 % and every flip sets `count_min` 100 steps on; those two stay fixed.

`use_botflux` reads `bot_BC_flux_file`, and a row naming a species outside the network is refused. The shipped
`atm/BC_bot_Earth.txt` names H2SO4, NO3 and HNO3, which the default network lacks: `Earth.yaml` runs it on
`SNCHO_full_photo_network.txt`, which holds them. With another network, copy the file and delete those rows.

`dt_min` (s, 1e-15 in every shipped config, master's is 1e-14) is the shortest step. A trial that fails there is force-accepted and keeps the previous state, so
a second such failure stops the run with `DtMinFrozenError`, which a caller that jits its solve raises itself (docs/api.md).
Each force-accept is counted, and a run that recovers from one ends with a WARNING giving the count, where VULCAN 2
prints a line per force-accept. That holds for `OuterLoop.__call__` and an eager call of `OuterLoop.runner`; under an
outer jit, read `force_accept_count` off the exit carry.

`sequestered_frac` (element to fraction of its bulk abundance, `{}` in `default.yaml`, not in VULCAN 2) is the share of each
element held deep in the planet by condensates of elements outside the network: silicates take O, and in cool planets
FeS takes S, as in `{O: 0.2, S: 0.1}`. The `EQ` seed multiplies each named element X in its elemental abundances by
`1 - sequestered_frac[X]`, once, after the preset, the `<X>_H` overrides and any per-run ratios, so the gas column holds
that much less of X and every other element is unchanged. The factor is a constant on the elemental vector, the same on
the host path and the traced per-run path. Refused at setup: a key that is H (the reference
element) or not in `atom_list`, an element the seed does not carry, a value outside [0, 1), and a non-empty mapping with
another `ini_mix`. The former `O_sequestered_frac` key is refused with the remedy `sequestered_frac: {O: f}`.
