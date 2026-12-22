# Architecture

## Layout

`OuterLoop` (one JIT-compiled `lax.while_loop`) drives `jax_step.jax_ros2_step`, which calls the generated chemistry RHS, the
analytical Jacobian (`chem.chem_jac_analytical`) and the block solve: `solver_fast.factor` / `solve` by default, or the
reference pair `solver.factor_block_thomas_diag_offdiag` / `solve_block_thomas_diag_offdiag`. The `photo.py` kernels fire
through `lax.cond`. `state.RunState.with_pre_loop_setup(cfg)` runs setup, and `legacy_io.Output.save_out(runstate, dname)`
writes a `.vul` pickle from a `RunState` only.

| Module | Holds |
|---|---|
| `outer_loop` | `OuterLoop` |
| `_carry` | the carry and closure pytrees, what the step closes over, field lists, batch axes |
| `_convergence` | when a run has reached steady state and when the loop stops: the comparison against an earlier saved state (`longdy`), the tight-or-loose check, the certificate, the stop condition |
| `_step_control` | clip, aggregate truncation error, adaptive rtol, next step size |
| `_loop_body`, `_loop_branches` | one trial step, in program order; its photolysis and condensation branches |
| `_runners`, `_runner_jvp`, `_runner_queue` | solo, chunk and batch; forward mode; queue and compaction |
| `_build_statics`, `_pack_state` | setup into the runner's inputs; `RunState` to carry and back |
| `steady_state_grad`, `_adjoint_core`, `_adjoint_audit` | public sensitivities; the solve; the scope audit |
| `atm_setup`, `_tp_kzz`, `_transport_setup`, `_stellar_flux`, `_saturation` | `Atm` facade and setup pieces |
| `state`, `_legacy_containers` | pytrees and the pre-loop pipeline; the legacy views |
| `_settings` | the one Python reader of `VULCAN3_*` (the CUDA kernel also reads `VULCAN3_BT_BUFFERS`) |
| `__init__`, `_version` | float64 switch and the public names; the version string |
| `config`, `runtime_validation`, `_validate_numbers` | YAML-backed configuration; pre-run validation of it; the bound checks on its numeric knobs |
| `_paths`, `paths` | package-root discovery and data-path resolution; the public `resolve_data_path` |
| `network`, `chem_funs`, `composition` | network parser; the network parsed once at import with its tables; per-species composition and mass tables |
| `chem`, `make_chem_funs`, `rates_jax`, `gibbs` | network arrays and the analytical Jacobian; codegen for the chemistry RHS; the rate-coefficient build on the AD graph; NASA-9 thermo table I/O and shared constants |
| `jax_step`, `solver_fast`, `solver` | the vmap-compatible Ros2 step; the default block-Thomas path; the reference block-Thomas pair |
| `photo`, `photo_setup`, `op_jax` | optical depth, two-stream RT and J rates; cross-section preprocessing; the photochemistry adapter and kernel dispatch |
| `photo_pallas` | the photolysis depth and two-stream flux as one Pallas kernel, under `ffi` on a CUDA device, with the XLA pair's tangent; in a batch it writes a lane's fields in place, only if the lane takes photolysis. Written in Pallas `load`, `store` and the Triton backend, so it needs jax before 0.9 and refuses a later one |
| `conden`, `ini_abun` | condensation kernels and profile builder; initial-abundance setup |
| `atm_jax`, `atm_refresh` | on-graph molecular-diffusion inputs; atmosphere-refresh kernels (mu, dz, g, Hp, diffusion-limited escape) |
| `cli`, `legacy_io` | the driver (`cli_main`): build `RunState`, integrate, write `.vul`; the legacy I/O surface |
| `diagnose` | ranks the reactions that make and destroy a species in a saved `.vul` |
| `phy_const` | physical constants in CGS |

## Import order

`import vulcan3` enables x64 and freezes the network: `chem_funs` parses it, `composition` reads the tables and
`make_chem_funs` emits the RHS. `jax_step` and `solver_fast` load later, so `$VULCAN3_SOLVER` stays open after the package
import; `tests/test_import_laziness.py` pins this. Consumers that need another network set the variables before the first
import, and `cli_main` re-execs once to match a config. `docs/settings.md` lists the variables.

## Generated RHS

`make_chem_funs.emit_chem_rhs_source` writes Python and compiles it. A data-driven RHS lets XLA rewrite `H*H` as
`exp(2*log(H))`, which moves bits. `VULCAN3_CHEM_RHS=grouped` is the data form, opt-in until it is bitwise in full CPU runs.

## Where this code departs from the general standards

Each row is deliberate.

| Standard | What stays | Why |
|---|---|---|
| Names say what a thing is | Master's symbols and classes (`glossary.md`) | A faithful port: master's `plot_py/` and the facades read them |
| Modern file formats | `.vul` pickle with master's three keys | Master's plotting code loads it |
| No code from strings | `emit_chem_rhs_source` and its `exec` | See "Generated RHS" |
| Import does no work | x64 and the frozen network and tables | notes "Approaches tried": a pre-import launcher, an in-process hot-swap and conftest reordering all failed. vulcan-forward owns the order |
| No hidden environment variables | `VULCAN3_NETWORK`, `_ATOM_LIST`, `_COM_FILE`, `_SOLVER`, `_CHEM_RHS`, `_BT_BUFFERS`, `_ATOM_CONSERVATION`, `_ATOM_RESERVOIRS` | A contract with vulcan-forward, vulcan-retrieval and jwst-transit-authority; documented in `settings.md` |
| No history in comments | `op.py:NNN`, `exoclime@80f75b9` | Provenance citations to the pinned clone are required by the parity rules |
| No duplicated logic | Scans and kernels listed in notes "Approaches tried", Bit-moving refactors | Folding them moved bits; each has an agreement test |
| Fix a finding in the code | Items in notes "Parity ledger" and "Decided by the maintainer, not to be re-opened" | Settled parity decisions |
| Size limits | Kernels, with `size-limit-ok` | notes "Approaches tried", kernel restructurings; a logic edit needs a GPU run |
| pytest style | `main()` plus `run_oracle_subprocess` | Master must run in a subprocess, on a copy |
| A cleanup proof replaces checks | The normal tier still runs before a push | The repository's Tests rule |
| `dev` as a dependency group | The `dev` extra stays, beside the groups | The workspace and `tests.yml` install `vulcan3[dev,plot]` |

## Known exceptions

- `state._cfg_overlay` writes a caller's config over the process default during setup, and `_CFG = default_config()` is read in
  eight modules. Threading `cfg` through setup is a separate job.
- `tests/conftest.py` must snapshot that default around every test for the same reason.
