# Method

VULCAN3 is a JAX port of the VULCAN 2 photochemical-kinetics solver
([Tsai et al. 2017](https://doi.org/10.3847/1538-4365/228/2/20),
[Tsai et al. 2021](https://doi.org/10.3847/1538-4357/ac29bc)). This page holds the equations and solver design that the
module docstrings point to. Measurements and reasons for each decision are in `notes.md`.

## State and chemistry

`y[nz, ni]` holds number densities (cm^-3), `M[nz]` the total third-body density (cm^-3) and `k[nr+1, nz]` the rate
constants per reaction and layer, 1-based. The rate of reaction `i` in layer `z` is

$$\mathrm{rate}_{i,z} = k_{i,z} \prod_{\mathrm{slot}} y_{r(i,\mathrm{slot}),z}^{\,s(i,\mathrm{slot})} \quad (\times M_z \text{ if three-body}).$$

The RHS comes from `make_chem_funs.build_chem_rhs`: SymPy-faithful per-reaction code with master's term order
(see "Generated RHS" in `architecture.md`). The analytical Jacobian (`chem.chem_jac_analytical`) uses the `y_r ** stoich`
form, because the leave-one-out derivative is naturally written that way and has no cancellation amplifier. It agrees
with master at machine precision. Test oracles are in `tests/_oracles.py`.

## Network files

`network.parse_network` reads the sections in file order: two-body, three-body with `k_inf` (Lindemann), three-body
without `k_inf`, special (hardcoded), condensation, radiative recombination, photo and ionisation.
Radiative-recombination networks are refused. So are a thermal row with fewer than three leading numeric coefficients
(`A n E`; six with `k_inf`) and a special row other than `OH + CH3 + M -> CH3OH + M`, the one hardcoded rate, as VULCAN
2 fails on both. More than one M on a side (`2*M`, `M + M`) is refused: the rate takes one M. A repeated reaction is
refused, where VULCAN 2's `check_duplicate` only warns: a row before the photo section matches any earlier one in either
direction, a photo or ion row one of its own section and branch. A photo or ion row must name its species and branch,
and the species must have a row for every branch 1..n, as VULCAN 2 requires.

Forward reactions sit at odd parser indices with a reverse slot at `i+1`. Reverse rates come from NASA-9 Gibbs energies.
Thermal reverse rates fill only slots below `stop_rev_indx` (the `# reverse stops` line; a file without one is refused,
as VULCAN 2 fails on it) and skip condensation, photo and ion rows: photo and ion reverse
slots stay zero, and a condensation reverse slot holds the evaporation rate set at run time.

No rate may exceed collision rates, a limit VULCAN 2 does not have (`rates_jax.apply_collision_limit`). A rate fit
extrapolated far from its range, or a reverse computed from one, can exceed them. For a direction with `m` reactant
molecules, three-body flag `b` and `m + b >= 2` collision partners (M counts as one), the bimolecular-equivalent rate is

$$q = k\, M^{\,b + m - 2},$$

so for a dissociation `A + M` it is `k` itself: in the low-pressure limit at most every collision with the bath gas
activates. A thermal pair is scaled by $c = \min(1, K_\mathrm{coll} / \max(q_f, q_r))$ with
$K_\mathrm{coll} = 10^{-9}$ cm^3 s^-1, a ceiling rather than a computed collision rate. Both directions take the same `c`,
so `K_eq` and the equilibrium are kept. A first-order direction (one molecule, no M) does not count; a slot in
`remove_list` is zeroed first and does not scale its partner.

Species order is first appearance in the file. A species that appears only in the config (an inert `const_mix` gas like
Ar) is not appended; `runtime_validation` refuses such a config.

## Initial abundances

`ini_mix` has five modes, in `ini_abun`:

| Mode | What it does |
|---|---|
| `EQ` | Gibbs minimisation (ExoGibbs) on the network's own NASA-9 thermochemistry |
| `const_mix` | a per-species mixing dict from the config |
| `vulcan_ini` | the composition of a previous `.vul` file |
| `table` | a per-layer mixing-ratio table |
| `const_lowT` | the five-molecule H2/H2O/CH4/He/NH3 system by Newton |

The EQ seed uses the same NASA-9 polynomials as the reverse rates, so the seed and the kinetics cannot disagree about
thermochemistry. It is solved layer by layer from the bottom up, each layer starting from the one below. Its tangent
is zero, and a batched lane equals the solo seed bitwise. Condensates and ions are not
seeded, nor, with `use_photo` off, species that appear only in photolysis or ionisation rows: VULCAN 2 leaves those out
of a photo-off run, and here they start and stay at 0. Cite
[ExoGibbs](https://github.com/HajimeKawahara/exogibbs) when a run uses it.

## Time step

`jax_step.jax_ros2_step` is the second-order two-stage Rosenbrock step of VULCAN
([Verwer et al. 1999](https://doi.org/10.1137/S1064827597326651)), with `gamma = 1 + 1/sqrt(2)`. The Jacobian models
transport as a diagonal-in-species tridiagonal without the `ysum` coupling, so it is a W-method, not an L-stable
Rosenbrock method. A cell the run fixes (`fix_species`, `use_fix_sp_bot`, `use_fix_H2He`) is held through both stages: its
row keeps only the diagonal and its right-hand side is zero.

## Block-tridiagonal solve

Each stage solves `[A_j; B_{j-1}, C_j] k = rhs` for `nz` layers of `ni` species. Forward elimination computes
`A'_j = A_j - C_j inv(A'_{j-1}) B_{j-1}` by one LU factorisation per block, at cost `O(nz ni^3)`.

The factorisation builds `inv(A'_{j-1})` by solving against the identity. With diagonal off-blocks the update is the
elementwise product `A_j - (c[:, None] * b[None, :]) * inv(A'_{j-1})`, which replaces a cubic matrix product with a
quadratic scaling but still reads all `ni^2` entries. The sweep stays cubic in `ni`. Both Ros2 stages share one
factorisation. The dense-off-block oracle is in `tests/_oracles.py`.

`solver_fast` differs from the plain `solver` pair in two ways:

1. `solve` is a `lax.custom_linear_solve`. Its tangent is `A dx = db - dA x` on the primal factors, so both stages and every
   tangent direction share one factorisation instead of differentiating through the pivoted LU. The primal is the same
   code on the same inputs and is bitwise equal. Under `fast` and `reference`, reverse mode transposes the primal sweep on
   the same factors; under `ffi` it is refused.
2. With `VULCAN3_SOLVER=ffi` the raw factor and solve are one C++ call each (`csrc/block_thomas_cpu.cc`), the CPU reference
   for the fused GPU kernel. `custom_linear_solve` makes these calls differentiable in forward mode.

On a CUDA device `ffi` runs `csrc/block_thomas_cuda.cu`: one factor launch and two solve launches per Ros2 step, with the CPU
kernel's factor format and its results to roundoff, not bitwise. It takes at most `CUDA_MAX_NI` species per layer; a wider
network is refused while the step is traced. The kernel's header gives the launch layouts. `python -m vulcan3.solver_fast
--cuda` builds it, on a host with nvcc, for sm_80 and later. Without the library a device call under `ffi` fails at dispatch.

## Condensation

`conden.update_conden_rates` recomputes each condensation and evaporation rate:

$$\mathrm{rate}_{r,z} = D_{g,r,z} \frac{m_r}{\rho_{p,r} r_{p,r}^2} (y_{z,\mathrm{sp}(r)} - n_{\mathrm{sat},r,z}).$$

`apply_h2o_relax_jax` and `apply_nh3_relax_jax` run an implicit-Euler cold-trap relaxation toward saturation. NH3 also limits
the condensation region to layers at or below `nh3_conden_top`.

After `stop_conden_time` the `fix_species` pin freezes each listed gas below its cold-trap level and each listed condensate
through the whole column. The level is the saturation minimum among the layers at or above saturation at the step the pin
fires, as in VULCAN 2. Relaxed NH3 is the exception: its level is `nh3_conden_top`, because the relaxation keeps that layer
too close to saturation for the one-step test to decide.

`make_conden_spec` (host, once per config) extracts the temperature-independent metadata. `build_conden_profile` (pure JAX)
rebuilds every array that depends on temperature or structure, so a caller with a live T(P) can regenerate the `ProfileVars`
`c_*` fields and splice them into the runner carry. `_build_statics.build_conden_static` delegates to it, so host and on-graph
paths share one implementation.

## Reverse-mode sensitivities

The runner's `lax.while_loop` has no reverse mode. `steady_state_grad` solves the fixed-point adjoint

$$(I - \partial G/\partial y)^T z = \partial L/\partial y^*$$

of the solver map `G` (the hydrostatic-renormalised Ros2 step, `SOLVER_MAP`) in log-abundance coordinates. The conserved-element
null space is deflated by a QR projector, with LGMRES on the deflated system. One solve gives `dL/d(ln k_r)` for every rate
row; one more VJP gives `dL/dp` for an input pytree.

- Only `ros2_step (+ renorm) (+ photo recompute)` and optional `body_terms` are linearised. Run `audit_adjoint_scope` on the
  converged run first.
- On a photo-on column pass `make_photo_recompute_k(...)`, so the operator carries `dJ/dy`.
- `body_dt` is the time step of `G`, and it is required: pass the run's final time step, `body_dt=float(final.dt)`. After
  each step the runner rescales every layer to its hydrostatic density, so the steady state depends on the step: probe it at
  the run's own. `final.dt` is the step the solver proposes next; it matched the last one taken to 5e-6 (relative) on
  HD 189733 b and WASP-39 b. It ranges from 4e4 s (HD 189733 b) to 2e6 s (WASP-39 b) in the shipped hot-Jupiter cases. Probed
  at 1e7 s, both states fail `audit_adjoint_scope`, and the NH3 photolysis score for CH4 on HD 189733 b is 17% off
  re-converged runs, against under 1% at the final time step.
- The gradient is a twin-ensemble mean; `info["ensemble_spread"]` is the magnitude error bar. With a large residual or spread,
  read it as a ranking.
- A reversible row's detailed-balance perturbation is the pair sum `g[fwd] + g[rev]`; `info["pair_antisym"]` near 1 is not an
  error signal.
- The first call compiles the reverse-mode map, and on CPU that compile can set the peak memory. For the WASP-39b column with
  the 2025 sulfur network (150 layers, 93 species), one 16 GB, 4-core machine compiled it in 3.4 minutes with a 7.2 GB peak
  under JAX 0.6.2; under JAX 0.8.2 it had not finished after 34 minutes and had reached 12.6 GB. If the compile stalls or runs
  out of memory, use JAX 0.6.2. Versions between the two were not tested.

The recipe is `examples/grad_reverse_example.py`.
