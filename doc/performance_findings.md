# Core performance findings

Profiling of the core implementation (Kaps/SDIRK2, explicit Euler, 2k-20k steps,
OpenMDAO 3.45.2), performed while implementing the `feature/core-performance`
changes. This document tracks findings: the "Already implemented" section
summarizes what was done, the remaining sections were measured but intentionally
left unimplemented (or are marked IMPLEMENTED where they were picked up later).
Line numbers refer to the code at the time of writing.

## Already implemented (for context)

- Per-step `deepcopy` of the discretization state removed (it was the dominant
  cost: ~28% of an explicit fixed-step run; measured 1.34 s -> 0.87 s for 5000
  steps with a state of size 1000, scalar trivial ODE 171 -> 97 us/step):
  - Adaptive path (`CheckpointedTimeIntegration._iterate_on_step`): tentative
    steps run on a reused scratch state (restored via `set()` before each
    attempt) instead of a deep copy per attempt.
  - Non-adaptive path (`_compute_single_step`): the step is computed directly
    on the state; no copy is needed at all since the step cannot be repeated.
  - State snapshots in `AllCheckpointTimeIntegration.integrate`,
    `OpenMDAOTimeIntegrationWrapper.compute` and
    `PyrevolveTimeIntegration.integrate` use clone-via-`set()`.
- `IntegrationConfig.use_adaptive_time_stepping` is now honored: non-adaptive
  runs skip the error measurer/controller and the retry loop.
- `OpenMDAOODE(..., primal_only=True)` skips storing per-stage linearization
  points (a further ~14% on the explicit benchmark).
- Linearization-point export writes directly into the caller's state row via the
  new `compute_update(..., linearization_point_buffer=...)` argument
  (details below): ~16% on a large-I/O fixed-step run.

### Forward-mode derivatives on AllCheckpointTimeIntegration (implemented in a follow-up commit)

`CheckpointedTimeIntegration._run_step_derivative` called `_iterate_on_step`
(a full primal step, including any error-control retries) before every
`compute_step_derivative`, so each forward-mode `compute_jacvec_product` call
(one per seed in `compute_totals`) cost roughly primal + jacvec.

`AllCheckpointTimeIntegration` now overrides `integrate_derivative` to iterate
its existing per-step storage (the same states the adjoint pass consumes) and
only propagate the perturbation, skipping the primal recomputation entirely.
The storage is iterated, not consumed, so multiple seeds can be propagated
after a single primal run, and the adjoint can still run afterwards. With an
empty storage (e.g. direct API use without a prior primal run) it falls back to
the base implementation. The other integrators keep the recomputing base
implementation on purpose: their selling point is not storing the full history.

Measured (Kaps, 2000 steps, SDIRK2, 2 seeds): forward differentiation
2.0x faster (2.16x -> 1.04x primal cost per seed). Results differ from the
recomputing path only at the level of the inner solver tolerance
(~1e-17 relative here): the recomputed primal may take a slightly different
iterative-solve trajectory than the stored one; using the stored linearization
points is the more consistent choice since it matches the reported primal
solution exactly.

### Linearization-point export (implemented in a follow-up commit)

Formerly, `OpenMDAOODE._get_linearization_point` built a fresh `np.zeros` buffer
filled via `inputs.asarray(copy=True)` / `outputs.asarray(copy=True)`, and
`StageOrderedRungeKuttaDiscretization._compute_stage` copied that array a second
time into `state.linearization_points[stage, :]` (three full serialization
passes plus three allocations per stage). `DiscretizedODE.compute_update` now
accepts an optional keyword-only `linearization_point_buffer`; `OpenMDAOODE`
writes the (non-copying) input/output vector views into it directly, so one
write remains and the intermediate allocations are gone. Measured with a 480 kB
linearization point (inner I/O of 60000 doubles): serialization 76.1 us/call ->
direct row write, whole fixed-step run 564 -> 475 us/step (state size 10000).

Possible follow-up (not done): the linearization point stores both the input
vector and the output vector, but inputs connected to auto-ivc outputs are
stored twice (once as auto-ivc output, once as input). Storing a canonical half
of that redundancy would shrink the points substantially for typical setups,
but requires care about what exactly must be restored by
`_set_linearization_point` for differentiated runs.

### Per-step `comm.allreduce` in `OpenMDAOODE.compute_state_norm` (implemented in a follow-up commit)

`_allreduce_own_intermediate` was always invoked, even when no time-integrated
quantity is distributed, making every adaptive norm evaluation a collective sync
point in MPI runs. `OpenMDAOODE` now caches a
`_norm_involves_distributed_quantities` flag at construction (derived from the
already-allreduced distributivity metadata, so it is rank-consistent) and skips
the allreduce when it is false: with no distributed quantity every process holds
the replicated data and computes the identical value, so the reduction would
return the local value anyway. The flag deliberately ignores `norm_exclusions` so
later edits to them cannot leave it stale (at worst a redundant allreduce stays
enabled). Measured on Kaps with adaptive Heun-Euler under 2 ranks: 1402 norm
evaluations now do zero allreduces, and the run time loses the ~5% collective
overhead it carried relative to the single-process run.

### Per-stage data transfer via `model.get_source` and `Vector.__getitem__` (implemented in a follow-up commit)

`OpenMDAOODE._input_state_to_om_vector`, `_om_vector_to_output_state`,
`_om_vector_to_input_state` and `_output_state_to_om_vector` resolved
`model.get_source(...)` and used string-keyed `Vector.__getitem__/__setitem__`
on every stage of every step (name lookups plus OpenMDAO
`set_var`/`prom_or_rel2abs` machinery). `OpenMDAOODE` now resolves all source
names once at construction (prepared transfer tuples) and accesses the vectors
through numpy views cached per vector object (a `Vector.__getitem__` result is
a write-through view of the variable's storage; for distributed variables it is
the local part, which is exactly what was written via `set_var` before). The
view cache is keyed by vector identity and rebuilt whenever a different vector
object shows up, so a reallocation of the wrapped problem's vectors cannot leave
stale views behind. Writes skip the `factor` multiplication for the primal's
`factor == 1.0` case. Measured: the isolated write+read transfer pair for a
single-quantity problem drops from 10.5 to 3.3 us (min of 5, 200k iterations);
end-to-end this corresponds to roughly 7 us/step (~7%) on the scalar fixed-step
benchmark and a few percent on Kaps.

### Misc small per-step allocations (implemented in a follow-up commit)

- `OpenMDAOODE.compute_update`/`compute_update_derivative` allocated fresh
  `stage_update`/`stage_state`/`independent_output` arrays per stage that the
  scheme then copied into its state rows. Both methods (and the
  `DiscretizedODE` interface) now accept a keyword-only
  `result_buffer: DiscretizedODEResultState` (replacing the
  `linearization_point_buffer` kwarg of the previous iteration on this branch,
  which it subsumes); the scheme passes its per-stage state rows, OpenMDAOODE
  reads vector data and serializes the linearization point directly into them,
  and all copies became `is not` identity checks. Custom implementations may
  ignore the buffer as before. Measured on explicit Euler with 5000 steps:
  state 1 81 -> 73 us/step, state 1000 138.5 -> 127.9 us/step (best of 3).
- `_compute_final_independent_outputs` and its forward derivative variant
  allocated a zero array per step (which was immediately copied into an
  already-zero destination); they became `_set_final_independent_outputs`/
  `_set_final_independent_output_derivative` writing `out[:] = 0.0`, keeping the
  single extension point for a future real implementation. The adjoint variant
  keeps its accumulation semantics and was left as is.
- `_accumulate_step` gained an `out` parameter; `compute_step` and
  `compute_step_derivative` use it to write into `final_state` via `np.add(...,
  out=out)`, saving one temporary and one copy per step.
- `_roll_step_and_error_history` replaced two `np.roll` temporaries per accepted
  step with an in-place slice shift.

Deliberately not done: caching the stage-0 zero array of `_accumulate_stages`
(input arrays are handed to user ODE implementations and must not be shared
mutable buffers; the per-call cost is one small `np.zeros`), buffering the
`final_state - start_state` temporary in `get_ode_state` (adaptive-only, would
need a scratch lifecycle across the scheme interface, and the OpenMDAOODE norm
does not even read that field), and result buffers for the adjoint stage
evaluations (results are consumed by accumulation with negative factors, so
destination buffers would save little).

## Remaining optimization opportunities

### 1. `warnings.warn` in `error_controller.ErrorController._run`

`ErrorController._run` emits `warnings.warn` on every step when
`error_measure == 0` (deduplicated by the default warning filter, but expensive
under `pytest -W always` or `-W error`).

## Bugs found and fixed alongside

- `EmbeddedRungeKuttaDiscretizationState.set` did not copy `embedded_state` or
  `error_estimate` (silently stale data after every accepted step and in
  pyRevolve checkpoint round-trips).
- `EmbeddedRungeKuttaDiscretizationState.from_dict` read key
  `"embedded_dict"` (never written) and never returned the state.
- `RungeKuttaDiscretizationState.from_dict` passed an array to the integer
  parameter `independent_input_size`.
- `TimeIntegrationState.from_dict` put a scalar into the `step_size_suggestion`
  ndarray field.
- For non-embedded schemes, `step_size_history`/`error_history` were never
  updated (they are now rolled in the fixed-step path as well, matching the
  embedded behavior; the adaptive path is unchanged).

## Benchmark summary

| benchmark | before | after |
| --- | --- | --- |
| explicit Euler, 5000 steps, state 1000 | 1.336 s | 0.867 s (`primal_only=True`: 0.774 s) |
| explicit Euler, 20000 scalar steps | 171 us/step | 97 us/step |
| explicit Euler, 2000 steps, state 10000 (480 kB lin. points) | 564 us/step | 475 us/step |
| Kaps SDIRK2, 2000 steps, fwd x2 seeds (AllCheckpoint) | 23.6 s | 11.7 s |
| Kaps adaptive Heun-Euler, 2 ranks (norm allreduces) | 3.14 s (1402) | 3.03 s (0) |
| transfer pair, 1 qty (get_source/name access -> cached views) | 10.5 us | 3.3 us |
| explicit Euler, 5000 steps, result buffers (state 1 / state 1000) | 81 / 138.5 us/step | 73 / 127.9 us/step |
| pytest tests/test_checkpointed_time_integration.py | 233 s | 164-177 s |

All values reproduce the original final states bit-for-bit (fixed-step paths are
mathematically identical; adaptive path verified against the step-size
regression data and cross-version comparison of fixed-step + final-time runs).
