# Changelog

## Unreleased

- Split `IntegrationControl` into three classes
    1. `IntegrationConfig`, containing general configuration options for the time integration.
    2. `TerminationCriterion`, the condition on when to terminate time integration.
    3. `OMDataExchange`, the object with which the time integration exchanges data with the OpenMDAO based ODE implementation.
- Changes time from being a "pseudo-constant" to a variable in the OpenMDAO ODE implementation and time integration in order to allow in the future for optimization scenarios with termination criteratia that need derivatives wrt. to eg initial or final time.
- Add custom explicit and implicit component types for use with OpenMDAO-based time integration.
- Removed heat equation example
- Removed convergence test from `src/rkopenmdao/utils`.
- Added interface for Callbacks.
- Logging of time step now works as a callback.
- Changed current file writing implementation to use callbacks.
- Added callback to measure wall-clock time of time integration steps.
- Introduce `TimeIntegrationInterface` to split of OpenMDAO from the time integration routines.
- Different checkpointing methods now correspond to different time integration classes, instead of being a controller by a member of a single class.
- `IntegrationConfig.use_adaptive_time_stepping` is now actually honored: non-adaptive runs no longer call the error controller/measurer.
- `OpenMDAOODE` accepts `primal_only=True` to skip storing per-stage linearization points for integrations that never take derivatives.
- `DiscretizedODE.compute_update` and `compute_update_derivative` gained an optional keyword argument `result_buffer` of type `DiscretizedODEResultState`; implementations that support it write the stage update, stage state, independent output and (for `compute_update`) linearization point into its arrays in place, letting the caller skip copies. Custom implementations may ignore it (a correct result still has to be returned).
- Performance: `StageOrderedRungeKuttaDiscretization` passes its per-stage state rows as `result_buffer` to the ODE, so stage results are no longer allocated and copied per stage; the final independent outputs and the step accumulation likewise write into their destinations instead of returning temporaries.
- Performance: avoid a full state `deepcopy` on every (attempted) time step; reuse scratch/cloned states instead.
- `AllCheckpointTimeIntegration.integrate_derivative` now reuses the stored primal states (like the adjoint pass does) instead of recomputing the primal on every forward-mode derivative seed. The other checkpointing strategies keep recomputing the primal, since not storing the full history is their point.
- Performance: `OpenMDAOODE.compute_state_norm` skips the MPI allreduce when no time-integrated quantity is distributed, avoiding a collective sync point on every norm evaluation in MPI runs.
- Performance: `OpenMDAOODE` resolves the OpenMDAO source names of all transferred variables once at construction and performs the per-stage data transfer through cached numpy views into the problem vectors instead of repeated `get_source` + name-keyed vector accesses.

## Version 0.2

 - Initial version before change tracking