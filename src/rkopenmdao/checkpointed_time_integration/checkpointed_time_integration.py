"""Base class for checkpointed time integration implementations."""

from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np

from rkopenmdao.callback import Callback
from rkopenmdao.discretized_ode.discretized_ode import DiscretizedODE
from rkopenmdao.error_controller import ErrorController
from rkopenmdao.error_controllers import pseudo
from rkopenmdao.error_measurer import ErrorMeasurer, SimpleErrorMeasurer
from rkopenmdao.integration_config import IntegrationConfig
from rkopenmdao.time_discretization.time_discretization_scheme_interface import (
    TimeDiscretizationSchemeInterface,
)
from rkopenmdao.states import (
    TimeIntegrationState,
    TimeDiscretizationStateInterface,
    StartingValues,
    FinalizationValues,
)
from rkopenmdao.time_integration_interface import (
    TimeIntegrationInterface,
)


@dataclass
class CheckpointedTimeIntegration(TimeIntegrationInterface):
    """
    Base class for checkpointed time integration implementations.

    This abstract base class provides a partial implementation of the time integration
    interface with checkpointing support. It handles the forward integration loop,
    error control, and callbacks, while delegating checkpoint-specific operations
    to subclasses.

    Checkpointing strategies determine how intermediate states are stored and retrieved
    during reverse-mode (adjoint) integration. The base class provides common operations
    for:
    - Primal time integration of single time steps with adaptive stepping
    - Forward-mode differentiated integration of single time steps
    - Forward-mode differentiated integration for the whole time domain
    - Reverse-mode differentiated integration of single time steps

    Subclasses must implement checkpoint-specific integration methods:
    - integrate(): primal time integration of the whole time domain with checkpointing
    - integrate_adjoint_derivative(): Reverse-mode differentiated integration of the
      whole time domain with checkpointing

    Parameters
    ----------
    ode : DiscretizedODE
        The discretized ordinary differential equation system to integrate.
        Contains the problem definition, including methods for computing solutions
        and their derivatives

    time_discretization_scheme : TimeDiscretizationSchemeInterface
        The time discretization scheme to use.
        Provides methods for:
        - Advancing the solution by one step
        - Computing error estimates
        - Computing derivatives (forward and adjoint)

    error_controller : ErrorController
        The adaptive step size controller. Determines whether a step is accepted
        and suggests new step sizes based on error estimates.

    error_measurer : ErrorMeasurer
        Computes scalar error measures from error estimates and current state.
        Provides the norm or measure used by the error_controller to decide step
        acceptance.

    time_integration_config : IntegrationConfig
        Configuration for the integration process, including:
        - Termination criterion (fixed steps, final time, etc.)
        - Initial step size
        - Usage of adaptive time stepping

    integrate_callbacks : list[Callback]
        List of callback objects invoked during primal integration, called at:
        - before_iteration(): Before each integration step
        - after_iteration(): After each integration step

    integrate_derivative_callbacks : list[Callback]
        List of callback objects invoked during direct derivative integration, called
        at:
        - before_iteration(): Before each integration step
        - after_iteration(): After each integration step

    integrate_adjoint_derivative_callbacks : list[Callback]
        List of callback objects invoked during adjoint derivative integration,
        called at:
        - before_iteration(): Before each integration step
        - after_iteration(): After each integration step
    """

    ode: DiscretizedODE
    time_discretization_scheme: TimeDiscretizationSchemeInterface

    time_integration_config: IntegrationConfig

    integrate_callbacks: list[Callback] = field(default_factory=list)
    integrate_derivative_callbacks: list[Callback] = field(default_factory=list)
    integrate_adjoint_derivative_callbacks: list[Callback] = field(default_factory=list)

    error_controller: ErrorController = field(default_factory=lambda: pseudo(1))
    error_measurer: ErrorMeasurer = field(default_factory=SimpleErrorMeasurer)

    _step_scratch_state: TimeDiscretizationStateInterface | None = field(
        init=False, repr=False, compare=False, default=None
    )

    def create_empty_primal_integration_state(self) -> TimeIntegrationState:
        """
        Creates an empty state for primal integration.

        The state is sized for the full time integration process with arrays for
        step size and error history.

        Returns
        -------
        TimeIntegrationState
            Empty primal state with:
            - Zero-filled discretization_state matching ODE dimensions
            - step_size_history and error_history arrays of size 2
            - step_size_suggestion array of size 1
        """
        disc_state = self.time_discretization_scheme.create_empty_discretization_state(
            self.ode
        )
        return TimeIntegrationState(
            discretization_state=disc_state,
            step_size_suggestion=np.zeros(1),
            step_size_history=np.zeros(2),
            error_history=np.zeros(2),
        )

    def create_empty_derivative_integration_state(self) -> TimeIntegrationState:
        """
        Creates an empty state for differentiated integration.

        The state is sized for the differentiated computation, as currently,
        derivatives are not taken into account by the error control, and as the
        step sizes are the same as for the primal integration.

        Returns
        -------
        TimeIntegrationState
            Empty derivative state with:
            - Zero-filled discretization_state matching ODE dimensions
            - Empty (size 0) step_size_suggestion, step_size_history, error_history
        """
        disc_state = self.time_discretization_scheme.create_empty_discretization_state(
            self.ode
        )
        return TimeIntegrationState(
            discretization_state=disc_state,
            step_size_suggestion=np.zeros(0),
            step_size_history=np.zeros(0),
            error_history=np.zeros(0),
        )

    def integrate_derivative(
        self,
        initial_state: TimeIntegrationState,
        initial_state_perturbation: TimeIntegrationState,
    ) -> tuple[list[TimeIntegrationState], list[TimeIntegrationState]]:
        """
        Performs differentiated integration following the same steps as primal
        integration.

        The differentiated integration uses the exact same time steps as the primal
        integration (from initial_state.step_size_history), ensuring consistent
        linearization.

        Parameters
        ----------
        initial_state : TimeIntegrationState
            Primal integration state containing:
            - discretization_state: Linearization point (unperturbed initial values)
            - step_size_suggestion: Initial step size suggestion
            - step_size_history: Initial step size history (often filled with same
              value)
            - error_history: Initial error history (often filled with tolerance)

        initial_state_perturbation : TimeIntegrationState
            Initial perturbation state containing:
            - discretization_state: Perturbation of initial conditions

        Returns
        -------
        tuple[list[TimeIntegrationState], list[TimeIntegrationState]]
            Tuple of:
            - List with final primal state (same as integrate)
            - List containing the final perturbation state
        """
        criterion = self.time_integration_config.termination_criterion
        iteration = 0
        while not criterion.is_iteration_finished(
            iteration, initial_state, self.ode, self.time_discretization_scheme
        ):
            iteration += 1
            self._run_step_derivative(
                iteration,
                initial_state,
                initial_state_perturbation,
            )

        return [initial_state], [initial_state_perturbation]

    def _run_step(
        self, iteration: int, time_integration_state: TimeIntegrationState
    ) -> None:
        """
        Executes one integration step with callback support.

        This method advances the integration state by one time step using the
        configured time discretization scheme and error controller. It invokes
        callbacks before and after the iteration for monitoring.

        Parameters
        ----------
        iteration : int
            The current iteration (time step) number, starting from 1.

        time_integration_state : TimeIntegrationState
            The state to advance by one step. Modified in-place:
            - discretization_state: Updated to new time level
            - step_size_suggestion: Updated with new step size suggestion
            - step_size_history: Updated with most recent step size
            - error_history: Updated with most recent error measure

        See Also
        --------
        _compute_single_step : Step advancement without error control
        _iterate_on_step : Core step advancement logic with adaptive stepping
        """
        for callback in self.integrate_callbacks:
            callback.before_iteration(
                iteration,
                time_integration_state,
                self.ode,
                self.time_discretization_scheme,
            )
        if self.time_integration_config.use_adaptive_time_stepping:
            self._iterate_on_step(time_integration_state)
        else:
            self._compute_single_step(time_integration_state)
        for callback in self.integrate_callbacks:
            callback.after_iteration(
                iteration,
                time_integration_state,
                self.ode,
                self.time_discretization_scheme,
            )

    def _run_step_derivative(
        self,
        iteration: int,
        time_integration_state: TimeIntegrationState,
        time_integration_state_perturbations: TimeIntegrationState,
    ) -> None:
        """
        Executes one differentiated integration step with callback support.

        Advances both the primal state and the perturbation state by one time step.
        The perturbation state is updated using the time discretization scheme's
        derivative computation method.

        Parameters
        ----------
        iteration : int
            The current iteration (time step) number.

        time_integration_state : TimeIntegrationState
            The primal state (linearization point). Modified in-place.

        time_integration_state_perturbations : TimeIntegrationState
            The perturbation state. Modified in-place with derivative values.
        """
        if self.time_integration_config.use_adaptive_time_stepping:
            self._iterate_on_step(time_integration_state)
        else:
            self._compute_single_step(time_integration_state)
        self._apply_step_derivative(
            iteration, time_integration_state, time_integration_state_perturbations
        )

    def _apply_step_derivative(
        self,
        iteration: int,
        time_integration_state: TimeIntegrationState,
        time_integration_state_perturbations: TimeIntegrationState,
    ) -> None:
        """
        Propagates the perturbation state through one differentiated time step,
        using the given primal state as linearization point, with callback support.

        Does not touch the primal state, which makes this reusable for
        implementations that obtain the linearization points from storage instead
        of recomputing the primal step.

        Parameters
        ----------
        iteration : int
            The current iteration (time step) number.

        time_integration_state : TimeIntegrationState
            The primal state at the time level after the step to propagate
            through (linearization point, including step size history). Not
            modified.

        time_integration_state_perturbations : TimeIntegrationState
            The perturbation state. Modified in-place with derivative values.
        """
        for callback in self.integrate_derivative_callbacks:
            callback.before_iteration(
                iteration,
                time_integration_state_perturbations,
                self.ode,
                self.time_discretization_scheme,
            )
        time_integration_state_perturbations.discretization_state.set(
            self.time_discretization_scheme.compute_step_derivative(
                self.ode,
                time_integration_state.discretization_state,
                time_integration_state_perturbations.discretization_state,
                time_integration_state.step_size_history[0],
            )
        )
        for callback in self.integrate_derivative_callbacks:
            callback.after_iteration(
                iteration,
                time_integration_state_perturbations,
                self.ode,
                self.time_discretization_scheme,
            )

    def _run_step_adjoint_derivative(
        self,
        iteration: int,
        time_integration_state: TimeIntegrationState,
        time_integration_state_perturbations: TimeIntegrationState,
    ) -> None:
        """
        Executes one adjoint differentiated integration step with callback support.

        Advances the perturbation state backward in time using the adjoint of
        the time discretization scheme's Jacobian.

        Parameters
        ----------
        iteration : int
            The current iteration (time step) number, counting down during reverse.

        time_integration_state : TimeIntegrationState
            The primal state (linearization point) at this time level.

        time_integration_state_perturbations : TimeIntegrationState
            The perturbation state. Modified in-place with adjoint derivative values.
        """
        for callback in self.integrate_adjoint_derivative_callbacks:
            callback.before_iteration(
                iteration,
                time_integration_state_perturbations,
                self.ode,
                self.time_discretization_scheme,
            )
        time_integration_state_perturbations.discretization_state.set(
            self.time_discretization_scheme.compute_step_adjoint_derivative(
                self.ode,
                time_integration_state.discretization_state,
                time_integration_state_perturbations.discretization_state,
                time_integration_state.step_size_history[0],
            )
        )
        for callback in self.integrate_adjoint_derivative_callbacks:
            callback.after_iteration(
                iteration,
                time_integration_state_perturbations,
                self.ode,
                self.time_discretization_scheme,
            )

    def _get_step_scratch_state(self) -> TimeDiscretizationStateInterface:
        """
        Returns a scratch discretization state for tentative step computations.

        The scratch state is created once (lazily) with sizes matching the ODE
        and reused across steps, avoiding a full state copy per step attempt.

        Returns
        -------
        TimeDiscretizationStateInterface
            Reusable scratch state for tentative steps.
        """
        if self._step_scratch_state is None:
            self._step_scratch_state = (
                self.time_discretization_scheme.create_empty_discretization_state(
                    self.ode
                )
            )
        return self._step_scratch_state

    @staticmethod
    def _roll_step_and_error_history(
        time_integration_state: TimeIntegrationState,
        step_size: float,
        error_measure: float,
    ) -> None:
        """
        Records the given step size and error measure as most recent entries of
        the step size and error history windows of the integration state.

        Parameters
        ----------
        time_integration_state : TimeIntegrationState
            State whose history windows are updated in-place.
        step_size : float
            Accepted step size to record.
        error_measure : float
            Error measure of the accepted step to record.
        """
        new_step_size_history = np.roll(time_integration_state.step_size_history, 1)
        new_step_size_history[0] = step_size
        new_error_history = np.roll(time_integration_state.error_history, 1)
        new_error_history[0] = error_measure
        time_integration_state.step_size_history[:] = new_step_size_history
        time_integration_state.error_history[:] = new_error_history

    def _compute_single_step(
        self,
        time_integration_state: TimeIntegrationState,
    ) -> None:
        """
        Advances the solution by one time step without error control, as used
        when ``use_adaptive_time_stepping`` is deactivated.

        The step is computed directly on the discretization state of the
        integration state, since no repetition of the step can occur. If the
        termination criterion supports it, the step size is clipped to the
        remaining simulation time so the final time is hit exactly. The step
        size suggestion stays untouched.

        Parameters
        ----------
        time_integration_state : TimeIntegrationState
            The state to advance. Modified in-place.
        """
        criterion = self.time_integration_config.termination_criterion
        scheme = self.time_discretization_scheme
        discretization_state = time_integration_state.discretization_state
        step_size = time_integration_state.step_size_suggestion[0]
        if hasattr(criterion, "remaining_time"):
            step_size = min(
                step_size,
                criterion.remaining_time(discretization_state.final_time[0]),
            )
        scheme.compute_step(self.ode, discretization_state, step_size)
        ode_error_estimate = scheme.get_ode_error_estimate(
            self.ode, discretization_state, step_size
        )
        if ode_error_estimate:
            ode_state = scheme.get_ode_state(self.ode, discretization_state, step_size)
            error_measure = self.error_measurer.get_measure(
                ode_error_estimate, ode_state, self.ode
            )
            self._roll_step_and_error_history(
                time_integration_state, step_size, error_measure
            )

    def _iterate_on_step(
        self,
        time_integration_state: TimeIntegrationState,
    ) -> None:
        """
        Core logic for advancing the solution by one time step with adaptive
        step size control.

        This method implements the adaptive time stepping algorithm:
        1. Tentative step computation using the time discretization scheme
        2. Error estimation from the computed solution
        3. Error measurement (norm) computation
        4. Step acceptance decision using error_controller
        5. Step size adjustment for next step

        The method may iterate multiple times if the step is rejected, adjusting
        the step size suggestion each time until acceptance or a stall threshold.
        Tentative steps are computed on a reused scratch state instead of a deep
        copy, which is restored from the integration state before every attempt.

        Parameters
        ----------
        time_integration_state : TimeIntegrationState
            The state to advance. Modified in-place:
            - discretization_state: Updated to new time level if step accepted
            - step_size_suggestion: Updated with new suggestion for next step
            - step_size_history: Updated with most recent accepted step size
            - error_history: Updated with most recent error measure
        """
        criterion = self.time_integration_config.termination_criterion
        scheme = self.time_discretization_scheme
        scratch = self._get_step_scratch_state()

        stall_counter = 0
        while True:
            step_size = time_integration_state.step_size_suggestion[0]
            scratch.set(time_integration_state.discretization_state)
            scratch = scheme.compute_step(self.ode, scratch, step_size)
            self._step_scratch_state = scratch
            ode_state = scheme.get_ode_state(self.ode, scratch, step_size)
            ode_error_estimate = scheme.get_ode_error_estimate(
                self.ode, scratch, step_size
            )
            if ode_error_estimate:
                error_measure = self.error_measurer.get_measure(
                    ode_error_estimate, ode_state, self.ode
                )
            else:
                error_measure = 0.0

            if hasattr(criterion, "remaining_time"):
                remaining_time = criterion.remaining_time(
                    scheme.time_discretization_finalization_scheme(
                        self.ode, scratch, step_size
                    ).final_time
                )
            else:
                remaining_time = np.inf

            error_controller_status = self.error_controller(
                error_measure=error_measure,
                delta_t=step_size,
                remaining_time=remaining_time,
                error_history=time_integration_state.error_history,
                step_size_history=time_integration_state.step_size_history,
            )

            if error_controller_status.acceptance or stall_counter > 4:
                break
            stall_counter += 1
            time_integration_state.step_size_suggestion[0] = (
                error_controller_status.step_size_suggestion
            )

        if ode_error_estimate:
            self._roll_step_and_error_history(
                time_integration_state,
                time_integration_state.step_size_suggestion[0],
                error_measure,
            )
        time_integration_state.step_size_suggestion[0] = (
            error_controller_status.step_size_suggestion
        )
        time_integration_state.discretization_state.set(scratch)

    def starting_scheme(self, starting_values: StartingValues) -> TimeIntegrationState:
        """
        Initializes the integration state from starting values.

        Creates the initial integration state that will be used as input to integrate.

        Parameters
        ----------
        starting_values : StartingValues
            Problem-specific initial conditions containing:
            - time: Initial time value
            - Values for each time integration quantity (state variables)

        Returns
        -------
        TimeIntegrationState
            Initialized state with:
            - discretization_state: Populated from starting_values
            - step_size_suggestion: Set to initial_step_size from config
            - step_size_history: Filled with initial_step_size
            - error_history: Filled with error_controller tolerance
        """
        scheme = self.time_discretization_scheme
        return TimeIntegrationState(
            discretization_state=scheme.time_discretization_starting_scheme(
                self.ode,
                starting_values,
                self.time_integration_config.initial_step_size,
            ),
            step_size_suggestion=np.array(
                [self.time_integration_config.initial_step_size]
            ),
            step_size_history=np.full(
                2, self.time_integration_config.initial_step_size
            ),
            error_history=np.full(2, self.error_controller.config.tol),
        )

    def starting_scheme_derivative(
        self,
        starting_values: StartingValues,
        starting_value_perturbations: StartingValues,
    ) -> TimeIntegrationState:
        """
        Computes the derivative of initialization with respect to perturbed starting
        values.

        Parameters
        ----------
        starting_values : StartingValues
            Unperturbed initial conditions (linearization point)
        starting_value_perturbations : StartingValues
            Perturbations to initial conditions

        Returns
        -------
        TimeIntegrationState
            Perturbed initial integration state with:
            - discretization_state: Derivative of initial state w.r.t. starting values
            - Empty step_size_suggestion, step_size_history, error_history
        """
        scheme = self.time_discretization_scheme
        state = scheme.time_discretization_starting_scheme_derivative(
            self.ode,
            starting_values,
            starting_value_perturbations,
            self.time_integration_config.initial_step_size,
        )
        return TimeIntegrationState(
            discretization_state=state,
            step_size_suggestion=np.zeros(0),
            step_size_history=np.zeros(0),
            error_history=np.zeros(0),
        )

    def starting_scheme_adjoint_derivative(
        self,
        starting_values: StartingValues,
        integration_state_perturbations: TimeIntegrationState,
    ) -> StartingValues:
        """
        Computes the adjoint derivative of initialization.

        Parameters
        ----------
        starting_values : StartingValues
            Unperturbed initial conditions (linearization point)
        integration_state_perturbations : TimeIntegrationState
            Perturbation of initial integration state (adjoint variable)

        Returns
        -------
        StartingValues
            Perturbation of starting values (gradient)
        """
        scheme = self.time_discretization_scheme
        return scheme.time_discretization_starting_scheme_adjoint_derivative(
            self.ode,
            starting_values,
            integration_state_perturbations.discretization_state,
            self.time_integration_config.initial_step_size,
        )

    def finalization_scheme(
        self, integration_state: TimeIntegrationState
    ) -> FinalizationValues:
        """
        Finalizes the integration and extracts final values.

        Parameters
        ----------
        integration_state : TimeIntegrationState
            The final state after completing all time steps

        Returns
        -------
        FinalizationValues
            Problem-specific final values (final time and state values)
        """
        return self.time_discretization_scheme.time_discretization_finalization_scheme(
            self.ode,
            integration_state.discretization_state,
            integration_state.step_size_history[0],
        )

    def finalization_scheme_derivative(
        self,
        integration_state: TimeIntegrationState,
        integration_state_perturbations: TimeIntegrationState,
    ) -> FinalizationValues:
        """
        Computes the derivative of finalization.

        Parameters
        ----------
        integration_state : TimeIntegrationState
            The final state (linearization point)
        integration_state_perturbations : TimeIntegrationState
            Perturbation of final state

        Returns
        -------
        FinalizationValues
            Perturbation of final values
        """
        scheme = self.time_discretization_scheme
        return scheme.time_discretization_finalization_scheme_derivative(
            self.ode,
            integration_state.discretization_state,
            integration_state_perturbations.discretization_state,
            integration_state.step_size_history[0],
        )

    def finalization_scheme_adjoint_derivative(
        self,
        integration_state: TimeIntegrationState,
        finalization_value_perturbations: FinalizationValues,
    ) -> TimeIntegrationState:
        """
        Computes the adjoint derivative of finalization.

        Parameters
        ----------
        integration_state : TimeIntegrationState
            The final state (linearization point)
        finalization_value_perturbations : FinalizationValues
            Perturbations of final values (adjoint variable)

        Returns
        -------
        TimeIntegrationState
            Perturbation of final integration state
        """
        scheme = self.time_discretization_scheme
        state = scheme.time_discretization_finalization_scheme_adjoint_derivative(
            self.ode,
            integration_state.discretization_state,
            finalization_value_perturbations,
            integration_state.step_size_history[0],
        )
        return TimeIntegrationState(
            discretization_state=state,
            step_size_suggestion=np.zeros(0),
            step_size_history=np.zeros(0),
            error_history=np.zeros(0),
        )
