"""Base class for checkpointed time integration implementations."""

from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from rkopenmdao.callback import Callback
from rkopenmdao.discretized_ode.discretized_ode import DiscretizedODE
from rkopenmdao.error_controller import ErrorController
from rkopenmdao.error_controllers import pseudo
from rkopenmdao.error_measurer import ErrorMeasurer, SimpleErrorMeasurer
from rkopenmdao.errors import ConvergenceError
from rkopenmdao.integration_config import IntegrationConfig
from rkopenmdao.time_discretization.time_discretization_scheme_interface import (
    TimeDiscretizationSchemeInterface,
)
from rkopenmdao.states import TimeIntegrationState, StartingValues, FinalizationValues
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
        _iterate_on_step : Core step advancement logic without callbacks
        """
        for callback in self.integrate_callbacks:
            callback.before_iteration(
                iteration,
                time_integration_state,
                self.ode,
                self.time_discretization_scheme,
            )
        self._iterate_on_step(time_integration_state)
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
        for callback in self.integrate_derivative_callbacks:
            callback.before_iteration(
                iteration,
                time_integration_state_perturbations,
                self.ode,
                self.time_discretization_scheme,
            )
        self._iterate_on_step(time_integration_state)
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

    def _iterate_on_step(
        self,
        time_integration_state: TimeIntegrationState,
    ) -> None:
        """
        Core logic for advancing the solution by one time step.

        This method implements the adaptive time stepping algorithm:
        1. Tentative step computation using the time discretization scheme
        2. Error estimation from the computed solution
        3. Error measurement (norm) computation
        4. Step acceptance decision using error_controller
        5. Step size adjustment for next step

        The method may iterate multiple times if the step is rejected, adjusting
        the step size suggestion each time until acceptance or a stall threshold.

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

        stall_counter = 0
        model = self.ode._time_stage_problem.model
        saved_outputs = model._outputs.asarray().copy()
        # saved_residuals = model._residuals.asarray().copy()
        while True:
            try:
                temp_discretization_state = deepcopy(
                    time_integration_state.discretization_state
                )
                temp_discretization_state = (
                    self.time_discretization_scheme.compute_step(
                        self.ode,
                        temp_discretization_state,
                        time_integration_state.step_size_suggestion[0],
                    )
                )
            except ConvergenceError:
                print("Step computation failed, thus rejected.")
                new_step_size = self.handle_step_failure(
                    time_integration_state.step_size_suggestion[0],
                    self.error_controller.config.lower_bound,
                    self.error_controller.config.upper_bound,
                )
                if (
                    new_step_size <= self.error_controller.config.lower_bound
                    and time_integration_state.step_size_suggestion[0]
                    <= self.error_controller.config.lower_bound
                ):
                    raise RuntimeError("Minimum timestep reached")
                time_integration_state.step_size_suggestion[0] = new_step_size
                print("Restarting with dt =", new_step_size)

                model._outputs.set_val(saved_outputs)
                # model._residuals.set_val(saved_residuals)
                continue

            ode_state = self.time_discretization_scheme.get_ode_state(
                self.ode,
                temp_discretization_state,
                time_integration_state.step_size_suggestion[0],
            )
            ode_error_estimate = self.time_discretization_scheme.get_ode_error_estimate(
                self.ode,
                temp_discretization_state,
                time_integration_state.step_size_suggestion[0],
            )
            if ode_error_estimate:
                error_measure = self.error_measurer.get_measure(
                    ode_error_estimate, ode_state, self.ode
                )
            else:
                error_measure = 0.0

            if hasattr(
                self.time_integration_config.termination_criterion,
                "remaining_time",
            ):
                remaining_time = criterion.remaining_time(
                    scheme.time_discretization_finalization_scheme(
                        self.ode,
                        temp_discretization_state,
                        time_integration_state.step_size_suggestion[0],
                    ).final_time
                )
            else:
                remaining_time = np.inf

            error_controller_status = self.error_controller(
                error_measure=error_measure,
                delta_t=time_integration_state.step_size_suggestion[0],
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
            new_step_size_history = np.roll(time_integration_state.step_size_history, 1)
            new_step_size_history[0] = time_integration_state.step_size_suggestion[0]
            new_error_history = np.roll(time_integration_state.error_history, 1)
            new_error_history[0] = error_measure
            time_integration_state.step_size_history[:] = new_step_size_history
            time_integration_state.error_history[:] = new_error_history
        time_integration_state.step_size_suggestion[0] = (
            error_controller_status.step_size_suggestion
        )
        time_integration_state.discretization_state.set(temp_discretization_state)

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

    def handle_step_failure(self, dt, dt_min, dt_max, safety_min=0.5, safety_max=0.95):
        """
        Reduce the timestep after a rejected step based on the nonlinear solver's
        residual convergence.  The reduction factor is determined by the ratio of the
        absolute residuals of the last two solver iterations. Faster convergence allows
        a smaller timestep reduction, while poor convergence results in a more
        conservative reduction. If fewer than two residuals are available,
        safety_min is used.

        Parameters
        ----------
        dt : float Current timestep size.
        dt_min : float Minimum allowed timestep size.
        dt_max : float Maximum allowed timestep size.
        safety_min : float, optional Minimum reduction factor. Defaults to 0.5.
        safety_max : float, optional Maximum reduction factor. Defaults to 0.95.

        Returns
        -------

        float Updated timestep size, bounded by dt_min and dt_max."""
        history = np.asarray(self.ode.residual_history, dtype=float)
        if len(history) < 2:
            return max(dt_min, dt * safety_min)

        # Residual reduction between the last two iterations
        if history[-2] > 0:
            rho = history[-1] / history[-2]
        else:
            rho = 0.0

        # Estimate convergence quality
        #
        # Small rho: residual decreases quickly
        # Large rho: residual decreases slowly
        # rho > 1: residual increases
        if rho >= 1.0:
            factor = 0.5
        else:
            # Map rho from [0, 1] to a timestep factor
            factor = safety_max - (safety_max - safety_min) * rho
        factor = np.clip(factor, safety_min, safety_max)

        dt_new = np.clip(dt * factor, dt_min, dt_max)
        return dt_new
