"""
Tests the time integration of the ODE system x' = y, y' = x modeled by OpenMDAO
components, both in a single and in two split components.
"""

import numpy as np
import openmdao.api as om
from openmdao.utils.assert_utils import assert_check_partials
import pytest

from om_components import (
    BlowUpODE,
    ODE2dUnified,
    ODE2dSplit1,
    ODE2dSplit2,
    ode2d_analytical_solution,
    blowupode_analytical_solution,
)

from rkopenmdao.butcher_tableaux import (
    embedded_fourth_order_five_stage_sdirk,
    embedded_second_order_two_stage_sdirk,
)
from rkopenmdao.checkpointed_time_integration.pyrevolve_time_integration import (
    PyrevolveTimeIntegration,
)
from rkopenmdao.checkpointed_time_integration.no_checkpoint_time_integration import (
    NoCheckpointTimeIntegration,
)
from rkopenmdao.callback import TimeStepsLog, NonLinearIterationsLog
from rkopenmdao.discretized_ode.openmdao_ode import OpenMDAOODE
from rkopenmdao.states import StartingValues
from rkopenmdao.openmdao_time_stepping import OpenMDAOTimeStepping
from rkopenmdao.integration_config import IntegrationConfig
from rkopenmdao.termination_criterion import (
    PredefinedNumberOfSteps,
    PredefinedFinalTime,
)
from rkopenmdao.error_controllers import integral
from rkopenmdao.error_controller import ErrorControllerConfig
from rkopenmdao.error_measurer import SimpleErrorMeasurer
from rkopenmdao.time_discretization.stage_ordered_runge_kutta_discretization import (
    StageOrderedRungeKuttaDiscretization,
    StageOrderedEmbeddedRungeKuttaDiscretization,
)
from rkopenmdao.utils.openmdao_utils import ResidualRecorder


@pytest.fixture(name="single_component_problem")
def single_component_problem_fixture():
    """Provide an OpenMDAO problem with a single ODE2dUnified component.

    The problem models the ODE system x' = y, y' = x in one component and
    is set up already, i.e. its final_setup() method has been called.
    """
    problem = om.Problem()
    problem.model.add_subsystem("ode_component", ODE2dUnified(), promotes=["*"])
    problem.setup()
    problem.final_setup()
    return problem


@pytest.fixture(name="split_component_problem")
def split_component_problem_fixture():
    """Provide an OpenMDAO problem with the ODE2dSplit1 and ODE2dSplit2
    components.

    The problem models the ODE system x' = y, y' = x in two split
    components, solved with a Newton solver, and is set up already, i.e.
    its final_setup() method has been called.
    """
    problem = om.Problem()
    problem.model.add_subsystem("ode_component_1", ODE2dSplit1(), promotes=["*"])
    problem.model.add_subsystem("ode_component_2", ODE2dSplit2(), promotes=["*"])
    problem.model.nonlinear_solver = om.NewtonSolver(solve_subsystems=False, iprint=-1)
    problem.model.linear_solver = om.ScipyKrylov()
    problem.setup()
    problem.final_setup()
    return problem


@pytest.fixture(name="single_component_om_time_integrator")
def single_component_om_time_integrator_fixture(single_component_problem):
    """Provide an OpenMDAO problem time integrating the single component ODE.

    Wraps ``single_component_problem`` into an OpenMDAOODE, which is
    integrated by a PyrevolveTimeIntegration with the embedded fourth
    order SDIRK scheme for 100 steps of size 0.01, and embeds the
    integration into a new OpenMDAO problem as an OpenMDAOTimeStepping
    component.
    """
    time_integration = PyrevolveTimeIntegration(
        ode=OpenMDAOODE(single_component_problem, ["x"]),
        time_discretization_scheme=StageOrderedRungeKuttaDiscretization(
            embedded_fourth_order_five_stage_sdirk
        ),
        time_integration_config=IntegrationConfig(
            False, PredefinedNumberOfSteps(100), 0.01
        ),
    )
    problem = om.Problem()
    problem.model.add_subsystem(
        "time_integration",
        OpenMDAOTimeStepping(time_integrator=time_integration),
        promotes=["*"],
    )
    problem.setup()
    return problem


@pytest.fixture(name="split_component_om_time_integrator")
def split_component_om_time_integrator_fixture(split_component_problem):
    """Provide an OpenMDAO problem time integrating the split component ODE.

    Wraps ``split_component_problem`` into an OpenMDAOODE, which is
    integrated by a PyrevolveTimeIntegration with the embedded fourth
    order SDIRK scheme for 100 steps of size 0.01, and embeds the
    integration into a new OpenMDAO problem as an OpenMDAOTimeStepping
    component.
    """
    time_integration = PyrevolveTimeIntegration(
        ode=OpenMDAOODE(split_component_problem, ["x", "y"]),
        time_discretization_scheme=StageOrderedRungeKuttaDiscretization(
            embedded_fourth_order_five_stage_sdirk
        ),
        time_integration_config=IntegrationConfig(
            False, PredefinedNumberOfSteps(100), 0.01
        ),
    )
    problem = om.Problem()
    problem.model.add_subsystem(
        "time_integration",
        OpenMDAOTimeStepping(time_integrator=time_integration),
        promotes=["*"],
    )
    problem.setup()
    return problem


def test_single_component_partials(single_component_problem):
    """Check the partial derivatives of the single component ODE problem."""
    single_component_problem.run_model()
    partials_data = single_component_problem.check_partials()
    assert_check_partials(partials_data)


def test_split_component_partials(split_component_problem):
    """Check the partial derivatives of the split component ODE problem."""
    split_component_problem.run_model()
    partials_data = split_component_problem.check_partials()
    assert_check_partials(partials_data)


def test_single_component_time_integration(single_component_om_time_integrator):
    """Integrate the single component ODE and compare the final state to the
    analytical solution at time 1 for the initial value (1, 1)."""
    single_component_om_time_integrator.run_model()
    assert single_component_om_time_integrator["x_final"] == pytest.approx(
        ode2d_analytical_solution(1, np.ones(2), 0.0)
    )


def test_split_component_time_integration(split_component_om_time_integrator):
    """Integrate the split component ODE and compare the final state (x, y) to
    the analytical solution at time 1 for the initial value (1, 1)."""
    split_component_om_time_integrator.run_model()
    assert np.array(
        [
            split_component_om_time_integrator["x_final"][0],
            split_component_om_time_integrator["y_final"][0],
        ]
    ) == pytest.approx(ode2d_analytical_solution(1, np.ones(2), 0.0))


def test_single_component_time_integration_partials(
    single_component_om_time_integrator,
):
    """Check the partial derivatives of the time integrated single component
    ODE problem."""
    single_component_om_time_integrator.run_model()
    partials_data = single_component_om_time_integrator.check_partials()
    assert_check_partials(partials_data)


def test_split_component_time_integration_partials(split_component_om_time_integrator):
    """Check the partial derivatives of the time integrated split component
    ODE problem."""
    split_component_om_time_integrator.run_model()
    partials_data = split_component_om_time_integrator.check_partials()
    assert_check_partials(partials_data)


def test_adaptive_break():
    """Tests adaptive timestep reduction for an ODE with finite-time blow-up."""

    class HandleStepFailureVerifierTimeIntegration(NoCheckpointTimeIntegration):
        rejected_steps = 0

        def handle_step_failure(
            self, dt, dt_min, dt_max, safety_min=0.5, safety_max=0.95
        ):
            self.rejected_steps += 1
            return super().handle_step_failure(
                dt, dt_min, dt_max, safety_min=safety_min, safety_max=safety_max
            )

    test_problem = om.Problem()
    test_problem.model.add_subsystem("comp", BlowUpODE(), promotes=["*"])
    test_problem.model.nonlinear_solver = om.NewtonSolver(
        solve_subsystems=False,
        maxiter=100,
        err_on_non_converge=True,
        iprint=False,
    )
    nonlinear_solver = test_problem.model.nonlinear_solver
    nonlinear_iterations_log = NonLinearIterationsLog()
    _solver_recorder = ResidualRecorder(callback=nonlinear_iterations_log)

    nonlinear_solver.add_recorder(_solver_recorder)
    nonlinear_solver.recording_options["record_abs_error"] = True
    nonlinear_solver.recording_options["record_rel_error"] = False
    nonlinear_solver.recording_options["record_inputs"] = False
    nonlinear_solver.recording_options["record_outputs"] = False
    nonlinear_solver.recording_options["record_solver_residuals"] = False

    test_problem.setup()
    test_problem.final_setup()

    param = 1.0
    test_problem.set_val("param", np.array([param]))

    ode = OpenMDAOODE(
        test_problem,
        ["x"],
        independent_input_quantities=["param"],
        solver_recorder=_solver_recorder,
    )

    time_integrator = HandleStepFailureVerifierTimeIntegration(
        ode=ode,
        time_discretization_scheme=StageOrderedEmbeddedRungeKuttaDiscretization(
            embedded_second_order_two_stage_sdirk
        ),
        time_integration_config=IntegrationConfig(
            True,
            PredefinedFinalTime(0.6),
            1.0,
        ),
        error_controller=integral(
            embedded_second_order_two_stage_sdirk.min_p_order(),
            ErrorControllerConfig(lower_bound=1e-6, tol=1e-6),
        ),
        integrate_callbacks=[TimeStepsLog(), nonlinear_iterations_log],
        error_measurer=SimpleErrorMeasurer(),
    )

    starting_values = StartingValues(
        initial_time=0.0,
        initial_values=np.ones(1),
        independent_inputs=np.array([param]),
    )

    initial_state = time_integrator.starting_scheme(starting_values)

    # Perform integration
    integration_result = time_integrator.integrate(initial_state)

    # Check that at least one rejected step occurred
    assert time_integrator.rejected_steps > 0, "No rejected steps occurred."

    # Extract final solution
    final_values = time_integrator.finalization_scheme(integration_result[-1])

    # Compare against analytical solution
    expected_solution = blowupode_analytical_solution(
        final_values.final_time,
        1.0,
        0.0,
        param,
    )

    assert final_values.final_values == pytest.approx(expected_solution)
