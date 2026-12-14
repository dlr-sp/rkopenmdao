"""
Tests the wrapper for turning an OpenMDAO problem into a discretized ODE.
"""

import openmdao.api as om
import numpy as np
import pytest

from om_components import ODE1dParameter, ODE4dDistributedSplit1, ODE4dDistributedSplit2

from rkopenmdao.discretized_ode.discretized_ode import (
    DiscretizedODEInputState,
    DiscretizedODEResultState,
)
from rkopenmdao.discretized_ode.openmdao_ode import OpenMDAOODE

DELTA_T = 0.1


@pytest.fixture(name="identity_openmdao_ode")
def fixture_identity_openmdao_ode() -> OpenMDAOODE:
    """Creates an OpenMDAO ODE for the identity ODE x'=x."""
    test_problem = om.Problem()
    test_problem.model.add_subsystem("comp", ODE1dParameter(), promotes=["*"])
    test_problem.setup()
    test_problem.final_setup()
    test_time_integration_quantities = ["x"]
    test_independent_input_quantities = ["b"]
    ode = OpenMDAOODE(
        test_problem,
        test_time_integration_quantities,
        independent_input_quantities=test_independent_input_quantities,
    )
    return ode


@pytest.fixture(name="compute_update_output")
def fixture_compute_update_output(
    identity_openmdao_ode,
) -> DiscretizedODEResultState:
    """Solution of the ODE with export of linearization points."""
    return identity_openmdao_ode.compute_update(
        DiscretizedODEInputState(np.ones(1), np.ones(1), np.ones(1), 0.0),
        DELTA_T,
        0.0,
    )


def test_ode_attributes(identity_openmdao_ode):
    """
    Tests that all public attributes of the OpenMDAO ODE are accessible.
    """
    assert hasattr(identity_openmdao_ode, "time_integration_metadata")


def test_compute_update_stage_update(compute_update_output):
    """
    Tests the stage_update member of the compute_update method of the OpenMDAO ODE.
    """
    assert compute_update_output.stage_update == pytest.approx(np.array([1 + DELTA_T]))


@pytest.mark.parametrize(
    "result, expected_linearization",
    [
        (
            "compute_update_output",
            np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1 + DELTA_T]),
        ),
    ],
)
def test_compute_update_linearization_point(result, expected_linearization, request):
    """Test that the linearization point is correctly (not) exported."""
    result_state = request.getfixturevalue(result)
    assert result_state.linearization_point == pytest.approx(expected_linearization)


def test_compute_update_result_buffer(identity_openmdao_ode):
    """Test that a provided result buffer is written in place for all result
    arrays and that those arrays are also returned as the result."""
    buffer = DiscretizedODEResultState(
        np.full(1, np.nan),
        np.full(1, np.nan),
        np.zeros(0),
        np.zeros(identity_openmdao_ode.get_linearization_point_size()),
    )
    result_state = identity_openmdao_ode.compute_update(
        DiscretizedODEInputState(np.ones(1), np.ones(1), np.ones(1), 0.0),
        DELTA_T,
        0.0,
        result_buffer=buffer,
    )
    assert result_state.stage_update is buffer.stage_update
    assert result_state.stage_state is buffer.stage_state
    assert result_state.independent_output is buffer.independent_output
    assert result_state.linearization_point is buffer.linearization_point
    assert buffer.stage_update == pytest.approx([1 + DELTA_T])
    assert np.all(np.isnan(buffer.stage_state))  # stage state is currently unwritten
    assert buffer.linearization_point == pytest.approx(
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1 + DELTA_T])
    )


def test_compute_update_linearization_point_is_snapshot(identity_openmdao_ode):
    """Test that a linearization point exported without a buffer stays a valid
    snapshot after subsequent stage computations."""
    result_state = identity_openmdao_ode.compute_update(
        DiscretizedODEInputState(np.ones(1), np.ones(1), np.ones(1), 0.0),
        DELTA_T,
        0.0,
    )
    snapshot = result_state.linearization_point
    identity_openmdao_ode.compute_update(
        DiscretizedODEInputState(np.zeros(1), np.zeros(1), np.zeros(1), 0.0),
        DELTA_T,
        0.0,
    )
    assert snapshot == pytest.approx(
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1 + DELTA_T])
    )


def test_compute_update_derivative(identity_openmdao_ode, compute_update_output):
    """
    Tests the compute_update_derivative method of the OpenMDAO ODE.
    """
    update_pert = identity_openmdao_ode.compute_update_derivative(
        DiscretizedODEInputState(
            np.ones(1),
            np.ones(1),
            np.ones(1),
            0.0,
            compute_update_output.linearization_point,
        ),
        DELTA_T,
        0.0,
    ).stage_update

    assert update_pert == pytest.approx(2 + 2 * DELTA_T)


def test_compute_update_derivative_result_buffer(
    identity_openmdao_ode, compute_update_output
):
    """Test that a provided result buffer is written in place for all forward
    derivative result arrays and returned as the result."""
    buffer = DiscretizedODEResultState(
        np.full(1, np.nan), np.full(1, np.nan), np.zeros(0), None
    )
    result_pert = identity_openmdao_ode.compute_update_derivative(
        DiscretizedODEInputState(
            np.ones(1),
            np.ones(1),
            np.ones(1),
            0.0,
            compute_update_output.linearization_point,
        ),
        DELTA_T,
        0.0,
        result_buffer=buffer,
    )
    assert result_pert.stage_update is buffer.stage_update
    assert result_pert.stage_state is buffer.stage_state
    assert result_pert.independent_output is buffer.independent_output
    assert buffer.stage_update == pytest.approx(2 + 2 * DELTA_T)


def test_compute_update_adjoint_derivative(
    identity_openmdao_ode, compute_update_output
):
    """
    Tests the compute_update_adjoint_derivative method of the OpenMDAO ODE.
    """
    stage_input_perturbation = identity_openmdao_ode.compute_update_adjoint_derivative(
        DiscretizedODEResultState(
            np.ones(1),
            np.zeros(1),
            np.zeros(1),
            compute_update_output.linearization_point,
        ),
        DELTA_T,
        0.0,
    )
    assert stage_input_perturbation == pytest.approx(
        DiscretizedODEInputState(
            np.ones(1), np.full(1, DELTA_T), np.full(1, 1 + DELTA_T), 0.0
        )
    )


def test_reimport(identity_openmdao_ode):
    """
    Tests that exporting and reimporting a cached linearization state provides the
    correct results.
    """
    ode_result = identity_openmdao_ode.compute_update(
        DiscretizedODEInputState(np.ones(1), np.ones(1), np.ones(1), 0.0),
        DELTA_T,
        0.0,
    )
    cache = ode_result.linearization_point.copy()
    update_pert = identity_openmdao_ode.compute_update_derivative(
        DiscretizedODEInputState(np.ones(1), np.ones(1), np.ones(1), 0.0, cache),
        DELTA_T,
        0.0,
    ).stage_update

    identity_openmdao_ode.compute_update(
        DiscretizedODEInputState(np.zeros(1), np.zeros(1), np.zeros(1), 0.0),
        DELTA_T,
        0.0,
    )
    update_pert_new = identity_openmdao_ode.compute_update_derivative(
        DiscretizedODEInputState(np.ones(1), np.ones(1), np.ones(1), 0.0, cache),
        DELTA_T,
        0.0,
    ).stage_update
    assert update_pert_new == update_pert


@pytest.mark.parametrize(
    "state, expected_norm",
    [
        (
            DiscretizedODEResultState(
                np.zeros(1),
                np.ones(1),
                np.zeros(1),
            ),
            1.0,
        ),
        (
            DiscretizedODEResultState(
                np.zeros(1),
                np.full(1, -2),
                np.zeros(1),
            ),
            2.0,
        ),
    ],
)
def test_sequential_norm(identity_openmdao_ode, state, expected_norm):
    """Tests the norm calculation for strictly nondistributed variables."""
    norm = identity_openmdao_ode.compute_state_norm(state)
    assert norm == pytest.approx(expected_norm)


@pytest.fixture(name="distributed_openmdao_ode")
def fixture_complicated_openmdao_ode() -> OpenMDAOODE:
    """More complicated OpenMDAO ODE with a mix of distributed and non-distributed
    variables. Is used here only for the calculation of the norm."""
    test_problem = om.Problem()
    test_problem.model.add_subsystem("comp", ODE1dParameter(), promotes=["*"])
    test_problem.model.add_subsystem(
        "comp_1",
        ODE4dDistributedSplit1(),
        promotes=["*"],
    )
    test_problem.model.add_subsystem(
        "comp_2",
        ODE4dDistributedSplit2(),
        promotes=["*"],
    )
    ivc = om.IndepVarComp()
    ivc.add_output("x12_old", shape=1, distributed=True)
    ivc.add_output("s12_i", shape=1, distributed=True)
    ivc.add_output("x43_old", shape=1, distributed=True)
    ivc.add_output("s43_i", shape=1, distributed=True)
    test_problem.model.add_subsystem("ivc", ivc, promotes=["*"])
    test_problem.model.nonlinear_solver = om.NewtonSolver(
        solve_subsystems=False, iprint=-1
    )
    test_problem.model.linear_solver = om.PETScKrylov(atol=1e-12, rtol=1e-12, iprint=-1)

    test_problem.setup()
    test_problem.final_setup()
    test_time_integration_quantities = ["x12", "x43", "x"]
    ode = OpenMDAOODE(
        test_problem,
        test_time_integration_quantities,
    )
    return ode


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "state, solution_base",
    [
        (
            DiscretizedODEResultState(
                np.zeros(1),
                np.ones(3),
                np.zeros(1),
            ),
            1.0,
        ),
        (
            DiscretizedODEResultState(
                np.zeros(1),
                np.full(3, -2),
                np.zeros(1),
            ),
            2.0,
        ),
    ],
)
@pytest.mark.parametrize("excluded_vars", (["x"], ["x12"], ["x", "x43"]))
@pytest.mark.parametrize("order", [1.0, 2.0, 3.0, 4.0])
def test_parallel_norm(
    distributed_openmdao_ode, state, solution_base, excluded_vars, order
):
    """Tests the parallel compution of the norm"""
    # pylint: disable=protected-access
    # Set norm and its exclusion here after construction, since creating multiple
    # fixtures that is annoying.
    distributed_openmdao_ode._norm_order = order
    distributed_openmdao_ode._norm_exclusions = excluded_vars
    norm = distributed_openmdao_ode.compute_state_norm(state)
    num_vals = 5
    if "x" in excluded_vars:
        num_vals -= 1
    if "x12" in excluded_vars:
        num_vals -= 2
    if "x43" in excluded_vars:
        num_vals -= 2
    expected_norm = num_vals ** (1 / order) * solution_base
    assert norm == pytest.approx(expected_norm)


def test_norm_skips_allreduce_without_distributed_quantities(
    identity_openmdao_ode, monkeypatch
):
    """For an ODE without distributed time integrated quantities, the norm must be
    computed purely locally, without ever invoking the MPI allreduce."""
    ode = identity_openmdao_ode
    # pylint: disable=protected-access
    assert not ode._norm_involves_distributed_quantities

    def fail_on_allreduce(*args, **kwargs):
        raise AssertionError(
            "the norm of a purely non-distributed state must not be allreduced"
        )

    monkeypatch.setattr(ode, "_allreduce_own_intermediate", fail_on_allreduce)
    norm = ode.compute_state_norm(
        DiscretizedODEResultState(np.zeros(1), np.ones(1), np.zeros(1))
    )
    assert norm == pytest.approx(1.0)


@pytest.mark.mpi(min_size=2)
def test_norm_uses_allreduce_with_distributed_quantities(
    distributed_openmdao_ode, monkeypatch
):
    """For an ODE with distributed time integrated quantities, the norm must still
    perform exactly one allreduce to combine the process contributions."""
    ode = distributed_openmdao_ode
    # pylint: disable=protected-access
    assert ode._norm_involves_distributed_quantities

    calls = []
    original_allreduce = ode._allreduce_own_intermediate

    def counting_allreduce(intermediate_value, order):
        calls.append(intermediate_value)
        return original_allreduce(intermediate_value, order)

    monkeypatch.setattr(ode, "_allreduce_own_intermediate", counting_allreduce)
    norm = ode.compute_state_norm(
        DiscretizedODEResultState(np.zeros(1), np.ones(3), np.zeros(1))
    )
    assert len(calls) == 1
    assert norm > 0.0


def test_transfer_views_alias_vector_data(identity_openmdao_ode):
    """The cached transfer views must write through to the underlying vector and
    must be rebuilt with fresh aliasing views when the cache is invalidated."""
    ode = identity_openmdao_ode
    # pylint: disable=protected-access
    _, outputs, _ = ode._time_stage_problem.model.get_nonlinear_vectors()
    views = ode._transfer_views(outputs)
    assert views is ode._transfer_views(outputs)  # cached per vector object
    assert all(isinstance(view, np.ndarray) for view in views.values())
    assert len(views) == len(ode._transfer_plan.var_names) > 0
    for view in views.values():
        view[:] = 3.25
    for name in views:
        assert np.all(np.asarray(outputs[name]) == 3.25)
    assert ode._transfer_plan.view_cache[id(outputs)][0] is outputs

    ode._transfer_plan.view_cache.clear()
    rebuilt = ode._transfer_views(outputs)
    assert rebuilt is not views
    for name in views:
        assert np.all(rebuilt[name] == 3.25)  # rebuilt views alias the same data


def test_compute_derivatives_independent_of_view_cache(
    identity_openmdao_ode,
):
    """Clearing the transfer view cache mid-integration must not change any
    result, since the rebuilt views alias the same vector data."""
    ode = identity_openmdao_ode
    # pylint: disable=protected-access
    ode_result = ode.compute_update(
        DiscretizedODEInputState(np.ones(1), np.ones(1), np.ones(1), 0.0),
        DELTA_T,
        0.0,
    )
    perturbation = DiscretizedODEInputState(
        np.full(1, 0.5), np.zeros(1), np.zeros(1), 0.0, ode_result.linearization_point
    )
    update_pert = ode.compute_update_derivative(perturbation, DELTA_T, 0.0).stage_update
    adjoint_pert = ode.compute_update_adjoint_derivative(
        DiscretizedODEResultState(
            np.full(1, 2.0), np.zeros(1), np.zeros(1), ode_result.linearization_point
        ),
        DELTA_T,
        0.0,
    )

    ode._transfer_plan.view_cache.clear()

    update_pert_cached = ode.compute_update_derivative(
        perturbation, DELTA_T, 0.0
    ).stage_update
    adjoint_pert_cached = ode.compute_update_adjoint_derivative(
        DiscretizedODEResultState(
            np.full(1, 2.0), np.zeros(1), np.zeros(1), ode_result.linearization_point
        ),
        DELTA_T,
        0.0,
    )
    np.testing.assert_allclose(update_pert_cached, update_pert, rtol=1e-14)
    np.testing.assert_allclose(
        adjoint_pert_cached.step_input, adjoint_pert.step_input, rtol=1e-14
    )
    np.testing.assert_allclose(
        adjoint_pert_cached.stage_input, adjoint_pert.stage_input, rtol=1e-14
    )
