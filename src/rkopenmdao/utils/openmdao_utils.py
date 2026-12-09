from collections import deque

import numpy as np
from openmdao.recorders.case_recorder import CaseRecorder
from rkopenmdao.callback import NonLinearIterationsLog


class ResidualRecorder(CaseRecorder):
    """Stores iterative nonlinear solver residual history window in memory."""

    def __init__(self, callback: NonLinearIterationsLog = None):
        super().__init__(record_viewer_data=False)
        self.best_value = np.inf
        self.callback = callback
        self.iteration = 0

        self.residual_history = deque(maxlen=2)
        self.best_residuals = deque(maxlen=2)

    def record_iteration_solver(self, recording_requester, data, metadata):
        abs_err = data.get("abs")
        if abs_err is None:
            return

        abs_err = float(abs_err)
        if self.callback is not None:
            self.callback.residuals.append((self.iteration, abs_err))
        # Previous iteration's residual
        previous = self.residual_history[-1] if self.residual_history else None

        # Update best residual and its preceding step
        if np.isfinite(abs_err) and abs_err < self.best_value:
            self.best_value = abs_err
            self.best_residuals.clear()

            if previous is not None:
                self.best_residuals.append(previous)

            self.best_residuals.append(abs_err)

        # Keep the two most recent residuals
        self.residual_history.append(abs_err)
        self.iteration += 1

    def reset(self):
        self.residual_history.clear()
        self.best_residuals.clear()
        self.best_value = np.inf
        self.iteration = 0

    def push_step_size(self, step_size):
        self.callback.step_sizes.append(step_size)
