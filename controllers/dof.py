from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  Tube MPC + 2‑DOF PID controller.
  The MPC part provides a feed‑forward term based on a short‑term
  prediction of the target lateral‑acceleration trend. The 2‑DOF PID
  part tracks the error between the target and the actual lateral
  acceleration, with anti‑windup, derivative filtering and exponential
  smoothing to keep jerk low.
  """
  def __init__(self):
    # PID gains – lightly tuned for the TinyPhysics model
    self.p = 0.19
    self.i = 0.10
    self.d = -0.045
    # Integral anti‑windup limits
    self.integral_max = 10.0
    self.error_integral = 0.0
    self.prev_error = 0.0
    # Derivative filter (low‑pass)
    self.d_filter_alpha = 0.2
    self.prev_derivative = 0.0
    # Exponential smoothing of the final command
    self.smoothing_alpha = 0.90
    self.max_delta = 0.15  # tighter rate-limit to reduce jerk
    self.prev_action = 0.0
    # Simple MPC parameters
    self.horizon = 6          # short horizon for modest feed‑forward
    self.dt = 0.1             # time step of the simulator
    self.feedforward_gain = 0.30

  def _simple_mpc_feedforward(self, future_plan):
    """
    Very light “tube MPC” – we look at the short‑term trend of the
    target lateral‑acceleration and turn it into a feed‑forward term.
    """
    if not hasattr(future_plan, "lataccel"):
      return 0.0
    # Take up to `self.horizon` future points
    future = future_plan.lataccel[:self.horizon]
    if len(future) < 2:
      return 0.0
    # Trend = average first‑difference
    trend = np.mean(np.diff(future))
    return self.feedforward_gain * trend

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    """
    Compute the control action.

    Parameters
    ----------
    target_lataccel : float
        Desired lateral acceleration from the planner.
    current_lataccel : float
        Measured lateral acceleration from the simulator.
    state : object
        Unused – kept for API compatibility.
    future_plan : object
        Must contain a `lataccel` attribute (list/array) with future
        target values.
    """
    # 1️⃣ Feed‑forward from the simple MPC
    ff = self._simple_mpc_feedforward(future_plan)

    # 2️⃣ PID error computation
    error = target_lataccel - current_lataccel

    # Integral with anti‑windup
    self.error_integral = np.clip(
        self.error_integral + error,
        -self.integral_max,
        self.integral_max,
    )

    # Derivative with low‑pass filter
    raw_derivative = error - self.prev_error
    derivative = (
        self.d_filter_alpha * raw_derivative
        + (1.0 - self.d_filter_alpha) * self.prev_derivative
    )

    # PID output
    pid = self.p * error + self.i * self.error_integral + self.d * derivative

    # 3️⃣ Combine feed‑forward and PID, apply rate‑limit, then smooth
    combined = ff + pid
    # Rate‑limit change in action to reduce jerk
    delta = combined - self.prev_action
    delta = np.clip(delta, -self.max_delta, self.max_delta)
    limited = self.prev_action + delta
    action = (
        self.smoothing_alpha * limited
        + (1.0 - self.smoothing_alpha) * self.prev_action
    )

    # Store state for next step
    self.prev_error = error
    self.prev_derivative = derivative
    self.prev_action = action

    return action
