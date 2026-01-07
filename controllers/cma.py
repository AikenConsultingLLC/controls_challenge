from . import BaseController
import numpy as np
import cma

class Controller(BaseController):
  """
  6-Parameter Velocity-Scheduled PI + Feedforward Controller
  """
  def __init__(self, params=[0.12677355520849284, 0.01664798040714606, 1.155184252141744, -0.09388093853419599, 0.22259810216362738, 0.15832272594019448]):
    self.params = params
    self.error_integral = 0.0
    self.dt = 0.1

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    v_ego = state[0]

    # Unpack parameters
    p0, p1, p2, p3, p4, p5 = self.params

    # Calculate velocity-scheduled gains
    K_p = p0 + p1 * v_ego
    K_i = p2 + p3 * v_ego
    K_ff = p4 + p5 * v_ego

    # Calculate control action
    error = target_lataccel - current_lataccel
    self.error_integral += error * self.dt
    self.error_integral = np.clip(self.error_integral, -1.0, 1.0) # Anti-windup

    steer_action = (K_p * error) + \
                   (K_i * self.error_integral) + \
                   (K_ff * target_lataccel)

    return np.clip(steer_action, -1.0, 1.0)
