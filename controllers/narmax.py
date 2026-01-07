from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  A NARMAX-inspired controller with PID-like behavior
  """
  def __init__(self,):
    # Tuned PID gains for NARMAX structure
    self.p = 0.22  # Increased for better tracking
    self.i = 0.105  # Slightly increased
    self.d = -0.055  # Slightly more derivative action
    
    # Nonlinear gains for NARMAX-like behavior
    self.nl_gain1 = 0.025  # Interaction gain
    self.nl_gain2 = 0.015  # Error-based nonlinear gain
    self.nl_gain3 = 0.008  # Higher-order interaction
    
    self.error_integral = 0
    self.prev_error = 0
    self.u_history = [0.0, 0.0, 0.0]
    self.y_history = [0.0, 0.0, 0.0]
    self.error_history = [0.0, 0.0]

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    error = target_lataccel - current_lataccel
    self.error_integral += error
    error_diff = error - self.prev_error
    self.prev_error = error
    
    # Basic PID control
    u_pid = self.p * error + self.i * self.error_integral + self.d * error_diff
    
    # Nonlinear NARMAX terms
    # 1. Interaction between control and output
    nl_term1 = self.nl_gain1 * self.u_history[-1] * self.y_history[-1]
    
    # 2. Error-dependent nonlinearity (stronger correction for larger errors)
    nl_term2 = self.nl_gain2 * error * abs(error)
    
    # 3. Cross-product terms for better dynamics
    nl_term3 = self.nl_gain3 * self.u_history[-2] * self.y_history[-2]
    
    # 4. Adaptive term based on error history
    if abs(self.error_history[-1]) > 0.1:
      adaptive_gain = 0.02 * np.sign(error)
    else:
      adaptive_gain = 0.0
    
    # Combine all terms
    u_new = u_pid + nl_term1 + nl_term2 + nl_term3 + adaptive_gain
    
    # Soft saturation function instead of hard clipping
    # This provides smoother transitions
    if abs(u_new) > 1.0:
      u_new = np.tanh(u_new)
    else:
      u_new = np.clip(u_new, -1.0, 1.0)
    
    # Update history
    self.y_history.append(current_lataccel)
    self.y_history.pop(0)
    self.u_history.append(u_new)
    self.u_history.pop(0)
    self.error_history.append(error)
    self.error_history.pop(0)
    
    return u_new
