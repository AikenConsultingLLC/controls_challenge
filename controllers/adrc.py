from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  An ADRC controller
  """
  def __init__(self,):
    # ADRC parameters
    self.b0 = 5.0
    self.delta = 0.01
    self.z1 = 0.0
    self.z2 = 0.0
    self.z3 = 0.0
    # Observer gains (tuned for stability)
    self.beta1 = 2.0
    self.beta2 = 3.0
    self.beta3 = 10.0
    # Controller gains (based on PID values)
    self.kp = 0.195
    self.kd = 0.053
    self.last_steer_action = 0.0

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    error = target_lataccel - current_lataccel
    
    # Extended State Observer (ESO)
    e = self.z1 - current_lataccel
    self.z1 += self.delta * (self.z2 - self.beta1 * e)
    self.z2 += self.delta * (self.z3 - self.beta2 * e + self.b0 * self.last_steer_action)
    self.z3 += self.delta * (-self.beta3 * e)
    
    # Control Law
    u0 = self.kp * error - self.kd * self.z2
    u = (u0 - self.z3) / self.b0
    
    self.last_steer_action = u
    return u
