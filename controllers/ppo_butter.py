from . import BaseController
import numpy as np

class Controller(BaseController):
  """
  A PPO-inspired controller that uses:
  - Multi-horizon lookahead from future_plan
  - Adaptive control gains based on vehicle state
  - Action smoothing (similar to PPO's trust region)
  - Trajectory value estimation
  """
  def __init__(self):
    # Actor parameters (policy network inspired)
    self.kp_base = 0.5  # Base proportional gain
    self.ki_base = 0.11  # Base integral gain
    self.kd_base = -0.053  # Base derivative gain
    
    # Critic parameters (value estimation inspired)
    self.future_weight = 0.3  # Weight for future trajectory anticipation
    self.gamma = 0.95  # Discount factor for future rewards
    
    # Trust region parameters (PPO-inspired)
    self.action_smoothing = 0.7  # Action smoothing coefficient (1 = no smoothing)
    self.max_action_change = 0.4  # Maximum action change per step
    
    # State tracking
    self.error_integral = 0
    self.prev_error = 0
    self.prev_action = 0
    self.step_count = 0
    
    # Butterworth filter state
    self.butterworth_x1 = 0
    self.butterworth_x2 = 0
    self.butterworth_y1 = 0
    self.butterworth_y2 = 0
    
    # Adaptive parameters
    self.integral_decay = 0.995  # Prevent integral windup
    self.integral_limit = 10.0
    
  def estimate_trajectory_value(self, future_plan):
    """
    Estimate the 'value' of following the planned trajectory
    Similar to a value function in PPO
    """
    if not future_plan or not hasattr(future_plan, 'lataccel') or len(future_plan.lataccel) == 0:
      return 0.0
    
    # Calculate trajectory characteristics
    lataccel_plan = np.array(future_plan.lataccel[:30])  # Look ahead ~3 seconds
    
    if len(lataccel_plan) == 0:
      return 0.0
    
    # Value is based on upcoming maneuver difficulty
    trajectory_magnitude = np.mean(np.abs(lataccel_plan))
    trajectory_variance = np.std(lataccel_plan) if len(lataccel_plan) > 1 else 0.0
    trajectory_changes = np.mean(np.abs(np.diff(lataccel_plan))) if len(lataccel_plan) > 1 else 0.0
    
    # Higher value for more demanding trajectories
    value = trajectory_magnitude * 0.5 + trajectory_variance * 0.3 + trajectory_changes * 0.2
    return np.clip(value, 0, 5)
  
  def compute_advantage(self, error, future_plan):
    """
    Compute advantage-like term based on current error and future trajectory
    Similar to GAE (Generalized Advantage Estimation) in PPO
    """
    if not future_plan or not hasattr(future_plan, 'lataccel') or len(future_plan.lataccel) == 0:
      return error
    
    # Multi-step lookahead advantage
    lataccel_plan = np.array(future_plan.lataccel[:20])
    
    if len(lataccel_plan) == 0:
      return error
    
    discounts = np.array([self.gamma ** i for i in range(len(lataccel_plan))])
    
    # Anticipated future error
    discount_sum = np.sum(discounts)
    if discount_sum > 0:
      future_trend = np.sum(lataccel_plan * discounts) / discount_sum
    else:
      future_trend = 0.0
    
    # Combine current error with anticipated trajectory
    advantage = error + self.future_weight * future_trend
    return advantage
  
  def adapt_gains(self, state, future_plan, trajectory_value):
    """
    Adapt control gains based on vehicle state and trajectory
    Similar to how PPO adapts its policy based on state
    """
    v_ego = state.v_ego if (state and hasattr(state, 'v_ego')) else 30.0
    
    # Velocity-dependent adaptation
    speed_factor = np.clip(v_ego / 30.0, 0.5, 1.5)
    
    # Trajectory-dependent adaptation
    trajectory_factor = 1.0 + 0.2 * np.tanh(trajectory_value / 2.0)
    
    # Adaptive gains
    kp = self.kp_base * speed_factor * trajectory_factor
    ki = self.ki_base * speed_factor
    kd = self.kd_base * speed_factor * trajectory_factor
    
    return kp, ki, kd
  
  def butterworth_filter(self, action):
    """
    A 2nd order Butterworth filter to smooth the action signal.
    Cutoff frequency: 1.5 Hz
    """
    # Coefficients for a 1.5Hz cutoff frequency at a 20Hz sample rate
    a0 = 0.0201
    a1 = 0.0402
    a2 = 0.0201
    b1 = -1.5610
    b2 = 0.6414
    
    y = (a0 * action +
         a1 * self.butterworth_x1 +
         a2 * self.butterworth_x2 -
         b1 * self.butterworth_y1 -
         b2 * self.butterworth_y2)
    
    # Update state
    self.butterworth_x2 = self.butterworth_x1
    self.butterworth_x1 = action
    self.butterworth_y2 = self.butterworth_y1
    self.butterworth_y1 = y
    
    return y
  
  def smooth_action(self, raw_action):
    """
    Smooth actions using a Butterworth filter and exponential moving average.
    Similar to PPO's trust region constraint.
    """
    # Apply Butterworth filter for primary smoothing
    butter_filtered = self.butterworth_filter(raw_action)
    
    # Exponential moving average for additional smoothing
    smoothed = self.action_smoothing * butter_filtered + (1 - self.action_smoothing) * self.prev_action
    
    # Clip action change (trust region)
    action_delta = smoothed - self.prev_action
    action_delta = np.clip(action_delta, -self.max_action_change, self.max_action_change)
    final_action = self.prev_action + action_delta
    
    return final_action
  
  def update(self, target_lataccel, current_lataccel, state, future_plan):
    """
    Main control update using PPO-inspired components
    """
    # Compute basic error terms
    error = target_lataccel - current_lataccel
    error_diff = error - self.prev_error
    
    # Update integral with decay (prevent windup)
    self.error_integral = self.error_integral * self.integral_decay + error
    self.error_integral = np.clip(self.error_integral, -self.integral_limit, self.integral_limit)
    
    # Estimate trajectory value (critic)
    trajectory_value = self.estimate_trajectory_value(future_plan)
    
    # Compute advantage (actor-critic concept)
    advantage = self.compute_advantage(error, future_plan)
    
    # Adapt gains based on state (adaptive policy)
    kp, ki, kd = self.adapt_gains(state, future_plan, trajectory_value)
    
    # Compute raw action using adapted gains
    raw_action = kp * advantage + ki * self.error_integral + kd * error_diff
    
    # Add feedforward term from future trajectory
    if future_plan and hasattr(future_plan, 'lataccel') and len(future_plan.lataccel) > 0:
      # Anticipate upcoming changes
      near_future = np.mean(future_plan.lataccel[:5])  # Next 0.5 seconds
      feedforward = 0.15 * np.tanh(near_future / 3.0)
      raw_action += feedforward
    
    # Smooth action (trust region / PPO clipping inspired)
    final_action = self.smooth_action(raw_action)
    
    # Update state for next iteration
    self.prev_error = error
    self.prev_action = final_action
    self.step_count += 1
    
    return final_action
