from . import BaseController
import numpy as np
import os
import pickle
import tempfile
import shutil
from threading import Lock

class Controller(BaseController):
  """
  Online RL controller with continuous learning and weight persistence.
  Saves learned weights to disk and loads them on initialization to remember past learning.
  Uses a hybrid neural network + PID approach with online weight updates.
  """
  def __init__(self):
    # Network parameters - deeper 4-layer network
    self.input_size = 10  # Extended state features
    self.hidden1_size = 64
    self.hidden2_size = 32
    self.hidden3_size = 16
    self.output_size = 1  # Direct continuous output
    
    # Weight persistence
    self.weights_file = os.path.join(os.path.dirname(__file__), 'rl_online_weights.pkl')
    self.lock_file = os.path.join(os.path.dirname(__file__), 'rl_online_weights.lock')
    
    # Try to load existing weights, otherwise initialize new ones
    loaded = False
    if os.path.exists(self.weights_file):
      loaded = self._load_weights()
      if loaded:
        print(f"Loaded learned weights from {self.weights_file}")
    
    if not loaded:
      # Initialize weights with He initialization for ReLU
      np.random.seed(42)
      self.W1 = np.random.randn(self.input_size, self.hidden1_size) * np.sqrt(2.0/self.input_size)
      self.b1 = np.zeros(self.hidden1_size)
      self.W2 = np.random.randn(self.hidden1_size, self.hidden2_size) * np.sqrt(2.0/self.hidden1_size)
      self.b2 = np.zeros(self.hidden2_size)
      self.W3 = np.random.randn(self.hidden2_size, self.hidden3_size) * np.sqrt(2.0/self.hidden2_size)
      self.b3 = np.zeros(self.hidden3_size)
      self.W4 = np.random.randn(self.hidden3_size, self.output_size) * 0.01
      self.b4 = np.zeros(self.output_size)
      print("Initialized new weights (no saved weights found)")
    
    # Online learning parameters
    self.learning_rate = 0.00005  # Very small for stability
    self.learning_enabled = True  # Toggle learning on/off
    self.update_frequency = 5  # Update every N steps
    self.save_frequency = 100  # Save weights every N updates
    self.step_count = 0
    self.update_count = 0
    
    # Experience replay buffer for smoother learning
    self.experience_buffer = []
    self.buffer_size = 50
    self.batch_size = 5
    
    # Adam optimizer parameters (better than simple momentum)
    self.beta1 = 0.9
    self.beta2 = 0.999
    self.epsilon = 1e-8
    self.m_W1 = np.zeros_like(self.W1)
    self.v_W1 = np.zeros_like(self.W1)
    self.m_b1 = np.zeros_like(self.b1)
    self.v_b1 = np.zeros_like(self.b1)
    self.m_W2 = np.zeros_like(self.W2)
    self.v_W2 = np.zeros_like(self.W2)
    self.m_b2 = np.zeros_like(self.b2)
    self.v_b2 = np.zeros_like(self.b2)
    self.m_W3 = np.zeros_like(self.W3)
    self.v_W3 = np.zeros_like(self.W3)
    self.m_b3 = np.zeros_like(self.b3)
    self.v_b3 = np.zeros_like(self.b3)
    self.m_W4 = np.zeros_like(self.W4)
    self.v_W4 = np.zeros_like(self.W4)
    self.m_b4 = np.zeros_like(self.b4)
    self.v_b4 = np.zeros_like(self.b4)
    
    # State tracking for learning
    self.prev_state_features = None
    self.prev_nn_output = 0  # Store NN output from previous step
    self.prev_pid_output = 0  # Store PID output from previous step
    self.prev_target = 0
    self.prev_current = 0
    self.prev_error = 0
    self.prev_error_2 = 0  # Second order derivative
    self.error_integral = 0
    self.prev_action = 0
    self.prev_action_2 = 0  # For second order smoothing
    self.action_buffer = []  # Moving average buffer
    self.error_buffer = []   # Error history for filtering
    
    # Moderate smoothing for balance
    self.alpha_fast = 0.25   # Lighter smoothing for better tracking
    self.alpha_slow = 0.85   # Reduced slow component
    self.slow_action = 0      # Long-term action average
    
    # PID gains - tuned for stability
    self.kp = 0.195  # From original PID
    self.ki = 0.100
    self.kd = -0.053
    
    # Low-pass filter parameters
    self.filter_size = 3  # Reduced from 5 for faster response
    
    # Learning statistics
    self.total_loss = 0
    self.loss_count = 0
  
  def _load_weights(self):
    """Load learned weights from disk with retry logic"""
    max_retries = 3
    for attempt in range(max_retries):
      try:
        # Check file exists and is not empty
        if not os.path.exists(self.weights_file):
          return False
        
        if os.path.getsize(self.weights_file) == 0:
          print(f"Warning: Weights file is empty, skipping load")
          return False
        
        with open(self.weights_file, 'rb') as f:
          weights = pickle.load(f)
          self.W1 = weights['W1']
          self.b1 = weights['b1']
          self.W2 = weights['W2']
          self.b2 = weights['b2']
          self.W3 = weights['W3']
          self.b3 = weights['b3']
          self.W4 = weights['W4']
          self.b4 = weights['b4']
          if 'stats' in weights:
            stats = weights['stats']
            print(f"  Previous training: {stats['updates']} updates, avg loss: {stats['avg_loss']:.6f}")
        return True
      except (EOFError, pickle.UnpicklingError) as e:
        if attempt < max_retries - 1:
          print(f"Warning: Failed to load weights (attempt {attempt+1}/{max_retries}), retrying...")
          import time
          time.sleep(0.1)  # Brief delay before retry
        else:
          print(f"Warning: Failed to load weights after {max_retries} attempts: {e}")
          return False
      except Exception as e:
        print(f"Warning: Unexpected error loading weights: {e}")
        return False
    return False
  
  def _save_weights(self):
    """Save learned weights to disk using atomic write"""
    try:
      weights = {
        'W1': self.W1,
        'b1': self.b1,
        'W2': self.W2,
        'b2': self.b2,
        'W3': self.W3,
        'b3': self.b3,
        'W4': self.W4,
        'b4': self.b4,
        'stats': {
          'updates': self.update_count,
          'avg_loss': self.total_loss / max(self.loss_count, 1)
        }
      }
      
      # Write to temporary file first, then atomic rename
      # This prevents corruption from parallel processes
      temp_fd, temp_path = tempfile.mkstemp(dir=os.path.dirname(self.weights_file), suffix='.tmp')
      try:
        with os.fdopen(temp_fd, 'wb') as f:
          pickle.dump(weights, f)
        # Atomic rename (on Unix systems)
        shutil.move(temp_path, self.weights_file)
      except Exception as e:
        # Clean up temp file on error
        if os.path.exists(temp_path):
          os.unlink(temp_path)
        raise e
    except Exception as e:
      print(f"Warning: Failed to save weights: {e}")
  
  def _relu(self, x):
    """Leaky ReLU for better gradient flow"""
    return np.where(x > 0, x, 0.01 * x)
  
  def _tanh(self, x):
    """Tanh activation"""
    return np.tanh(x)
  
  def _forward(self, state_features, return_activations=False):
    """Forward pass through the network"""
    # Layer 1
    z1 = np.dot(state_features, self.W1) + self.b1
    h1 = self._relu(z1)
    
    # Layer 2
    z2 = np.dot(h1, self.W2) + self.b2
    h2 = self._relu(z2)
    
    # Layer 3
    z3 = np.dot(h2, self.W3) + self.b3
    h3 = self._relu(z3)
    
    # Output layer with bounded output
    z4 = np.dot(h3, self.W4) + self.b4
    output = self._tanh(z4)
    
    if return_activations:
      return output[0] * 0.4, (state_features, h1, h2, h3, z1, z2, z3, z4)
    return output[0] * 0.4
  
  def _backward(self, activations, nn_output, target_action):
    """
    Compute gradients via backpropagation using supervised learning.
    The NN learns to output actions that lead to lower error.
    Target action is what would have reduced error more (PID + error correction).
    """
    state_features, h1, h2, h3, z1, z2, z3, z4 = activations
    
    # Loss is squared difference between NN output and target action
    # This teaches the NN to output better actions over time
    action_error = nn_output - target_action
    
    # Gradient through output scaling (0.4) and tanh
    dtanh = 1 - np.tanh(z4) ** 2
    delta4 = action_error * 0.4 * dtanh
    
    dW4 = np.outer(h3, delta4)
    db4 = delta4
    
    # Layer 3 gradient (leaky ReLU derivative)
    delta3 = np.dot(delta4, self.W4.T) * np.where(z3 > 0, 1, 0.01)
    dW3 = np.outer(h2, delta3)
    db3 = delta3
    
    # Layer 2 gradient
    delta2 = np.dot(delta3, self.W3.T) * np.where(z2 > 0, 1, 0.01)
    dW2 = np.outer(h1, delta2)
    db2 = delta2
    
    # Layer 1 gradient
    delta1 = np.dot(delta2, self.W2.T) * np.where(z1 > 0, 1, 0.01)
    dW1 = np.outer(state_features, delta1)
    db1 = delta1
    
    return dW1, db1, dW2, db2, dW3, db3, dW4, db4
  
  def _update_weights(self, gradients):
    """Update weights using Adam optimizer"""
    dW1, db1, dW2, db2, dW3, db3, dW4, db4 = gradients
    t = self.update_count + 1
    
    # Update W1
    self.m_W1 = self.beta1 * self.m_W1 + (1 - self.beta1) * dW1
    self.v_W1 = self.beta2 * self.v_W1 + (1 - self.beta2) * (dW1 ** 2)
    m_hat = self.m_W1 / (1 - self.beta1 ** t)
    v_hat = self.v_W1 / (1 - self.beta2 ** t)
    self.W1 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    # Update b1
    self.m_b1 = self.beta1 * self.m_b1 + (1 - self.beta1) * db1
    self.v_b1 = self.beta2 * self.v_b1 + (1 - self.beta2) * (db1 ** 2)
    m_hat = self.m_b1 / (1 - self.beta1 ** t)
    v_hat = self.v_b1 / (1 - self.beta2 ** t)
    self.b1 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    # Update W2
    self.m_W2 = self.beta1 * self.m_W2 + (1 - self.beta1) * dW2
    self.v_W2 = self.beta2 * self.v_W2 + (1 - self.beta2) * (dW2 ** 2)
    m_hat = self.m_W2 / (1 - self.beta1 ** t)
    v_hat = self.v_W2 / (1 - self.beta2 ** t)
    self.W2 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    # Update b2
    self.m_b2 = self.beta1 * self.m_b2 + (1 - self.beta1) * db2
    self.v_b2 = self.beta2 * self.v_b2 + (1 - self.beta2) * (db2 ** 2)
    m_hat = self.m_b2 / (1 - self.beta1 ** t)
    v_hat = self.v_b2 / (1 - self.beta2 ** t)
    self.b2 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    # Update W3
    self.m_W3 = self.beta1 * self.m_W3 + (1 - self.beta1) * dW3
    self.v_W3 = self.beta2 * self.v_W3 + (1 - self.beta2) * (dW3 ** 2)
    m_hat = self.m_W3 / (1 - self.beta1 ** t)
    v_hat = self.v_W3 / (1 - self.beta2 ** t)
    self.W3 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    # Update b3
    self.m_b3 = self.beta1 * self.m_b3 + (1 - self.beta1) * db3
    self.v_b3 = self.beta2 * self.v_b3 + (1 - self.beta2) * (db3 ** 2)
    m_hat = self.m_b3 / (1 - self.beta1 ** t)
    v_hat = self.v_b3 / (1 - self.beta2 ** t)
    self.b3 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    # Update W4
    self.m_W4 = self.beta1 * self.m_W4 + (1 - self.beta1) * dW4
    self.v_W4 = self.beta2 * self.v_W4 + (1 - self.beta2) * (dW4 ** 2)
    m_hat = self.m_W4 / (1 - self.beta1 ** t)
    v_hat = self.v_W4 / (1 - self.beta2 ** t)
    self.W4 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    # Update b4
    self.m_b4 = self.beta1 * self.m_b4 + (1 - self.beta1) * db4
    self.v_b4 = self.beta2 * self.v_b4 + (1 - self.beta2) * (db4 ** 2)
    m_hat = self.m_b4 / (1 - self.beta1 ** t)
    v_hat = self.v_b4 / (1 - self.beta2 ** t)
    self.b4 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    self.update_count += 1
    
    # Periodically save weights
    if self.update_count % self.save_frequency == 0:
      self._save_weights()
      print(f"Saved weights after {self.update_count} updates")
  
  def _learn_from_experience(self):
    """
    Learn from recent experience using supervised learning.
    The NN learns to output actions that would have reduced error more.
    """
    if len(self.experience_buffer) < self.batch_size:
      return
    
    # Sample random batch from experience buffer
    indices = np.random.choice(len(self.experience_buffer),
                               min(self.batch_size, len(self.experience_buffer)),
                               replace=False)
    
    # Accumulate gradients over batch
    total_gradients = None
    total_loss = 0
    
    for idx in indices:
      exp = self.experience_buffer[idx]
      state_features = exp['state']
      nn_output = exp['nn_output']
      pid_output = exp['pid_output']
      lataccel_error = exp['lataccel_error']
      
      # Compute target action: teach NN to output like PID with error correction
      # PID is optimal baseline, NN should learn to match and improve it
      error_correction = lataccel_error * 0.8  # Strong correction for faster learning
      
      # Target: PID's output (proven strategy) plus error correction
      # This teaches NN both PID's strategy AND how to improve it
      target_action = pid_output + error_correction
      target_action = np.clip(target_action, -0.5, 0.5)
      
      # Forward pass with activations
      _, activations = self._forward(state_features, return_activations=True)
      
      # Backward pass to compute gradients
      gradients = self._backward(activations, nn_output, target_action)
      
      if total_gradients is None:
        total_gradients = gradients
      else:
        total_gradients = tuple(g1 + g2 for g1, g2 in zip(total_gradients, gradients))
      
      # Track loss as squared error between NN output and target
      loss = (nn_output - target_action) ** 2
      total_loss += loss
    
    # Average gradients
    avg_gradients = tuple(g / len(indices) for g in total_gradients)
    
    # Update weights
    self._update_weights(avg_gradients)
    
    # Track loss
    avg_loss = total_loss / len(indices)
    self.total_loss += avg_loss
    self.loss_count += 1
  
  def _moving_average(self, buffer, value, size):
    """Maintain a moving average buffer"""
    buffer.append(value)
    if len(buffer) > size:
      buffer.pop(0)
    return np.mean(buffer) if buffer else value
  
  def _get_state_features(self, target_lataccel, current_lataccel, state, future_plan):
    """Extract comprehensive state features with filtering"""
    # Ensure all inputs are scalars
    target_lataccel = float(np.asarray(target_lataccel).flat[0])
    current_lataccel = float(np.asarray(current_lataccel).flat[0])
    
    error = target_lataccel - current_lataccel
    
    # Apply moving average to error for smoother derivative
    filtered_error = self._moving_average(self.error_buffer, error, 3)
    
    error_rate = filtered_error - self.prev_error
    error_accel = error_rate - (self.prev_error - self.prev_error_2)  # Second derivative
    
    # Update integral with anti-windup
    self.error_integral += error * 0.01
    self.error_integral = np.clip(self.error_integral, -2, 2)
    
    # Extract vehicle state - ensure scalars
    v_ego = 0.0
    a_ego = 0.0
    if isinstance(state, dict):
      v_ego = float(np.asarray(state.get('v_ego', 0)).flat[0]) if 'v_ego' in state else 0.0
      a_ego = float(np.asarray(state.get('a_ego', 0)).flat[0]) if 'a_ego' in state else 0.0
    
    # Action smoothness features
    action_rate = self.prev_action - self.prev_action_2
    action_smoothness = float(np.std(self.action_buffer[-5:])) if len(self.action_buffer) >= 5 else 0.0
    
    # Future plan feature (if available)
    future_error = 0.0
    if future_plan is not None and len(future_plan) > 0:
      future_item = np.asarray(future_plan[0])
      if future_item.size > 0:  # Check if the array has elements
        future_target = float(future_item.flat[0])
        future_error = future_target - current_lataccel
    
    # Create normalized feature vector - all scalars
    features = np.array([
      float(np.tanh(filtered_error)),                    # Filtered error
      float(np.tanh(error_rate * 0.5)),                  # Error derivative
      float(np.tanh(error_accel * 0.25)),                # Error second derivative
      float(np.tanh(self.error_integral * 0.5)),         # Error integral
      float(np.tanh(target_lataccel * 0.5)),             # Target
      float(np.tanh(current_lataccel * 0.5)),            # Current
      float(v_ego / 30.0),                               # Velocity
      float(np.clip(a_ego / 3.0, -1, 1)),               # Acceleration
      float(np.tanh(action_rate * 2.0)),                # Action derivative
      float(np.tanh(future_error * 0.5))                # Look-ahead error
    ], dtype=np.float64)
    
    return features
  
  def update(self, target_lataccel, current_lataccel, state, future_plan):
    # Get state features
    state_features = self._get_state_features(target_lataccel, current_lataccel, state, future_plan)
    
    # Neural network output
    nn_action = self._forward(state_features)
    
    # PID controller for baseline stability
    error = target_lataccel - current_lataccel
    error_rate = error - self.prev_error
    pid_action = (
      self.kp * error +
      self.ki * self.error_integral +
      self.kd * error_rate
    )
    
    # Store experience for learning using data from PREVIOUS step
    # We now see what happened after taking the previous action
    if self.learning_enabled and self.prev_state_features is not None:
      # The lataccel error is what we're trying to minimize
      # This is the error that resulted from the previous action
      lataccel_error = self.prev_target - current_lataccel
      
      experience = {
        'state': self.prev_state_features,
        'nn_output': self.prev_nn_output,  # What NN output on PREVIOUS step
        'pid_output': self.prev_pid_output,  # What PID would have output on PREVIOUS step
        'lataccel_error': lataccel_error,  # The error we got as a result
      }
      
      self.experience_buffer.append(experience)
      if len(self.experience_buffer) > self.buffer_size:
        self.experience_buffer.pop(0)
    
    # Adaptive blend: Give NN more control as it learns
    # Start at 70% NN influence, can increase as network improves
    nn_weight = 0.70  # Increased from 0.5 for better tracking
    pid_weight = 0.30
    raw_action = nn_weight * nn_action + pid_weight * pid_action
    
    # Reduced two-stage smoothing for better tracking
    # Stage 1: Fast exponential smoothing (lighter than before)
    smoothed_1 = self.alpha_fast * raw_action + (1 - self.alpha_fast) * self.prev_action
    
    # Stage 2: Moving average filter (smaller window)
    filtered_action = self._moving_average(self.action_buffer, smoothed_1, self.filter_size)
    
    # Removed Stage 3 (slow adaptive) - was creating too much lag
    
    # Moderate jerk limiting - less restrictive than before
    max_change = 0.035  # Increased from 0.02 for more responsiveness
    if abs(filtered_action - self.prev_action) > max_change:
      final_action = self.prev_action + np.sign(filtered_action - self.prev_action) * max_change
    else:
      final_action = filtered_action
    
    # Clip to valid range
    final_action = np.clip(final_action, -0.5, 0.5)
    
    # Perform online learning periodically
    self.step_count += 1
    if self.learning_enabled and self.step_count % self.update_frequency == 0:
      self._learn_from_experience()
    
    # Update state variables for next iteration
    self.prev_state_features = state_features
    self.prev_nn_output = nn_action  # Store for next learning step
    self.prev_pid_output = pid_action  # Store for next learning step
    self.prev_target = target_lataccel
    self.prev_current = current_lataccel
    self.prev_error_2 = self.prev_error
    self.prev_error = error
    self.prev_action_2 = self.prev_action
    self.prev_action = final_action
    
    return final_action
  
  def __del__(self):
    """Save weights when controller is destroyed"""
    if hasattr(self, 'learning_enabled') and self.learning_enabled and hasattr(self, 'update_count'):
      # Only save if we actually did updates
      if self.update_count > 0:
        self._save_weights()
        print(f"Final save: {self.update_count} total updates")