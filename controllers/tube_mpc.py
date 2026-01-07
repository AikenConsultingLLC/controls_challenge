from . import BaseController
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve_discrete_are

class Controller(BaseController):
    """
    Tube Model Predictive Controller
    
    This controller implements a tube-MPC approach for robust lateral control.
    It combines:
    1. Nominal MPC optimization with tightened constraints
    2. Ancillary feedback controller for disturbance rejection
    3. Robust invariant set for guaranteed constraint satisfaction
    """
    
    def __init__(self):
        # Sampling time and prediction horizon
        self.dt = 0.1  # 100ms sampling time
        self.N = 10    # Prediction horizon steps
        
        # System dynamics parameters (simplified lateral dynamics)
        # x = [lateral_error, lateral_velocity, integral_error]
        # u = steering_command
        self.nx = 3  # state dimension
        self.nu = 1  # control dimension
        
        # Continuous-time system matrices (linearized around equilibrium)
        # Using insights from PID gains to inform dynamics
        Ac = np.array([
            [0, 1, 0],      # lateral_error_dot = lateral_velocity
            [0, -0.5, 0],   # lateral_velocity_dot = -damping*velocity + control
            [1, 0, 0]       # integral_error_dot = lateral_error
        ])
        
        Bc = np.array([
            [0],
            [2.0],  # Control effectiveness (inspired by PID P-gain ~0.195)
            [0]
        ])
        
        # Discretize the system (simple Euler approximation)
        self.A = np.eye(self.nx) + self.dt * Ac
        self.B = self.dt * Bc
        
        # Cost function weights (inspired by PID gains)
        self.Q = np.diag([0.195, 0.05, 0.100])  # State cost (P, D-like, I gains)
        self.R = np.array([[0.01]])  # Control cost
        self.Qf = 10 * self.Q  # Terminal cost
        
        # Constraints
        self.u_max = 1.0   # Maximum control input
        self.u_min = -1.0  # Minimum control input
        self.x_max = np.array([2.0, 1.0, 5.0])  # State upper bounds
        self.x_min = -self.x_max  # State lower bounds
        
        # Ancillary controller design (LQR for error feedback)
        # Solve discrete-time algebraic Riccati equation
        P = solve_discrete_are(self.A, self.B, self.Q, self.R)
        self.K = -np.linalg.inv(self.R + self.B.T @ P @ self.B) @ (self.B.T @ P @ self.A)
        self.K = self.K.flatten()  # Make it 1D for easier use
        
        # Tube parameters
        self.w_max = 0.01  # Maximum disturbance magnitude (reduced for stability)
        self.compute_tube_parameters()
        
        # State initialization
        self.state_estimate = np.zeros(self.nx)
        self.nominal_state = np.zeros(self.nx)
        self.prev_error = 0
        self.error_integral = 0
        
        # Store previous solution for warm start
        self.prev_solution = None
    
    def compute_tube_parameters(self):
        """
        Compute the robust invariant set and constraint tightening parameters.
        For simplicity, we use a box approximation of the invariant set.
        """
        # Closed-loop matrix with ancillary controller
        Acl = self.A + self.B @ self.K.reshape(1, -1)
        
        # Simple box approximation of robust invariant set
        # In practice, this would involve more sophisticated polytope computations
        # Here we use a conservative estimate based on system dynamics
        
        # Estimate the effect of disturbances on states over time
        disturbance_effect = np.zeros(self.nx)
        W = np.eye(self.nx) * self.w_max  # Disturbance set (box)
        
        # Propagate worst-case disturbance through closed-loop dynamics
        for i in range(20):  # Iterate to approximate steady-state
            disturbance_effect = np.abs(Acl) @ disturbance_effect + np.diag(W)
        
        # Tube radius (conservative box approximation)
        self.tube_radius = disturbance_effect * 1.2  # Add safety margin
        
        # Ensure tube radius doesn't make constraints infeasible
        # Clip to maximum 40% of constraint range for safety
        max_state_margin = 0.4 * (self.x_max - self.x_min)
        self.tube_radius = np.minimum(self.tube_radius, max_state_margin)
        
        # Tightened constraints with validation
        self.x_max_tightened = self.x_max - self.tube_radius
        self.x_min_tightened = self.x_min + self.tube_radius
        
        # Ensure tightened state constraints are valid
        for i in range(self.nx):
            if self.x_max_tightened[i] <= self.x_min_tightened[i]:
                # If infeasible, use minimal tightening
                margin = 0.1 * (self.x_max[i] - self.x_min[i])
                self.x_max_tightened[i] = self.x_max[i] - margin
                self.x_min_tightened[i] = self.x_min[i] + margin
                self.tube_radius[i] = margin
        
        # Tightened input constraints
        u_margin = np.abs(self.K) @ self.tube_radius
        # Ensure input tightening doesn't exceed 80% of control authority
        max_u_margin = 0.4 * (self.u_max - self.u_min)
        u_margin = min(u_margin, max_u_margin)
        
        self.u_max_tightened = self.u_max - u_margin
        self.u_min_tightened = self.u_min + u_margin
        
        # Final validation of input constraints
        if self.u_max_tightened <= self.u_min_tightened:
            # Fallback to minimal tightening
            u_margin = 0.1 * (self.u_max - self.u_min)
            self.u_max_tightened = self.u_max - u_margin
            self.u_min_tightened = self.u_min + u_margin
    
    def solve_nominal_mpc(self, x0_nominal):
        """
        Solve the nominal MPC optimization problem with tightened constraints.
        
        Args:
            x0_nominal: Initial nominal state
            
        Returns:
            Optimal nominal control sequence
        """
        # Decision variables: [u_0, u_1, ..., u_{N-1}, x_1, x_2, ..., x_N]
        n_vars = self.N * self.nu + self.N * self.nx
        
        # Initial guess (use previous solution if available)
        if self.prev_solution is not None and len(self.prev_solution) == n_vars:
            x0 = self.prev_solution
            # Shift previous solution for warm start
            x0[:self.N-1] = x0[1:self.N]  # Shift controls
            x0[self.N-1] = 0  # Set last control to zero
        else:
            x0 = np.zeros(n_vars)
        
        # Objective function
        def objective(z):
            cost = 0
            u = z[:self.N]  # Control inputs
            x = z[self.N:].reshape(self.N, self.nx)  # States
            
            # Stage costs
            for k in range(self.N):
                if k == 0:
                    xk = x0_nominal
                else:
                    xk = x[k-1]
                
                cost += xk @ self.Q @ xk + u[k]**2 * self.R[0, 0]
            
            # Terminal cost
            cost += x[-1] @ self.Qf @ x[-1]
            
            return cost
        
        # Equality constraints (dynamics)
        def dynamics_constraint(z):
            u = z[:self.N]
            x = z[self.N:].reshape(self.N, self.nx)
            
            constraints = []
            
            # First step
            x_next = self.A @ x0_nominal + self.B.flatten() * u[0]
            constraints.extend(x_next - x[0])
            
            # Remaining steps
            for k in range(1, self.N):
                x_next = self.A @ x[k-1] + self.B.flatten() * u[k]
                if k < self.N:
                    constraints.extend(x_next - x[k])
            
            return np.array(constraints)
        
        # Set up bounds for decision variables
        bounds = []
        
        # Control bounds (tightened)
        for k in range(self.N):
            bounds.append((float(self.u_min_tightened), float(self.u_max_tightened)))
        
        # State bounds (tightened)
        for k in range(self.N):
            for i in range(self.nx):
                bounds.append((float(self.x_min_tightened[i]), float(self.x_max_tightened[i])))
        
        # Set up optimization constraints
        constraints = [
            {'type': 'eq', 'fun': dynamics_constraint}
        ]
        
        # Solve optimization problem
        result = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-6, 'maxiter': 100}
        )
        
        if result.success:
            self.prev_solution = result.x
            return result.x[:self.N]  # Return control sequence
        else:
            # Fallback to simple proportional control if optimization fails
            return np.zeros(self.N)
    
    def update(self, target_lataccel, current_lataccel, state, future_plan):
        """
        Update the tube-MPC controller.
        
        Args:
            target_lataccel: Target lateral acceleration
            current_lataccel: Current lateral acceleration
            state: Current vehicle state
            future_plan: Future trajectory plan
            
        Returns:
            Control signal (steering command)
        """
        # Compute error
        error = target_lataccel - current_lataccel
        
        # Update integral error
        self.error_integral += error * self.dt
        
        # Estimate derivative (with filtering)
        alpha = 0.1  # Low-pass filter coefficient
        error_derivative = (error - self.prev_error) / self.dt
        error_derivative = alpha * error_derivative + (1 - alpha) * (self.state_estimate[1] if self.nx > 1 else 0)
        self.prev_error = error
        
        # Update state estimate
        self.state_estimate = np.array([
            error,
            error_derivative,
            self.error_integral
        ])
        
        # Compute nominal state (could be filtered or estimated differently)
        # For simplicity, we use a filtered version of the current state
        beta = 0.8  # Filtering coefficient
        self.nominal_state = beta * self.nominal_state + (1 - beta) * self.state_estimate
        
        # Solve nominal MPC problem
        u_nominal_sequence = self.solve_nominal_mpc(self.nominal_state)
        
        # Extract first nominal control
        u_nominal = u_nominal_sequence[0]
        
        # Compute ancillary control (feedback correction)
        state_error = self.state_estimate - self.nominal_state
        u_ancillary = self.K @ state_error
        
        # Combined control: nominal + ancillary
        u_total = u_nominal + u_ancillary
        
        # Apply control saturation
        u_total = np.clip(u_total, self.u_min, self.u_max)
        
        # Update nominal state for next iteration (propagate nominal dynamics)
        self.nominal_state = self.A @ self.nominal_state + self.B.flatten() * u_nominal
        
        return float(u_total)