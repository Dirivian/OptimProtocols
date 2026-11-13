"""
Utility module for Raman spectroscopy neural network optimization.

This module provides core components for training a neural network to optimize
the phase-space distribution of a Morse oscillator system using optimal transport.

Physical System
---------------
The system models a diatomic molecule with a Morse potential:

    .. math::
        V(r) = D \\left(1 - e^{-\\alpha (r - r_e)}\\right)^2

where:
    - D is the dissociation energy
    - alpha is the width parameter controlling the potential well
    - r_e is the equilibrium bond length

The equations of motion in dimensionless form are:

    .. math::
        \\frac{dx}{dt} = \\frac{p}{\\mu}

        \\frac{dp}{dt} = F_{\\text{Morse}}(x) + \\epsilon u(t)

where u(t) is the neural network control signal.

Module Contents
---------------
- MorseParameters: Dataclass holding physical constants
- SimpleFNN: Feedforward neural network for control signal generation
- morse_force: Computes the Morse potential force
- odeint_verlet: Symplectic Verlet integrator for Hamiltonian systems
- odeint_verlet_forced: Symplectic Verlet integrator with an added cosine forcing in the drive
- Loss functions: EMD, Sliced Wasserstein, Sinkhorn divergence
- Model I/O utilities: save/load with metadata
"""

import torch
import torch.nn as nn
import numpy as np
import ot
from ot.sliced import sliced_wasserstein_distance
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Tuple
from datetime import datetime
import os


# =============================================================================
# Physical Parameters
# =============================================================================


@dataclass
class MorseParameters:
    """
    Physical parameters for the Morse oscillator system.

    The Morse potential models anharmonic vibrations in diatomic molecules:

        V(r) = D * (1 - exp(-alpha * (r - r_e)))^2

    Attributes
    ----------
    epsilon : float
        Coupling strength between the control field and the system.
        Dimensionless parameter controlling the perturbation magnitude.
    alpha : float
        Morse potential width parameter (1/length units).
        Determines the curvature of the potential well.
    D : float
        Dissociation energy (energy units).
        Depth of the potential well.
    Omega : float
        Characteristic angular frequency (1/time units).
        Used to define dimensionless time: s = Omega * t.
    mu : float
        Reduced mass of the diatomic system (mass units).
    r_eq : float
        Equilibrium bond length (length units).
        Position of the potential minimum.
    """

    epsilon: float = 0.00165  # Coupling strength
    alpha: float = 1.1741  # Morse width parameter
    D: float = 0.22509  # Dissociation energy
    Omega: float = 0.01807  # Characteristic frequency
    mu: float = 1744.8  # Reduced mass
    r_eq: float = 1.7329  # Equilibrium position (currently unused)


# Global default parameters instance
DEFAULT_PARAMS = MorseParameters()


# =============================================================================
# Neural Network Model
# =============================================================================


class SimpleFNN(nn.Module):
    """
    Simple feedforward neural network for generating control signals.

    This network takes dimensionless time s = Omega * t as input and outputs
    a control signal u(s). A hard cutoff is applied so the control is zero
    after a specified time (allowing free evolution in the final period).

    Architecture
    ------------
    Input -> Linear(hidden_size) -> sin() -> Linear(output_size) -> Gate

    The sinusoidal activation encourages smooth, oscillatory control signals
    appropriate for driving molecular vibrations.

    Parameters
    ----------
    input_size : int, default=1
        Number of input features (typically 1 for time).
    hidden_size : int, default=50
        Number of neurons in the hidden layer.
    output_size : int, default=1
        Number of output features (typically 1 for scalar control).
    cutoff_time : float, default=0.0
        Physical time after which the control signal is gated to zero.
        This allows the system to evolve freely in the final period.
    omega : float, default=0.01807
        Characteristic frequency for converting dimensionless time.

    Attributes
    ----------
    fc1 : nn.Linear
        First fully connected layer.
    fc2 : nn.Linear
        Second fully connected layer.
    cutoff_time : float
        Time cutoff for gating.
    omega : float
        Frequency parameter for time conversion.

    Examples
    --------
    >>> net = SimpleFNN(hidden_size=100, cutoff_time=5000.0)
    >>> s = torch.tensor([[0.5]])  # Dimensionless time
    >>> u = net(s)  # Control signal
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 50,
        output_size: int = 1,
        cutoff_time: float = 0.0,
        omega: float = DEFAULT_PARAMS.Omega,
    ):
        super().__init__()

        # Network layers
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

        # Store configuration
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.cutoff_time = cutoff_time
        self.omega = float(omega)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """
        Initialize network weights with bounded random values.

        Weight initialization strategy:
        - Weights: Normal(0, 1) clamped to [-1, 1]
        - Biases: Normal(0, 1) with fc1 biases clamped to [0, 0.2]

        This initialization promotes diverse initial behavior while
        keeping the control signal bounded.
        """
        # Initialize from normal distribution
        nn.init.normal_(self.fc1.weight, mean=0, std=1)
        nn.init.normal_(self.fc1.bias, mean=0, std=1)
        nn.init.normal_(self.fc2.weight, mean=0, std=1)
        nn.init.normal_(self.fc2.bias, mean=0, std=1)

        # Clamp weights to prevent extreme values
        # self.fc1.weight.data.clamp_(-1, 1)
        # self.fc2.weight.data.clamp_(-1, 1)

        # Clamp first layer biases to positive range
        # This shifts the sin activation phase
        # self.fc1.bias.data.clamp_(0, 0.2)

        # Ensure all parameters are trainable
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: compute control signal u(s).

        Parameters
        ----------
        s : torch.Tensor
            Dimensionless time input, shape (batch_size, 1) or (batch_size,).

        Returns
        -------
        torch.Tensor
            Control signal u(s), gated to zero after cutoff_time.

        Notes
        -----
        The gating function ensures smooth transition:
            u(s) = u_raw(s) * I(t < cutoff_time)
        where t = s / Omega is the physical time.
        """
        # Convert dimensionless time to physical time for gating
        t = s / self.omega

        # Hard gate: 1 before cutoff, 0 after
        gate = (t < self.cutoff_time).to(dtype=s.dtype)

        # Forward through network with sinusoidal activation
        h1 = self.fc1(s)
        h2 = torch.sin(h1)
        out = self.fc2(h2)

        return gate * out

    def get_output(self, time: float) -> float:
        """
        Evaluate control signal at a specific physical time.

        Parameters
        ----------
        time : float
            Physical time at which to evaluate the control.

        Returns
        -------
        float
            Control signal value u(t).

        Examples
        --------
        >>> net = SimpleFNN(cutoff_time=100.0)
        >>> u_at_50 = net.get_output(50.0)
        """
        # Convert physical time to dimensionless time
        s = torch.tensor([[self.omega * time]], dtype=torch.get_default_dtype())
        with torch.no_grad():
            return float(self(s).item())

    def get_config(self) -> Dict[str, Any]:
        """
        Get network configuration as a dictionary.

        Returns
        -------
        Dict[str, Any]
            Configuration parameters for reconstruction.
        """
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "cutoff_time": self.cutoff_time,
            "omega": self.omega,
        }


# =============================================================================
# Transformations
# =============================================================================

def action_angle_transform(input_tensor, params, eps=1e-8):
    """
    Inverse of x_p transformation - converts (p, x) to (action, angle).
    
    PyTorch implementation that preserves gradients with numerical stability.
    Uses hard clamps for robustness during training.
    
    Input:
        input_tensor: torch.Tensor of shape (N, 2) where columns are [p, x]
        params: MorseParameters object containing alpha, D, mu
        eps: Small epsilon for numerical stability
    
    Returns:
        torch.Tensor of shape (N, 2) where columns are [action, angle]
    """
    # Extract p and x
    p = input_tensor[:, 0]  # momentum
    x = input_tensor[:, 1]  # position (y = r - r_eq)
    
    # Constants
    f = torch.sqrt(torch.tensor(8.0 * params.mu * params.D, dtype=input_tensor.dtype, device=input_tensor.device))
    omega_0 = torch.sqrt(torch.tensor(2.0 * params.D * params.alpha**2 / params.mu, dtype=input_tensor.dtype, device=input_tensor.device))
    
    # Energy
    exp_term = torch.exp(-params.alpha * x)
    E = p**2 / (2.0 * params.mu) + params.D * (1.0 - exp_term)**2
    
    # Lambda (normalized energy parameter)
    # Clamp E/D to [0, 1] to ensure lambda is real and in valid range
    E_ratio = torch.clamp(E / params.D, min=0.0, max=1.0)
    lambda_val = torch.sqrt(1.0 - E_ratio)
    
    # Action
    act = 0.5 * ((f / params.alpha) * (1.0 - lambda_val) - 1.0)
    
    # Angle reconstruction
    exp_pos = torch.exp(params.alpha * x)
    
    # Prevent sqrt of negative numbers and division by zero
    sqrt_arg = torch.clamp(1.0 - lambda_val**2, min=eps)
    sqrt_term = torch.sqrt(sqrt_arg)
    
    # Prevent division by zero in lambda_val
    lambda_val_safe = torch.clamp(lambda_val, min=eps)
    
    # Cosine and sine of angle'
    cos_angp = (1.0 - lambda_val**2 * exp_pos) / sqrt_term
    sin_angp = (p * params.alpha * exp_pos) / (params.mu * omega_0 * lambda_val_safe * sqrt_term)
    
    # Clip for numerical stability
    cos_angp = torch.clamp(cos_angp, -1.0, 1.0)
    
    # Angle calculation
    angp = torch.atan2(sin_angp, cos_angp)
    ang = angp - torch.pi
    
    # Stack into (N, 2) output
    output = torch.stack([act, ang], dim=1)
    
    return output
# =============================================================================
# Dynamical System: Morse Oscillator
# =============================================================================


def morse_force(
    x: torch.Tensor, params: MorseParameters = DEFAULT_PARAMS
) -> torch.Tensor:
    """
    Compute the Morse potential force.

    The Morse force is derived from the potential V(x):

        F(x) = -dV/dx = 2 * alpha * D * (exp(-2*alpha*x) - exp(-alpha*x))

    This force drives anharmonic oscillations with:
    - Restoring force near equilibrium (harmonic-like)
    - Softening at large displacements (dissociation)

    Parameters
    ----------
    x : torch.Tensor
        Displacement coordinate (can be any shape).
    params : MorseParameters, optional
        Physical parameters. Default uses global DEFAULT_PARAMS.

    Returns
    -------
    torch.Tensor
        Force at each position, same shape as input.

    Notes
    -----
    The coordinate x represents displacement from equilibrium.
    Positive x corresponds to bond stretching.
    """

    alpha = params.alpha
    D = params.D
    # Morse force: F = 2*alpha*D*(exp(-2*alpha*x) - exp(-alpha*x))
    exp_term = torch.exp(-alpha * x)
    return alpha * 2 * D * (exp_term * exp_term - exp_term)

@torch.jit.script
def morse_force_jit(
    x: torch.Tensor,
        alpha: float,
    D: float,
   ) -> torch.Tensor:
    """
    JIT-compiled Morse potential force computation.
    
    F(x) = 2 * alpha * D * (exp(-2*alpha*x) - exp(-alpha*x))
    """
    exp_term = torch.exp(-alpha * x)
    return alpha * 2.0 * D * (exp_term * exp_term - exp_term)
# =============================================================================
# Numerical Integrator for the Undriven Morse Oscillator: Symplectic Verlet
# =============================================================================


def odeint_verlet(
    nn_model: nn.Module,
    y0: torch.Tensor,
    t: torch.Tensor,
    params: MorseParameters = DEFAULT_PARAMS,
) -> torch.Tensor:
    """
    Integrate the Undriven Morse oscillator using velocity Verlet method.

    The velocity Verlet algorithm is a symplectic integrator that preserves
    the geometric structure of Hamiltonian systems.

    Equations of motion:

        dx/dt = p / mu
        dp/dt = F_morse(x) + epsilon * u(t)

    Algorithm (velocity Verlet, kick-drift-kick variant):

        1. Half-kick:  p_{1/2} = p_n + (dt/2) * F(x_n, t_n)
        2. Drift:      x_{n+1} = x_n + dt * p_{1/2} / mu
        3. Half-kick:  p_{n+1} = p_{1/2} + (dt/2) * F(x_{n+1}, t_{n+1})

    Parameters
    ----------
    nn_model : nn.Module
        Neural network that outputs control signal u(s) given s = Omega * t.
    y0 : torch.Tensor
        Initial state [p0, x0] where p0 is momentum and x0 is position.
    t : torch.Tensor
        Time grid, must be uniform (fixed step size).
    params : MorseParameters, optional
        Physical parameters for the Morse oscillator.

    Returns
    -------
    torch.Tensor
        Solution array of shape (len(t), 2) where columns are [p, x].

    Raises
    ------
    ValueError
        If time grid has fewer than 2 points or non-uniform spacing.

    Notes
    -----
    The integrator uses a kick-drift-kick formulation, which is equivalent
    to standard velocity Verlet.

    """
    # Flatten time tensor if needed
    if t.ndim != 1:
        t = t.flatten()
    if t.numel() < 2:
        raise ValueError("Time grid must have at least 2 points for integration.")

    # Verify uniform time step (required for Verlet stability)
    dt = t[1] - t[0]
    dts = t[1:] - t[:-1]
    max_deviation = torch.max(torch.abs(dts - dt))
    tolerance = 1e-7 * torch.abs(dt) + 1e-9

    if max_deviation > tolerance:
        raise ValueError(
            f"Verlet integrator requires uniform time grid. "
            f"Max step deviation: {float(max_deviation):.2e}"
        )

    # Precompute control signal at all time points
    # Input to network is dimensionless time s = Omega * t
    s_all = (params.Omega * t).view(-1, 1)
    drive = nn_model(s_all).view(-1)  # Shape: (num_steps,)

    # Allocate solution array
    num_steps = t.numel()
    sol = torch.empty((num_steps, 2), dtype=y0.dtype, device=y0.device)
    sol[0] = y0

    # Extract initial conditions
    # Convention: y = [p, x] where p is momentum, x is position
    p = y0[0]  # Momentum (called 'x')
    x = y0[1]  # Position (called 'v')

    # Time-stepping loop
    for i in range(num_steps - 1):
        # Total force at current time: Morse + control
        F_i = morse_force(x, params) + params.epsilon * drive[i]

        # Half-kick: advance momentum by half step
        p_half = p + 0.5 * dt * F_i

        # Drift: advance position by full step
        x_new = x + dt * (p_half / params.mu)

        # Total force at new position and next time
        F_ip1 = morse_force(x_new, params) + params.epsilon * drive[i + 1]

        # Half-kick: complete momentum update
        p_new = p_half + 0.5 * dt * F_ip1

        # Store and update
        p, x = p_new, x_new
        sol[i + 1] = torch.stack((p, x))

    return sol


# =============================================================================
# Numerical Integrator for the Driven Morse Oscillator: Symplectic Verlet
# =============================================================================


def odeint_verlet_forced(
    nn_model: nn.Module,
    y0: torch.Tensor,
    t: torch.Tensor,
    params: MorseParameters = DEFAULT_PARAMS,
) -> torch.Tensor:
    """
    Integrate the Undriven Morse oscillator using velocity Verlet method.

    The velocity Verlet algorithm is a symplectic integrator that preserves
    the geometric structure of Hamiltonian systems.

    Equations of motion:

        dx/dt = p / mu
        dp/dt = F_morse(x) + epsilon * (cos(Omega*t) + u(t))

    Algorithm (velocity Verlet, kick-drift-kick variant):

        1. Half-kick:  p_{1/2} = p_n + (dt/2) * F(x_n, t_n)
        2. Drift:      x_{n+1} = x_n + dt * p_{1/2} / mu
        3. Half-kick:  p_{n+1} = p_{1/2} + (dt/2) * F(x_{n+1}, t_{n+1})

    Parameters
    ----------
    nn_model : nn.Module
        Neural network that outputs control signal u(s) given s = Omega * t.
    y0 : torch.Tensor
        Initial state [p0, x0] where p0 is momentum and x0 is position.
    t : torch.Tensor
        Time grid, must be uniform (fixed step size).
    params : MorseParameters, optional
        Physical parameters for the Morse oscillator.

    Returns
    -------
    torch.Tensor
        Solution array of shape (len(t), 2) where columns are [p, x].

    Raises
    ------
    ValueError
        If time grid has fewer than 2 points or non-uniform spacing.

    Notes
    -----
    The integrator uses a kick-drift-kick formulation, which is equivalent
    to standard velocity Verlet.

    """
    # Flatten time tensor if needed
    if t.ndim != 1:
        t = t.flatten()
    if t.numel() < 2:
        raise ValueError("Time grid must have at least 2 points for integration.")

    # Verify uniform time step (required for Verlet stability)
    dt = t[1] - t[0]
    dts = t[1:] - t[:-1]
    max_deviation = torch.max(torch.abs(dts - dt))
    tolerance = 1e-7 * torch.abs(dt) + 1e-9

    if max_deviation > tolerance:
        raise ValueError(
            f"Verlet integrator requires uniform time grid. "
            f"Max step deviation: {float(max_deviation):.2e}"
        )

    # Precompute control signal at all time points
    # Input to network is dimensionless time s = Omega * t
    s_all = (params.Omega * t).view(-1, 1)
    drive = torch.cos(s_all).view(-1) + nn_model(s_all).view(-1)  # Shape: (num_steps,)

    # Allocate solution array
    num_steps = t.numel()
    sol = torch.empty((num_steps, 2), dtype=y0.dtype, device=y0.device)
    sol[0] = y0

    # Extract initial conditions
    # Convention: y = [p, x] where p is momentum, x is position
    p = y0[0]  # Momentum (called 'x')
    x = y0[1]  # Position (called 'v')

    # Time-stepping loop
    for i in range(num_steps - 1):
        # Total force at current time: Morse + control
        F_i = morse_force(x, params) + params.epsilon * drive[i]

        # Half-kick: advance momentum by half step
        p_half = p + 0.5 * dt * F_i

        # Drift: advance position by full step
        x_new = x + dt * (p_half / params.mu)

        # Total force at new position and next time
        F_ip1 = morse_force(x_new, params) + params.epsilon * drive[i + 1]

        # Half-kick: complete momentum update
        p_new = p_half + 0.5 * dt * F_ip1

        # Store and update
        p, x = p_new, x_new
        sol[i + 1] = torch.stack((p, x))

    return sol

@torch.jit.script
def odeint_candy_rozmus_forced_jit_core(
    drive: torch.Tensor,  # Shape: (num_steps, 4) - drives at all substep times
    y0: torch.Tensor,
    dt: float,
    alpha: float,
    D: float,
    mu: float,
    epsilon: float,
    save_every: int = 1 
) -> torch.Tensor:
    """
    JIT-compiled core Candy-Rozmus integration loop for forced system.
    """
    num_steps = drive.shape[0]+1
    sol = torch.empty(((num_steps - 1) // save_every + 1, 2), dtype=y0.dtype, device=y0.device)
    sol[0] = y0
    
    # Candy-Rozmus coefficients
    w1 = 1.0 / (2.0 - 2.0**(1.0/3.0))
    w0 = -2.0**(1.0/3.0) * w1
    
    c1 = w1 / 2.0
    c2 = (w1 + w0) / 2.0
    c3 = (w1 + w0) / 2.0
    c4 = w1 / 2.0
    d1 = w1
    d2 = w0
    d3 = w1
    
    p = y0[0]
    x = y0[1]
   
    save_idx = 0 
    for i in range(num_steps - 1):
        # Substep 1: c1 kick, d1 drift
        exp_term = torch.exp(-alpha * x)
        F_morse = alpha * 2.0 * D * (exp_term * exp_term - exp_term)
        F = F_morse + epsilon * drive[i, 0]
        p = p + c1 * dt * F
        x = x + d1 * dt * (p / mu)
        
        # Substep 2: c2 kick, d2 drift
        exp_term = torch.exp(-alpha * x)
        F_morse = alpha * 2.0 * D * (exp_term * exp_term - exp_term)
        F = F_morse + epsilon * drive[i, 1]
        p = p + c2 * dt * F
        x = x + d2 * dt * (p / mu)
        
        # Substep 3: c3 kick, d3 drift
        exp_term = torch.exp(-alpha * x)
        F_morse = alpha * 2.0 * D * (exp_term * exp_term - exp_term)
        F = F_morse + epsilon * drive[i, 2]
        p = p + c3 * dt * F
        x = x + d3 * dt * (p / mu)
        
        # Substep 4: c4 kick (final, no drift)
        exp_term = torch.exp(-alpha * x)
        F_morse = alpha * 2.0 * D * (exp_term * exp_term - exp_term)
        F = F_morse + epsilon * drive[i, 3]
        p = p + c4 * dt * F
        
        
        if (i + 1) % save_every == 0:
            sol[save_idx + 1, 0] = p
            sol[save_idx + 1, 1] = x
    
    return sol


def odeint_candy_rozmus_forced_jit_precomputed_drive(
    nn_model: nn.Module,
    y0: torch.Tensor,
    t: torch.Tensor,
    params: MorseParameters = DEFAULT_PARAMS,
    save_every: int = 1 
) -> torch.Tensor:
    """
    Integrate the Driven Morse oscillator using Candy-Rozmus 4th-order method.
    Uses JIT-compiled core for performance.
    """
    if t.ndim != 1:
        t = t.flatten()
    if t.numel() < 2:
        raise ValueError("Time grid must have at least 2 points for integration.")
    
    # Verify uniform time step
    dt = t[1] - t[0]
    dts = t[1:] - t[:-1]
    max_deviation = torch.max(torch.abs(dts - dt))
    tolerance = 1e-7 * torch.abs(dt) + 1e-9
    
    if max_deviation > tolerance:
        raise ValueError(
            f"Candy-Rozmus integrator requires uniform time grid. "
            f"Max step deviation: {float(max_deviation):.2e}"
        )
    
    # Candy-Rozmus time coefficients for substeps
    w1 = 1.0 / (2.0 - 2.0**(1.0/3.0))
    w0 = -2.0**(1.0/3.0) * w1
    d1 = d3 = w1
    d2 = w0
    
    num_steps = t.numel()
    
    # Pre-compute all substep times (vectorized)
    # For each step i, we need times at: t[i], t[i]+d1*dt, t[i]+(d1+d2)*dt, t[i]+(d1+d2+d3)*dt
    t_base = t[:-1].unsqueeze(1)  # (num_steps-1, 1)
    dt_offsets = torch.tensor([0.0, d1, d1 + d2, d1 + d2 + d3], 
                              dtype=t.dtype, device=t.device).unsqueeze(0)
    substep_times = t_base + dt * dt_offsets  # (num_steps-1, 4)
    
    # Vectorized drive computation for ALL substeps at once
    substep_times_flat = substep_times.flatten()  # ((num_steps-1)*4,)
    s_all = (params.Omega * substep_times_flat).view(-1, 1)
    
    # Compute both components separately, then combine
    cos_drive = torch.cos(s_all).view(-1)
    nn_drive = nn_model(s_all).view(-1)
    drive_flat = cos_drive + nn_drive
    
    # Reshape to (num_steps-1, 4)
    drive = drive_flat.view(num_steps - 1, 4)
    
    # Call JIT-compiled core
    return odeint_candy_rozmus_forced_jit_core(
        drive, y0, float(dt), params.alpha, params.D, params.mu, params.epsilon, save_every
        )

@torch.jit.script
def odeint_candy_rozmus_forced_jit_step(
    p: torch.Tensor,
    x: torch.Tensor,
    drive: torch.Tensor,  # Shape: (num_steps, 4) - drives at all substep times
    dt: float, 
    alpha: float,
    D: float,
    mu: float,
    epsilon: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    JIT-compiled core Candy-Rozmus integration loop for forced system.
    """
    w1 = 1.0 / (2.0 - 2.0**(1.0/3.0))
    w0 = -2.0**(1.0/3.0) * w1
    
    c1 = w1 / 2.0
    c2 = (w1 + w0) / 2.0
    c3 = c2  # They're equal
    c4 = w1 / 2.0
    d1 = w1
    d2 = w0
    d3 = w1
    # Substep 1: c1 kick, d1 drift
    F = morse_force_jit(x, alpha, D) + epsilon * drive[0]
    p = p + c1 * dt * F
    x = x + d1 * dt * (p / mu)

    # Substep 2: c2 kick, d2 drift
    F = morse_force_jit(x, alpha, D) + epsilon * drive[1]
    p = p + c2 * dt * F
    x = x + d2 * dt * (p / mu)

    # Substep 3: c3 kick, d3 drift
    F = morse_force_jit(x, alpha, D) + epsilon * drive[2]
    p = p + c3 * dt * F
    x = x + d3 * dt * (p / mu)
    
    # Substep 4: c4 kick (final, no drift)
    F = morse_force_jit(x, alpha, D) + epsilon * drive[3]
    p = p + c4 * dt * F
    
    return p, x


def odeint_candy_rozmus_forced_jit(
    nn_model: nn.Module,
    y0: torch.Tensor,
    t: torch.Tensor,
    params: MorseParameters = DEFAULT_PARAMS,
    save_every: int = 1, 
    cutoff_time: torch.Tensor = 0.0
    ) -> torch.Tensor:
    """
    Integrate the Driven Morse oscillator using Candy-Rozmus 4th-order method.
    Uses JIT-compiled core for performance.
    """
    if t.ndim != 1:
        t = t.flatten()
    if t.numel() < 2:
        raise ValueError("Time grid must have at least 2 points for integration.")
    
    # Verify uniform time step
    dt = t[1] - t[0]
    dts = t[1:] - t[:-1]
    max_deviation = torch.max(torch.abs(dts - dt))
    tolerance = 1e-7 * torch.abs(dt) + 1e-9
    
    if max_deviation > tolerance:
        raise ValueError(
            f"Candy-Rozmus integrator requires uniform time grid. "
            f"Max step deviation: {float(max_deviation):.2e}"
        )
    
    # Candy-Rozmus time coefficients for substeps
    w1 = 1.0 / (2.0 - 2.0**(1.0/3.0))
    w0 = -2.0**(1.0/3.0) * w1
    d1 = d3 = w1
    d2 = w0
    
    num_steps = t.numel()
    sol = torch.empty(((num_steps - 1) // save_every + 1, 2), dtype=y0.dtype, device=y0.device)
    sol[0] = y0
    p = y0[0]
    x = y0[1]
    
    # Precompute substep offset tensor
    dt_offsets = torch.tensor([0.0, d1 * dt, (d1 + d2) * dt, (d1 + d2 + d3) * dt],
                               dtype=t.dtype, device=t.device)   
    
    # Main integration loop
    save_idx = 0 
    for i in range(num_steps - 1):
        # Compute drives for this timestep (4 substeps)
        substep_times = t[i] + dt_offsets
        s = (params.Omega * substep_times).view(-1, 1)
        
        # NN forward pass + cosine (computed on-the-fly, no storage)
        cos_drive = torch.cos(s.view(-1))
        if t[i] < cutoff_time:
            nn_drive = nn_model(s).view(-1)
            drives = cos_drive + nn_drive  # Shape: (4,)
        else:
            drives = cos_drive # Shape: (4,)
        
        # Call JIT-compiled physics step
        p, x = odeint_candy_rozmus_forced_jit_step(
            p, x, drives, float(dt),
            params.alpha, params.D, params.mu, params.epsilon
        )
        
        if (i + 1) % save_every == 0:
            sol[save_idx + 1, 0] = p
            sol[save_idx + 1, 1] = x
            save_idx += 1
    return sol 

def odeint_candy_rozmus_forced_jit_dt(
    nn_model: nn.Module,
    y0: torch.Tensor,
    dt: torch.Tensor,
    num_steps: int,
    params: MorseParameters = DEFAULT_PARAMS,
    save_every: int = 1 
    ) -> torch.Tensor:
    """
    Integrate the Driven Morse oscillator using Candy-Rozmus 4th-order method.
    Uses JIT-compiled core for performance.
    """
    
    sol = torch.empty(((num_steps - 1) // save_every + 1, 2), dtype=y0.dtype, device=y0.device)
    sol[0] = y0
    p = y0[0]
    x = y0[1]
    
    # Candy-Rozmus time coefficients for substeps
    w1 = 1.0 / (2.0 - 2.0**(1.0/3.0))
    w0 = -2.0**(1.0/3.0) * w1
    d1 = d3 = w1
    d2 = w0
    
    # Precompute substep offset tensor
    dt_offsets = torch.tensor([0.0, d1 * dt, (d1 + d2) * dt, (d1 + d2 + d3) * dt])
    
    # Main integration loop
    save_idx = 0 
    for i in range(num_steps - 1):
        # Compute drives for this timestep (4 substeps)
        substep_times = i*dt + dt_offsets
        s = (params.Omega * substep_times).view(-1, 1)
        
        # NN forward pass + cosine (computed on-the-fly, no storage)
        nn_drive = nn_model(s).view(-1)
        cos_drive = torch.cos(s.view(-1))
        drives = cos_drive + nn_drive  # Shape: (4,)
        
        # Call JIT-compiled physics step
        p, x = odeint_candy_rozmus_forced_jit_step(
            p, x, drives, float(dt),
            params.alpha, params.D, params.mu, params.epsilon
        )
        
        if (i + 1) % save_every == 0:
            sol[save_idx + 1, 0] = p
            sol[save_idx + 1, 1] = x
            save_idx += 1
    
    return sol
# =============================================================================
# Loss Functions: Optimal Transport Distances
# =============================================================================




def emd_loss(
    samples: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Compute Earth Mover's Distance (EMD) between sample and target distributions.

    The EMD, also known as the 1-Wasserstein distance, finds the optimal
    transport plan that minimizes the total cost of moving mass from the
    sample distribution to the target distribution.

    Mathematically:

        EMD(P, Q) = min_{gamma} sum_{i,j} gamma_{ij} * c(x_i, y_j)

    where gamma is a transport plan and c is the ground cost (Euclidean distance).

    Parameters
    ----------
    samples : torch.Tensor
        Sample points from current distribution, shape (N, D).
    target : torch.Tensor
        Target distribution points, shape (M, D).

    Returns
    -------
    torch.Tensor
        Scalar EMD loss value.

    Notes
    -----
    This uses uniform weights for both distributions. The cost matrix
    is computed as squared Euclidean distance.
    """
    # Compute pairwise squared Euclidean distance matrix
    cost_matrix = ot.dist(samples, target)

    # Solve optimal transport with uniform weights (empty arrays -> uniform)
    return ot.emd2([], [], cost_matrix)


def sliced_wasserstein_loss(
    samples: torch.Tensor,
    target: torch.Tensor,
    n_projections: int = 512,
    p: int = 2,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Compute Sliced Wasserstein Distance (SWD) between distributions.

    The SWD approximates the Wasserstein distance by averaging 1D Wasserstein
    distances over random projections. This is computationally efficient
    and provides a smooth approximation.

    Mathematically:

        SWD(P, Q) = E_{theta}[W_p(P_theta, Q_theta)]

    where P_theta denotes the projection of P onto direction theta.

    Parameters
    ----------
    samples : torch.Tensor
        Sample points, shape (N, D).
    target : torch.Tensor
        Target points, shape (M, D).
    n_projections : int, default=512
        Number of random projection directions.
    p : int, default=2
        Order of the Wasserstein distance (p=2 for W2).
    seed : int, optional
        Random seed for reproducible projections.

    Returns
    -------
    torch.Tensor
        Scalar SWD loss value.

    """
    return sliced_wasserstein_distance(
        samples,
        target,
        n_projections=n_projections,
        p=p,
        seed=seed,
    )


def sinkhorn_loss(
    samples: torch.Tensor,
    target: torch.Tensor,
    reg: float = 0.05,
    num_iter_max: int = 200,
) -> torch.Tensor:
    """
    Compute Sinkhorn divergence (entropy-regularized optimal transport).

    The Sinkhorn algorithm solves the entropy-regularized OT problem:

        min_{gamma} <gamma, C> - reg * H(gamma)

    where H is the entropy. This yields a smooth, differentiable
    approximation to the EMD.

    Parameters
    ----------
    samples : torch.Tensor
        Sample points, shape (N, D).
    target : torch.Tensor
        Target points, shape (M, D).
    reg : float, default=0.05
        Entropic regularization strength. Smaller values approach exact EMD.
    num_iter_max : int, default=200
        Maximum Sinkhorn iterations.

    Returns
    -------
    torch.Tensor
        Scalar Sinkhorn loss value.

    Notes
    -----
    The regularization parameter typical values are 0.01-0.1.
    """
    n = samples.shape[0]
    m = target.shape[0]

    # Uniform marginal distributions
    a = torch.full((n,), 1.0 / n, dtype=samples.dtype, device=samples.device)
    b = torch.full((m,), 1.0 / m, dtype=target.dtype, device=target.device)

    # Compute cost matrix
    cost_matrix = ot.dist(samples, target)

    return ot.sinkhorn2(a, b, cost_matrix, reg=reg, numItermax=num_iter_max)


# =============================================================================
# Training History and Checkpointing
# =============================================================================


@dataclass
class TrainingSnapshot:
    """
    A snapshot of the training state at a particular epoch.

    This captures the trajectory and loss at periodic intervals during
    training, allowing visualization of how the optimization evolves.

    Attributes
    ----------
    epoch : int
        Training epoch when snapshot was taken.
    loss : float
        Loss value at this epoch.
    trajectory : torch.Tensor
        Full phase-space trajectory, shape (num_timesteps, 2).
        Columns are [momentum, position].
    final_period : torch.Tensor
        Final period trajectory used for loss computation.
    control_signal : torch.Tensor, optional
        Control signal u(t) evaluated at trajectory times.
    time_grid : torch.Tensor, optional
        The time grid of the simulation (concatenation of t_tensor_1, t_tensor_2)
    """

    epoch: int
    loss: float
    trajectory: torch.Tensor
    final_period: torch.Tensor
    control_signal: Optional[torch.Tensor] = None
    time_grid: Optional[torch.Tensor] = None


def save_training_history(
    filepath: str,
    loss_history: list,
    lr_history: list,
    snapshots: list,
    target_distribution: torch.Tensor,
    time_grid: torch.Tensor,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Save complete training history for post-training analysis and plotting.

    This function saves:
    - Loss curve over all epochs (as a plottable tensor)
    - Learning rate curve over all epochs
    - Periodic trajectory snapshots showing optimization progress
    - Target distribution for comparison
    - Time grid for trajectory plotting

    Parameters
    ----------
    filepath : str
        Output file path (without extension, .pt will be added).
    loss_history : list
        List of loss values for each epoch, length = num_epochs.
    lr_history : list
        List of learning rate values for each epoch, length = num_epochs.
    snapshots : list
        List of TrainingSnapshot objects at checkpoint intervals.
    target_distribution : torch.Tensor
        Target phase-space distribution, shape (N, 2).
    time_grid : torch.Tensor
        Time points for trajectory, shape (num_timesteps,).
    metadata : Dict[str, Any], optional
        Additional metadata (training config, parameters, etc.).

    Returns
    -------
    str
        Actual filepath where history was saved.

    Notes
    -----
    The saved file structure:
        {
            'loss_history': tensor of shape (num_epochs,),
            'lr_history': tensor of shape (num_epochs,),
            'loss_history_list': original list (for compatibility),
            'lr_history_list': original list (for compatibility),
            'epochs': tensor of epoch numbers for snapshots,
            'snapshot_losses': tensor of losses at snapshot epochs,
            'snapshot_trajectories': list of trajectory tensors,
            'snapshot_final_periods': list of final period tensors,
            'snapshot_control_signals': list of control signal tensors,
            'snapshot_time_grids': list of time grid tensors,
            'target_distribution': target tensor,
            'time_grid': time tensor,
            'metadata': dict,
            'timestamp': ISO timestamp,
        }

    Examples
    --------
    >>> # After training, load and plot:
    >>> history = torch.load('training_history.pt')
    >>> fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    >>> ax1.plot(history['loss_history'].numpy())
    >>> ax1.set_ylabel('Loss')
    >>> ax2.plot(history['lr_history'].numpy())
    >>> ax2.set_ylabel('Learning Rate')
    >>> ax2.set_xlabel('Epoch')
    """
    # Ensure .pt extension
    if not filepath.endswith(".pt"):
        filepath = filepath + ".pt"

    # Convert histories to tensors for easy plotting
    loss_tensor = torch.tensor(loss_history, dtype=torch.float64)
    lr_tensor = torch.tensor(lr_history, dtype=torch.float64)

    # Extract snapshot data into separate lists/tensors
    snapshot_epochs = []
    snapshot_losses = []
    snapshot_trajectories = []
    snapshot_final_periods = []
    snapshot_control_signals = []
    snapshot_time_grids = []

    for snap in snapshots:
        snapshot_epochs.append(snap.epoch)
        snapshot_losses.append(snap.loss)
        snapshot_trajectories.append(snap.trajectory.detach().cpu())
        snapshot_final_periods.append(snap.final_period.detach().cpu())
        if snap.control_signal is not None:
            snapshot_control_signals.append(snap.control_signal.detach().cpu())
        if snap.time_grid is not None:
            snapshot_time_grids.append(snap.time_grid.detach().cpu())

    # Build history dictionary
    history = {
        # Loss curve (main plotting data)
        "loss_history": loss_tensor,
        "loss_history_list": loss_history,  # Keep original list
        # Learning rate curve
        "lr_history": lr_tensor,
        "lr_history_list": lr_history,  # Keep original list
        # Snapshot summary tensors
        "epochs": torch.tensor(snapshot_epochs, dtype=torch.int64),
        "snapshot_losses": torch.tensor(snapshot_losses, dtype=torch.float64),
        # Snapshot trajectory data (as lists of tensors)
        "snapshot_trajectories": snapshot_trajectories,
        "snapshot_final_periods": snapshot_final_periods,
        "snapshot_control_signals": (
            snapshot_control_signals if snapshot_control_signals else None
        ),
        "snapshot_time_grids": snapshot_time_grids if snapshot_time_grids else None,
        # Reference data
        "target_distribution": target_distribution.detach().cpu(),
        "time_grid": time_grid.detach().cpu(),
        # Metadata
        "timestamp": datetime.now().isoformat(),
        "num_epochs": len(loss_history),
        "num_snapshots": len(snapshots),
    }

    if metadata is not None:
        history["metadata"] = metadata

    # Save history
    torch.save(history, filepath)

    return filepath


def load_training_history(filepath: str) -> Dict[str, Any]:
    """
    Load training history from checkpoint file.

    Parameters
    ----------
    filepath : str
        Path to training history file.

    Returns
    -------
    Dict[str, Any]
        Training history dictionary containing loss curve and snapshots.

    Raises
    ------
    FileNotFoundError
        If history file does not exist.

    Examples
    --------
    >>> history = load_training_history('training_history.pt')
    >>> loss_curve = history['loss_history']
    >>> snapshots = list(zip(
    ...     history['epochs'],
    ...     history['snapshot_trajectories']
    ... ))
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Training history not found: {filepath}")

    return torch.load(filepath)


# =============================================================================
# Model I/O Utilities
# =============================================================================


def save_model_with_metadata(
    model: nn.Module,
    filepath: str,
    metadata: Optional[Dict[str, Any]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    loss: Optional[float] = None,
    seed: Optional[int] = None,
    params: Optional[MorseParameters] = None,
) -> str:
    """
    Save model with comprehensive metadata for reproducibility.

    Creates a checkpoint containing the model state, optimizer state,
    training progress, and all relevant configuration.

    Parameters
    ----------
    model : nn.Module
        Neural network model to save.
    filepath : str
        Output file path (without extension, .pt will be added).
    metadata : Dict[str, Any], optional
        Additional custom metadata to include.
    optimizer : torch.optim.Optimizer, optional
        Optimizer state to save for resuming training.
    epoch : int, optional
        Current training epoch.
    loss : float, optional
        Current loss value.
    seed : int, optional
        Random seed used for training.
    params : MorseParameters, optional
        Physical parameters used.

    Returns
    -------
    str
        Actual filepath where model was saved.

    Notes
    -----
    The saved checkpoint structure:
        {
            'model_state_dict': ...,
            'model_config': ...,
            'optimizer_state_dict': ...,
            'epoch': ...,
            'loss': ...,
            'seed': ...,
            'morse_params': ...,
            'timestamp': ...,
            'pytorch_version': ...,
            'numpy_version': ...,
            'metadata': ...,
        }
    """
    # Ensure .pt extension
    if not filepath.endswith(".pt"):
        filepath = filepath + ".pt"

    # Build checkpoint dictionary
    checkpoint = {
        # Core model data
        "model_state_dict": model.state_dict(),
        # Timestamp and versions for reproducibility
        "timestamp": datetime.now().isoformat(),
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__,
    }

    # Add model configuration if available
    if hasattr(model, "get_config"):
        checkpoint["model_config"] = model.get_config()

    # Add optional components
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if epoch is not None:
        checkpoint["epoch"] = epoch

    if loss is not None:
        checkpoint["loss"] = loss

    if seed is not None:
        checkpoint["seed"] = seed

    if params is not None:
        checkpoint["morse_params"] = asdict(params)

    if metadata is not None:
        checkpoint["metadata"] = metadata

    # Save checkpoint
    torch.save(checkpoint, filepath)

    return filepath


def load_model_with_metadata(
    filepath: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load model and metadata from checkpoint.

    Parameters
    ----------
    filepath : str
        Path to checkpoint file.
    model : nn.Module, optional
        Model instance to load weights into. If None, creates new SimpleFNN.
    optimizer : torch.optim.Optimizer, optional
        Optimizer to restore state into.

    Returns
    -------
    Tuple[nn.Module, Dict[str, Any]]
        Loaded model and full checkpoint dictionary.

    Raises
    ------
    FileNotFoundError
        If checkpoint file does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    checkpoint = torch.load(filepath)

    # Create model if not provided
    if model is None:
        config = checkpoint.get("model_config", {})
        model = SimpleFNN(**config)

    # Load model weights
    model.load_state_dict(checkpoint["model_state_dict"])

    # Load optimizer state if provided
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return model, checkpoint


# =============================================================================
# Utility Functions
# =============================================================================


def safe_cuda_empty_cache() -> None:
    """
    Safely clear CUDA memory cache if GPU is available.

    This helps prevent memory fragmentation during long training runs.
    Has no effect on CPU-only systems.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_time_grid(
    t_period: float,
    num_periods: int,
    steps_per_period: int,
) -> Tuple[np.ndarray, torch.Tensor, float]:
    """
    Create a uniform time grid for integration.

    Parameters
    ----------
    t_period : float
        Duration of one oscillation period.
    num_periods : int
        Total number of periods to simulate.
    steps_per_period : int
        Number of time steps per period.

    Returns
    -------
    Tuple[np.ndarray, torch.Tensor, float]
        - t_eval: NumPy array of time points
        - t_tensor: PyTorch tensor of time points
        - dt: Time step size
    """
    dt = t_period / steps_per_period
    total_steps = num_periods * steps_per_period + 1

    t_eval = np.arange(total_steps, dtype=np.float64) * dt
    t_tensor = torch.from_numpy(t_eval).double()

    return t_eval, t_tensor, dt


def format_time(seconds: float) -> str:
    """
    Format time duration as pretty human-readable string.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Formatted string like "1h 23m 45s" or "45.2s".
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {mins}m {secs:.0f}s"


def morse_period(x, params):
    """
    Compute the classical period of the undriven Morse oscillator
    for initial position q and momentum p.
    """
    epsilon = params.epsilon  # Control coupling strength
    alpha = params.alpha  # Morse potential width
    D = params.D  # Dissociation energy
    mu = params.mu
    p, q = x

    def morse_potential(q):
        """Morse potential V(q)"""
        return D * (1 - torch.exp(-alpha * (q))) ** 2

    # Total energy
    E = 0.5 * (p**2) / mu + morse_potential(q)
    # Analytical period formula
    T = (torch.pi / alpha) * torch.sqrt((2 * mu / D) / (1 - E / D))
    return T
