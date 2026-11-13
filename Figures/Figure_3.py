import marimo

__generated_with = "0.19.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return


@app.cell
def _():
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.append(str(ROOT / "src" / "driven_morse"))
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    """
    Driven Morse Neural Network Optimization Driver
    ======================================================

    This script trains a neural network to optimize the phase-space distribution
    of a Morse oscillator system using optimal transport distance as the loss.

    Overview
    --------
    The goal is to find a control signal u(t) that drives a molecular system
    (modeled as a Morse oscillator) from an initial state to a target phase-space
    distribution. The neural network learns u(t) by minimizing the Wasserstein distance
    between the final period trajectory and the target.

    Physical Model
    --------------
    The system evolves according to:

        dx/dt = p / mu
        dp/dt = F_Morse(x) + epsilon * (cos(Omega*t + u(t)))

    where:
        - x is the position (bond length deviation from equilibrium)
        - p is the momentum
        - F_Morse is the Morse potential force
        - u(t) is the neural network control signal
        - epsilon is the coupling strength

    Training Protocol
    -----------------
    1. Initialize the neural network with random weights
    2. For each epoch:
       a. Integrate the equations of motion over multiple periods
       b. Extract the final period trajectory
       c. Compute OT loss against target distribution
       d. Backpropagate and update network weights
    3. Save the best model (lowest loss) with full metadata

    Usage
    -----
        python run_driven.py

    Requirements
    ------------
        - PyTorch
        - NumPy
        - POT (Python Optimal Transport)
        - raman_utils.py (companion module)

    Outputs
    -------
        - best_model_driven.pt: Best model checkpoint with metadata
        - Console output: Training progress with timing information
    """

    import torch
    import torch.optim as optim
    from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
    import numpy as np
    import random
    import os
    import time
    from typing import Optional

    # Import utilities from companion module
    from raman_utils import (
        # Physical parameters
        MorseParameters,
        DEFAULT_PARAMS,
        # Neural network
        SimpleFNN,
        # Integration
        odeint_verlet_forced,
        odeint_candy_rozmus_forced_jit,
        # Period of driven Morse oscillator
        morse_period,
        # Loss functions
        emd_loss,
        sliced_wasserstein_loss,
        action_angle_transform,
        sinkhorn_loss,
        # Model I/O
        save_model_with_metadata,
        # Training history
        TrainingSnapshot,
        save_training_history,
        # Utilities
        safe_cuda_empty_cache,
        create_time_grid,
        format_time,
    )


    # =============================================================================
    # Configuration
    # =============================================================================

    # -----------------------------------------------------------------------------
    # Reproducibility Settings
    # -----------------------------------------------------------------------------
    # Generate random seed or set fixed seed for debugging
    SEED: Optional[int] = None  # Set to integer for reproducible runs

    # -----------------------------------------------------------------------------
    # Network Architecture
    # -----------------------------------------------------------------------------
    INPUT_SIZE = 1  # Single input: dimensionless time s
    HIDDEN_SIZE = 50  # Hidden layer neurons (controls expressiveness)
    OUTPUT_SIZE = 1  # Single output: control signal u(s)

    # -----------------------------------------------------------------------------
    # Physical System Parameters
    # -----------------------------------------------------------------------------
    # Use default Morse parameters
    MORSE_PARAMS = MorseParameters(
        epsilon=0.00165,  # Control coupling strength
        alpha=1.1741,  # Morse potential width
        D=0.22509,  # Dissociation energy
        Omega=0.01807,  # Characteristic frequency
        mu=1744.8,  # Reduced mass
        r_eq=1.7329,  # Equilibrium position
    )


    # -----------------------------------------------------------------------------
    # Simulation Parameters
    # -----------------------------------------------------------------------------
    T_PERIOD = 2*np.pi/MORSE_PARAMS.Omega  # Duration of one oscillation period
    NUM_PERIODS = 2000  # Total periods to simulate
    # Note: steps_per_period is determined by target distribution size

    # -----------------------------------------------------------------------------
    # Training Parameters
    # -----------------------------------------------------------------------------
    NUM_EPOCHS = 200  # Total training epochs
    LEARNING_RATE = 2e-3  # Adam optimizer initial learning rate

    # Loss function selection: 'emd', 'swd', or 'sinkhorn'
    LOSS_TYPE = "swd"

    # Sinkhorn parameters (if using Sinkhorn loss)
    SINKHORN_REG = 0.01  # Entropic regularization
    SINKHORN_MAX_ITER = 500  # Maximum iterations

    # SWD parameters (if using Sliced Wasserstein)
    SWD_PROJECTIONS = 1024  # Number of random projections

    # -----------------------------------------------------------------------------
    # Learning Rate Scheduler
    # -----------------------------------------------------------------------------
    # Scheduler type: 'none', 'plateau', or 'cosine'
    #   - 'none':    Constant learning rate throughout training
    #   - 'plateau': ReduceLROnPlateau - reduces LR when loss stops improving
    #   - 'cosine':  CosineAnnealingWarmRestarts - multiple cosine cycles with restarts,
    #                timed to reach minimum at epoch (NUM_EPOCHS - COSINE_FINAL_DWELL),
    #                then holds minimum for the final dwell epochs
    LR_SCHEDULER = "cosine"  # 'none', 'plateau', or 'cosine'

    # ReduceLROnPlateau parameters (used when LR_SCHEDULER = 'plateau')
    PLATEAU_FACTOR = 0.5  # Factor to reduce LR by (new_lr = lr * factor)
    PLATEAU_PATIENCE = 20  # Epochs to wait before reducing LR
    PLATEAU_MIN_LR = 1e-7  # Minimum learning rate
    PLATEAU_THRESHOLD = 1e-4  # Threshold for measuring improvement
    PLATEAU_COOLDOWN = 5  # Epochs to wait after LR reduction before resuming

    # CosineAnnealingWarmRestarts parameters (used when LR_SCHEDULER = 'cosine')
    COSINE_ETA_MIN = 1e-7  # Minimum learning rate
    COSINE_NUM_CYCLES = 2  # Number of cosine cycles (restarts from high LR)
    COSINE_FINAL_DWELL = 5  # Epochs to stay at minimum LR at the end

    # -----------------------------------------------------------------------------
    # File Paths
    # -----------------------------------------------------------------------------
    BEST_MODEL_SAVE_PATH = "best_model_driven"
    FINAL_MODEL_SAVE_PATH = "final_model_driven"
    TRAINING_HISTORY_PATH = "training_history"

    # -----------------------------------------------------------------------------
    # Checkpointing and History
    # -----------------------------------------------------------------------------
    # Save trajectory snapshots every N epochs (set to 0 to disable)
    CHECKPOINT_INTERVAL = 10

    # Whether to save control signal with each snapshot (increases file size)
    SAVE_CONTROL_SIGNAL = True
    return (
        HIDDEN_SIZE,
        INPUT_SIZE,
        MORSE_PARAMS,
        NUM_PERIODS,
        OUTPUT_SIZE,
        SEED,
        SimpleFNN,
        T_PERIOD,
        action_angle_transform,
        np,
        odeint_candy_rozmus_forced_jit,
        plt,
        random,
        torch,
    )


@app.cell
def _(
    HIDDEN_SIZE,
    INPUT_SIZE,
    MORSE_PARAMS,
    NUM_PERIODS,
    OUTPUT_SIZE,
    SEED: "Optional[int]",
    SimpleFNN,
    T_PERIOD,
    np,
    random,
    torch,
):
    """
    Main training loop with timing, best model tracking, and progress reporting.

    This function:
    1. Sets up reproducibility (seeds, deterministic mode)
    2. Loads target distribution and creates time grid
    3. Initializes neural network and optimizer
    4. Runs training loop with:
    - Per-epoch timing and ETA estimation
    - Best model tracking and saving
    - Periodic progress reporting
    5. Saves final model with comprehensive metadata
    """
    print("=" * 70)
    print("Raman Spectroscopy Neural Network Optimization")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # Initialize Random Seeds for Reproducibility
    # -------------------------------------------------------------------------
    if SEED is None:
        seed = np.random.randint(0, 2**30 - 1)
    else:
        seed = SEED

    print(f"\n[Setup] Random seed: {seed}")

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    # Set default precision to float64 for numerical stability
    torch.set_default_dtype(torch.float64)

    # -------------------------------------------------------------------------
    # Load Target Distribution


    steps_per_period = 400
    print(f"[Setup] Target distribution: {steps_per_period} points in 2D phase space")

    # Define cutoff time (time when the forcing turns off)
    NUM_CUTOFF = 0  # 3 period duration
    cutoff_index = (NUM_PERIODS - 1) * steps_per_period
    cutoff_time = NUM_CUTOFF * T_PERIOD
    # -------------------------------------------------------------------------
    # Create Time Grid
    # -------------------------------------------------------------------------
    dt = T_PERIOD / steps_per_period
    total_steps = NUM_PERIODS * steps_per_period + 1

    t_eval = np.arange(total_steps, dtype=np.float64) * dt
    t_tensor = torch.from_numpy(t_eval).double()

    print(f"\n[Simulation Parameters]")
    print(f"  Period duration:     {T_PERIOD:.4f}")
    print(f"  Number of periods:   {NUM_PERIODS}")
    print(f"  Steps per period:    {steps_per_period}")
    print(f"  Time step (dt):      {dt:.6f}")
    print(f"  Total time points:   {total_steps}")
    print(f"  Control cutoff time: {cutoff_time:.4f} (index {cutoff_index})")
    print(f"  -> Drive ON:  t in [0, {cutoff_time:.1f})")
    print(f"  -> Drive OFF: t in [{cutoff_time:.1f}, {t_eval[-1]:.1f}]")

    # -------------------------------------------------------------------------
    # Initialize Neural Network
    # -------------------------------------------------------------------------
    print(f"\n[Network Architecture]")
    print(f"  Input size:  {INPUT_SIZE}")
    print(f"  Hidden size: {HIDDEN_SIZE}")
    print(f"  Output size: {OUTPUT_SIZE}")
    print(f"  Activation:  sin()")

    net = SimpleFNN(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    output_size=OUTPUT_SIZE,
    cutoff_time=cutoff_time,
    omega=MORSE_PARAMS.Omega,
    )
    net = net.double()
    return net, steps_per_period, t_tensor


@app.cell
def _(
    MORSE_PARAMS,
    net,
    odeint_candy_rozmus_forced_jit,
    steps_per_period,
    t_tensor,
    torch,
):
    # Initial state: [momentum, position]
    # Starting with positive momentum, at equilibrium position
    def simulate(INITIAL_STATE):
        init_tensor = torch.tensor(INITIAL_STATE)
        with torch.no_grad():
            sol = odeint_candy_rozmus_forced_jit(net, init_tensor, t_tensor, MORSE_PARAMS)
            final_values = sol[steps_per_period:][::steps_per_period].clone()
        del sol
        del init_tensor
        torch.cuda.empty_cache()
        return final_values  # safe even if CPU-only

    return (simulate,)


@app.cell
def _(MORSE_PARAMS, action_angle_transform, simulate):
    for INITIAL_STATE_2 in [[0.0, 2.2]]:
        final_values_2 = simulate(INITIAL_STATE_2)
        action_angle_coordinates = action_angle_transform(final_values_2, MORSE_PARAMS).detach().numpy()

    return (action_angle_coordinates,)


@app.cell
def _(action_angle_coordinates, np, plt):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.tight_layout(pad=3.5)
    ax_a = axes[0]
    ax_b = axes[1]
    colors = ['tab:green', 'tab:red', 'tab:brown', 'y', 'y', 'g']
    color_index = -1
    # --- a) Morse potenti


    ax_b.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
    ax_a.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
    ax_a.set_xlabel('$q$', fontsize=18)
    ax_a.set_ylabel('$p$', fontsize=18)
    ax_a.tick_params(axis='both', labelsize=14)
    ax_a.set_title('a)', loc='left', fontsize=14, fontweight='bold')
    ax_b.set_xlabel('Angle', fontsize=18)
    ax_b.set_ylabel('Action', fontsize=18)
    ax_b.tick_params(axis='both', labelsize=14)
    ax_b.set_title('b)', loc='left', fontsize=14, fontweight='bold')
    ax_b.set_xlim([-4.8,-4.2])
    ax_b.set_ylim([14.2,14.3])
    plt.show()
    return color_index, colors


@app.cell
def _(action_angle_coordinates, color_index, colors, np, plt):
    plt.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
    plt.xlim([-4.6, -4.2])
    plt.ylim(14.1, 14.3)
    plt.show()
    return


@app.cell
def _(action_angle_coordinates, color_index, colors, np, plt):
    fig2, ax_c =  plt.subplots(1, 1, figsize=(6, 5))
    ax_c.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
    ax_c.set_xlabel('Angle', fontsize=18)
    ax_c.set_ylabel('Action', fontsize=18)
    ax_c.tick_params(axis='both', labelsize=14)

    # --- 4 trajectory insets inside c) ---
    from matplotlib.collections import LineCollection
    import matplotlib as mpl

    inset_positions = [
        [0.2, 0.62, 0.27, 0.34],  # top-left
        [0.71, 0.64, 0.27, 0.34],  # top-right
        [0.14, 0.04, 0.27, 0.44],  # bottom-left
        [0.73, 0.2, 0.27, 0.34],  # bottom-right
    ]

    for pos in inset_positions:
        ax_ins = ax_c.inset_axes(pos)
        ax_ins.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
        ax_ins.set_xlim([-2, -4])
        ax_ins.set_ylim(14, 14.05)
        #ax_ins.autoscale()
        #ax_ins.axis('off')
        #ax_ins.set_title(f'epoch {history["epochs"][index]}', fontsize=7)
        #ax_ins.tick_params
        ax_ins.patch.set_alpha(0.85)

        # draw a line from the red dot on the loss curve to the inset
        epoch_x = -4
        loss_y = 14
        ax_c.annotate('', xy=(epoch_x, loss_y),
                      xytext=(pos[0]+0.5*pos[2], pos[1]+0.5*pos[3]),
                      textcoords=ax_c.transAxes,
                      xycoords=ax_c.transData,
                      arrowprops=dict(arrowstyle='<-', color='red', lw=0.8, linestyle='-'))
    plt.show()
    return


@app.cell
def _(action_angle_coordinates, color_index, colors, np, plt):
    def try_plot():
        fig2, ax_c = plt.subplots(1, 1, figsize=(6, 5))
        ax_c.plot(
            np.array(action_angle_coordinates)[:, 1],
            np.array(action_angle_coordinates)[:, 0],
            '.', c=colors[color_index]
        )
        ax_c.set_xlabel('Angle', fontsize=18)
        ax_c.set_ylabel('Action', fontsize=18)
        ax_c.tick_params(axis='both', labelsize=14)

        inset_configs = [
            {"pos": [0.08, 0.05, 0.22, 0.28], "xlim": (-4.87, -4.65), "ylim": (13.81, 13.85)},  # top-left
            {"pos": [0.38, 0.05, 0.22, 0.28], "xlim": (-4,  -2.4),  "ylim": (14.015, 14.025)},  # top-center
            {"pos": [0.08, 0.65, 0.22, 0.28], "xlim": (-4.98, -4.92), "ylim": (13.94, 13.99)},  # bottom-left
            {"pos": [0.38, 0.68, 0.22, 0.28], "xlim": (-4.6,  -4.3),  "ylim": (14.12, 14.25)},  # bottom-center
        ]

        for cfg in inset_configs:
            pos, xlim, ylim = cfg["pos"], cfg["xlim"], cfg["ylim"]

            ax_ins = ax_c.inset_axes(pos)
            ax_ins.plot(
                np.array(action_angle_coordinates)[:, 1],
                np.array(action_angle_coordinates)[:, 0],
                '.', c=colors[color_index], markersize=2
            )
            ax_ins.set_xlim(*xlim)
            ax_ins.set_ylim(*ylim)
            ax_ins.tick_params(labelsize=5)
            ax_ins.patch.set_alpha(0.85)

            data_cx = (xlim[0] + xlim[1]) / 2
            data_cy = (ylim[0] + ylim[1]) / 2
            inset_cx = pos[0] + 0.5 * pos[2]
            inset_cy = pos[1] + 0.5 * pos[3]

            ax_c.annotate(
                '',
                xy=(data_cx, data_cy),
                xycoords='data',
                xytext=(inset_cx, inset_cy),
                textcoords=ax_c.transAxes,
                arrowprops=dict(arrowstyle='<-', color='red', lw=0.8)
            )

        plt.tight_layout()
        plt.show()


    try_plot()
    return


@app.cell
def _(action_angle_coordinates, colors, np, plt):
    def try_plot2():
        fig2, ax_c = plt.subplots(1, 1, figsize=(6, 5))
        ax_c.plot(
            np.array(action_angle_coordinates)[:, 1]+2*np.pi,
            np.array(action_angle_coordinates)[:, 0],
            '.', c='tab:blue'
        )
        ax_c.set_xlabel('Angle(rad)', fontsize=18)
        ax_c.set_ylabel(r'Action($\hbar$)', fontsize=18)
        ax_c.tick_params(axis='both', labelsize=14)
        inset_configs = [
            {"pos": [0.76, 0.09, 0.22, 0.28], "xlim": (-1.6, -1.44), "ylim": (13.819, 13.84)},  # top-left,
            # {"pos": [0.06, 0.09, 0.22, 0.28], "xlim": (-5., -4.9), "ylim": (13.95, 14.02)},  # top-left
            {"pos": [0.38, 0.05, 0.22, 0.28], "xlim": (-3.6,  -2.7),  "ylim": (14.016, 14.025)},  # top-center
            #{"pos": [0.78, 0.65, 0.22, 0.28], "xlim": (-.6, .2), "ylim": (14.25, 14.3)},  # bottom-left
            {"pos": [0.03, 0.5, 0.22, 0.28], "xlim": (-4.6, -4.56), "ylim": (14.145, 14.19)},  # bottom-left
            {"pos": [0.38, 0.68, 0.22, 0.28], "xlim": (-4.54,  -4.5),  "ylim": (14.22, 14.24)},  # bottom-center
        ]
        color_index = -1
        print(color_index)
        for cfg in inset_configs:
            color_index += 1
            print(color_index)
            pos, xlim, ylim = cfg["pos"], cfg["xlim"], cfg["ylim"]

            ax_ins = ax_c.inset_axes(pos)
            ax_ins.plot(
                np.array(action_angle_coordinates)[:, 1],
                np.array(action_angle_coordinates)[:, 0],
                '.', c=colors[color_index], markersize=2
            )
            ax_ins.set_xlim(*xlim)
            ax_ins.set_ylim(*ylim)
            ax_ins.tick_params(labelsize=5)
            ax_ins.patch.set_alpha(0.85)
            ax_ins.axis('off')

            data_cx = (xlim[0] + xlim[1]) / 2
            data_cy = (ylim[0] + ylim[1]) / 2
            inset_cx = pos[0] + 0.5 * pos[2]
            inset_cy = pos[1] + 0.5 * pos[3]

            ax_c.annotate(
                '',
                xy=(data_cx+2*np.pi, data_cy),
                xycoords='data',
                xytext=(inset_cx, inset_cy),
                textcoords=ax_c.transAxes,
                arrowprops=dict(arrowstyle='<-', color='gray', lw=0.8)
            )

        plt.tight_layout()
        #plt.show()
        plt.savefig('try_20.svg')
    try_plot2()
    return


@app.cell
def _(action_angle_coordinates, colors, np, plt):
    from matplotlib.patches import Ellipse

    def try_plot3():
        fig2, ax_c = plt.subplots(1, 1, figsize=(6, 5))
        ax_c.plot(
            np.array(action_angle_coordinates)[:, 1],
            np.array(action_angle_coordinates)[:, 0],
            '.', c=colors[1]
        )
        ax_c.set_xlabel('Angle', fontsize=18)
        ax_c.set_ylabel('Action', fontsize=18)
        ax_c.tick_params(axis='both', labelsize=14)

        inset_configs = [
            {"pos": [0.76, 0.09, 0.22, 0.28], "xlim": (-1.6,  -1.44), "ylim": (13.819, 13.84)},
            {"pos": [0.06, 0.09, 0.22, 0.28], "xlim": (-5.0,  -4.9),  "ylim": (13.95,  14.02)},
            {"pos": [0.38, 0.05, 0.22, 0.28], "xlim": (-3.6,  -2.7),  "ylim": (14.016, 14.025)},
            {"pos": [0.78, 0.65, 0.22, 0.28], "xlim": (-0.6,   0.2),  "ylim": (14.25,  14.3)},
            {"pos": [0.03, 0.5,  0.22, 0.28], "xlim": (-4.6,  -4.56), "ylim": (14.145, 14.19)},
            {"pos": [0.38, 0.68, 0.22, 0.28], "xlim": (-4.54, -4.5),  "ylim": (14.22,  14.24)},
        ]

        color_index = -1
        for cfg in inset_configs:
            color_index += 1
            pos, xlim, ylim = cfg["pos"], cfg["xlim"], cfg["ylim"]
            c = colors[color_index]

            data_cx = (xlim[0] + xlim[1]) / 2
            data_cy = (ylim[0] + ylim[1]) / 2

            # Ellipse on main plot only
            ell_w = (xlim[1] - xlim[0]) * 2.0
            ell_h = (ylim[1] - ylim[0]) * .1
            ellipse = Ellipse(
                xy=(data_cx, data_cy),
                width=ell_w, height=ell_h,
                edgecolor=c, facecolor='none', lw=1.2,
                transform=ax_c.transData, zorder=5
            )
            ax_c.add_patch(ellipse)

            # Inset
            ax_ins = ax_c.inset_axes(pos)
            ax_ins.plot(
                np.array(action_angle_coordinates)[:, 1],
                np.array(action_angle_coordinates)[:, 0],
                '.', c=c, markersize=2
            )
            ax_ins.set_xlim(*xlim)
            ax_ins.set_ylim(*ylim)
            ax_ins.tick_params(labelsize=5)
            ax_ins.patch.set_alpha(0.85)
            ax_ins.axis('off')

            # Arrow from inset centre to ellipse on main plot
            inset_cx = pos[0] + 0.5 * pos[2]
            inset_cy = pos[1] + 0.5 * pos[3]
            ax_c.annotate(
                '',
                xy=(data_cx, data_cy),
                xycoords='data',
                xytext=(inset_cx, inset_cy),
                textcoords=ax_c.transAxes,
                arrowprops=dict(arrowstyle='<-', color=c, lw=0.8)
            )

        plt.tight_layout()
        plt.show()

    try_plot3()
    return


@app.cell
def _():
    814.0+ (0.5/7)*(-2.5+3.9)
    return


@app.cell
def _(action_angle_coordinates, color_index, colors, np, plt):
    plt.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
    plt.xlim([-4.6, -4.5])
    plt.ylim(14.145, 14.19)
    plt.show()
    return


@app.cell
def _(action_angle_coordinates, color_index, colors, np, plt):
    plt.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
    plt.xlim([-2, -4])
    plt.ylim(14, 14.05)
    plt.show()
    return


@app.cell
def _(action_angle_coordinates, color_index, colors, np, plt):
    plt.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
    plt.xlim([-5.0, -4.9])
    plt.ylim(13.9, 14.05)
    plt.show()
    return


@app.cell
def _(action_angle_coordinates, color_index, colors, np, plt):
    plt.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', c = colors[color_index])
    plt.xlim([-6, -7])
    plt.ylim(14.25, 14.3)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
