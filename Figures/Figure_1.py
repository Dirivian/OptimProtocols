import marimo

__generated_with = "0.19.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import torch
    import numpy as np
    import random
    import os
    import time
    from typing import Optional
    import sys
    from pathlib import Path
    import glob
    import matplotlib.pyplot as plt

    return Path, np, plt, sys, torch


@app.cell
def _(Path, sys):
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.append(str(ROOT / "src" / "undriven_morse"))
    DATA = ROOT / "data" / "undriven_morse"
    return (DATA,)


@app.cell
def _():
    # Import utilities from companion module
    from raman_utils import (
        # Physical parameters
        MorseParameters,
        DEFAULT_PARAMS,
        # Neural network
        SimpleFNN,
        # Integration
        odeint_verlet,
       # odeint_candy_rozmus_forced_jit,
        #transform
        #action_angle_transform,
        # Period of driven Morse oscillator
        #morse_period,
        # Loss functions
        #emd_loss,
        sliced_wasserstein_loss,
        #sinkhorn_loss,
        # Model I/O
        save_model_with_metadata,
        # Training history
        TrainingSnapshot,
        save_training_history,
        # Utilities
        safe_cuda_empty_cache,
        create_time_grid,
        format_time
    )

    return MorseParameters, SimpleFNN, odeint_verlet, sliced_wasserstein_loss


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # a)
    """)
    return


@app.cell
def _(MorseParameters, np, plt):
    from scipy.integrate import solve_ivp
    alpha = MorseParameters.alpha
    D = MorseParameters.D
    mu = MorseParameters.mu
    x_eq = 0.0

    def V(x):
        return D * (1 - np.exp(-alpha * (x - x_eq))) ** 2

    def F(x):
        return -2 * D * alpha * (1 - np.exp(-alpha * (x - x_eq))) * np.exp(-alpha * (x - x_eq))

    def morse_dynamics(t, y):
        q, p = y
        dqdt = p / mu
        dpdt = F(q)
        return [dqdt, dpdt]
    x = np.linspace(-1.2, 4, 500)
    plt.figure(figsize=(8, 5))
    plt.plot(x, V(x), c='tab:grey', label='Morse potential $V(x)$')
    q0, p0 = (0.0, 8.0)
    y0 = [q0, p0]
    t_span = (0, 10050)
    t_eval = np.linspace(*t_span, 5000)
    sol = solve_ivp(morse_dynamics, t_span, y0, t_eval=t_eval, rtol=1e-08, atol=1e-08)
    E = 0.5 * sol.y[1] ** 2 / mu + V(sol.y[0])
    plt.plot(sol.y[0], E, 'k', lw=2, label='Classical trajectory energy')
    q0, p0 = (3.0, 0.0)
    y0 = [q0, p0]
    t_span = (0, 10050)
    t_eval = np.linspace(*t_span, 5000)
    sol = solve_ivp(morse_dynamics, t_span, y0, t_eval=t_eval, rtol=1e-08, atol=1e-08)
    E = 0.5 * sol.y[1] ** 2 / mu + V(sol.y[0])
    plt.plot(sol.y[0], E, c='tab:blue', lw=2, label='Classical trajectory energy')
    y_force = np.linspace(0.019, 0.163, 400)
    y_center = V(1.9) + 0.015
    x_force = 0.05 * np.sin(10 * np.pi * (y_force - y_force[0]) / (y_force[-1] - y_force[0]))
    plt.plot(x_force, y_force, color='tab:orange', lw=2.0)
    x_start, y_start = (0.0, y_center - 0.032)
    dx, dy = (0.0, 0.05)
    plt.arrow(x_start, y_start, dx, dy, color='tab:orange', lw=2, head_width=0.05, head_length=0.01, length_includes_head=True)
    plt.text(x_start + 0.15, y_start - 0.05, '$f(t)$', fontsize=16, color='tab:orange')
    plt.xlabel('$q$', fontsize=17)
    plt.ylabel('Morse Potential', fontsize=17)
    plt.tick_params(axis='both', labelsize=14)
    plt.ylim(0, D * 1.4)
    plt.xlim(-1, 4)
    plt.savefig('morse.svg', dpi=700)
    plt.show()
    return D, alpha, mu, solve_ivp, x_eq


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # b)
    """)
    return


@app.cell
def _(mu):
    mu
    return


@app.cell
def _(D, np):
    #from scipy.integrate import solve_ivp

    ϵ = 0.00165
    α = 1.1741
    #D = 0.22509
    Ω = 0.01807
    μ = 1744.8
    rebc = 1.7329

    def morse_de(t, x):
        return np.array([α*2*D*(np.exp(-2*α*x[1])-np.exp(-α*x[1])) +ϵ*np.cos(Ω*t) , x[0]/μ])
    def undrivenmorse_de(t, x):
        return np.array([α*2*D*(np.exp(-2*α*x[1])-np.exp(-α*x[1])) , x[0]/μ])

    tspace = np.linspace(0, 2*np.pi/Ω, 1000)
    return α, μ


@app.cell
def _(D, np, α, μ):
    def morse_force_1(q):
        return 2 * α * D * (np.exp(-2 * α * q) - np.exp(-α * q))
    w1_1 = 1.0 / (2 - 2 ** (1 / 3))
    # 4th-order Yoshida symplectic coefficients
    w0_1 = 1.0 - 2 * w1_1

    def symplectic_yoshida4_1(p0, q0, dt, nsteps):
    # -----------------------------
    # 4th-order symplectic integrator
        p = np.zeros(nsteps)
        q = np.zeros(nsteps)
        t = np.zeros(nsteps)
        p[0] = p0
        q[0] = q0
        for i in range(nsteps - 1):
            for w in [w1_1, w0_1, w1_1]:
                q_half = q[i] + 0.5 * w * dt * p[i] / μ
                p[i] = p[i] + w * dt * morse_force_1(q_half)
                q[i] = q_half + 0.5 * w * dt * p[i] / μ
            t[i + 1] = t[i] + dt
            q[i + 1] = q[i]  # half-step position update
            p[i + 1] = p[i]
        return (t, q, p)  # full-step momentum update


    return (symplectic_yoshida4_1,)


@app.function
def put_colored_wasserstein_label(ax, x_axes, y_axes, fontsize=18):
    """
    Place W(gamma_1, gamma_2) at axes coords (x_axes, y_axes),
    coloring gamma_1 black, gamma_2 'tab:blue', and other text 'tab:green'.
    Uses separate ax.text fragments and measures extents to align them.
    """
    fig = ax.figure

    def place_fragment(s, x, color):
        txt = ax.text(x, y_axes, s, transform=ax.transAxes, fontsize=fontsize, color=color, va='center', ha='left')
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = txt.get_window_extent(renderer=renderer)
        ax_bbox = ax.get_window_extent(renderer=renderer)
        return bbox.width / ax_bbox.width
    x = x_axes
    x = x + place_fragment('$W($', x, 'tab:green')
    x = x + place_fragment('$\\gamma_1$', x, 'k')
    x = x + place_fragment('$,$', x, 'tab:green')
    x = x + place_fragment('$\\,$', x, 'tab:green')
    x = x + place_fragment('$\\gamma_2$', x, 'tab:blue')
    place_fragment('$)$', x, 'tab:green')


@app.cell
def _(plt, symplectic_yoshida4_1):
    t_final_4 = 20000  #10*2*np.pi/Ω
    nsteps_4 = 1000000
    dt_4 = t_final_4 / (nsteps_4 - 1)
    q0_4 = 3.0  # -.45903
    p0_4 = 0.0
    t_4, q_3, p_3 = symplectic_yoshida4_1(p0_4, q0_4, dt_4, nsteps_4)

    idx = [0, 20000, 30000, 33000, 34500, 36000, 40000, 49000]
    plt.plot(p_3, q_3)
    plt.plot(p_3[idx], q_3[idx], 'o')

    t_final_5 = 20000  #10*2*np.pi/Ω
    nsteps_5 = 1000000
    dt_5 = t_final_5 / (nsteps_5 - 1)
    q0_5 = 0.0  # -.45903
    p0_5 = 8.0
    t_5, q_8, p_8 = symplectic_yoshida4_1(p0_5, q0_5, dt_5, nsteps_5)

    idx_1 = [0, 7500, 10000, 20000, 30000, 31300, 33000, 40000]
    plt.plot(p_8, q_8)
    plt.plot(p_8[idx_1], q_8[idx_1], 'o')
    plt.xlabel('p')
    plt.ylabel('q')
    plt.show()
    return p_3, p_8, q_3, q_8


@app.cell
def _(np, p_3, p_8, plt, q_3, q_8, symplectic_yoshida4_1):
    q0_6 = 2.5  # -.45903
    p0_6 = 0.0
    t_final_6 = 3000  #10*2*np.pi/Ω
    nsteps_6 = 20000
    dt_6 = t_final_6 / (nsteps_6 - 1)
    for q0_6 in np.linspace(0.2, 3.4, 7):
        t_6, q_7, p_7 = symplectic_yoshida4_1(p0_6, q0_6, dt_6, nsteps_6)
        plt.plot(p_7, q_7, c='tab:grey')
    idx1_1 = [40000, 7500, 10000, 30000, 31300, 33000, 0, 20000]
    idx2 = [0, 20000, 30000, 33000, 34500, 36000, 40000, 49000]
    og_color = 'k'
    plt.plot(p_8, q_8, color=og_color)
    plt.plot(p_8[idx1_1], q_8[idx1_1], 'o', c=og_color)
    k1_1 = 0
    k2_1 = 0
    for i in range(8):
        k1_1 = idx1_1[i]
        k2_1 = idx2[i]
        plt.plot([p_8[k1_1], p_3[k2_1]], [q_8[k1_1], q_3[k2_1]], '--', color='tab:green')
    ng_color = 'tab:blue'
    plt.plot(p_3, q_3, color=ng_color)
    plt.plot(p_3[idx2], q_3[idx2], 'o', color=ng_color)
    plt.xlabel('$p$', fontsize=18)
    plt.ylabel('$q$', fontsize=18)
    text = '$\\mathcal{W}($\\mathdefault{\\color{black}\\gamma_1}, \\mathdefault{\\color{blue}\\gamma_2}$)$'
    ax = plt.gca()
    put_colored_wasserstein_label(ax, x_axes=0.62, y_axes=0.85, fontsize=18)
    ax.tick_params(axis='both', labelsize=14)
    plt.xlabel('$p$', fontsize=18)
    plt.ylabel('$q$', fontsize=18)
    plt.savefig('pq.svg', dpi=700)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # c)
    """)
    return


@app.cell
def _(DATA, SimpleFNN, sys, torch):
    ckpt= torch.load(DATA / 'best_model_undriven.pt', weights_only = 0)

    cfg = ckpt["model_config"]
    net = SimpleFNN(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        output_size=cfg["output_size"],
        cutoff_time = cfg["cutoff_time"],
        omega=cfg["omega"],
    ).double()  # must be float64 BEFORE loading: weights are stored in float64

    # 5. Load weights
    net.load_state_dict(ckpt["model_state_dict"])
    return (net,)


@app.cell
def _(torch):
    _KEYS = ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")


    def _state_dict(net):
        """Accept an nn.Module, a state dict, a checkpoint dict, or a file path."""
        if isinstance(net, str):
            # weights_only=False is needed for old whole-module pickles; for those, a class named
            # SimpleFNN must be importable in __main__ (e.g. `from score_fig6_protocols import SimpleFNN`).
            net = torch.load(net, weights_only=False, map_location="cpu")
        if hasattr(net, "state_dict"):
            net = net.state_dict()
        if "model_state_dict" in net:
            net = net["model_state_dict"]
        if "fc1_weights" in net:                      # saved_tensors.pth style
            net = {"fc1.weight": net["fc1_weights"], "fc1.bias": net["fc1_bias"],
                   "fc2.weight": net["fc2_weights"], "fc2.bias": net["fc2_bias"]}
        return {k: torch.as_tensor(net[k]).detach().double().reshape(-1) for k in _KEYS}


    def _fmt(x, digits):
        """Plain decimals for ordinary magnitudes, scientific notation for very small/large ones."""
        if x == 0:
            return "0"
        if 1e-3 <= abs(x) < 1e4:
            return f"{x:.{digits}f}"
        m, e = f"{x:.{digits}e}".split("e")
        return rf"{m}\times10^{{{int(e)}}}"

    def net_to_latex(net, digits=4, freq_scale=1.0, amp_scale=1.0, sort="amplitude",
                     drop_below=None, freq_unit=None, amp_unit=None,
                     caption=None, label=None, longtable=None, path=None):
        """
        Return (and optionally write) a LaTeX table of mode amplitudes, frequencies and phases.

        digits      decimals shown
        freq_scale  multiply frequencies by this (unit conversion); phases are unchanged
        amp_scale   multiply amplitudes and the offset by this
        sort        "amplitude" (largest |a_k| first), "frequency", or None (network order)
        drop_below  omit modes with |a_k| (after scaling) below this value; the count is noted
        longtable   use longtable (default: automatically for more than 25 modes)
        path        if given, also write the table to this file
        """
        sd = _state_dict(net)
        w = sd["fc1.weight"] * freq_scale
        phi = sd["fc1.bias"]
        a = sd["fc2.weight"] * amp_scale
        b = float(sd["fc2.bias"][0]) * amp_scale

        idx = list(range(len(a)))
        if sort == "amplitude":
            idx.sort(key=lambda k: -abs(float(a[k])))
        elif sort == "frequency":
            idx.sort(key=lambda k: float(w[k]))
        dropped = 0
        if drop_below is not None:
            kept = [k for k in idx if abs(float(a[k])) >= drop_below]
            dropped = len(idx) - len(kept)
            idx = kept

        if longtable is None:
            longtable = len(idx) > 25
        a_head = r"$a_k$" + (f" ({amp_unit})" if amp_unit else "")
        w_head = r"$\omega_k$" + (f" ({freq_unit})" if freq_unit else "")
        header = rf"$k$ & {a_head} & {w_head} & $\phi_k$ (rad) \\"
        rows = [rf"{n} & {_fmt(float(a[k]), digits)} & {_fmt(float(w[k]), digits)} & "
                rf"{_fmt(float(phi[k]), digits)} \\" for n, k in enumerate(idx, start=1)]
        note = rf"\multicolumn{{4}}{{l}}{{Offset $b = {_fmt(b, digits)}$"
        note += (f" {amp_unit}" if amp_unit else "")
        note += (rf"; {dropped} modes with $|a_k| < {_fmt(drop_below, 1)}$ omitted" if dropped else "")
        note += r"} \\"

        if longtable:
            lines = [r"\begin{longtable}{rrrr}"]
            if caption:
                lines.append(rf"\caption{{{caption}}}" + (rf"\label{{{label}}}" if label else "") + r" \\")
            lines += [r"\hline", header, r"\hline", r"\endfirsthead",
                      r"\hline", header, r"\hline", r"\endhead",
                      r"\hline", r"\endfoot"]
            lines += rows + [r"\hline", note, r"\end{longtable}"]
        else:
            lines = [r"\begin{table}[htbp]", r"\centering"]
            if caption:
                lines.append(rf"\caption{{{caption}}}")
            if label:
                lines.append(rf"\label{{{label}}}")
            lines += [r"\begin{tabular}{rrrr}", r"\hline", header, r"\hline"]
            lines += rows + [r"\hline", note, r"\end{tabular}", r"\end{table}"]

        tex = "\n".join(lines) + "\n"
        if path:
            with open(path, "w") as f:
                f.write(tex)
        return tex

    return (net_to_latex,)


@app.cell
def _(MorseParameters, net, net_to_latex):
    print(net_to_latex(net, amp_scale= MorseParameters.epsilon))
    return


@app.cell
def _(MorseParameters):
    print(MorseParameters.epsilon)
    return


@app.cell
def _(MorseParameters, np, odeint_verlet, torch):
    initial_state = [8.0, 0.0]
    omega = MorseParameters.Omega
    t_eval2 = np.arange(10001) * 0.001 * 4 * np.pi / omega
    n_points = 30000

    inputs = torch.linspace(t_eval2[-100], t_eval2[-1], n_points).unsqueeze(1).repeat(1, 1)
    t_tensor = torch.from_numpy(t_eval2).float()
    print(len(t_tensor))
    init_tensor = torch.tensor(initial_state)

    def simulate(net):# -----------------------------------------------------------------
    # Forward pass: Integrate dynamics under forcing
    # -----------------------------------------------------------------

        net = net.double()
        with torch.no_grad():
            t_tensor = torch.from_numpy(t_eval2).double()
            sol = odeint_verlet(net, init_tensor, t_tensor, MorseParameters)

            final_values = sol

        del sol
        del t_tensor
        torch.cuda.empty_cache()  # safe even if CPU-only
        return final_values

    return omega, simulate, t_eval2, t_tensor


@app.cell
def _(odeint_verlet):
    help(odeint_verlet)
    return


@app.cell
def _(odeint_verlet):
    import inspect

    print(inspect.getsource(odeint_verlet))
    return


@app.cell
def _(net):
    net(0.0)
    return


@app.cell
def _(DATA, net, omega, plt, simulate, sys, torch):

    net.omega = omega
    #net.cutoff_time = net.threshold_time
    final_values = simulate(net)

    desired_dist = torch.load(DATA / 'desired_dist_undriven.pt')
    plt.plot(desired_dist.detach()[:, 0], desired_dist.detach()[:, 1], '-', c='tab:blue')
    plt.plot(final_values.detach().numpy()[::2, 0], final_values.detach().numpy()[::2, 1], '--', c='tab:orange')
    plt.xlabel('$p$', fontsize=18)
    plt.ylabel('$q$', fontsize=18)
    #plt.savefig('min_sol.svg')
    return desired_dist, final_values


@app.cell
def _(sol_np):
    len(sol_np)
    return


@app.cell
def _(desired_dist, final_values, np, plt):
    sol_np = final_values.detach().numpy()[::1]
    p = sol_np[:, 0]
    q = sol_np[:, 1]
    t_idx = np.linspace(0, 1, len(sol_np))
    plt.plot(desired_dist.detach()[:, 0], desired_dist.detach()[:, 1], '-', c='tab:blue')
    plt.scatter(p, q, c=t_idx, cmap='viridis', marker='.', s=20, linewidths=2)
    plt.colorbar(label='Time index')
    plt.show()
    return p, q, sol_np


@app.cell
def _(desired_dist, np, p, plt, q, sol_np, t_eval2):
    from matplotlib.collections import LineCollection
    import matplotlib as mpl
    #sol_np_1 = sol_1.detach().numpy()[::10]
    t_np = t_eval2

    dash_idx = range(0, len(sol_np) - 1, 2)
    segments = [np.array([[p[i], q[i]], [p[i + 1], q[i + 1]]]) for i in dash_idx]
    t_seg = t_np[list(dash_idx)]
    norm = mpl.colors.Normalize(vmin=t_np.min(), vmax=t_np.max())
    for option in ['gist_ncar_r', 'coolwarm', 'hsv_r', 'Accent', 'Dark2', 'Spectral_r', 'gnuplot', 'Accent_r']:
        lc = LineCollection(segments, cmap=option, norm=norm)
        lc.set_array(t_seg)
        lc.set_linewidth(2)
        fig, ax2 = plt.subplots()
        ax2.plot(desired_dist.detach()[:, 0], desired_dist.detach()[:, 1], '-', c='tab:blue')
        ax2.add_collection(lc)
        plt.colorbar(lc, label='Time')
        ax2.tick_params(axis='both', labelsize=14)
        plt.xlabel('$p$', fontsize=18)
        plt.ylabel('$q$', fontsize=18)
        plt.title(option)
        plt.show()
    return LineCollection, mpl, t_np


@app.cell
def _(net, torch):
    net(torch.tensor([0.0]).double())
    return


@app.cell
def _(net, omega, t_tensor):
    values = [net(t.unsqueeze(0).double()).item() for t in omega*t_tensor]
    return (values,)


@app.cell
def _(net):
    net.threshold_time
    return


@app.cell
def _(plt, t_tensor, values):
    plt.plot(t_tensor[:9000], values[:9000], c = 'tab:orange')
    plt.ylabel(r"f(t)", fontsize=18)
    plt.xlabel(r"$t$", fontsize=18)
    plt.show()
    plt.savefig('f_t.svg')
    return


@app.cell
def _(plt, t_tensor, values):
    plt.plot(t_tensor[:], values[:], c = 'tab:orange')
    plt.ylabel(r"f(t)", fontsize=18)
    plt.xlabel(r"$t$", fontsize=18)
    plt.show()
    plt.savefig('f_t.svg')
    return


@app.cell
def _(desired_dist):
    len(desired_dist)
    return


@app.cell
def _(desired_dist, plt):
    plt.plot(desired_dist.detach().numpy()[:,0], desired_dist.detach().numpy()[:,1])
    return


@app.cell
def _(sliced_wasserstein_loss):
    help(sliced_wasserstein_loss)
    return


@app.cell
def _(desired_dist, final_values, sliced_wasserstein_loss):
    sliced_wasserstein_loss(desired_dist, final_values[-4000:], 1024)
    return


@app.cell
def _():


    from plot_training_history import (load_history,
        create_summary_figure,
        plot_loss_curve,
        plot_trajectory_evolution,
        plot_control_signal_evolution)

    return (
        create_summary_figure,
        load_history,
        plot_control_signal_evolution,
        plot_loss_curve,
        plot_trajectory_evolution,
    )


@app.cell
def _(DATA, load_history, sys):
    filepath = DATA / "training_history.pt"


    print(f"Loading training history from: {filepath}")
    history = load_history(filepath)
    print(f"  Epochs: {history['num_epochs']}")
    print(f"  Snapshots: {history['num_snapshots']}")
    return (history,)


@app.cell
def _(history):
    history
    return


@app.cell
def _(create_summary_figure, history):
    fig_summary = create_summary_figure(history)
    return


@app.cell
def _(history, plot_loss_curve, plt):
    fig_loss, ax3 = plt.subplots(figsize=(10, 6))
    plot_loss_curve(history, ax=ax3, show_lr=True)

    #fig_loss.savefig('loss_curve.png', dpi=150, bbox_inches='tight')
    return


@app.cell
def _(history, plot_trajectory_evolution, plt):
    fig_traj = plot_trajectory_evolution(history)
    plt.show()
    #fig_traj.savefig('trajectory_evolution.png', dpi=150, bbox_inches='tight')
    return


@app.cell
def _(history, plot_control_signal_evolution, plt):
    fig_ctrl = plot_control_signal_evolution(history)
    plt.show()
    fig_ctrl.savefig('control_evolution.png', dpi=150, bbox_inches='tight')
    return


@app.cell
def _(history):
    history['epochs']
    return


@app.cell
def _(history, plt):
    epoch_indices = [1, 20, 30, 40]
    plt.plot(history['loss_history_list'])
    plt.plot(history['epochs'][epoch_indices], history['snapshot_losses'][epoch_indices], 'ro')
    return (epoch_indices,)


@app.cell
def _(loss):
    loss
    return


@app.cell
def _(history, plt):
    plt.plot(history['lr_history_list'])
    return


@app.cell
def _(history):
    len(history['snapshot_time_grids'][-1])
    return


@app.cell
def _(history):
    len(history['snapshot_trajectories'][-1])
    return


@app.cell
def _(LineCollection, desired_dist, history, mpl, np, plt, t_np):
    index = 0
    def plot_index_traj(index):
        traj_0 = history['snapshot_trajectories'][index].detach().numpy()
        fig, ax_d = plt.subplots()
        p_sol = traj_0[:, 0]
        q_sol = traj_0[:, 1]
        t_p = history['snapshot_time_grids'][index].detach().numpy()
        dash_idx = range(0, len(traj_0) - 1, 2)
        segments = [np.array([[q_sol[i], p_sol[i]], [q_sol[i+1], p_sol[i+1]]]) for i in dash_idx]
        t_seg = t_p[list(dash_idx)]
        norm = mpl.colors.Normalize(vmin=t_np.min(), vmax=t_np.max())
        lc = LineCollection(segments, cmap='Dark2', norm=norm)
        lc.set_array(t_seg)
        lc.set_linewidth(2)
        ax_d.add_collection(lc)
        plt.colorbar(lc, ax=ax_d, label='Time')
        plt.plot(desired_dist.detach()[:, 1], desired_dist.detach()[:, 0], '--', c='tab:blue')
        #plt.plot(traj_0[:,0], traj_0[:, 1], 'r--')
        plt.show()
    plot_index_traj(-1)
    return


@app.cell
def _():
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    return (inset_axes,)


@app.cell
def _(final_values, plt):
    plt.plot(final_values[-4000:,0], final_values[-4000:,1])
    return


@app.cell
def _(final_values):
    len(final_values)
    return


@app.cell
def _(final_values, mu, t_np):
    mu*(final_values[2]-final_values[1])/t_np[1]
    return


@app.cell
def _(final_values):
    final_values
    return


@app.cell
def _(
    D,
    MorseParameters,
    alpha,
    desired_dist,
    epoch_indices,
    final_values,
    history,
    inset_axes,
    mu,
    np,
    p_3,
    p_8,
    plt,
    q_3,
    q_8,
    solve_ivp,
    symplectic_yoshida4_1,
    t_np,
    t_tensor,
    values,
    x_eq,
):
    def plot_everything():
        def V_comb(x):
            return D * (1 - np.exp(-alpha * (x - x_eq))) ** 2

        def F_comb(x):
            return -2 * D * alpha * (1 - np.exp(-alpha * (x - x_eq))) * np.exp(-alpha * (x - x_eq))

        def morse_dynamics_comb(t, y):
            q, p = y
            return [p / mu, F_comb(q)]

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.tight_layout(pad=3.5)

        # --- a) Morse potential ---
        ax_a = axes[0, 0]
        x = np.linspace(-1.2, 4, 500)
        ax_a.plot(x, V_comb(x), c='tab:grey', label='Morse potential $V(X)$')
        for (q0_a, p0_a), color in [((0.0, 8.0), 'k'), ((3.0, 0.0), 'tab:blue')]:
            sol_a = solve_ivp(morse_dynamics_comb, (0, 10050), [q0_a, p0_a],
                              t_eval=np.linspace(0, 10050, 5000), rtol=1e-8, atol=1e-8)
            E_a = 0.5 * sol_a.y[1] ** 2 / mu + V_comb(sol_a.y[0])
            ax_a.plot(sol_a.y[0], E_a, c=color, lw=2)
        y_force = np.linspace(0.019, 0.163, 400)
        x_force = 0.05 * np.sin(10 * np.pi * (y_force - y_force[0]) / (y_force[-1] - y_force[0]))
        ax_a.plot(x_force, y_force, color='tab:orange', lw=2.0)
        ax_a.arrow(0.0, V_comb(1.9) - 0.017, 0.0, 0.05,
                   color='tab:orange', lw=2, head_width=0.05, head_length=0.01, length_includes_head=True)
        ax_a.text(0.15, V_comb(1.9) - 0.067, '$f(t)$', fontsize=16, color='tab:orange')
        ax_a.set_xlabel('$X(a_0)$', fontsize=18)
        ax_a.set_ylabel('Morse Potential ($E_h$)', fontsize=17)
        ax_a.tick_params(axis='both', labelsize=14)
        ax_a.set_ylim(0, D * 1.4)
        ax_a.set_xlim(-1, 4)
        ax_a.set_title('a)', loc='left', fontsize=14, fontweight='bold')

        # --- b) Phase space ---
        ax_b = axes[0, 1]
        p0_b = 0.0
        for q0_b in np.linspace(0.2, 3.4, 7):
            _, q_bg, p_bg = symplectic_yoshida4_1(p0_b, q0_b, 3000 / 19999, 20000)
            ax_b.plot(q_bg, p_bg, c='tab:grey')
        idx_p8 = [40000, 7500, 10000, 30000, 31300, 33000, 0, 20000]
        idx_p3 = [0, 20000, 30000, 33000, 34500, 36000, 40000, 49000]
        ax_b.plot( q_8,p_8, color='k')
        ax_b.plot( q_8[idx_p8], p_8[idx_p8],'o', c='k')
        ax_b.plot( q_3, p_3, color='tab:blue')
        ax_b.plot( q_3[idx_p3],p_3[idx_p3], 'o', color='tab:blue')
        for i in range(8):
            ax_b.plot([q_8[idx_p8[i]], q_3[idx_p3[i]]], [p_8[idx_p8[i]], p_3[idx_p3[i]]], '--', color='tab:green')
        ax_b.set_xlabel('$X(a_0)$', fontsize=18)
        ax_b.set_ylabel(r'$P(\hbar/a_0)$', fontsize=18)
        ax_b.tick_params(axis='both', labelsize=14)
        ax_b.set_title('b)', loc='left', fontsize=14, fontweight='bold')

    # --- c) Loss curve ---
        ax_c = axes[1, 0]
        ax_c.plot(history['loss_history_list'], 'g')
        ax_c.plot(history['epochs'][epoch_indices], history['snapshot_losses'][epoch_indices], 'ro')
        ax_c.set_ylabel('Loss', fontsize=18)
        ax_c.set_xlabel('Epochs', fontsize=18)
        ax_c.tick_params(axis='both', labelsize=14)
        ax_c.set_title('c)', loc='left', fontsize=14, fontweight='bold')

        # --- 4 trajectory insets inside c) ---
        from matplotlib.collections import LineCollection
        import matplotlib as mpl

        inset_positions = [
            [0.2, 0.62, 0.27, 0.34],  # top-left
            [0.71, 0.64, 0.27, 0.34],  # top-right
            [0.14, 0.04, 0.27, 0.44],  # bottom-left
            [0.73, 0.2, 0.27, 0.34],  # bottom-right
        ]

        for pos, index in zip(inset_positions, epoch_indices):
            ax_ins = ax_c.inset_axes(pos)
            traj = history['snapshot_trajectories'][index].detach().numpy()
            p_sol = traj[:, 0]
            q_sol = traj[:, 1]
            t_p = history['snapshot_time_grids'][index].detach().numpy()
            dash_idx = range(0, len(traj) - 1, 2)
            segments = [np.array([[q_sol[i], p_sol[i]], [q_sol[i+1], p_sol[i+1]]]) for i in dash_idx]
            t_seg = t_p[list(dash_idx)]
            norm = mpl.colors.Normalize(vmin=t_np.min(), vmax=t_np.max())
            lc = LineCollection(segments, cmap='Dark2', norm=norm)
            lc.set_array(t_seg)
            lc.set_linewidth(1.5)
            ax_ins.add_collection(lc)
            #ax_ins.colorbar(lc,  label='Time')
            #plt.colorbar(lc, ax=ax_ins, label='Time')
            ax_ins.plot(desired_dist.detach()[:, 1], desired_dist.detach()[:, 0], '--', c='tab:blue', lw=1)
            ax_ins.autoscale()
            ax_ins.axis('off')
            #ax_ins.set_title(f'epoch {history["epochs"][index]}', fontsize=7)
            #ax_ins.tick_params(axis='both', labelsize=6)
            ax_ins.patch.set_alpha(0.85)

            # draw a line from the red dot on the loss curve to the inset
            epoch_x = history['epochs'][index]
            loss_y = history['snapshot_losses'][index]
            ax_c.annotate('', xy=(epoch_x, loss_y),
                          xytext=(pos[0]+0.5*pos[2], pos[1]+0.5*pos[3]),
                          textcoords=ax_c.transAxes,
                          xycoords=ax_c.transData,
                          arrowprops=dict(arrowstyle='<-', color='red', lw=0.8, linestyle='-'))

        # --- d) Learned trajectory vs target ---
        ax_d = axes[1, 1]
        #x_c = axes[1, 0]
        ax_d.plot(desired_dist.detach()[:, 1], desired_dist.detach()[:, 0], '--', c='tab:blue', label='Target Distribution')

        sol_np = final_values.detach().numpy()[::1]
        p_sol = sol_np[:, 0]
        q_sol = sol_np[:, 1]
        #t_np = np.linspace(0, 1, len(sol_np))
        dash_idx = range(0, len(sol_np) - 1, 2)
        segments = [np.array([[q_sol[i], p_sol[i]], [q_sol[i+1], p_sol[i+1]]]) for i in dash_idx]
        t_seg = t_np[list(dash_idx)]
        norm = mpl.colors.Normalize(vmin=t_np.min(), vmax=t_np.max())
        lc = LineCollection(segments, cmap='Dark2', norm=norm)
        lc.set_array(t_seg)
        lc.set_linewidth(2)
        ax_d.add_collection(lc)
        cbar = plt.colorbar(lc, ax=ax_d, label='Time (a.u.)')
        #cbar.formatter.set_powerlimits((0, 0))   # always use scientific notation
        #cbar.formatter.set_useMathText(True)     # nicer ×10³ rendering
        #cbar.update_ticks()

        ax_d.set_xlabel('$X(a_0)$', fontsize=18)
        ax_d.set_ylabel(r'$P(\hbar/a_0)$', fontsize=18)
        ax_d.set_xlim([-0.75,3.75])
        ax_d.tick_params(axis='both', labelsize=14)
        ax_d.set_title('d)', loc='left', fontsize=14, fontweight='bold')

        # --- inset: f(t) inside c) ---
        ax_inset = inset_axes(ax_d, width='30%', height='30%', loc='upper right')
        ax_inset.plot(t_tensor[:9000], MorseParameters.epsilon*np.array(values[:9000]), c='tab:orange', lw=1.0)
        ax_inset.set_xlabel(r'$t(a.u.)$', fontsize=9)
        ax_inset.set_ylabel(r'$f(t)$', fontsize=9)
        ax_inset.tick_params(axis='both', labelsize=7)
        ax_inset.patch.set_alpha(0.8)


        plt.savefig('figure_1_combined_v3.svg', dpi=500, bbox_inches='tight')
        plt.show()

    plot_everything()
    return


@app.cell
def _(t_tensor):
    t_tensor[-1]
    return


@app.cell
def _(values):
    values
    return


@app.cell
def _(history):
    min(history['loss_history_list'])
    return


@app.cell
def _(desired_dist, final_values, sliced_wasserstein_loss):
    from raman_utils_undriven import normalize_phase_space, compute_phase_space_normalization
    norm_mean, norm_std = compute_phase_space_normalization(desired_dist)
    loss = sliced_wasserstein_loss(normalize_phase_space(final_values[-4000:],norm_mean,norm_std),
                                   normalize_phase_space(desired_dist,norm_mean,norm_std),
                                   n_projections=1024, seed=20)
    return (loss,)


@app.cell
def _(loss):
    loss
    return


@app.cell
def _(final_values, history):
    print("Figure 1 final_values:", final_values.shape, "t=[0,6954]")
    print("Training final:", history["snapshot_final_periods"][3].shape, "t=[4143,5524]")
    print("They are different arrays. Yours slices the wrong one.")
    return


@app.cell
def _(desired_dist, final_values, sliced_wasserstein_loss):
    _loss = sliced_wasserstein_loss(
        final_values.double()[-4000:], desired_dist.double(),
        n_projections=1024, p=2, seed=944958157
    )
    print(f"SWD loss (4000 samples, 1024 proj): {_loss.item():.6f}") # 0.002593
    return


@app.cell
def _(history, sliced_wasserstein_loss):
    final=history["snapshot_final_periods"][history["epochs"].tolist().index(392)].double() # 4000x2 undriven
    target=history["target_distribution"].double()
    print(sliced_wasserstein_loss(final,target,n_projections=1024,seed=944958157).item()) 
    return


@app.cell
def _(history):
    print(float(history["loss_history"][391]))
    return


@app.cell
def _(DATA, MorseParameters, net, np, odeint_verlet, sliced_wasserstein_loss, torch):
    import sys as zzz_sys
    from raman_utils import morse_period
    zzz_ckpt = torch.load(DATA / 'best_model_undriven.pt',weights_only=False)
    zzz_T = 1381.1075; zzz_N = 4000; zzz_dt = zzz_T/zzz_N
    zzz_t1 = torch.from_numpy(np.arange(3*zzz_N+1)*zzz_dt).double()
    zzz_y0 = torch.tensor([8.,0.],dtype=torch.float64)
    zzz_sol_f =odeint_verlet(net, zzz_y0, zzz_t1, MorseParameters(**zzz_ckpt["morse_params"]))
    zzz_T2 = morse_period(zzz_sol_f[-1], MorseParameters(**zzz_ckpt["morse_params"]))
    zzz_t2 = zzz_t1[-1] + torch.arange(zzz_N+1,dtype=torch.float64)*zzz_T2/zzz_N
    zzz_sol_u = odeint_verlet(net, zzz_sol_f[-1], zzz_t2, MorseParameters(**zzz_ckpt["morse_params"]))
    zzz_final_ok = zzz_sol_u[-(zzz_N+1):-1]
    zzz_target_ok = torch.load(DATA / 'desired_dist_undriven.pt').double()
    zzz_loss_ok = sliced_wasserstein_loss(zzz_final_ok, zzz_target_ok, n_projections=1024, seed=zzz_ckpt["seed"])
    print(f"SWD loss (4000 samples, 1024 proj): {zzz_loss_ok.item():.6f}") # 0.002593
    return


if __name__ == "__main__":
    app.run()
