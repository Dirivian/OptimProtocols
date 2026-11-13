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

    return Path, glob, np, os, plt, sys, torch


@app.cell
def _(Path, sys):
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.append(str(ROOT / "src" / "driven_morse"))
    return (ROOT,)


@app.cell
def _(ROOT):
    input_dir1 = str(ROOT / "data" / "driven_morse")             # trained models + histories (p8/, 2p2/)
    input_dir = str(ROOT / "data" / "driven_morse" / "targets")  # target distributions
    return input_dir, input_dir1


@app.cell
def _(input_dir, np, torch):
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
        action_angle_transform,
        # Loss functions
        emd_loss,
        sliced_wasserstein_loss,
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


    from plot_training_history import (load_history,
        create_summary_figure,
        plot_loss_curve,
        plot_trajectory_evolution,
        plot_control_signal_evolution)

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

    # Initial state: [momentum, position]
    # Starting with positive momentum, at equilibrium position
    INITIAL_STATE = [8.0, 0.0]
    init_tensor = torch.tensor(INITIAL_STATE, dtype=torch.float64)
    # -----------------------------------------------------------------------------
    # Simulation Parameters
    # -----------------------------------------------------------------------------
    T_PERIOD = 2*np.pi/MORSE_PARAMS.Omega  # Duration of one oscillation period

    # Loss function selection: 'emd', 'swd', or 'sinkhorn'
    LOSS_TYPE = "swd"

    SWD_PROJECTIONS = 200


    desired_dist = torch.load(input_dir+'/desired_dist_driven_init_p8_1000.pt').detach().double()
    target = torch.load(input_dir+'/desired_dist_driven_init_p8_action_angle.pt').detach().double()
    return (
        MORSE_PARAMS,
        MorseParameters,
        SimpleFNN,
        T_PERIOD,
        action_angle_transform,
        create_summary_figure,
        desired_dist,
        init_tensor,
        load_history,
        odeint_candy_rozmus_forced_jit,
        sliced_wasserstein_loss,
        target,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # a)
    """)
    return


@app.cell
def _(
    MORSE_PARAMS,
    SimpleFNN,
    T_PERIOD,
    init_tensor,
    input_dir1,
    np,
    odeint_candy_rozmus_forced_jit,
    torch,
):
    ckpt = torch.load(
        input_dir1 + "/p8/best_model_driven_p8_act_ang_379543186.pt",
        weights_only=False   # safe, you created it
    )
    cfg = ckpt["model_config"]
    net = SimpleFNN(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        output_size=cfg["output_size"],
        cutoff_time = cfg["cutoff_time"],
        omega=cfg["omega"],
    )


    # 5. Load weights
    net.load_state_dict(ckpt["model_state_dict"])
    steps_per_period = 500 

    # -------------------------------------------------------------------------
    # Create Time Grid
    # -------------------------------------------------------------------------
    dt = T_PERIOD / steps_per_period
    NUM_PERIODS = ckpt["metadata"]["num_periods"]
    NUM_CUTOFF = NUM_PERIODS-1000
    total_steps = NUM_PERIODS * steps_per_period + 1
    t_eval = np.arange(total_steps, dtype=np.float64) * dt
    def simulate(net):# -----------------------------------------------------------------
    # Forward pass: Integrate dynamics under forcing
    # -----------------------------------------------------------------

        net = net.double()
        with torch.no_grad():
            t_tensor = torch.from_numpy(t_eval).double()
            sol = odeint_candy_rozmus_forced_jit(net, init_tensor, t_tensor, MORSE_PARAMS, steps_per_period, cfg["cutoff_time"])

            final_values = sol#[NUM_CUTOFF:]

        del sol
        del t_tensor
        torch.cuda.empty_cache()  # safe even if CPU-only
        return final_values
    # -----------------------------------------------------------------
    # Compute loss
    # -----------------------------------------------------------------
    #final_values = simulate(net)
    return cfg, ckpt, dt, net, simulate, steps_per_period, t_eval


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
def _(net, net_to_latex):
    print(net_to_latex(net))
    return


@app.cell
def _(net):
    net.fc1.values()
    return


@app.cell
def _(net):
    print(net.parameters)
    return


@app.cell
def _(net):
    print(net.state_dict())
    return


@app.cell
def _(net, simulate):
    final_values = simulate(net)
    return (final_values,)


@app.cell
def _(final_values):
    final_values
    return


@app.cell
def _(desired_dist):
    len(desired_dist)
    return


@app.cell
def _(desired_dist, plt):
    plt.plot(desired_dist[::1,0], desired_dist[::1,1], '*')
    return


@app.cell
def _(final_values, plt):
    plt.plot(final_values[::1,0], final_values[::1,1], '*')
    return


@app.cell
def _(final_values):
    len(final_values)
    return


@app.cell
def _(cfg, net, t_eval, torch):
    t_tensor = torch.from_numpy(t_eval).double()
    values2 = [net(t.unsqueeze(0).double()).item() for t in cfg["omega"]*t_tensor]
    return t_tensor, values2


@app.cell
def _(history):
    history
    return


@app.cell
def _(
    MorseParameters,
    SimpleFNN,
    action_angle_transform,
    ckpt,
    np,
    odeint_candy_rozmus_forced_jit,
    sliced_wasserstein_loss,
    target,
    torch,
):
    def reproduce_p8_loss(ckpt_path="data/driven_morse/p8/best_model_driven_p8_act_ang_379543186.pt",
                          target_path="data/driven_morse/targets/desired_dist_driven_init_p8_action_angle.pt"):
        #ckpt=torch.load(ckpt_path,weights_only=False)
        cfg=ckpt["model_config"]; md=ckpt["metadata"]
        net=SimpleFNN(**cfg).double(); net.load_state_dict(ckpt["model_state_dict"])
        T=md["t_period"]; Np=md["num_periods"]; steps=md["steps_per_period"]; Tc=cfg["cutoff_time"]
        dt=T/steps; t=torch.from_numpy(np.arange(Np*steps+1)*dt).double()
        y0=torch.tensor([8.,0.],dtype=torch.float64)
        sol=odeint_candy_rozmus_forced_jit(net,y0,t,MorseParameters(**ckpt["morse_params"]),steps,Tc)
        final=sol[Np-1000:]
        #target=torch.load(target_path).double()
        return sliced_wasserstein_loss(action_angle_transform(final,MorseParameters(**ckpt["morse_params"])),target,n_projections=628,seed=ckpt["seed"]).item()

    print(reproduce_p8_loss())
    return


@app.cell
def _(history):
    history
    return


@app.cell
def _():
    11*347.7136
    return


@app.cell
def _():
    1011*347.7136
    return


@app.cell
def _(glob, input_dir1, load_history, os, plt):
    pattern = os.path.join(input_dir1, "p8", "training_history_driven_*.pt")
    for file in [os.path.join(input_dir1, "p8", "training_history_driven_p8_actang_379543186.pt")]:
        print(file)
        history  = load_history(file)
        plt.plot(history['loss_history'])
        #print(history['loss_history'])
        #print(history)
        #print(f"  Epochs: {history['num_epochs']}")
        #print(f"  Snapshots: {history['num_snapshots']}")
        #fig_summary = create_summary_figure(history)
    plt.show()#1.2466, 1.1445, 1.0411, 0.9382, 0.8337, 0.7315, 0.6297
    return (history,)


@app.cell
def _():
    from matplotlib.collections import LineCollection
    import matplotlib as mpl

    return (mpl,)


@app.cell
def _():
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    return (inset_axes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # b)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # c)
    """)
    return


@app.cell
def _(create_summary_figure, glob, input_dir1, load_history, os, plt):
    pattern2 = os.path.join(input_dir1, "2p2", "training_history_driven_*.pt")
    for file2 in [os.path.join(input_dir1, "2p2", "training_history_driven_2p2_actang_208834940.pt")]:
        print(file2)
        history2  = load_history(file2)
        #print(f"  Epochs: {history['num_epochs']}")
        #print(f"  Snapshots: {history['num_snapshots']}")
        fig_summary2 = create_summary_figure(history2)
        plt.show()
        plt.plot(history2['loss_history_list'])
        plt.show()
    return (history2,)


@app.cell
def _(
    MORSE_PARAMS,
    SimpleFNN,
    dt,
    init_tensor,
    input_dir1,
    np,
    odeint_candy_rozmus_forced_jit,
    steps_per_period,
    torch,
):
    ckpt2p2 = torch.load(
        input_dir1 + "/2p2/best_model_driven_2p2_actang_208834940.pt",
        weights_only=False   # safe, you created it
    )
    cfg2p2 = ckpt2p2["model_config"]
    net2p2 = SimpleFNN(
        input_size=cfg2p2["input_size"],
        hidden_size=cfg2p2["hidden_size"],
        output_size=cfg2p2["output_size"],
        cutoff_time = cfg2p2["cutoff_time"],
        omega=cfg2p2["omega"],
    )


    # 5. Load weights
    net2p2.load_state_dict(ckpt2p2["model_state_dict"])
    ##steps_per_period = 500 

    # -------------------------------------------------------------------------
    # Create Time Grid
    # -------------------------------------------------------------------------
    #dt = T_PERIOD / steps_per_period
    NUM_PERIODS2p2 = ckpt2p2["metadata"]["num_periods"]
    NUM_CUTOFF2p2 = NUM_PERIODS2p2-1000
    total_steps2p2 = NUM_PERIODS2p2 * steps_per_period + 1
    t_eval2p2 = np.arange(total_steps2p2, dtype=np.float64) * dt
    def simulate2p2(net):# -----------------------------------------------------------------
    # Forward pass: Integrate dynamics under forcing
    # -----------------------------------------------------------------

        net = net.double()
        with torch.no_grad():
            t_tensor = torch.from_numpy(t_eval2p2).double()
            sol = odeint_candy_rozmus_forced_jit(net, init_tensor, t_tensor, MORSE_PARAMS, steps_per_period, cfg2p2["cutoff_time"])

            final_values = sol#[NUM_CUTOFF:]

        del sol
        del t_tensor
        torch.cuda.empty_cache()  # safe even if CPU-only
        return final_values
    # -----------------------------------------------------------------
    # Compute loss
    # -----------------------------------------------------------------
    #final_values = simulate(net)
    return cfg2p2, ckpt2p2, net2p2, simulate2p2, t_eval2p2


@app.cell
def _(net2p2, net_to_latex):
    print(net_to_latex(net2p2))
    return


@app.cell
def _(net2p2, simulate2p2):
    final_values2p2 = simulate2p2(net2p2)
    return (final_values2p2,)


@app.cell
def _(cfg2p2, net2p2, t_eval2p2, torch):
    t_tensor2p2 = torch.from_numpy(t_eval2p2).double()
    values2p2 = [net2p2(t.unsqueeze(0).double()).item() for t in cfg2p2["omega"]*t_tensor2p2]
    return t_tensor2p2, values2p2


@app.cell
def _(
    MorseParameters,
    action_angle_transform,
    ckpt2p2,
    final_values2p2,
    input_dir,
    sliced_wasserstein_loss,
    torch,
):
    #def run_this():
    _target2p2 = torch.load(input_dir+'/desired_dist_driven_init_2p2_action_angle.pt').double()
    _final2p2 = final_values2p2[42:].double() # 1042-1000=42 -> 1001
    print(sliced_wasserstein_loss(action_angle_transform(_final2p2,MorseParameters(**ckpt2p2["morse_params"])),_target2p2,n_projections=628,seed=ckpt2p2["seed"]).item())
    return


@app.cell
def _(Path, ckpt2p2, final_values2p2, input_dir, target2p2):
    print("ckpt loss", ckpt2p2["loss"]) # should be 0.04342
    print("ckpt seed", ckpt2p2["seed"])
    print("target2p2 path", input_dir+'/desired_dist_driven_init_2p2_action_angle.pt')
    print("target mean", target2p2.mean(dim=0))
    print("final mean", final_values2p2[42:].mean(dim=0))
    print("target bytes", Path(input_dir+'/desired_dist_driven_init_2p2_action_angle.pt').stat().st_size)
    return


@app.cell
def _(
    MorseParameters,
    action_angle_transform,
    ckpt2p2,
    final_values2p2,
    target2p2,
):
    trans_final = action_angle_transform(final_values2p2[42:].double(), MorseParameters(**ckpt2p2["morse_params"]))
    print("trans final mean", trans_final.mean(dim=0))
    print("target mean", target2p2.mean(dim=0))
    print("trans final shape", trans_final.shape, "target shape", target2p2.shape)
    return


@app.cell
def _(input_dir, torch):
    target2p2 = torch.load(input_dir+'/desired_dist_driven_init_2p2_action_angle.pt')
    return (target2p2,)


@app.cell
def _(plt, target2p2):
    plt.plot(target2p2.detach().numpy()[:,0], target2p2.detach().numpy()[:,1], '*')
    return


@app.cell
def _(target2p2):
    len(target2p2)
    return


@app.cell
def _(final_values2p2, input_dir, plt, torch):
    p_vec2p2 = torch.load(input_dir+'/desired_dist_driven_init_' +'2p2_1800.pt')#.detach().numpy()

    plt.plot(p_vec2p2[:,1], p_vec2p2[:,0], '.', markersize =3)
    plt.plot(final_values2p2.detach().numpy()[:,1], final_values2p2.detach().numpy()[:,0], '.', markersize =1)
    plt.show()
    return (p_vec2p2,)


@app.cell
def _(final_values2p2):
    final_values2p2[-1001:]
    return


@app.cell
def _(MorseParameters, action_angle_transform, ckpt2p2, final_values2p2):
    end = action_angle_transform(final_values2p2[-1001:].double(),MorseParameters(**ckpt2p2["morse_params"]))
    return


@app.cell
def _(ckpt2p2, final_values2p2, sliced_wasserstein_loss, target2p2):
    sliced_wasserstein_loss(final_values2p2[-1001:].double(),target2p2.double(),n_projections=628,seed=ckpt2p2["seed"]).item()
    return


@app.cell
def _(ckpt2p2, final_values2p2, target2p2):
    print(final_values2p2[42:].dtype, final_values2p2[42:].shape)
    print(target2p2.dtype, target2p2.shape)
    print(type(ckpt2p2["seed"]), ckpt2p2["seed"])
    return


@app.cell
def _(
    MorseParameters,
    action_angle_transform,
    ckpt2p2,
    final_values2p2,
    sliced_wasserstein_loss,
    target2p2,
):
    sliced_wasserstein_loss(
        action_angle_transform(final_values2p2[42:].double(), MorseParameters(**ckpt2p2["morse_params"])),
        target2p2.double(),
        n_projections=628, seed=0
    ).item()
    return


@app.cell
def _(
    MorseParameters,
    action_angle_transform,
    ckpt2p2,
    final_values2p2,
    sliced_wasserstein_loss,
    target2p2,
):
    sliced_wasserstein_loss(
        action_angle_transform(final_values2p2[42:].double(), MorseParameters(**ckpt2p2["morse_params"])),
        target2p2.double(),
        n_projections=628, seed=208834940
    ).item()
    return


@app.cell
def _(ckpt2p2, final_values2p2, target2p2):
    print(final_values2p2.dtype, final_values2p2.shape)
    print(target2p2.dtype, target2p2.shape)
    print(ckpt2p2["seed"])#sliced_wasserstein_loss(end,target2p2.double(),n_projections=628,seed=ckpt2p2["seed"]).item()
    return


@app.cell
def _(history2):
    min(history2['loss_history'])
    return


@app.cell
def _(
    T_PERIOD,
    desired_dist,
    final_values2p2,
    history,
    history2,
    inset_axes,
    mpl,
    np,
    p_vec2p2,
    plt,
    t_tensor,
    t_tensor2p2,
    values2,
    values2p2,
):
    def plot_everything():
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.tight_layout(pad=3.5)

        # --- a) Loss curve ---
        ax_a = axes[0, 0]
        ax_a.plot(history['loss_history_list'], 'k')
        #ax_c.plot(history['epochs'][epoch_indices], history['snapshot_losses'][epoch_indices], 'ro')
        ax_a.set_ylabel('Loss', fontsize=18)
        ax_a.set_xlabel('Epochs', fontsize=18)
        ax_a.tick_params(axis='both', labelsize=14)
        ax_a.set_title('a)', loc='left', fontsize=14, fontweight='bold')


        ax_b = axes[0,1]


        sol_np = final_values2p2.detach().numpy()[::1]
        p_sol = sol_np[:, 0]
        q_sol = sol_np[:, 1]

        t_np = np.arange(len(sol_np))
        t_cutoff = 14 #* steps_per_period  # adjust this to whatever period you want

        # --- split into early and late ---
        early = t_np <= t_cutoff
        late  = t_np >  t_cutoff

        # Plot late points first (underneath) in a flat grey
        #ax_d.scatter(q_sol[late], p_sol[late], c='darkgrey', s=10, zorder=2)

        # Plot early points on top with colormap
        norm = mpl.colors.Normalize(vmin=0, vmax=t_cutoff)
        sc = ax_b.scatter(q_sol[early], p_sol[early], 
                          c=t_np[early], cmap=colorbar_cmap, norm=norm, s=30, zorder=2)
        late_color = plt.cm.Dark2(norm(t_cutoff))  # last color of the colormap

        ax_b.scatter(q_sol[late], p_sol[late], c=[late_color], s=30, zorder=2)
        cbar = plt.colorbar(sc, ax=ax_b, label='Period')
        ticks = cbar.get_ticks()
        labels = [str(int(t)) for t in ticks]
        labels[-1] = '>'+str(t_cutoff)
        cbar.set_ticks(ticks)
        cbar.set_ticklabels(labels)
        ax_b.plot(desired_dist.detach()[:, 1], desired_dist.detach()[:, 0],'.', markersize = 4, c='g', label='Target Distribution')

        ax_b.set_xlabel('$q$', fontsize=18)
        ax_b.set_ylabel('$p$', fontsize=18)
        ax_b.tick_params(axis='both', labelsize=14)
        ax_b.set_title('b)', loc='left', fontsize=14, fontweight='bold')
        ax_b.legend(loc = 'lower right')

        # --- inset: f(t) ---
        ax_inset = inset_axes(ax_b, width='30%', height='30%', loc='upper right')
        ax_inset.plot((t_tensor/T_PERIOD)[:10000], values2[:10000], c='tab:orange', lw=1.0)
        ax_inset.set_xlabel(r'$Periods$', fontsize=9)
        ax_inset.set_ylabel(r'$f(t)$', fontsize=9)
        ax_inset.tick_params(axis='both', labelsize=7)
        ax_inset.patch.set_alpha(0.85)

        # --- c) Loss curve ---
        ax_c = axes[1, 0]
        ax_c.plot(history2['loss_history_list'], 'k')
        #ax_c.plot(history['epochs'][epoch_indices], history['snapshot_losses'][epoch_indices], 'ro')
        ax_c.set_ylabel('Loss', fontsize=18)
        ax_c.set_xlabel('Epochs', fontsize=18)
        ax_c.tick_params(axis='both', labelsize=14)
        ax_c.set_title('c)', loc='left', fontsize=14, fontweight='bold')


        ax_d = axes[1, 1]

        #ax_d.plot(p_vec2p2[:, 1], p_vec2p2[:, 0],'o', c='tab:blue', label='Target Distribution')

        sol_np = final_values2p2.detach().numpy()[::1]
        p_sol = sol_np[:, 0]
        q_sol = sol_np[:, 1]

        t_np = np.arange(len(sol_np))
        t_cutoff = 45 #* steps_per_period  # adjust this to whatever period you want

        # --- split into early and late ---
        early = t_np <= t_cutoff
        late  = t_np >  t_cutoff

        # Plot late points first (underneath) in a flat grey
        #ax_d.scatter(q_sol[late], p_sol[late], c='darkgrey', s=10, zorder=2)

        # Plot early points on top with colormap
        norm = mpl.colors.Normalize(vmin=0, vmax=t_cutoff)
        sc = ax_d.scatter(q_sol[early], p_sol[early], 
                          c=t_np[early], cmap=colorbar_cmap, norm=norm, s=30, zorder=2)
        late_color = plt.cm.Dark2(norm(t_cutoff))  # last color of the colormap

        ax_d.scatter(q_sol[late], p_sol[late], c=[late_color], s=30, zorder=2)
        cbar = plt.colorbar(sc, ax=ax_d, label='Period')
        ticks = cbar.get_ticks()
        labels = [str(int(t)) for t in ticks]
        labels[-1] = '>'+str(t_cutoff)
        cbar.set_ticks(ticks)
        cbar.set_ticklabels(labels)

        ax_d.set_xlabel('$q$', fontsize=18)
        ax_d.set_ylabel('$p$', fontsize=18)
        ax_d.tick_params(axis='both', labelsize=14)
        ax_d.set_title('d)', loc='left', fontsize=14, fontweight='bold')
        ax_d.plot(p_vec2p2[:, 1], p_vec2p2[:, 0],'.', markersize = 4,  c='tab:blue', label='Target Distribution')
        ax_d.legend(loc = 'lower right')

        # --- inset: f(t) ---
        ax_inset = inset_axes(ax_d, width='30%', height='30%', loc='upper right')
        ax_inset.plot((t_tensor2p2/T_PERIOD)[:30000], values2p2[:30000], c='tab:orange', lw=1.0)
        ax_inset.set_xlabel(r'$Periods$', fontsize=9)
        ax_inset.set_ylabel(r'$f(t)$', fontsize=9)
        ax_inset.tick_params(axis='both', labelsize=7)
        ax_inset.patch.set_alpha(0.85)

        plt.show()

    colorbar_cmap = 'gist_ncar_r'
    return


@app.cell
def _(
    MorseParameters,
    T_PERIOD,
    desired_dist,
    final_values,
    final_values2p2,
    inset_axes,
    mpl,
    np,
    p_vec2p2,
    plt,
    simulate_unforced,
    t_tensor,
    t_tensor2p2,
    values2,
    values2p2,
):
    def plot_everything2():
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.tight_layout(pad=3.5)

        # --- a) Loss curve ---
        ax_b = axes[0] 
        ax_d = axes[1]


        index_x_2 = 0
        for x_2 in np.linspace(-0.57151, 0.2, 30):
            index_x_2 += 1
            INITIAL_STATE_2 = [0.0, x_2]
            final_values_2 = simulate_unforced(INITIAL_STATE_2)
            ax_d.plot(final_values_2[:, 1].detach().numpy(), final_values_2[:, 0].detach().numpy(), '.', color='lightgrey')
            if index_x_2 >1:
                ax_b.plot(final_values_2[:, 1].detach().numpy(), final_values_2[:, 0].detach().numpy(), '.', color='lightgrey')

        sol_np = final_values.detach().numpy()[::1]
        p_sol = sol_np[:, 0]
        q_sol = sol_np[:, 1]
        colorbar_cmap = 'autumn_r'
        t_np = np.arange(len(sol_np))
        t_cutoff = 11 #* steps_per_period  # adjust this to whatever period you want

        # --- split into early and late ---
        early = t_np <= t_cutoff
        late  = t_np >  t_cutoff

        # Plot late points first (underneath) in a flat grey
        #ax_d.scatter(q_sol[late], p_sol[late], c='darkgrey', s=10, zorder=2)

        # Plot early points on top with colormap
        norm = mpl.colors.Normalize(vmin=0, vmax=t_cutoff)
        sc = ax_b.scatter(q_sol[early], p_sol[early], 
                          c=t_np[early],marker = '*', cmap=colorbar_cmap, norm=norm, s=30, zorder=2)
        late_color = plt.cm.get_cmap(colorbar_cmap)(norm(t_cutoff))

        ax_b.scatter(desired_dist.detach()[:, 1], desired_dist.detach()[:, 0], 
                 s=40, c='darkgreen', edgecolors='darkgreen', linewidths=1, alpha=0.48,
                 label='Target Distribution', zorder=2)
        ax_b.scatter(q_sol[late], p_sol[late], 
                 marker = '*', s=10, c='orange', alpha=0.95, edgecolors='red', linewidths=0.45,
                 zorder=30, label='Terminal Distribution')
        cbar = plt.colorbar(sc, ax=ax_b, label='Periods')
        ticks = cbar.get_ticks()
        #labels = [str(int(t)) for t in ticks]
        #labels[-1] = '>'+str(t_cutoff)
        #cbar.set_ticks(ticks)
        #cbar.set_ticklabels(labels)
        #ax_b.plot(desired_dist.detach()[:, 1], desired_dist.detach()[:, 0],'o', markersize = 4, c='g', label='Target Distribution')

        ax_b.set_xlabel('$X(a_0)$', fontsize=18)
        ax_b.set_ylabel(r'$P(\hbar/a_0)$', fontsize=18)
        ax_b.tick_params(axis='both', labelsize=14)
        ax_b.set_title('a)', loc='left', fontsize=14, fontweight='bold')
        ax_b.legend(loc = 'lower right')

        # --- inset: f(t) ---
        ax_inset = inset_axes(ax_b, width='30%', height='30%', loc='upper right')
        ax_inset.plot((t_tensor/T_PERIOD)[:10000],MorseParameters.epsilon*np.array(values2[:10000]), c='tab:orange', lw=1.0)
        ax_inset.set_xlabel(r'$Periods$', fontsize=9)
        ax_inset.set_ylabel(r'$f(t)$', fontsize=9)
        ax_inset.tick_params(axis='both', labelsize=7)
        ax_inset.patch.set_alpha(0.85)


        #ax_d.plot(p_vec2p2[:, 1], p_vec2p2[:, 0],'o', c='tab:blue', label='Target Distribution')

        sol_np = final_values2p2.detach().numpy()[::1]
        p_sol = sol_np[:, 0]
        q_sol = sol_np[:, 1]

        t_np = np.arange(len(sol_np))
        t_cutoff = 42 #* steps_per_period  # adjust this to whatever period you want

        # --- split into early and late ---
        early = t_np <= t_cutoff
        late  = t_np >  t_cutoff

        # Plot late points first (underneath) in a flat grey
        #ax_d.scatter(q_sol[late], p_sol[late], c='darkgrey', s=10, zorder=2)

        # Plot early points on top with colormap
        norm = mpl.colors.Normalize(vmin=0, vmax=t_cutoff)
        sc = ax_d.scatter(q_sol[early], p_sol[early], 
                          c=t_np[early], marker = '*', cmap=colorbar_cmap, norm=norm, s=30, zorder=2)
        late_color = plt.cm.get_cmap(colorbar_cmap)(norm(t_cutoff))
        ax_d.scatter(p_vec2p2[:, 1], p_vec2p2[:, 0],
                  s=40, c='tab:blue', edgecolors='tab:blue', linewidths=1, alpha=0.8,
                 label='Target Distribution', zorder=2)
        ax_d.scatter(q_sol[late], p_sol[late], 
                 marker = '*', s=10, c='orange', alpha=0.95, edgecolors='red', linewidths=0.45,
                 zorder=30, label='Terminal Distribution')
        cbar = plt.colorbar(sc, ax=ax_d, label='Periods')
        ticks = cbar.get_ticks()
        #labels = [str(int(t)) for t in ticks]
        #labels[-1] = '>'+str(t_cutoff)
        #cbar.set_ticks(ticks)
        #cbar.set_ticklabels(labels)

        ax_d.set_xlabel('$X(a_0)$', fontsize=18)
        ax_d.set_ylabel(r'$P(\hbar/a_0)$', fontsize=18)
        ax_d.tick_params(axis='both', labelsize=14)
        ax_d.set_title('b)', loc='left', fontsize=14, fontweight='bold')
        ax_d.legend(loc = 'lower right')

        # --- inset: f(t) ---
        ax_inset = inset_axes(ax_d, width='30%', height='30%', loc='upper right')
        ax_inset.plot((t_tensor2p2/T_PERIOD)[:30000], MorseParameters.epsilon*np.array(values2p2[:30000]), c='tab:orange', lw=1.0)
        ax_inset.set_xlabel(r'$Periods$', fontsize=9)
        ax_inset.set_ylabel(r'$f(t)$', fontsize=9)
        ax_inset.tick_params(axis='both', labelsize=7)
        ax_inset.patch.set_alpha(0.5)
        ax_b.set_xlim([-0.55,1.6])
        ax_d.set_xlim([-.7,3.3])
        #plt.tight_layout()
        plt.savefig('figure_4.svg', dpi=500)
        plt.show()

    plot_everything2()
    return


@app.cell
def _(desired_dist, final_values2p2, inset_axes, np, p_vec2p2, plt):
    def plot_everything3():
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.tight_layout(pad=3.5)
        colorbar_cmap = 'gist_ncar_r'

        # --- Panel a) ---
        ax_b = axes[0]
        sol_np = final_values2p2.detach().numpy()[::1]
        p_sol, q_sol = sol_np[:, 0], sol_np[:, 1]
        t_np = np.arange(len(sol_np))
        t_cutoff = 11
        late = t_np > t_cutoff
        """
        ax_b.scatter(desired_dist.detach()[:, 1], desired_dist.detach()[:, 0],
                     s=20, facecolors='none', edgecolors='g', linewidths=1.5,
                     label='Target Distribution', zorder=2)
        ax_b.scatter(q_sol[late], p_sol[late], marker='*', c='tomato', s=10, zorder=3, label='Converged orbit')
        """
        ax_b.scatter(desired_dist.detach()[:, 1], desired_dist.detach()[:, 0], 
                 s=40, c='darkgreen', edgecolors='darkgreen', linewidths=1, alpha=0.48,
                 label='Target Distribution', zorder=2)
        ax_b.scatter(q_sol[late], p_sol[late], 
                 s=10, c='orange', alpha=0.95, edgecolors='red', linewidths=0.25,
                 zorder=30, label='Converged orbit')
        ax_b.set_xlabel('$q$', fontsize=18)
        ax_b.set_ylabel('$p$', fontsize=18)
        ax_b.tick_params(axis='both', labelsize=14)
        ax_b.set_title('a)', loc='left', fontsize=14, fontweight='bold')
        ax_b.legend(loc='lower right')

        ax_inset = inset_axes(ax_b, width='30%', height='30%', loc='upper right')
        #ax_inset.plot((t_tensor/T_PERIOD)[:10000], values2[:10000], c='tab:orange', lw=1.0)
        ax_inset.set_xlabel(r'$Periods$', fontsize=9)
        ax_inset.set_ylabel(r'$f(t)$', fontsize=9)
        ax_inset.tick_params(axis='both', labelsize=7)
        ax_inset.patch.set_alpha(0.85)

        # --- Panel b) ---
        ax_d = axes[1]
        sol_np = final_values2p2.detach().numpy()[::1]
        p_sol, q_sol = sol_np[:, 0], sol_np[:, 1]
        t_np = np.arange(len(sol_np))
        t_cutoff = 42
        late = t_np > t_cutoff

        ax_d.scatter(p_vec2p2[:, 1], p_vec2p2[:, 0],
                     s=40, facecolors='none', edgecolors='tab:blue', linewidths=1,
                     label='Target Distribution', zorder=2)
        ax_d.scatter(q_sol[late], p_sol[late], c='orange', alpha = 0.95, s=2, zorder=3, label='Converged orbit')

        ax_d.set_xlabel('$q$', fontsize=18)
        ax_d.set_ylabel('$p$', fontsize=18)
        ax_d.tick_params(axis='both', labelsize=14)
        ax_d.set_title('b)', loc='left', fontsize=14, fontweight='bold')
        ax_d.legend(loc='lower right')

        ax_inset = inset_axes(ax_d, width='30%', height='30%', loc='upper right')
        #ax_inset.plot((t_tensor2p2/T_PERIOD)[:30000], values2p2[:30000], c='tab:orange', lw=1.0)
        ax_inset.set_xlabel(r'$Periods$', fontsize=10)
        ax_inset.set_ylabel(r'$f(t)$', fontsize=10)
        ax_inset.tick_params(axis='both', labelsize=7)
        ax_inset.patch.set_alpha(0.5)
        ax_b.set_xlim([-0.55,1.5])
        ax_d.set_xlim([-.7,3.3])

        plt.show()

    #plot_everything2()
    plot_everything3()
    return


@app.cell
def _(
    MORSE_PARAMS,
    SimpleFNN,
    dt,
    np,
    odeint_candy_rozmus_forced_jit,
    steps_per_period,
    torch,
):
    def simulate_unforced(INITIAL_STATE):
        init_tensor = torch.tensor(INITIAL_STATE)
        total_steps = 300 * steps_per_period + 1

        t_eval = np.arange(total_steps, dtype=np.float64) * dt
        t_tensor = torch.from_numpy(t_eval).double()
        net = SimpleFNN(
        input_size=1,
        hidden_size=50,
        output_size=1,
        cutoff_time=0.0,
        omega=MORSE_PARAMS.Omega,
    )
        net = net.double()
        with torch.no_grad():
            sol = odeint_candy_rozmus_forced_jit(net, init_tensor, t_tensor, MORSE_PARAMS)
            final_values = sol[steps_per_period:][::steps_per_period].clone()
        del sol
        del init_tensor
        torch.cuda.empty_cache()
        return final_values  # safe even if CPU-only

    return (simulate_unforced,)


@app.cell
def _(np, plt, simulate_unforced):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.tight_layout(pad=3.5)
    ax_a = axes[0]
    ax_b = axes[1]
    colors = ['k','g', 'tab:blue']
    color_index = -1
    # --- a) Morse potenti
    for x_2 in np.linspace(-0.57151, 0.2, 30)[-10:]:
        INITIAL_STATE_2 = [0.0, x_2]
        final_values_2 = simulate_unforced(INITIAL_STATE_2)
        ax_a.plot(final_values_2[:, 1].detach().numpy(), final_values_2[:, 0].detach().numpy(), '.', color='lightgrey')
        #action_angle_coordinates = action_angle_transform(final_values_2, MORSE_PARAMS).detach().numpy()
        #ax_b.plot(np.array(action_angle_coordinates)[:,1],np.array(action_angle_coordinates)[:,0] , '.', color='lightgrey')
    plt.show()
    return


@app.cell
def _(np):
    np.linspace(-0.57151, 0.2, 30)[-5:]
    return


if __name__ == "__main__":
    app.run()
