import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import torch
    import torch.nn as nn
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.cm import viridis
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib.colors import Normalize
    import copy
    import torch.optim as optim


    return nn, np, plt, torch


@app.cell
def _():
    from torchdiffeq import odeint
    import ot


    return (odeint,)


@app.cell
def _():
    from scipy.interpolate import interp1d, InterpolatedUnivariateSpline, CubicSpline
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize
    from pathlib import Path

    return CubicSpline, InterpolatedUnivariateSpline, Path, minimize


@app.cell
def _(Path):
    ROOT = Path(__file__).resolve().parents[1]
    DATA = ROOT / "data" / "bismuth"
    return (DATA,)


@app.cell
def _(DATA, Path):
    file_path = DATA / 'toten.dat'
    print(f"File exists: {file_path.exists()}")
    print(f"Absolute path: {file_path.absolute()}")
    return (file_path,)


@app.cell
def _(DATA, torch):
    desired_dist = torch.load(DATA / 'desired_dict.pt')
    return (desired_dist,)


@app.cell
def _(CubicSpline, InterpolatedUnivariateSpline, file_path, np):

    bi_mass = 208.9804
    energy_in_ev = 0.004180159285619251
    freq_in_thz = 6.3507799295888985
    t_in_ps = 1 / freq_in_thz
    x_saddle = 0.23589477841686

    # Use Path for proper cross-platform file handling
    energies = np.loadtxt(file_path)
    print(f"Loaded {len(energies)} energy values")

    x = np.linspace(-0.5, 0.9, len(energies))
    x = x - x_saddle

    bi_yinterp = CubicSpline(x, energies / energy_in_ev)
    deriv_bi_yinterp = bi_yinterp.derivative(1)
    neg_bi_yinterp = InterpolatedUnivariateSpline(x, -energies / energy_in_ev, k=5)

    #bi_xmin = minimize(bi_yinterp, [0.0], bounds=[(-0.1-x_saddle, 0.1-x_saddle)]).x
    return (
        bi_mass,
        bi_yinterp,
        deriv_bi_yinterp,
        freq_in_thz,
        neg_bi_yinterp,
        t_in_ps,
        x,
        x_saddle,
    )


@app.cell
def _(
    bi_mass,
    bi_yinterp,
    freq_in_thz,
    minimize,
    neg_bi_yinterp,
    np,
    x_saddle,
):


    # 1. Sanity check x_saddle
    print(f"x_saddle value: {x_saddle}")
    if np.isnan(x_saddle) or np.isinf(x_saddle):
        raise ValueError("x_saddle is NaN or Infinity! The bounds are invalid.")

    # 2. Create a wrapper function that guarantees a scalar float is returned
    def safe_objective(x):
        # minimize passes x as a 1D array. We extract the single float value.
        x_val = x[0] if isinstance(x, np.ndarray) else x
        # Evaluate the spline with a scalar, which returns a scalar
        y_val = bi_yinterp(x_val)

        # Return safely as a standard Python float
        return float(y_val)

    def neg_safe_objective(x):
        # minimize passes x as a 1D array. We extract the single float value.
        x_val = x[0] if isinstance(x, np.ndarray) else x

        # Evaluate the spline with a scalar, which returns a scalar
        y_val = neg_bi_yinterp(x_val)

        # Return safely as a standard Python float
        return float(y_val)

    # 3. Start the guess at the exact center of the bounds, NOT 0.0
    initial_guess = -x_saddle
    bounds =[(-0.1 - x_saddle, 0.1 - x_saddle)]

    # 4. Run the minimization
    bi_xmin = minimize(
        safe_objective, 
        x0=[initial_guess], 
        bounds=bounds,
        options={'maxiter': 500}
    ).x[0]


    bi_xmax = minimize(
        neg_safe_objective, 
        x0=[initial_guess], 
        bounds=bounds,
        options={'maxiter': 500}
    ).x[0]

    print(f"Found minimum at bi_xmin: {bi_xmin}")
    print(f"Found maximum at : {bi_xmax}")
    bi_phomega = np.sqrt(bi_yinterp(bi_xmin, nu=2) / bi_mass)
    bi_phfreq_in_thz = bi_phomega * freq_in_thz / (2 * np.pi)
    return (bi_xmin,)


@app.cell
def _(deriv_bi_yinterp, plt, torch, x):
    deriv_bi_yinterp_torch = torch.from_numpy(deriv_bi_yinterp.c)
    x_original = torch.from_numpy(x)

    def pes_interpolant(x):
        index = torch.searchsorted(x_original, x)
        #index[torch.where(index ==0)]=1
        if index == 0:
            index =1
        if index == len(x_original):
            index = len(x_original)-1
        x0 = x_original[index-1]
        return  deriv_bi_yinterp_torch[2,index-1] +deriv_bi_yinterp_torch[1,index-1]*(x- x0)  +deriv_bi_yinterp_torch[0,index-1]*(x- x0)**2

    plt.plot(x, [pes_interpolant(x_value) for x_value in x])
    plt.plot(x, [deriv_bi_yinterp(x_value) for x_value in x])
    return (pes_interpolant,)


@app.cell
def _():
    from numpy.linalg import lstsq

    all_pos2 = [4, 12, 16, 24, 28, 32, 38, 42, 48, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 64, 68, 73, 80, 88, 96]
    #all_pos2 = [4, 12, 16, 24, 28, 32, 38, 42, 48, 52, 56, 57, 64, 68, 73, 80, 88, 96]
    return all_pos2, lstsq


@app.cell
def _(all_pos2, DATA, lstsq, np, torch, x):

    bi_eps_2eV_chi_2 = np.load(DATA / 'bi_eps_2eV_chi_2.npy')
    xcoarse = x[all_pos2]
    x_1 = xcoarse
    y = bi_eps_2eV_chi_2.real  #print(f"i, bi_eps = {i, row[1]}")
    num = 9
    X_poly = np.column_stack([np.ones_like(x_1)] + [x_1 ** i for i in range(2, num, 2)])
    coefficients, residuals, rank, s = lstsq(X_poly, y, rcond=None)
    coefficients_torch = torch.from_numpy(coefficients)
    poly_model = lambda x: sum([coefficients_torch[i] * x ** (2 * i) for i in range(len(coefficients_torch))])
    #bi2_1_epsrinterp = InterpolatedUnivariateSpline(xcoarse, bi_eps_2eV_chi_2.real, k=3)
    #bi2_1_depsrdxinterp = bi2_1_epsrinterp.derivative(1)
    # Fit a regression model: solve the normal equations for least squares
    poly_derivative_func = lambda x: sum([2 * i * coefficients_torch[i] * x ** (2 * i - 1) for i in range(1, len(coefficients_torch))])
    return (poly_derivative_func,)


@app.cell
def _(np):
    input_size = 1
    hidden_size = 50
    output_size = 1
    n_pop = 50
    n_gen = 21
    select_gen = [0, 10, 20]
    select_pop = [0, 9, 19]
    lower_y = -50
    upper_y = 50
    node_val = np.linspace(1, hidden_size, 1000)
    bi_mass_1 = 208.9804
    _energy_in_ev = 0.004180159285619251
    _freq_in_thz = 6.3507799295888985
    t_in_ps_1 = 1 / _freq_in_thz
    steps = 999*20+1
    _total_time = 7
    _tspan = [0, _total_time / t_in_ps_1]
    _tfine = np.linspace(*_tspan, steps)
    t_eval = _tfine
    return bi_mass_1, hidden_size, input_size, output_size, t_eval, t_in_ps_1


@app.cell
def _(bi_mass_1, nn, pes_interpolant, poly_derivative_func, t_eval, torch):
    class SimpleFNN(nn.Module):

        def __init__(self, input_size, hidden_size, output_size):
            super(SimpleFNN, self).__init__()  # Simple feed-forward with one hidden layer
            self.fc1 = nn.Linear(input_size, hidden_size)
            self.fc2 = nn.Linear(hidden_size, output_size)
            self.init_weights()

        def init_weights(self):
            nn.init.normal_(self.fc1.weight, mean=0, std=0)  # Initialize weights and biases with Gaussian distribution (mean=0, std=1)
            nn.init.normal_(self.fc1.bias, mean=0, std=0)
            nn.init.normal_(self.fc2.weight, mean=0, std=0)
            nn.init.normal_(self.fc2.bias, mean=0, std=0)
            self.fc1.weight.data.clamp_(-1, 1)
            self.fc2.weight.data.clamp_(-1, 1)
            self.fc1.bias.data.clamp_(0, 0.2)  # Clamp weights after initialization
            for param in self.parameters():
                param.requires_grad = True

        def forward(self, x):  #self.fc2.bias.data.clamp_(-0.1, 0.1)
            x = torch.sin(self.fc1(x))  # Set parameters to require gradients
            x = self.fc2(x)
            return x

        @staticmethod
        def custom_clamp(x, lower_y, upper_y):  # Using sinusoidal activation function
            range_width = upper_y - lower_y
            return (x - lower_y) % range_width + lower_y  # Clamping the output between -50 and 50
      #x = torch.clamp(x, min=-50, max=50)
        def get_output(self, time):  #x = self.custom_clamp(x, lower_y, upper_y)
            """Get neural network output for a given time input."""
            time_tensor = torch.tensor([[time]], dtype=torch.float32)
            with torch.no_grad():
                return self(time_tensor).item()
      # Clamping function to ensure outputs are within specified bounds
    def mutate(network, mutation_strength=0.01):
        """ Mutates the network by adding Gaussian noise to its weights and biases. """
        with torch.no_grad():
            for param in network.parameters():
                noise = torch.randn_like(param) * mutation_strength
                param.add_(noise)

    class ODEFunc(nn.Module):

        def __init__(self, nn_model):
            super(ODEFunc, self).__init__()
            self.nn_model = nn_model

        def forward(self, t, y):
            t_tensor = t.view(1, 1)
            x, v = y
            dxdt = x
    # Differential equation solver using torchdiffeq's odeint
            dydt = torch.zeros_like(y)
            dydt[0] = v
            nn_field = self.nn_model(t_tensor)
            driving_force = poly_derivative_func(x) * nn_field ** 2
            dvdt = -(pes_interpolant(x) + driving_force) / bi_mass_1 - 0.05 * v
            dydt[1] = dvdt
            return dydt

    def get_l1_auc(net):
        inputs = torch.linspace(0, t_eval[-1], 300).unsqueeze(1).repeat(1, 1)
        outputs = torch.abs(net(inputs) )** 2
        auc = torch.trapz(outputs.squeeze(), inputs.squeeze(), dim=0)
        l1_norm = torch.norm(net.fc2.weight, 1)
        return (l1_norm, auc)

    return ODEFunc, SimpleFNN, get_l1_auc


@app.cell
def _(d):
    d.fc1.weight
    return


@app.cell
def _(bi_xmin, DATA, hidden_size, input_size, np, output_size, SimpleFNN, t_in_ps_1, torch):
    values = torch.load(DATA / 'saved_tensors.pth')
    d = SimpleFNN(input_size, hidden_size, output_size)
    d.fc1.weight = torch.nn.Parameter(values['fc1_weights'])
    d.fc2.weight = torch.nn.Parameter(torch.tensor(0.1252) * values['fc2_weights'])
    d.fc1.bias = torch.nn.Parameter(values['fc1_bias'])
    d.fc2.bias = torch.nn.Parameter(torch.tensor(0.1252) * values['fc2_bias'])
    _total_time = 7
    _tspan = [0, _total_time / t_in_ps_1]
    _tfine = np.linspace(*_tspan, 1000)
    t_eval_1 = _tfine
    y0 = torch.tensor([bi_xmin + 0.0, 0.0], dtype=torch.float32)
    t0 = 0.0
    t_end = t_eval_1[-1]
    return d, t_eval_1, y0


@app.cell
def _(t_eval, torch):


    def get_energy(net, t_targets = [float(t_eval[-1])]):
        """
        t_targets: a tensor or list of endpoints, e.g., torch.tensor([0.0, 0.1, 7.0])
        """
        if not isinstance(t_targets, torch.Tensor):
            t_targets = torch.tensor(t_targets, device=next(net.parameters()).device)

        # Create a normalized grid [0, 1] with shape (2000,)
        # Then scale it by t_targets to get shape (num_targets, 2000)
        steps = 2000
        normalized_grid = torch.linspace(0, 1, steps, device=t_targets.device)
        inputs = t_targets.unsqueeze(1) * normalized_grid.unsqueeze(0) 

        # Reshape for the network: (Total Points, 1)
        # Then reshape output back to (num_targets, 2000)
        flat_inputs = inputs.reshape(-1, 1)
        outputs = torch.abs(net(flat_inputs))**2
        outputs = outputs.view(t_targets.shape[0], steps)

        # Integrate across the second dimension (the 2000 steps)|
        # Resulting shape: (num_targets,)
        auc = torch.trapz(outputs, inputs, dim=-1)

        return auc.detach().numpy()


    return (get_energy,)


@app.cell
def _(t_eval):
    t_eval
    return


@app.cell
def _(d2, t_eval, t_in_ps, torch):
    def get_energy2(net):
        inputs = torch.linspace(0, t_eval[-1], 300).unsqueeze(1).repeat(1, 1)
        outputs = (net(inputs) )** 2
        auc = torch.trapz(outputs.squeeze(), inputs.squeeze(), dim=0)
        return auc

    get_energy2(d2)/t_in_ps
    return (get_energy2,)


@app.cell
def _(d, DATA, np, ODEFunc, odeint, t_eval, t_in_ps_1, torch, y0):
    label = 'Energy: 8.7520'
    label1 = 'Energy: 6.3264'
    label2 = 'Energy: 6.2008'
    label3 = 'Energy: 6.1885'
    _total_time = 7
    _tspan = [0, _total_time / t_in_ps_1]
    _tfine = np.linspace(*_tspan, 1000)
    t_eval_2 = _tfine
    d1 = torch.load(DATA / 'nets' / 'net_0.007470267', weights_only = 0)
    d2 = torch.load(DATA / 'nets' / 'net_0.007811964', weights_only = 0)
    d3 = torch.load(DATA / 'nets' / 'net_0.089464016', weights_only = 0)
    ode_func = ODEFunc(d)
    ode_func1 = ODEFunc(d1)
    ode_func2 = ODEFunc(d2)
    ode_func3 = ODEFunc(d3)
    sol = odeint(ode_func, y0, torch.from_numpy(t_eval).float())
    #sol1 = odeint(ode_func1, y0, torch.from_numpy(t_eval_2).float())
    sol2 = odeint(ode_func2, y0, torch.from_numpy(t_eval_2).float())
    sol3 = odeint(ode_func3, y0, torch.from_numpy(t_eval_2).float())
    return d2, d3, sol, sol2, sol3, t_eval_2


@app.cell
def _(DATA, ODEFunc, SimpleFNN, torch):
    params = torch.load(DATA / 'models' / 'best_model_draman_omega848421427.pt', weights_only=False)
    cfg = params["model_config"]
    net = SimpleFNN(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        output_size=cfg["output_size"],
    )


    # 5. Load weights
    net.load_state_dict(params["model_state_dict"])
    ode_func_best = ODEFunc(net)
    #sol_best = odeint(ode_func_best, y0, torch.from_numpy(t_eval_2).float())
    return (net,)


@app.cell
def _(sol_best):
    len(sol_best)
    return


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
def _(t_in_ps):
    1/t_in_ps
    return


@app.cell
def _(d2, net_to_latex, t_in_ps_1):
    print(net_to_latex(d2, amp_scale= 1/t_in_ps_1, freq_scale=1/t_in_ps_1))
    return


@app.cell
def _(d2, net_to_latex):
    print(net_to_latex(d2))
    return


@app.cell
def _(desired_dist, sol_best, torch):
    torch.norm(sol_best[-1]-desired_dist[-1])
    return


@app.cell
def _(get_energy, net, t_in_ps):
    get_energy(net)*t_in_ps
    return


@app.cell
def _():
    import sympy as sp

    return (sp,)


@app.cell
def _():
    import glob

    return


@app.cell
def _(desired_dist, plt, sol_best):
    label_1 = 'Energy: 8.7520'
    label1_1 = 'Energy: 6.3264'
    label2_1 = 'Energy: 6.2008'
    label3_1 = 'Energy: 6.1885'
    plt.figure()
    plt.plot(desired_dist[:, 0].detach().numpy(), desired_dist[:, 1].detach().numpy(), 'ko', label='desired')
    #.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy(), label=label_1)
    k = -92
    plt.plot(sol_best[k:, 0].detach().numpy(), sol_best[k:, 1].detach().numpy(), '.-')
    #plt.plot(sol2[:, 0].detach().numpy(), sol2[:, 1].detach().numpy(), 'g--', label=label2_1)
    #plt.plot(sol3[:, 0].detach().numpy(), sol3[:, 1].detach().numpy(), 'r--', label=label3_1)
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.legend(fontsize=12)
    plt.show()
    #plt.savefig('energy_1.pdf')
    return label2_1, label3_1, label_1


@app.cell
def _(label2_1, label3_1, label_1, np, plt):
    from matplotlib.collections import LineCollection

    def plot_fadeout(x, y, color, ax, n_segments=100):
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        # Alpha goes from 0.2 to 1.0
        alphas = np.linspace(0.1, .9, len(segments))

        for i, (seg, alpha) in enumerate(zip(segments, alphas)):
            ax.plot(seg[:, 0], seg[:, 1], color=color, alpha=alpha, linewidth=1.5)

    fig, ax23 = plt.subplots(figsize=(8, 6))

    # Add legend manually
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color='blue', linewidth=2, label=label_1),
                       Line2D([0], [0], color='green', linewidth=2, label=label2_1),
                       Line2D([0], [0], color='red', linewidth=2, label=label3_1)]
    ax23.legend(handles=legend_elements, fontsize=12)
    plt.show()
    return (Line2D,)


@app.cell
def _(np):
    def plot_fadeout_styled(x, y, color, ax, linestyle='-', n_segments=100, linewidth=1.5):
        """Plot with fade-in effect and custom line style"""
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        # Alpha goes from 0.2 to 1.0
        alphas = np.linspace(0.1, .7, len(segments))

        for i, (seg, alpha) in enumerate(zip(segments, alphas)):
            ax.plot(seg[:, 0], seg[:, 1], color=color, alpha=alpha, 
                    linewidth=linewidth, linestyle=linestyle)
    def add_fading_arrows(x, y, ax, color, step=5, width=0.003):
        """Add fading arrows along a trajectory"""
        dx = np.diff(x)
        dy = np.diff(y)

        x_mid = x[:-1]
        y_mid = y[:-1]

        # Subsample to avoid clutter
        x_mid = x_mid[::step]
        y_mid = y_mid[::step]
        dx = dx[::step]
        dy = dy[::step]

        # Fade from 0.2 → 1.0 (same as your line)
        alphas = np.linspace(0.1, 1, len(x_mid))

        # Convert color to RGBA with varying alpha
        from matplotlib.colors import to_rgba
        base_color = to_rgba(color)

        colors = [(base_color[0], base_color[1], base_color[2], a) for a in alphas]

        ax.quiver(
            x_mid, y_mid,
            dx, dy,
            angles='xy',
            scale_units='xy',
            scale=1,
            color=colors,
            width=width,
            zorder=6
        )

    return add_fading_arrows, plot_fadeout_styled


@app.cell
def _():
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    return


@app.cell
def _(
    Line2D,
    add_fading_arrows,
    d,
    d2,
    d3,
    get_energy,
    np,
    plot_fadeout_styled,
    plt,
    sol,
    sol2,
    sol3,
    t_eval_1,
    t_eval_2,
    t_in_ps_1,
    torch,
):
    # Convert tensors to numpy
    sol_np = sol.detach().numpy()
    sol2_np = sol2.detach().numpy()
    sol3_np = sol3.detach().numpy()

    figab, axesab = plt.subplots(1, 2, figsize=(12, 5))
    figab.tight_layout(pad=3.5)
    ax_a = axesab[0]
    ax_b = axesab[1]
    plot_fadeout_styled(sol_np[:, 0], sol_np[:, 1], '#73C2FB', ax_a, linestyle='--', linewidth=2)
    add_fading_arrows(sol_np[:, 0], sol_np[:, 1], ax_a, '#73C2FB', step = 2)

    #plot_fadeout_styled(sol2_np[:, 0], sol2_np[:, 1], 'green', ax21, #linestyle='--', linewidth=2)
    add_fading_arrows(sol2_np[:, 0], sol2_np[:, 1], ax_a, 'green', step =1)

    #plot_fadeout_styled(sol3_np[:, 0], sol3_np[:, 1], 'red', ax21, linestyle=':', linewidth=2)
    add_fading_arrows(sol3_np[:, 0], sol3_np[:, 1], ax_a, 'red', step = 3)
    ax_a.set_xlabel('$X_0(t)$', fontsize=15)
    ax_a.set_ylabel('$X_1(t)$', fontsize=15)
    legend_elements33 = [
        Line2D([0], [0], color='#73C2FB', lw=2, linestyle='-', label='Energy: 1.38 (Reference Solution)'),
        Line2D([0], [0], color='green', lw=2, linestyle='--', label='Energy: 0.9763'),
        Line2D([0], [0], color='red', lw=2, linestyle=':', label='Energy: 0.9744'),
    ]

    #ax_a.legend(handles=legend_elements33)

    energy_0 = get_energy(d, torch.from_numpy(t_eval_2).float())* t_in_ps_1

    energy_2 = get_energy(d2, torch.from_numpy(t_eval_2).float())* t_in_ps_1
    energy_3 = get_energy(d3, torch.from_numpy(t_eval_2).float())* t_in_ps_1

    ax_inset = ax_b.inset_axes([0.14, 0.6, 0.39, 0.39])
    ax_inset.plot(t_eval_1* t_in_ps_1, np.array([d.get_output(t) for t in t_eval_1]), '#73C2FB')
    ax_inset.plot(t_eval_1*t_in_ps_1, np.array([d2.get_output(t) for t in t_eval_1]), 'g--')
    ax_inset.plot(t_eval_1*t_in_ps_1, np.array([d3.get_output(t) for t in t_eval_1]), 'r--')
    ax_inset.set_xlabel('Time (ps)', fontsize = 13)

    ax_inset.set_ylabel('E(t)', fontsize = 13)

    ax_b.plot(t_eval_2 * t_in_ps_1, energy_0, '#73C2FB')
    ax_b.plot(t_eval_2 * t_in_ps_1, energy_2, 'g--')
    ax_b.plot(t_eval_2 * t_in_ps_1, energy_3, 'r--')
    #plt.plot(t_eval*t_in_ps, sol1[:,0].detach().numpy(), '--')
    figab.legend(handles=legend_elements33, loc="lower center", ncol=3, fontsize = 15)
    ax_b.set_xlabel('Time (ps)', fontsize=15)
    ax_b.set_ylabel('Energy (t)', fontsize=15)
    plt.tight_layout()
    plt.savefig('energy.svg')
    plt.show()
    return energy_0, sol_np


@app.cell
def _(d3, get_energy, t_in_ps_1):
    get_energy(d3)*t_in_ps_1
    return


@app.cell
def _(d, DATA, get_l1_auc, np, ODEFunc, odeint, plt, t_eval_1, t_in_ps_1, torch, y0):
    dsparse_1 = torch.load(DATA / 'nets' / 'net3_0.001266675', weights_only= 0)
    dsparse_2 = torch.load(DATA / 'nets' / 'net3_0.007945326', weights_only = 0)
    dsparse_3 = torch.load(DATA / 'nets' / 'net3_0.00954248', weights_only = 0)

    print(get_l1_auc(d))
    print(get_l1_auc(dsparse_1))
    print(get_l1_auc(dsparse_2))
    print(get_l1_auc(dsparse_3))
    plt.plot(t_eval_1, np.array([d.get_output(t) for t in t_eval_1]))
    plt.plot(t_eval_1, np.array([dsparse_3.get_output(t) for t in t_eval_1]))
    plt.xlabel('time')
    plt.ylabel('A(t)')
    plt.title('Net')


    ode_funcsparse_1 = ODEFunc(dsparse_1)
    ode_funcsparse_2 = ODEFunc(dsparse_2)
    ode_funcsparse_3 = ODEFunc(dsparse_3)
    #sol = odeint(ode_func, y0, torch.from_numpy(t_eval_1).float())
    solsparse_1 = odeint(ode_funcsparse_1, y0, torch.from_numpy(t_eval_1).float())
    solsparse_2 = odeint(ode_funcsparse_2, y0, torch.from_numpy(t_eval_1).float())
    solsparse_3 = odeint(ode_funcsparse_3, y0, torch.from_numpy(t_eval_1).float())
    plt.figure()
    #plt.plot(t_eval_1 * t_in_ps_1, sol[:, 0].detach().numpy())
    plt.plot(t_eval_1 * t_in_ps_1, solsparse_3[:, 0].detach().numpy())
    plt.xlabel('Time (ps)')
    plt.ylabel('$X_0(t$)', fontsize=15)
    plt.figure()
    #plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(solsparse_1[:, 0].detach().numpy(), solsparse_1[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.figure()
    #plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(solsparse_2[:, 0].detach().numpy(), solsparse_2[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.show()
    return (
        dsparse_1,
        dsparse_2,
        dsparse_3,
        solsparse_1,
        solsparse_2,
        solsparse_3,
    )


@app.cell
def _(plt, sol, solsparse_1, solsparse_2, solsparse_3):

    plt.figure()
    plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(solsparse_1[:, 0].detach().numpy(), solsparse_1[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.figure()
    plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(solsparse_2[:, 0].detach().numpy(), solsparse_2[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.show()
    plt.figure()
    plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(solsparse_3[:, 0].detach().numpy(), solsparse_3[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.show()
    return


@app.cell
def _(dsparse_1):
    n  = 3
    def value(x, number_of_points = n):
            return float(str('%.'+str(number_of_points)+'f')%(x))
    value(list(dsparse_1.parameters())[1][1])
    return


@app.cell
def _(dsparse_1, dsparse_2, dsparse_3, sp):
    def sprint(net, n=3):
        x = sp.Symbol('x')

        def value(x, number_of_points=n):
            return float(str('%.' + str(number_of_points) + 'f') % x)
        netlist = list(net.parameters())
        expr = value(netlist[-1])
        for i in range(len(netlist[-2][0])):
            a = value(netlist[-2][0][i])
            b = value(netlist[0][i])
            c = value(netlist[1][i])
            expr = expr + a * sp.sin(b * x + c)
        print(expr)
    sprint(dsparse_1)
    sprint(dsparse_2)
    sprint(dsparse_3, n=5)
    return (sprint,)


@app.cell
def _(DATA, get_l1_auc, ODEFunc, odeint, plt, sol, sprint, t_eval_1, t_in_ps_1, torch, y0):
    d1_4 = torch.load(DATA / 'nets' / 'net_0.0036408578', weights_only=0)
    sprint(d1_4)
    print('L1 norm and AUC : ' + str([float(i) for i in list(get_l1_auc(d1_4))]))
    ode_func1_4 = ODEFunc(d1_4)
    sol1_4 = odeint(ode_func1_4, y0, torch.from_numpy(t_eval_1).float())
    plt.figure()
    plt.plot(t_eval_1 * t_in_ps_1, sol[:, 0].detach().numpy())
    plt.plot(t_eval_1 * t_in_ps_1, sol1_4[:, 0].detach().numpy())
    plt.xlabel('Time (ps)')
    plt.ylabel('$X_0(t$)', fontsize=15)
    plt.figure()
    #plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(sol1_4[:, 0].detach().numpy(), sol1_4[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.show()
    return


@app.cell
def _(DATA, get_l1_auc, ODEFunc, odeint, plt, sol, sprint, t_eval_1, t_in_ps_1, torch, y0):
    d1_3 = torch.load(DATA / 'nets' / 'net_0.003363917', weights_only=0)
    sprint(d1_3)
    print('L1 norm and AUC : ' + str([float(i) for i in list(get_l1_auc(d1_3))]))
    ode_func1_3 = ODEFunc(d1_3)
    sol1_3 = odeint(ode_func1_3, y0, torch.from_numpy(t_eval_1).float())
    plt.figure()
    plt.plot(t_eval_1 * t_in_ps_1, sol[:, 0].detach().numpy())
    plt.plot(t_eval_1 * t_in_ps_1, sol1_3[:, 0].detach().numpy())
    plt.xlabel('Time (ps)')
    plt.ylabel('$X_0(t$)', fontsize=15)
    plt.figure()
    plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(sol1_3[:, 0].detach().numpy(), sol1_3[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.show()
    return


@app.cell
def _(DATA, get_l1_auc, ODEFunc, odeint, plt, sol, sprint, t_eval_1, t_in_ps_1, torch, y0):
    d1_2 = torch.load(DATA / 'nets' / 'net_0.0034906124', weights_only=0)
    sprint(d1_2)
    print('L1 norm and AUC : ' + str([float(i) for i in list(get_l1_auc(d1_2))]))
    ode_func1_2 = ODEFunc(d1_2)
    sol1_2 = odeint(ode_func1_2, y0, torch.from_numpy(t_eval_1).float())
    plt.figure()
    plt.plot(t_eval_1 * t_in_ps_1, sol[:, 0].detach().numpy())
    plt.plot(t_eval_1 * t_in_ps_1, sol1_2[:, 0].detach().numpy())
    plt.xlabel('Time (ps)')
    plt.ylabel('$X_0(t$)', fontsize=15)
    plt.show()
    plt.figure()
    plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(sol1_2[:, 0].detach().numpy(), sol1_2[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.show()
    return


@app.cell
def _(DATA, torch):
    d1_t = torch.load(DATA / 'nets' / 'net_0.0036408578', weights_only=0)
    d1_t
    return (d1_t,)


@app.cell
def _(d1_t):
    d1_t['state']
    return


@app.cell
def _(DATA, get_l1_auc, ODEFunc, odeint, plt, sol, sprint, t_eval_1, t_in_ps_1, torch, y0):
    d1_5 = torch.load(DATA / 'nets' / 'net_0.0036408578', weights_only=0)
    d1_5.fc1.weight = torch.nn.Parameter(torch.tensor([[2.55, 0.303, 2.923]]).T)
    d1_5.fc2.weight = torch.nn.Parameter(torch.tensor([[0.269, 0.2695, 0.25525]]))
    d1_5.fc1.bias = torch.nn.Parameter(torch.tensor([0.9342, 0.1295, -0.9643]))
    d1_5.fc2.bias = torch.nn.Parameter(torch.tensor([-0.1978]))
    sprint(d1_5, n=5)
    print('L1 norm and AUC : ' + str([float(i) for i in list(get_l1_auc(d1_5))]))
    ode_func1_5 = ODEFunc(d1_5)
    sol1_5 = odeint(ode_func1_5, y0, torch.from_numpy(t_eval_1).float())
    plt.figure()
    #plt.plot(t_eval_1 * t_in_ps_1, sol[:, 0].detach().numpy())
    plt.plot(t_eval_1 * t_in_ps_1, sol1_5[:, 0].detach().numpy())
    plt.xlabel('Time (ps)')
    plt.ylabel('$X_0(t$)', fontsize=15)
    plt.show()
    plt.figure()
    plt.plot(sol[:, 0].detach().numpy(), sol[:, 1].detach().numpy())
    plt.plot(sol1_5[:, 0].detach().numpy(), sol1_5[:, 1].detach().numpy())
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.show()
    return d1_5, sol1_5


@app.cell
def _(t_in_ps):
    6.5109*t_in_ps
    return


@app.cell
def _(
    Line2D,
    add_fading_arrows,
    d,
    d1_5,
    dsparse_1,
    energy_0,
    get_energy,
    np,
    plot_fadeout_styled,
    plt,
    sol1_5,
    sol_np,
    solsparse_1,
    t_eval_1,
    t_eval_2,
    t_in_ps_1,
    torch,
):

    solsparse_1_np = solsparse_1.detach().numpy()
    sol1_5_np = sol1_5.detach().numpy()

    figcd, axescd = plt.subplots(1, 2, figsize=(12, 5))
    figcd.tight_layout(pad=3.5)
    ax_c = axescd[0]
    ax_d = axescd[1]
    plot_fadeout_styled(sol_np[:, 0], sol_np[:, 1], '#73C2FB', ax_c, linestyle='dotted', linewidth=2)
    add_fading_arrows(sol_np[:, 0], sol_np[:, 1], ax_c, '#73C2FB', step = 2)
    plot_fadeout_styled(sol1_5_np[:, 0], sol1_5_np[:, 1], 'orange', ax_c, linestyle=':', linewidth=1)
    add_fading_arrows(sol1_5_np[:, 0], sol1_5_np[:, 1], ax_c, 'orange', step = 2)
    #plot_fadeout_styled(solsparse_1_np[:, 0], solsparse_1_np[:, 1], 'magenta', ax_c ,linestyle='--', linewidth=2)
    add_fading_arrows(solsparse_1_np[:, 0], solsparse_1_np[:, 1], ax_c, 'magenta', step =2)


    ax_c.set_xlabel('$X_0(t)$', fontsize=15)
    ax_c.set_ylabel('$X_1(t)$', fontsize=15)
    legend_elements2 = [
        Line2D([0], [0], color='#73C2FB', lw=2, linestyle='-', label='50 modes (Reference Solution)'),
        Line2D([0], [0], color='orange', lw=2, linestyle='-', label='Three modes'),
        Line2D([0], [0], color='magenta', lw=2, linestyle='-', label='Two modes'),
    ]
    #ax_a.legend(handles=legend_elements33)

    #energy_0 = get_energy(d, torch.from_numpy(t_eval_2).float())* t_in_ps_1

    energy_sparse_1 = get_energy(dsparse_1, torch.from_numpy(t_eval_2).float())* t_in_ps_1
    energy_1_5 = get_energy(d1_5, torch.from_numpy(t_eval_2).float())* t_in_ps_1

    ax_inset_2 = ax_d.inset_axes([0.69, 0.75, 0.24, 0.24])
    ax_d.plot(t_eval_1* t_in_ps_1, np.array([d.get_output(t) for t in t_eval_1]), color ='#73C2FB')
    ax_d.plot(t_eval_1*t_in_ps_1, np.array([dsparse_1.get_output(t) for t in t_eval_1]), '--',color = 'magenta')
    ax_d.plot(t_eval_1*t_in_ps_1, np.array([d1_5.get_output(t) for t in t_eval_1]), '--', color ='orange')
    ax_d.set_xlabel('Time (ps)', fontsize = 13)

    ax_d.set_ylabel('E(t)', fontsize = 13)

    ax_inset_2.plot(t_eval_2 * t_in_ps_1, energy_0, color = '#73C2FB')
    ax_inset_2.plot(t_eval_2 * t_in_ps_1, energy_sparse_1, 'magenta')
    ax_inset_2.plot(t_eval_2 * t_in_ps_1, energy_1_5, 'orange')
    #plt.plot(t_eval*t_in_ps, sol1[:,0].detach().numpy(), '--')
    figcd.legend(handles=legend_elements2, loc="lower center", ncol=3, fontsize = 15)
    ax_inset_2.set_xlabel('Time (ps)', fontsize=9)
    ax_inset_2.set_ylabel('Energy (t)', fontsize=9)
    plt.tight_layout()
    plt.savefig('sparse.svg')
    plt.show()
    return


@app.cell
def _(
    Line2D,
    d,
    d1_5,
    d2,
    d3,
    dsparse_1,
    np,
    plt,
    sol,
    sol1_5,
    sol2,
    sol3,
    solsparse_1,
    t_eval_1,
    t_in_ps_1,
):
    # roster: (net, phase-space solution, color, linestyle, label)
    _curves = [
        (d,         sol,         '#73C2FB', '-',  'Reference (50 modes)'),
        (d2,        sol2,        'green',   '--', 'Energy: 0.9763'),
        (d3,        sol3,        'red',     '--', 'Energy: 0.9744'),
        (dsparse_1, solsparse_1, 'magenta', '-.', 'Two modes'),
        (d1_5,      sol1_5,      'orange',  ':',  'Three modes'),
    ]

    _fig, (_ax_traj, _ax_force) = plt.subplots(1, 2, figsize=(13, 5))

    # panel 1: phase-space trajectories X0 vs X1
    for _net, _s, _c, _ls, _lbl in _curves:
        _sn = _s.detach().numpy()
        _ax_traj.plot(_sn[:, 0], _sn[:, 1], color=_c, linestyle=_ls, linewidth=2)
    _ax_traj.set_xlabel('$X_0(t)$', fontsize=15)
    _ax_traj.set_ylabel('$X_1(t)$', fontsize=15)

    # panel 2: forcing protocols E(t)
    for _net, _s, _c, _ls, _lbl in _curves:
        _e = np.array([_net.get_output(_t) for _t in t_eval_1])
        _ax_force.plot(t_eval_1 * t_in_ps_1, _e, color=_c, linestyle=_ls, linewidth=2)
    _ax_force.set_xlabel('Time (ps)', fontsize=15)
    _ax_force.set_ylabel('E(t)', fontsize=15)

    # single shared legend
    _legend = [Line2D([0], [0], color=_c, lw=2, linestyle=_ls, label=_lbl)
               for _net, _s, _c, _ls, _lbl in _curves]
    _fig.legend(handles=_legend, loc='lower center', ncol=5, fontsize=12)
    _fig.tight_layout(rect=[0, 0.08, 1, 1])
    plt.show()
    return


@app.cell
def _(
    Line2D,
    d,
    d1_5,
    d2,
    d3,
    dsparse_1,
    np,
    plt,
    sol,
    sol1_5,
    sol2,
    sol3,
    solsparse_1,
    t_eval_1,
    t_in_ps_1,
):
    _curves = [
        (d,         sol,         '#73C2FB', '-',  'Reference (50 modes)'),
        (d,         sol,         '#73C2FB', '-',  'Reference (50 modes)'),
        (d2,        sol2,        'green',   '--', 'Energy: 0.9763'),
        (d3,        sol3,        'red',     '--', 'Energy: 0.9744'),
        (dsparse_1, solsparse_1, 'magenta', '-.', 'Two modes'),
       (d1_5,      sol1_5,      'orange',  ':',  'Three modes'),
    ]

    _fig = plt.figure(figsize=(13, 7))
    _gs = _fig.add_gridspec(len(_curves), 2, width_ratios=[1.3, 1])

    # panel 1 (left): all phase-space trajectories X0 vs X1 overlaid
    _ax_traj = _fig.add_subplot(_gs[:, 0])
    for _net, _s, _c, _ls, _lbl in _curves:
        _sn = _s.detach().numpy()
        _ax_traj.plot(_sn[:, 0], _sn[:, 1], color=_c, linestyle=_ls, linewidth=2)
    _ax_traj.set_xlabel('$X_0(t)$', fontsize=15)
    _ax_traj.set_ylabel('$X_1(t)$', fontsize=15)

    # panel 2 (right): forcing protocols E(t), one per row, vertically stacked
    _force_axes = []
    for _i, (_net, _s, _c, _ls, _lbl) in enumerate(_curves):
        _ax = _fig.add_subplot(_gs[_i, 1],
                               sharex=_force_axes[0] if _force_axes else None)
        _force_axes.append(_ax)
        _e = np.array([_net.get_output(_t) for _t in t_eval_1])
        _ax.plot(t_eval_1 * t_in_ps_1, _e, color=_c)
        _ax.set_ylabel('E(t)', fontsize=10)
        if _i < len(_curves) - 1:
            plt.setp(_ax.get_xticklabels(), visible=False)
        else:
            _ax.set_xlabel('Time (ps)', fontsize=13)

    _legend = [Line2D([0], [0], color=_c, lw=2, linestyle=_ls, label=_lbl)
               for _net, _s, _c, _ls, _lbl in _curves]
    _fig.legend(handles=_legend, loc='lower center', ncol=5, fontsize=12)
    _fig.tight_layout(rect=[0, 0.06, 1, 1])
    _fig
    return


@app.cell
def _(get_energy2, net, t_in_ps_1):
    get_energy2(net)/t_in_ps_1
    return


@app.cell
def _(
    Line2D,
    d1_5,
    d2,
    d3,
    desired_dist,
    dsparse_1,
    net,
    np,
    plt,
    sol1_5,
    sol2,
    sol3,
    sol_best,
    solsparse_1,
    t_eval_1,
    t_in_ps_1,
):
    _curves = [
        (net,         sol_best,         '#73C2FB', '-',  'Original (50 modes)'),
         (net,         sol_best,         'white', '-',  ''),
        (d2,        sol2,        'green',   '-', r'$\mathcal{J}_{\mathrm{fluence}}$: 39.3797 $\mathrm{amu}/(\mathring{A} \cdot\mathrm{ps})$'),
        (d3,        sol3,        'red',     '-', r'$\mathcal{J}_{\mathrm{fluence}}$: 39.3016 $\mathrm{amu}/(\mathring{A} \cdot\mathrm{ps})$'),
        (dsparse_1, solsparse_1, 'magenta', '-', 'Two modes'),
        (d1_5,     sol1_5,      'orange',  '-',  'Three modes'),
    ]
    _n = len(_curves)-1

    # both columns are vertical stacks; each column shares one y-axis (sharey='col')
    # and rows touch (hspace=0) so each column reads as a single merged axis
    _fig, _axes = plt.subplots(
        _n, 2, figsize=(10, 2.2 * _n),
        sharex='col', sharey='col',
        gridspec_kw={'hspace': 0, 'wspace': 0.3},
    )

    for _i, (_net, _s, _c, _ls, _lbl) in enumerate(_curves):
        if _i != 1:
            if _i > 1:
                _i -=1
            _ax_t, _ax_f = _axes[_i, 0], _axes[_i, 1]

            _sn = _s.detach().numpy()
            _ax_t.plot(desired_dist[:, 0].detach().numpy(), desired_dist[:, 1].detach().numpy()/ t_in_ps_1, '.', color = 'slategrey', label = '')
            _ax_t.plot(_sn[:, 0], _sn[:, 1]/ t_in_ps_1, color=_c, linestyle=_ls, linewidth=2)

            _e = np.array([_net.get_output(_t)/ t_in_ps_1 for _t in t_eval_1])
            _ax_f.plot(t_eval_1 * t_in_ps_1, _e, color=_c, linestyle=_ls, linewidth=1.5)

            if _i < _n - 1:                       # x tick labels only on the bottom row
                plt.setp(_ax_t.get_xticklabels(), visible=False)
                plt.setp(_ax_f.get_xticklabels(), visible=False)

    _axes[-1, 0].set_xlabel(r'$X(t)(\mathring{A})$', fontsize=18)
    _axes[-1, 1].set_xlabel('Time (ps)', fontsize=18)
    _axes[_n // 2, 0].set_ylabel(r'$\dot{X}(t)(\mathring{A}/ps)$', fontsize=18)
    _axes[_n // 2, 1].set_ylabel(r'$F(t)( \sqrt{\mathrm{amu}/\mathring{A}}/\mathrm{ps})$', fontsize=18)

    _legend = [Line2D([0], [0], color=_c, lw=2, linestyle=_ls, label=_lbl)
               for _net, _s, _c, _ls, _lbl in _curves]

    _fig.legend(handles=_legend, loc='lower center', ncol=3, fontsize=14,
               bbox_to_anchor=(0.49, -0.03))  
    _fig.tight_layout(rect=[0, 0.05, 1, 1])
    _fig.savefig('figure_6.svg', dpi = 500, bbox_inches ='tight')
    _fig
    return


@app.cell
def _():
    _i
    return


@app.cell
def _(d1_5, net, np, plt, t_eval_1):
    plt.plot(np.array([net.get_output(_t) for _t in t_eval_1]))
    #plt.plot(np.array([d3.get_output(_t) for _t in t_eval_1]))
    plt.plot(np.array([d1_5.get_output(_t) for _t in t_eval_1]))
    return


@app.cell
def _(d1_5, d2, d3, net, np, t_eval_1):
    for _net in [net, d2, d3, d1_5]:
        print(np.sum(np.abs(np.array([_net.get_output(_t) for _t in t_eval_1]))))
    return


@app.cell
def _(get_l1_auc, net):
    get_l1_auc(net)
    return


@app.cell
def _(d2, get_l1_auc):
    get_l1_auc(d2)
    return


@app.cell
def _(d1_5, get_l1_auc):
    get_l1_auc(d1_5)
    return


if __name__ == "__main__":
    app.run()
