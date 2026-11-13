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
def _(energies):
    energies
    return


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
        energies,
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
def _(bi_yinterp, plt, x):
    plt.plot(x, [bi_yinterp(x_value) for x_value in x])
    plt.xlim([-0.5, 0.5])
    return


@app.cell
def _(ini):
    ini
    return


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
def _(t_in_ps_1):
    -0.5/t_in_ps_1
    return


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

    class ODEFunc_unforced(nn.Module):

        def __init__(self, nn_model):
            super(ODEFunc_unforced, self).__init__()
            self.nn_model = nn_model

        def forward(self, t, y):
            t_tensor = t.view(1, 1)
            x, v = y
            dxdt = x
    # Differential equation solver using torchdiffeq's odeint
            dydt = torch.zeros_like(y)
            dydt[0] = v
            nn_field = self.nn_model(t_tensor)
            dvdt = -(pes_interpolant(x)) / bi_mass_1 - 0.05 * v
            dydt[1] = dvdt
            return dydt

    def get_l1_auc(net):
        inputs = torch.linspace(0, t_eval[-1], 300).unsqueeze(1).repeat(1, 1)
        outputs = torch.abs(net(inputs) )** 2
        auc = torch.trapz(outputs.squeeze(), inputs.squeeze(), dim=0)
        l1_norm = torch.norm(net.fc2.weight, 1)
        return (l1_norm, auc)

    return ODEFunc, ODEFunc_unforced, SimpleFNN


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
def _(t_eval_1):
    len(t_eval_1)
    return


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


    return


@app.cell
def _(sol_u):
    sol_u
    return


@app.cell
def _(t_eval):
    t_eval
    return


@app.cell
def _(d1, t_eval, t_in_ps, torch):
    def get_energy2(net):
        inputs = torch.linspace(0, t_eval[-1], 300).unsqueeze(1).repeat(1, 1)
        outputs = (net(inputs) )** 2
        auc = torch.trapz(outputs.squeeze(), inputs.squeeze(), dim=0)
        return auc

    get_energy2(d1)*t_in_ps
    return


@app.cell
def _(d22):
    d22.state_dict()
    return


@app.cell
def _(DATA, net, torch):
    d22 = torch.load(DATA / 'nets' / 'net_0.007470267', weights_only = 0)
    net.fc1.weight = d22.fc1.weight
    return (d22,)


@app.cell
def _(net):
    net.cut
    return


@app.cell
def _(y0):
    y0[0]
    return


@app.cell
def _(d, DATA, np, ODEFunc, ODEFunc_unforced, odeint, t_eval, t_in_ps_1, torch, y0):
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
    ode_func_u = ODEFunc_unforced(d)
    sol = odeint(ode_func, y0, torch.from_numpy(t_eval).float())
    #sol_u = odeint(ode_func_u, desired_dist[-1], torch.from_numpy(5.0*t_eval).float())
    return d1, ode_func_u, sol, t_eval_2


@app.cell
def _(desired_dist, ode_func_u, odeint, t_eval, torch):
    sol_u = odeint(ode_func_u, desired_dist[-1], torch.from_numpy(t_eval).float())
    return (sol_u,)


@app.cell
def _(t_eval):
    len(t_eval)
    return


@app.cell
def _(t_eval, t_in_ps):
    t_eval[-1]*t_in_ps
    return


@app.cell
def _(sol_u):
    sol_u
    return


@app.cell
def _(sol_u, t_eval, t_in_ps):
    (sol_u[1:]-sol_u[:-1])/(t_eval[1]*t_in_ps)
    return


@app.cell
def _(DATA, params, torch):
    params_2 = torch.load(DATA / 'models' / 'best_model_draman_omega66645476.pt',weights_only=False)
    params_3 = torch.load(DATA / 'models' / 'best_model_draman_z86330051.pt',weights_only=False)
    params_2['model_state_dict']['fc1.weight']- params['model_state_dict']['fc1.weight']
    return (params_2,)


@app.cell
def _(params_2):
    params_2['model_state_dict']['fc1.weight']#-params_2['model_state_dict']['fc1.weight']
    return


@app.cell
def _(net):
    len(net.fc2.weight[3:])
    return


@app.cell
def _(net, torch):
    1*torch.norm(net.fc1.weight[3:5], p =1)
    return


@app.cell
def _(net, torch):
    1*torch.norm(net.fc2.weight[0][3:5], p =1)
    return


@app.cell
def _(net, torch):
    1*torch.norm(net.fc1.weight, p =1)
    return


@app.cell
def _(net):
    net.fc1.weight[3]= 10
    return


@app.cell
def _(DATA, ODEFunc, odeint, SimpleFNN, t_eval_2, torch, y0):
    params = torch.load(DATA / 'models' / 'best_model_draman_omega848421427.pt', weights_only=False)
    epsilon = 0.000
    for k_3, v in params['model_state_dict'].items():
        params['model_state_dict'][k_3] += epsilon * torch.rand_like(v)
    print(params['model_state_dict'])
    cfg = params["model_config"]
    net = SimpleFNN(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        output_size=cfg["output_size"],
    )


    # 5. Load weights
    net.load_state_dict(params["model_state_dict"])
    ode_func_best = ODEFunc(net)
    sol_best = odeint(ode_func_best, y0, torch.from_numpy(t_eval_2).float())
    return net, params, sol_best


@app.cell
def _(t_eval):
    t_eval[-1]
    return


@app.cell
def _():
    import glob

    return


@app.cell
def _(desired_dist, plt, sol, sol_best):
    label_1 = 'Energy: 8.7520'
    label1_1 = 'Energy: 6.3264'
    label2_1 = 'Energy: 6.2008'
    label3_1 = 'Energy: 6.1885'
    plt.figure()
    plt.plot(desired_dist[:, 0].detach().numpy(), desired_dist[:, 1].detach().numpy(), 'o',color = 'slategrey', label='Reference Distribution')
    k = -92*20
    plt.plot(sol[k:, 0].detach().numpy(), sol[k:, 1].detach().numpy(), label=label_1)
    #plt.plot(sol_u[:, 0].detach().numpy(), sol_u[:, 1].detach().numpy())
    plt.plot(sol_best[k:, 0].detach().numpy(), sol_best[k:, 1].detach().numpy(), '.-')
    #plt.plot(sol2[:, 0].detach().numpy(), sol2[:, 1].detach().numpy(), 'g--', label=label2_1)
    #plt.plot(sol3[:, 0].detach().numpy(), sol3[:, 1].detach().numpy(), 'r--', label=label3_1)
    plt.xlabel('$X_0(t$)', fontsize=15)
    plt.ylabel('$X_1(t$)', fontsize=15)
    plt.legend(fontsize=12)
    plt.show()
    #plt.savefig('energy_1.pdf')
    return (k,)


@app.cell
def _(desired_dist, np, plt, sol, sol_u):
    from matplotlib.collections import LineCollection
    def plot_a():
        k = -92 * 20
        x_match = sol[k:, 0].detach().numpy()
        y_match = sol[k:, 1].detach().numpy()

        x0, y0 = -0.236, 0.0          # initial condition
        x1, y1 = x_match[0], y_match[0]  # start of matched (t=6.3) solution

        # --- squiggle: sine perturbation transverse to the straight-line path ---
        n_pts = 400
        s = np.linspace(0, 1, n_pts)          # param along path
        base_x = x0 + (x1 - x0) * s
        base_y = y0 + (y1 - y0) * s


        # direction of travel and its perpendicular
        dx, dy = (x1 - x0), (y1 - y0)
        length = np.hypot(dx, dy)
        perp_x, perp_y = -dy / length, dx / length

        amp = 0.2* length                  # base loop radius, relative to path length
        envelope = 1 +  s             # grows from half-amplitude to full amplitude
        theta = 4 * np.pi * s                # number of loops ~ theta_max / (2*pi) = 3
        # smooth taper: full amplitude until s=0.85, then eases to 0 by s=1 (sine-based landing)
        taper = np.ones_like(s)
        tail = s > 0.85
        taper[tail] = np.cos((s[tail] - 0.85) / 0.15 * (np.pi / 2))

        envelope = envelope * taper

        loop_along = amp * envelope * np.cos(theta)   # component along the direct path
        loop_perp  = amp * envelope * np.sin(theta)   # component transverse to it

        x_transient = base_x + loop_along * (dx / length) + loop_perp * perp_x
        y_transient = base_y + loop_along * (dy / length) + loop_perp * perp_y
        x_transient[-1], y_transient[-1] = x1, y1   # force exact join

        # --- plot ---
        c_ref       = '#9099A2'   # neutral grey, background
        c_transient = '#8FA8D8'   # light blue - forced, still settling
        c_matched   = '#1F3B73'   # deep navy - forced, converged/matched
        c_decay     = '#D97B29'   # warm orange - clearly a different regime (unforced)
        plt.figure(figsize=(7, 6))

        plt.plot(desired_dist[:, 0].detach().numpy(), desired_dist[:, 1].detach().numpy(),
             'o', color='darkslategrey', alpha=0.9, markersize=5, label='Reference Distribution')


        plt.plot(x_transient, y_transient, color=c_matched, lw=2, alpha=0.85,
            label=r'Trajectory, $0 < t < 6.36\,\mathrm{ps}$ (illustration)', zorder=2)
        # simple envelope: thick, faint line behind the matched curve
        # simple envelope: thick, faint line behind the matched curve (no separate legend entry)
        plt.plot(x_match, y_match, color=c_transient, lw=12, alpha=0.15, zorder=1,
                 solid_capstyle='round')

        plt.plot(x_match, y_match, color=c_transient, lw=2.5, label=r'Forced trajectory ($6.36\,\mathrm{ps} < t< 7\,\mathrm{ps}$)', zorder=3)

        plt.plot(sol_u[:, 0].detach().numpy(), sol_u[:, 1].detach().numpy(),
             color=c_decay, lw=2, linestyle='--', label='Unforced decay', zorder=3)

        plt.xlabel('$X_0(t)$', fontsize=15)
        plt.ylabel('$X_1(t)$', fontsize=15)
        plt.legend(fontsize=11, loc ='lower left')
        plt.tight_layout()
        plt.show()

    return (plot_a,)


@app.cell
def _(sol_best):
    sol_best
    return


@app.cell
def _(plot_a):
    plot_a()
    return


@app.cell
def _(x_min):
    x_min
    return


@app.cell
def _(desired_dist, plt, sol, t_in_ps):
    def plot_a2():
        k = -92 * 20
        #sol = sol/t_in_ps
        #desired_dist = desired_dist/t_in_ps
        x_match = sol[k:, 0].detach().numpy()
        y_match = sol[k:, 1].detach().numpy()/t_in_ps
        x_transient = sol[:k, 0].detach().numpy()
        y_transient = sol[:k, 1].detach().numpy()/t_in_ps

        x0, y0 = -0.236, 0.0          # initial condition
        x1, y1 = x_match[0], y_match[0]  # start of matched (t=6.3) solution


        # --- plot ---
        c_ref       = '#9099A2'   # neutral grey, background
        c_transient = '#8FA8D8'   # light blue - forced, still settling
        c_matched   = '#D97B29'   # deep navy - forced, converged/matched
        c_decay     = '#D97B29'   # warm orange - clearly a different regime (unforced)
        plt.figure(figsize=(7, 6))

        plt.plot(desired_dist[:, 0].detach().numpy(), desired_dist[:, 1].detach().numpy()/t_in_ps,
             'o', color='darkgreen', alpha=0.9, markersize=7, label='Reference Distribution')


        plt.plot(x_transient, y_transient,'-', color=c_matched, lw=2, alpha=0.85,
            label=r'Forced trajectory ($0 < t < 6.36\,\mathrm{ps}$) ', zorder=2)
        # simple envelope: thick, faint line behind the matched curve
        # simple envelope: thick, faint line behind the matched curve (no separate legend entry)
        plt.plot(x_match, y_match, color=c_transient, lw=12, alpha=0.15, zorder=1,
                 solid_capstyle='round')
        print(len(x_match))
        plt.plot(x_match[::20], y_match[::20], '.-',color=c_transient, lw=2, label=r'Forced trajectory ($6.36\,\mathrm{ps} < t< 7\,\mathrm{ps}$)', zorder=3)

        #plt.plot(sol_u[:, 0].detach().numpy(), sol_u[:, 1].detach().numpy(),
         #    color=c_decay, lw=2, linestyle='--', label='Unforced decay', zorder=3)

        plt.xlabel(r'$X(t)(\mathring{A})$', fontsize=15)
        plt.ylabel(r'$\dot{X}(t)(\mathring{A}/ps)$', fontsize=15)
        plt.legend(fontsize=12, loc ='lower left')
        plt.legend(bbox_to_anchor=(-.06, 1.13), loc='upper left', ncol = 2)

        plt.tight_layout()
        plt.savefig('figure_5_b.svg', dpi=500, bbox_inches='tight')
        plt.show()

    plot_a2()
    return


@app.cell
def _(desired_dist, np, plt, sol):
    def plot_b():
        k = -92 * 20

        x_match = sol[k:, 0].detach().numpy()
        y_match = sol[k:, 1].detach().numpy()

        x0, y0 = -0.236, 0.0          # initial condition
        x1, y1 = x_match[50*20], y_match[50*20]  # start of matched (t=6.3) solution

        # --- squiggle: sine perturbation transverse to the straight-line path ---
        n_pts = 400
        s = np.linspace(0, 1, n_pts)          # param along path
        base_x = x0 + (x1 - x0) * s
        base_y = y0 + (y1 - y0) * s

        # direction of travel and its perpendicular, so the wiggle is transverse
        dx, dy = (x1 - x0), (y1 - y0)
        length = np.hypot(dx, dy)
        perp_x, perp_y = -dy / length, dx / length

        amp = 0.08 * length                    # tweak amplitude relative to path length
        freq = 6                             # tweak number of oscillations
        wiggle = amp * np.sin(freq * np.pi * s)

        x_transient = base_x + wiggle * perp_x
        y_transient = base_y + wiggle * perp_y
        x_transient[-1], y_transient[-1] = x1, y1   # force exact join


        # --- plot ---
        c_ref       = '#9099A2'   # neutral grey, background
        c_transient = '#8FA8D8'   # light blue - forced, still settling
        c_matched   = '#1F3B73'   # deep navy - forced, converged/matched
        c_decay     = '#D97B29'   # warm orange - clearly a different regime (unforced)
        plt.figure(figsize=(7, 6))

        plt.plot(desired_dist[:, 0].detach().numpy(), desired_dist[:, 1].detach().numpy(),
             'o', color='darkslategrey', alpha=0.9, markersize=5, label='Reference Distribution')


        plt.plot(x_transient, y_transient, color=c_matched, lw=2, alpha=0.85,
            label=r'Trajectory, $0 < t < 6.36\,\mathrm{ps}$ (illustration)', zorder=2)
        # simple envelope: thick, faint line behind the matched curve
        # simple envelope: thick, faint line behind the matched curve (no separate legend entry)
        plt.plot(x_match, y_match, color=c_transient, lw=12, alpha=0.15, zorder=1,
                 solid_capstyle='round')


        plt.xlabel('$X_0(t)$', fontsize=15)
        plt.ylabel('$X_1(t)$', fontsize=15)
        plt.legend(fontsize=11, loc ='lower left')
        plt.tight_layout()
        plt.show()

    return


@app.cell
def _(plot_c):
    plot_c()
    return


@app.cell
def _(desired_dist, k, np, plt, sol):
    def plot_c():
        x_match = sol[k:, 0].detach().numpy()
        y_match = sol[k:, 1].detach().numpy()

        x0, y0 = -0.236, 0.0          # initial condition
        x1, y1 = x_match[50*20], y_match[50*20]  # start of matched (t=6.3) solution


        # ============================================================
        # Construct illustrative transient trajectory
        # ============================================================

        n_pts = 400
        s = np.linspace(0, 1, n_pts)   # parameter along path

        # Straight-line path
        base_x = x0 + (x1 - x0) * s
        base_y = y0 + (y1 - y0) * s

        # Direction of travel and perpendicular direction
        dx, dy = (x1 - x0), (y1 - y0)
        length = np.hypot(dx, dy)

        perp_x = -dy / length
        perp_y =  dx / length

        # Transverse oscillation
        amp = 0.08 * length
        freq = 5.2

        wiggle = amp * np.sin(freq * np.pi * s)

        x_transient = base_x + wiggle * perp_x
        y_transient = base_y + wiggle * perp_y


        # ============================================================
        # Plot
        # ============================================================

        c_ref       = '#9099A2'   # neutral grey, background
        c_transient = '#8FA8D8'   # light blue - forced, still settling
        c_matched   = '#1F3B73'   # deep navy - forced, converged/matched
        c_decay     = '#D97B29'   # warm orange - different regime

        fig, ax = plt.subplots(figsize=(7, 6))


        # Reference distribution
        ax.plot(
            desired_dist[:, 0].detach().numpy(),
            desired_dist[:, 1].detach().numpy(),
            'o',
            color='darkslategrey',
            alpha=0.9,
            markersize=5,
            label='Reference Distribution'
        )


        # Transient trajectory
        ax.plot(
            x_transient[:-10],
            y_transient[:-10],
            color=c_matched,
            lw=2,
            alpha=0.85,
            label=r'Trajectory, $0 < t < 6.36\,\mathrm{ps}$ (illustration)',
            zorder=2
            )
        # --- second squiggle branching from the final point ---
        s2 = np.linspace(0, 1, n_pts)

        # New direction of travel: perpendicular to the original trajectory
        # Original direction (unit vector)
        ux = dx / length
        uy = dy / length
        theta = np.pi/6
        # Rotate original direction by theta
        direction2_x = np.cos(theta) * ux - np.sin(theta) * uy
        direction2_y = np.sin(theta) * ux + np.cos(theta) * uy

        base2_x = x_match[-1] + 0.8 * length * s2 * direction2_x
        base2_y = y_match[-1] + 0.8 * length * s2 * direction2_y

        # Wiggle transverse to the new direction
        wiggle2 = amp * np.sin((freq-0.2) * np.pi * s2)

        # Perpendicular to the new direction
        perp2_x = -direction2_y
        perp2_y =  direction2_x

        x_second = base2_x + wiggle2 * perp2_x
        y_second = base2_y + wiggle2 * perp2_y

        # Plot second squiggle
        ax.plot(
            x_second[:-20],
            y_second[:-20],
            color=c_decay,
            lw=2,
            alpha=0.85,
            zorder=2
        )


        # --- arrow near the end of the second squiggle ---
        i_start = -35
        i_end   = -4

        ax.annotate(
            '',
            xy=(x_second[i_end], y_second[i_end]),
            xytext=(x_second[i_start], y_second[i_start]),
            arrowprops=dict(
                arrowstyle='-|>',
                color=c_decay,
                lw=1.8,
                mutation_scale=24,
            ),
            zorder=5
        )


        # Faint envelope behind the trajectory
        ax.plot(
            x_match,
            y_match,
            color=c_transient,
            lw=12,
            alpha=0.15,
            zorder=1,
            solid_capstyle='round'
        )


        # ============================================================
        # Small arrowhead indicating direction of travel
        # ============================================================

        i_start = -25
        i_end   = -5

        ax.annotate(
            '',
            xy=(x_transient[i_end], y_transient[i_end]),
            xytext=(x_transient[i_start], y_transient[i_start]),
            arrowprops=dict(
                arrowstyle='-|>',
                color=c_matched,
                lw=1.8,
                mutation_scale=4,
            ),
            zorder=5
        )


        # ============================================================
        # Labels / formatting
        # ============================================================

        ax.set_xlabel('$X_0(t)$', fontsize=15)
        ax.set_ylabel('$X_1(t)$', fontsize=15)

        ax.legend(
            fontsize=11,
            loc='lower left'
        )

        plt.tight_layout()
        plt.show()

    return (plot_c,)


@app.cell
def _(np, plt, t_in_ps):
    def plot_illustrative_trajectory2(
        sol,
        k,
        desired_dist,
        bi_yinterp,
        x0=-0.236,
        y0=0.0,
        match_index=50 * 20,
        n_pts=400,
        amp_fraction=0.08,
        freq=5.2,
        freq2_offset=0.2,
        second_angle=np.pi / 6,
        second_length=0.8,
    ):
        # ============================================================
        # Extract solution
        # ============================================================

        x_match = sol[k:, 0].detach().numpy()
        y_match = sol[k:, 1].detach().numpy()

        x1 = x_match[match_index]
        y1 = y_match[match_index]

        # ============================================================
        # Colors
        # ============================================================

        c_transient = '#1F3B73'
        c_matched = '#D97B29'
        c_potential = '#555555'
        c_decay = '#8FA8D8'
        c_ref = 'darkgreen'

        # ============================================================
        # First squiggle: forced trajectory
        # ============================================================

        s = np.linspace(0, 1, n_pts)

        base_x = x0 + (x1 - x0) * s
        base_y = y0 + (y1 - y0) * s

        dx = x1 - x0
        dy = y1 - y0
        length = np.hypot(dx, dy)

        ux = dx / length
        uy = dy / length

        perp_x = -uy
        perp_y = ux

        amp = amp_fraction * length

        wiggle = amp * np.sin(freq * np.pi * s)

        x_transient = base_x + wiggle * perp_x
        y_transient = base_y + wiggle * perp_y

        x_transient[-1] = x1
        y_transient[-1] = y1

        # ============================================================
        # Second squiggle: unforced decay
        # ============================================================

        s2 = np.linspace(0, 1, n_pts)


        direction2_x = (
            np.cos(second_angle) * ux
            - np.sin(second_angle) * uy
        )

        direction2_y = (
            np.sin(second_angle) * ux
            + np.cos(second_angle) * uy
        )

        base2_x = (
            x_match[-1]
            + second_length * length * s2 * direction2_x
        )

        base2_y = (
            y_match[-1]
            + second_length * length * s2 * direction2_y
        )

        freq2 = freq - freq2_offset

        wiggle2 = amp * np.sin(freq2 * np.pi * s2)

        perp2_x = -direction2_y
        perp2_y = direction2_x

        x_second = base2_x + wiggle2 * perp2_x
        y_second = base2_y + wiggle2 * perp2_y

        # ============================================================
        # Figure
        # ============================================================

        fig, ax = plt.subplots(figsize=(8, 6))

        # ============================================================
        # Potential
        # ============================================================

        x_pot = np.linspace(-0.5, 0.5, 600)

        V_pot = np.array([
            bi_yinterp(x_value)
            for x_value in x_pot
        ])

        # Normalize potential for illustration
        V_pot = V_pot - V_pot.min()
        V_pot = V_pot / V_pot.max()

        potential_height = 1.0
        potential_y0 = -1.15

        V_plot = potential_y0 + potential_height * V_pot

        ax.plot(
            x_pot,
            V_plot/t_in_ps,
            color=c_potential,
            lw=2.5,
            alpha=0.55,
            zorder=1
        )

        # Potential label
        ax.text(
            -0.12,
            potential_y0/t_in_ps - 0.12,
            r'Potential landscape' + '\n' + r'            $V(X)$',
            fontsize=15,
            color=c_potential
        )

        # ============================================================
        # Reference distribution
        # ============================================================

        x_ref = desired_dist[:, 0].detach().numpy()
        y_ref = desired_dist[:, 1].detach().numpy()

        ax.scatter(
            x_ref,
            y_ref/t_in_ps,
            color=c_ref,
            s=25,
            alpha=0.8,
            zorder=4
        )

        # Reference distribution label
        # Position is relative to the distribution's center
        ref_x = np.mean(x_ref)
        ref_y = np.mean(y_ref)

        ax.text(
            ref_x + 0.075,
            ref_y/t_in_ps + 0.3/t_in_ps,
            'Reference distribution',
            fontsize=13,
            color=c_ref,
            va='center',
            ha='left'
        )

        # ============================================================
        # Faint matched trajectory
        # ============================================================

        ax.plot(
            x_ref,
            y_ref/t_in_ps,
            color=c_transient,
            lw=12,
            alpha=0.15,
            solid_capstyle='round',
            zorder=2
        )

        # ============================================================
        # First transient trajectory
        # ============================================================

        ax.plot(
            x_transient[:-10],
            y_transient[:-10]/t_in_ps,
            color=c_matched,
            lw=2.5,
            alpha=0.9,
            zorder=3
        )

        # Arrow on forced trajectory
        ax.annotate(
            '',
            xy=(x_transient[-4], y_transient[-4]/t_in_ps),
            xytext=(x_transient[-34], y_transient[-34]/t_in_ps),
            arrowprops=dict(
                arrowstyle='-|>',
                color=c_matched,
                lw=2,
                mutation_scale=18
            ),
            zorder=5
        )

        # Forced trajectory label
        forced_i = int(0.35 * n_pts)

        ax.text(
            x_transient[forced_i] +0.06,
            y_transient[forced_i]/t_in_ps + 0.06/t_in_ps,
            'Forced trajectory',
            fontsize=13,
            color=c_matched,
            ha='center',
            va='center'
        )

        # ============================================================
        # Second trajectory: unforced decay
        # ============================================================


        # Arrow on unforced decay
        i_start =  - 34
        i_end =  - 1

        ax.annotate(
            '',
            xy=(x_second[i_end], y_second[i_end]/t_in_ps),
            xytext=(x_second[i_start], y_second[i_start]/t_in_ps),
            arrowprops=dict(
                arrowstyle='-|>',
                color=c_decay,
                lw=2,
                mutation_scale=18
            ),
            zorder=5
        )
            # Plot second squiggle
        ax.plot(
            x_second[:-20],
            y_second[:-20]/t_in_ps,
            color=c_decay,
            lw=2,
            alpha=0.85,
            zorder=2
        )


        # Unforced decay label
        decay_i = int(0.45 * 800)

        ax.text(
            x_second[decay_i] -0.05,
            y_second[decay_i]/t_in_ps - 0.2/t_in_ps,
            'Unforced decay',
            fontsize=13,
            color=c_decay,
            ha='left',
            va='center'
        )

        # ============================================================
        # Initial point
        # ============================================================

        ax.scatter(
            x0,
            y0/t_in_ps,
            s=50,
            color=c_matched,
            zorder=6
        )

        # ============================================================
        # Formatting
        # ============================================================

        ax.set_xlim(-0.5, 0.5)

        all_y = np.concatenate([
            y_transient,
            y_second,
            y_match,
            V_plot
        ])/t_in_ps

        ax.set_ylim(
            all_y.min() - 0.1,
            all_y.max() + 0.2
        )

        ax.axis('off')

        plt.tight_layout(pad=0)

        return fig, ax

    return (plot_illustrative_trajectory2,)


@app.cell
def _(sol):
    len(sol)
    return


@app.cell
def _(bi_yinterp, desired_dist, k, plot_illustrative_trajectory2, plt, sol):
    fig, ax = plot_illustrative_trajectory2(
        sol,
        k*1,
        desired_dist,
        bi_yinterp
    )
    plt.savefig('figure_5_a.svg', dpi=500, bbox_inches='tight')
    plt.show()
    return


if __name__ == "__main__":
    app.run()
