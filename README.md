# OptimProtocols

Code and data to reproduce the figures for optimized driving protocols, learned with
neural-network controls, for a Morse oscillator (undriven and driven) and for the
Raman-driven phonon mode of bismuth.

Each figure is a [marimo](https://marimo.io) notebook in `Figures/`. The trained
protocols and target distributions the notebooks load are in `data/`.

## Repository layout

```
Figures/                 marimo notebooks, one per figure (Figure_1.py … Figure_6.py)
src/
  undriven_morse/        utilities for the undriven Morse oscillator   (used by Figure 1)
  driven_morse/          utilities for the driven Morse oscillator     (used by Figures 2–4)
data/
  undriven_morse/        trained model, target distribution, training history   (Figure 1)
  driven_morse/
    targets/             target distributions for the p8 and 2p2 initial conditions
    p8/, 2p2/            trained protocol + its training history                 (Figure 4)
  bismuth/               energy curve (toten.dat), ε/χ data (bi_eps_2eV_chi_2.npy), target distribution,
                         saved tensors, trained networks (nets/) and checkpoints (models/)
                                                                                  (Figures 5–6)
```

| Figure | Notebook              | Code                   | Data                  |
|--------|-----------------------|------------------------|-----------------------|
| 1      | `Figures/Figure_1.py` | `src/undriven_morse/`  | `data/undriven_morse/` |
| 2      | `Figures/Figure_2.py` | `src/driven_morse/`    | none                  |
| 3      | `Figures/Figure_3.py` | `src/driven_morse/`    | none                  |
| 4      | `Figures/Figure_4.py` | `src/driven_morse/`    | `data/driven_morse/`  |
| 5      | `Figures/Figure_5.py` | (self-contained)       | `data/bismuth/`       |
| 6      | `Figures/Figure_6.py` | (self-contained)       | `data/bismuth/`       |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Open a notebook interactively:

```bash
marimo edit Figures/Figure_1.py
```

or run it as a read-only app:

```bash
marimo run Figures/Figure_1.py
```

Notebooks build their paths from their own location, so you can launch them from
any directory. Saved figures (`*.svg`) are written to the current working directory.
