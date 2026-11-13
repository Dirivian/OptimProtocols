#!/usr/bin/env python3
"""
Plotting utilities for Raman optimization training history.

This script demonstrates how to load and visualize the training history
saved by run_raman_undriven.py, including:
- Loss curve over epochs
- Phase-space trajectory evolution
- Control signal evolution
- Comparison with target distribution

Usage
-----
    python plot_training_history.py [training_history.pt]

If no file is specified, defaults to 'training_history.pt' in current directory.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import sys
import os


def load_history(filepath: str = "training_history.pt") -> dict:
    """Load training history from checkpoint file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Training history not found: {filepath}")
    return torch.load(filepath)


def plot_loss_curve(history: dict, ax=None, log_scale: bool = True, show_lr: bool = True):
    """
    Plot the loss curve over training epochs with optional LR overlay.
    
    Parameters
    ----------
    history : dict
        Training history dictionary from save_training_history.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. Creates new figure if None.
    log_scale : bool, default=True
        Whether to use log scale for y-axis.
    show_lr : bool, default=True
        Whether to show learning rate on secondary y-axis.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure
    
    loss = history['loss_history'].numpy()
    epochs = np.arange(1, len(loss) + 1)
    
    # Plot loss curve
    line1 = ax.plot(epochs, loss, 'b-', linewidth=1.5, label='Training Loss')
    
    # Mark snapshot epochs
    snapshot_epochs = history['epochs'].numpy()
    snapshot_losses = history['snapshot_losses'].numpy()
    ax.scatter(snapshot_epochs, snapshot_losses, c='red', s=50, 
               zorder=5, label='Snapshots', marker='o')
    
    # Mark best epoch if in metadata
    if 'metadata' in history and 'best_epoch' in history['metadata']:
        best_epoch = history['metadata']['best_epoch']
        best_loss = history['metadata']['best_loss']
        ax.axvline(best_epoch, color='green', linestyle='--', alpha=0.7)
        ax.scatter([best_epoch], [best_loss], c='green', s=100, 
                   zorder=6, marker='*', label=f'Best (epoch {best_epoch})')
    
    if log_scale:
        ax.set_yscale('log')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12, color='blue')
    ax.tick_params(axis='y', labelcolor='blue')
    
    # Plot LR on secondary axis
    if show_lr and 'lr_history' in history:
        ax2 = ax.twinx()
        lr = history['lr_history'].numpy()
        ax2.plot(epochs, lr, 'r-', linewidth=1, alpha=0.7, label='Learning Rate')
        ax2.set_ylabel('Learning Rate', fontsize=12, color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        ax2.set_yscale('log')
        
        # Combine legends
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    else:
        ax.legend(loc='upper right')
    
    ax.set_title('Training Loss Curve', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_trajectory_evolution(history: dict, num_snapshots: int = 5, ax=None):
    """
    Plot phase-space trajectories at different training epochs on the same graph.
    
    Parameters
    ----------
    history : dict
        Training history dictionary.
    num_snapshots : int, default=5
        Maximum number of snapshots to display.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. Creates new figure if None.
    """
    trajectories = history['snapshot_trajectories']
    epochs = history['epochs'].numpy()
    target = history['target_distribution'].numpy()
    
    # Select evenly spaced snapshots
    n_available = len(trajectories)
    if n_available <= num_snapshots:
        indices = list(range(n_available))
    else:
        indices = np.linspace(0, n_available - 1, num_snapshots, dtype=int)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    else:
        fig = ax.figure
    
    # Plot target first (in background)
    ax.scatter(target[:, 1], target[:, 0], 
               c='red', s=2, alpha=0.3, label='Target', zorder=1)
    
    # Color map for trajectory evolution (light to dark)
    cmap = plt.cm.Blues
    colors = [cmap(0.3 + 0.7 * i / (len(indices) - 1)) if len(indices) > 1 else cmap(0.7)
              for i in range(len(indices))]
    
    # Plot trajectories from earliest to latest
    for i, idx in enumerate(indices):
        final_period = history['snapshot_final_periods'][idx].numpy()
        epoch = epochs[idx]
        loss = history['snapshot_losses'][idx].item()
        
        ax.scatter(final_period[:, 1], final_period[:, 0], 
                   c=[colors[i]], s=2, alpha=0.6, 
                   label=f'Epoch {epoch} (loss={loss:.4f})',
                   zorder=2 + i)
    
    ax.set_xlabel('Position x', fontsize=12)
    ax.set_ylabel('Momentum p', fontsize=12)
    ax.set_title('Trajectory Evolution', fontsize=14)
    ax.legend(loc='upper right', fontsize=9, markerscale=3)
    ax.set_box_aspect(1)  # Square plot box
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_control_signal_evolution(history: dict, num_snapshots: int = 5):
    """
    Plot control signal u(t) at different training epochs.
    
    Parameters
    ----------
    history : dict
        Training history dictionary.
    num_snapshots : int, default=5
        Maximum number of snapshots to display.
    """
    if history['snapshot_control_signals'] is None:
        print("No control signals saved in history.")
        return None
    
    signals = history['snapshot_control_signals']
    epochs = history['epochs'].numpy()
    if history['snapshot_time_grids'] is None:
        time_grid = history['time_grid'].numpy()
    else:
        variable_time_grids =True
        time_grids = history['snapshot_time_grids']
    
    # Select evenly spaced snapshots
    n_available = len(signals)
    if n_available <= num_snapshots:
        indices = list(range(n_available))
    else:
        indices = np.linspace(0, n_available - 1, num_snapshots, dtype=int)
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    cmap = plt.cm.viridis
    colors = [cmap(i / (len(indices) - 1)) if len(indices) > 1 else cmap(0.5) 
              for i in range(len(indices))]
    
    for idx, color in zip(indices, colors):
        signal = signals[idx].numpy()
        epoch = epochs[idx]
        if variable_time_grids:
            time_grid = time_grids[idx].numpy()
        ax.plot(time_grid, signal, color=color, alpha=0.7, 
                label=f'Epoch {epoch}')
    
    ax.set_xlabel('Time t', fontsize=12)
    ax.set_ylabel('Control signal u(t)', fontsize=12)
    ax.set_title('Control Signal Evolution', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_lr_history(history: dict, ax=None):
    """
    Plot the learning rate schedule over training.
    
    Parameters
    ----------
    history : dict
        Training history dictionary.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. Creates new figure if None.
    """
    if 'lr_history' not in history:
        print("No learning rate history in saved data.")
        return None
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    
    lr = history['lr_history'].numpy()
    epochs = np.arange(1, len(lr) + 1)
    
    ax.plot(epochs, lr, 'r-', linewidth=1.5)
    ax.set_yscale('log')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Learning Rate', fontsize=12)
    ax.set_title('Learning Rate Schedule', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Add scheduler info if available
    if 'metadata' in history:
        meta = history['metadata']
        if 'lr_scheduler' in meta:
            scheduler_type = meta['lr_scheduler']
            initial_lr = meta.get('learning_rate', lr[0])
            final_lr = meta.get('final_lr', lr[-1])
            info_text = (
                f"Scheduler: {scheduler_type}\n"
                f"Initial: {initial_lr:.2e}\n"
                f"Final: {final_lr:.2e}"
            )
            ax.text(0.98, 0.98, info_text, transform=ax.transAxes,
                    fontsize=9, verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    return ax


def create_summary_figure(history: dict):
    """
    Create a comprehensive summary figure with loss curve, trajectories,
    and control signals.
    
    Parameters
    ----------
    history : dict
        Training history dictionary.
    """
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1])
    
    # Loss curve (top left, spanning 2 columns)
    ax_loss = fig.add_subplot(gs[0, :2])
    plot_loss_curve(history, ax=ax_loss)
    
    # Training info (top right)
    ax_info = fig.add_subplot(gs[0, 2])
    ax_info.axis('off')
    
    metadata = history.get('metadata', {})
    info_text = "Training Summary\n" + "=" * 30 + "\n\n"
    info_text += f"Total epochs: {history['num_epochs']}\n"
    info_text += f"Snapshots: {history['num_snapshots']}\n"
    
    if 'best_epoch' in metadata:
        info_text += f"\nBest epoch: {metadata['best_epoch']}\n"
        info_text += f"Best loss: {metadata['best_loss']:.6f}\n"
    
    if 'loss_type' in metadata:
        info_text += f"\nLoss type: {metadata['loss_type'].upper()}\n"
    if 'learning_rate' in metadata:
        info_text += f"Initial LR: {metadata['learning_rate']:.2e}\n"
    if 'final_lr' in metadata:
        info_text += f"Final LR: {metadata['final_lr']:.2e}\n"
    if 'lr_scheduler' in metadata:
        info_text += f"Scheduler: {metadata['lr_scheduler']}\n"
    if 'seed' in metadata:
        info_text += f"Random seed: {metadata['seed']}\n"
    
    ax_info.text(0.1, 0.9, info_text, transform=ax_info.transAxes,
                 fontsize=11, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Phase space snapshots (bottom row)
    trajectories = history['snapshot_trajectories']
    epochs = history['epochs'].numpy()
    target = history['target_distribution'].numpy()
    
    # Select 3 snapshots: first, middle, last
    n_available = len(trajectories)
    if n_available >= 3:
        indices = [0, n_available // 2, n_available - 1]
    else:
        indices = list(range(n_available))
    
    for i, idx in enumerate(indices[:3]):
        ax = fig.add_subplot(gs[1, i])
        
        final_period = history['snapshot_final_periods'][idx].numpy()
        epoch = epochs[idx]
        loss = history['snapshot_losses'][idx].item()
        
        ax.scatter(final_period[:, 1], final_period[:, 0], 
                   c='blue', s=1, alpha=0.5, label='Current')
        ax.scatter(target[:, 1], target[:, 0], 
                   c='red', s=1, alpha=0.3, label='Target')
        
        ax.set_xlabel('Position x', fontsize=10)
        ax.set_ylabel('Momentum p', fontsize=10)
        ax.set_title(f'Epoch {epoch} | Loss: {loss:.4f}', fontsize=11)
        ax.legend(loc='upper right', fontsize=8)
        ax.set_box_aspect(1)  # Square plot box
    
    plt.tight_layout()
    return fig


def main():
    """Main function to plot training history."""
    # Get filepath from command line or use default
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = "training_history.pt"
    
    print(f"Loading training history from: {filepath}")
    history = load_history(filepath)
    
    print(f"  Epochs: {history['num_epochs']}")
    print(f"  Snapshots: {history['num_snapshots']}")
    
    # Create plots
    print("\nGenerating plots...")
    
    # Summary figure
    fig_summary = create_summary_figure(history)
    fig_summary.savefig('training_summary.png', dpi=150, bbox_inches='tight')
    print("  Saved: training_summary.png")
    
    # Loss curve only (with LR overlay)
    fig_loss, ax = plt.subplots(figsize=(10, 6))
    plot_loss_curve(history, ax=ax, show_lr=True)
    fig_loss.savefig('loss_curve.png', dpi=150, bbox_inches='tight')
    print("  Saved: loss_curve.png")
    
    # Learning rate history
    if 'lr_history' in history:
        fig_lr, ax_lr = plt.subplots(figsize=(10, 4))
        plot_lr_history(history, ax=ax_lr)
        fig_lr.savefig('lr_history.png', dpi=150, bbox_inches='tight')
        print("  Saved: lr_history.png")
    
    # Trajectory evolution
    fig_traj = plot_trajectory_evolution(history)
    fig_traj.savefig('trajectory_evolution.png', dpi=150, bbox_inches='tight')
    print("  Saved: trajectory_evolution.png")
    
    # Control signal evolution (if available)
    if history['snapshot_control_signals'] is not None:
        fig_ctrl = plot_control_signal_evolution(history)
        if fig_ctrl is not None:
            fig_ctrl.savefig('control_evolution.png', dpi=150, bbox_inches='tight')
            print("  Saved: control_evolution.png")
    
    print("\nDone! Close plot windows to exit.")
    plt.show()


if __name__ == "__main__":
    main()
