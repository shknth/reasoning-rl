"""
Training Visualization for Reasoning-RL.

Generates plots for:
- Training loss curves
- Reward progression
- Accuracy over time
- Self-correction emergence
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional

from rich.console import Console

console = Console()

# Try to import plotting libraries
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


class TrainingVisualizer:
    """
    Visualize training metrics and results.
    
    Generates publication-quality plots for:
    - Loss curves (total, policy, KL)
    - Reward progression
    - Accuracy over training
    - Self-correction rate emergence
    """
    
    def __init__(self, log_dir: str):
        """
        Initialize visualizer.
        
        Args:
            log_dir: Directory containing training logs/outputs
        """
        self.log_dir = Path(log_dir)
        self.metrics = self._load_metrics()
        
        if not MATPLOTLIB_AVAILABLE:
            console.print("[yellow]Warning: matplotlib not available. Install with 'pip install matplotlib'[/yellow]")
    
    def _load_metrics(self) -> Dict[str, List[float]]:
        """Load metrics from training logs."""
        metrics = {}
        
        # Try to load from wandb export
        wandb_file = self.log_dir / "wandb_export.json"
        if wandb_file.exists():
            with open(wandb_file) as f:
                data = json.load(f)
                return data
        
        # Try to load from trainer state
        state_file = self.log_dir / "training_state.pt"
        if state_file.exists():
            import torch
            state = torch.load(state_file, map_location="cpu")
            if "metrics_history" in state:
                return state["metrics_history"]
        
        # Try to load from JSON logs
        log_file = self.log_dir / "training_log.json"
        if log_file.exists():
            with open(log_file) as f:
                return json.load(f)
        
        console.print("[yellow]No metrics found in log directory[/yellow]")
        return {}
    
    def generate_all(self, output_dir: str):
        """
        Generate all visualization plots.
        
        Args:
            output_dir: Directory to save plots
        """
        if not MATPLOTLIB_AVAILABLE:
            console.print("[red]Cannot generate plots: matplotlib not installed[/red]")
            return
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate individual plots
        self.plot_loss_curves(output_path / "loss_curves.png")
        self.plot_rewards(output_path / "rewards.png")
        self.plot_accuracy(output_path / "accuracy.png")
        self.plot_self_correction(output_path / "self_correction.png")
        self.plot_kl_divergence(output_path / "kl_divergence.png")
        
        # Generate combined dashboard
        self.plot_dashboard(output_path / "dashboard.png")
        
        console.print(f"[green]Plots saved to {output_path}[/green]")
    
    def plot_loss_curves(self, output_path: str):
        """Plot training loss curves."""
        if not MATPLOTLIB_AVAILABLE or not self.metrics:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if "loss/total" in self.metrics:
            ax.plot(self.metrics["loss/total"], label="Total Loss", linewidth=2)
        if "loss/policy" in self.metrics:
            ax.plot(self.metrics["loss/policy"], label="Policy Loss", linewidth=2)
        if "loss/kl" in self.metrics:
            ax.plot(self.metrics["loss/kl"], label="KL Loss", linewidth=2)
        
        ax.set_xlabel("Training Steps", fontsize=12)
        ax.set_ylabel("Loss", fontsize=12)
        ax.set_title("Training Loss Curves", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
    
    def plot_rewards(self, output_path: str):
        """Plot reward progression."""
        if not MATPLOTLIB_AVAILABLE or not self.metrics:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if "rewards/mean" in self.metrics:
            ax.plot(self.metrics["rewards/mean"], label="Mean Reward", linewidth=2, color="green")
        
        if "rewards/std" in self.metrics:
            mean = self.metrics["rewards/mean"]
            std = self.metrics["rewards/std"]
            steps = range(len(mean))
            ax.fill_between(
                steps,
                [m - s for m, s in zip(mean, std)],
                [m + s for m, s in zip(mean, std)],
                alpha=0.2,
                color="green"
            )
        
        ax.set_xlabel("Training Steps", fontsize=12)
        ax.set_ylabel("Reward", fontsize=12)
        ax.set_title("Reward Progression", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
    
    def plot_accuracy(self, output_path: str):
        """Plot accuracy over training."""
        if not MATPLOTLIB_AVAILABLE or not self.metrics:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if "eval/accuracy" in self.metrics:
            ax.plot(self.metrics["eval/accuracy"], label="Evaluation Accuracy", 
                   linewidth=2, marker="o", markersize=6, color="blue")
        
        ax.set_xlabel("Evaluation Steps", fontsize=12)
        ax.set_ylabel("Accuracy", fontsize=12)
        ax.set_title("Accuracy Over Training", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
    
    def plot_self_correction(self, output_path: str):
        """Plot self-correction emergence."""
        if not MATPLOTLIB_AVAILABLE or not self.metrics:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # This would need to be tracked during training
        if "self_correction/rate" in self.metrics:
            ax.plot(self.metrics["self_correction/rate"], 
                   label="Self-Correction Rate", linewidth=2, color="purple")
        
        if "self_correction/success" in self.metrics:
            ax.plot(self.metrics["self_correction/success"],
                   label="Successful Corrections", linewidth=2, color="orange")
        
        ax.set_xlabel("Training Steps", fontsize=12)
        ax.set_ylabel("Rate", fontsize=12)
        ax.set_title("Self-Correction Emergence", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
    
    def plot_kl_divergence(self, output_path: str):
        """Plot KL divergence from reference model."""
        if not MATPLOTLIB_AVAILABLE or not self.metrics:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if "policy/approx_kl" in self.metrics:
            ax.plot(self.metrics["policy/approx_kl"], 
                   label="Approximate KL", linewidth=2, color="red")
        
        ax.set_xlabel("Training Steps", fontsize=12)
        ax.set_ylabel("KL Divergence", fontsize=12)
        ax.set_title("KL Divergence from Reference", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
    
    def plot_dashboard(self, output_path: str):
        """Generate a combined dashboard with all metrics."""
        if not MATPLOTLIB_AVAILABLE or not self.metrics:
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("Reasoning-RL Training Dashboard", fontsize=16, fontweight="bold")
        
        # Loss curves
        ax = axes[0, 0]
        if "loss/total" in self.metrics:
            ax.plot(self.metrics["loss/total"], label="Total", linewidth=1.5)
        if "loss/policy" in self.metrics:
            ax.plot(self.metrics["loss/policy"], label="Policy", linewidth=1.5)
        ax.set_title("Loss Curves")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Rewards
        ax = axes[0, 1]
        if "rewards/mean" in self.metrics:
            ax.plot(self.metrics["rewards/mean"], color="green", linewidth=1.5)
        ax.set_title("Mean Reward")
        ax.grid(True, alpha=0.3)
        
        # Accuracy
        ax = axes[0, 2]
        if "eval/accuracy" in self.metrics:
            ax.plot(self.metrics["eval/accuracy"], marker="o", markersize=4, color="blue")
        ax.set_title("Evaluation Accuracy")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        
        # Policy ratio
        ax = axes[1, 0]
        if "policy/ratio_mean" in self.metrics:
            ax.plot(self.metrics["policy/ratio_mean"], color="orange", linewidth=1.5)
        ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Policy Ratio")
        ax.grid(True, alpha=0.3)
        
        # KL divergence
        ax = axes[1, 1]
        if "policy/approx_kl" in self.metrics:
            ax.plot(self.metrics["policy/approx_kl"], color="red", linewidth=1.5)
        ax.set_title("KL Divergence")
        ax.grid(True, alpha=0.3)
        
        # Learning rate
        ax = axes[1, 2]
        if "lr" in self.metrics:
            ax.plot(self.metrics["lr"], color="purple", linewidth=1.5)
        ax.set_title("Learning Rate")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        
        console.print(f"[green]Dashboard saved to {output_path}[/green]")

