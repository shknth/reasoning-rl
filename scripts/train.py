#!/usr/bin/env python3
"""
Main training script for Reasoning-RL.

This script orchestrates the full GRPO training pipeline:
1. Load configuration
2. Initialize datasets
3. Setup distributed training
4. Run GRPO training loop
5. Evaluate and save results

Usage:
    python scripts/train.py --config configs/gsm8k.yaml
    python scripts/train.py --model Qwen/Qwen2.5-7B --dataset gsm8k
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import wandb
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from reasoning_rl.trainer import GRPOConfig, GRPOTrainer
from reasoning_rl.data import load_gsm8k, load_math, MixedDataset, create_dataloader
from reasoning_rl.rewards import VerifiableRewardFunction

console = Console()


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a model using GRPO for mathematical reasoning"
    )
    
    # Config file (takes precedence)
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to YAML config file"
    )
    
    # Model configuration
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help="Model name or path"
    )
    parser.add_argument(
        "--ref-model",
        type=str,
        default=None,
        help="Reference model (defaults to --model)"
    )
    
    # Dataset configuration
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="gsm8k",
        choices=["gsm8k", "math", "both"],
        help="Dataset to train on"
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Maximum training samples"
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=500,
        help="Maximum evaluation samples"
    )
    
    # Training configuration
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./outputs",
        help="Output directory"
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=3,
        help="Number of epochs"
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=4,
        help="Batch size (prompts)"
    )
    parser.add_argument(
        "--group-size", "-g",
        type=int,
        default=8,
        help="Completions per prompt"
    )
    parser.add_argument(
        "--lr", "--learning-rate",
        type=float,
        default=1e-6,
        help="Learning rate"
    )
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=0.05,
        help="KL divergence coefficient"
    )
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    
    # Efficiency options
    parser.add_argument(
        "--lora",
        action="store_true",
        help="Use LoRA for efficient training"
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=64,
        help="LoRA rank"
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=True,
        help="Use bfloat16"
    )
    parser.add_argument(
        "--flash-attn",
        action="store_true",
        default=True,
        help="Use Flash Attention 2"
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=True,
        help="Use gradient checkpointing"
    )
    
    # Logging
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="W&B project name"
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="W&B run name"
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Log every N steps"
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=250,
        help="Evaluate every N steps"
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=500,
        help="Save every N steps"
    )
    
    # Resume
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint"
    )
    
    # Misc
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="Number of GPUs (auto-detect if not set)"
    )
    
    return parser.parse_args()


def create_config(args) -> GRPOConfig:
    """Create GRPOConfig from arguments."""
    if args.config:
        config = GRPOConfig.from_yaml(args.config)
        console.print(f"[cyan]Loaded config from {args.config}[/cyan]")
        return config
    
    # Create run name if not specified
    run_name = args.wandb_run_name
    if run_name is None and args.wandb_project:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"grpo_{args.dataset}_{timestamp}"
    
    # Auto-detect GPUs
    num_gpus = args.num_gpus
    if num_gpus is None:
        num_gpus = torch.cuda.device_count()
    
    return GRPOConfig(
        # Model
        model_name=args.model,
        ref_model_name=args.ref_model,
        output_dir=args.output_dir,
        
        # Training
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        group_size=args.group_size,
        learning_rate=args.lr,
        kl_coef=args.kl_coef,
        gradient_accumulation_steps=args.gradient_accumulation,
        
        # Efficiency
        use_lora=args.lora,
        lora_r=args.lora_r,
        bf16=args.bf16,
        use_flash_attention=args.flash_attn,
        gradient_checkpointing=args.gradient_checkpointing,
        
        # Logging
        wandb_project=args.wandb_project,
        wandb_run_name=run_name,
        log_every_n_steps=args.log_every,
        eval_every_n_steps=args.eval_every,
        save_every_n_steps=args.save_every,
        
        # Dataset
        train_dataset=args.dataset,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        
        # Misc
        seed=args.seed,
        num_gpus=num_gpus,
    )


def load_datasets(args):
    """Load training and evaluation datasets."""
    console.print("\n[bold]Loading datasets...[/bold]")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        if args.dataset == "gsm8k":
            task = progress.add_task("Loading GSM8K...", total=None)
            train_dataset = load_gsm8k("train", max_samples=args.max_train_samples)
            eval_dataset = load_gsm8k("test", max_samples=args.max_eval_samples)
            progress.update(task, completed=True)
            
        elif args.dataset == "math":
            task = progress.add_task("Loading MATH...", total=None)
            train_dataset = load_math("train", max_samples=args.max_train_samples)
            eval_dataset = load_math("test", max_samples=args.max_eval_samples)
            progress.update(task, completed=True)
            
        elif args.dataset == "both":
            task = progress.add_task("Loading GSM8K + MATH...", total=None)
            gsm8k_train = load_gsm8k("train")
            math_train = load_math("train")
            train_dataset = MixedDataset(
                [gsm8k_train, math_train],
                weights=[0.6, 0.4],  # Favor easier GSM8K
            )
            eval_dataset = load_gsm8k("test", max_samples=args.max_eval_samples)
            progress.update(task, completed=True)
        else:
            raise ValueError(f"Unknown dataset: {args.dataset}")
    
    console.print(f"  [green]Train samples: {len(train_dataset)}[/green]")
    console.print(f"  [green]Eval samples: {len(eval_dataset)}[/green]")
    
    return train_dataset, eval_dataset


def display_banner():
    """Display startup banner."""
    banner = """
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║   [bold blue]Reasoning-RL[/bold blue]: Mathematical CoT via GRPO           ║
    ║                                                           ║
    ║   Mini-o1 Implementation                                  ║
    ║   Group Relative Policy Optimization                      ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """
    console.print(Panel(banner, border_style="blue"))


def display_config(config: GRPOConfig):
    """Display configuration summary."""
    from rich.table import Table
    
    table = Table(title="Training Configuration", show_header=True)
    table.add_column("Category", style="cyan", width=15)
    table.add_column("Parameter", style="white", width=25)
    table.add_column("Value", style="green", width=30)
    
    # Model
    table.add_row("Model", "Name", config.model_name)
    table.add_row("", "LoRA", str(config.use_lora))
    table.add_row("", "Flash Attention", str(config.use_flash_attention))
    
    # Training
    table.add_row("Training", "Epochs", str(config.num_epochs))
    table.add_row("", "Batch Size", str(config.batch_size))
    table.add_row("", "Group Size", str(config.group_size))
    table.add_row("", "Learning Rate", f"{config.learning_rate:.2e}")
    table.add_row("", "KL Coefficient", str(config.kl_coef))
    
    # Infrastructure
    table.add_row("Infra", "GPUs", str(config.num_gpus))
    table.add_row("", "BF16", str(config.bf16))
    table.add_row("", "Gradient Checkpointing", str(config.gradient_checkpointing))
    
    # Logging
    table.add_row("Logging", "W&B Project", config.wandb_project or "Disabled")
    table.add_row("", "Output Dir", config.output_dir)
    
    console.print(table)


def main():
    """Main training entry point."""
    # Parse arguments
    args = parse_args()
    
    # Display banner
    display_banner()
    
    # Create configuration
    config = create_config(args)
    display_config(config)
    
    # Load datasets
    train_dataset, eval_dataset = load_datasets(args)
    
    # Create reward function
    console.print("\n[bold]Initializing reward function...[/bold]")
    reward_fn = VerifiableRewardFunction(config)
    
    # Create trainer
    console.print("\n[bold]Initializing GRPO trainer...[/bold]")
    trainer = GRPOTrainer(
        config=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        reward_fn=reward_fn,
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        console.print(f"\n[yellow]Resuming from {args.resume}[/yellow]")
        trainer.load_checkpoint(args.resume)
    
    # Start training
    console.print("\n" + "="*60)
    console.print("[bold green]Starting GRPO Training[/bold green]")
    console.print("="*60 + "\n")
    
    try:
        trainer.train()
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/yellow]")
        trainer.save_checkpoint("interrupted")
    except Exception as e:
        console.print(f"\n[red]Training failed: {e}[/red]")
        trainer.save_checkpoint("failed")
        raise
    
    console.print("\n" + "="*60)
    console.print("[bold green]✓ Training Complete![/bold green]")
    console.print("="*60)
    
    # Final evaluation
    console.print("\n[bold]Running final evaluation...[/bold]")
    final_metrics = trainer.evaluate()
    
    from rich.table import Table
    table = Table(title="Final Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    for key, value in final_metrics.items():
        if isinstance(value, float):
            table.add_row(key, f"{value:.4f}")
        else:
            table.add_row(key, str(value))
    
    console.print(table)
    
    console.print(f"\n[green]Model saved to: {config.output_dir}[/green]")


if __name__ == "__main__":
    main()

