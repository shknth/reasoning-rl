"""
Command-line interface for Reasoning-RL.

Provides commands for:
- Training GRPO models
- Evaluating trained models
- Running inference demos
- Managing experiments
"""

import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(
    name="reasoning-rl",
    help="Mini-o1: Mathematical CoT Emergence via GRPO",
    add_completion=False,
)

console = Console()


@app.command()
def train(
    config: Optional[str] = typer.Option(
        None, "--config", "-c",
        help="Path to YAML config file"
    ),
    model: str = typer.Option(
        "Qwen/Qwen2.5-7B", "--model", "-m",
        help="Model name or path"
    ),
    dataset: str = typer.Option(
        "gsm8k", "--dataset", "-d",
        help="Dataset to train on (gsm8k, math, or both)"
    ),
    output_dir: str = typer.Option(
        "./outputs", "--output-dir", "-o",
        help="Output directory for checkpoints"
    ),
    epochs: int = typer.Option(
        3, "--epochs", "-e",
        help="Number of training epochs"
    ),
    batch_size: int = typer.Option(
        4, "--batch-size", "-b",
        help="Batch size (prompts per batch)"
    ),
    group_size: int = typer.Option(
        8, "--group-size", "-g",
        help="Number of completions per prompt"
    ),
    learning_rate: float = typer.Option(
        1e-6, "--lr",
        help="Learning rate"
    ),
    use_lora: bool = typer.Option(
        False, "--lora",
        help="Use LoRA for efficient training"
    ),
    wandb_project: Optional[str] = typer.Option(
        None, "--wandb",
        help="W&B project name (None to disable)"
    ),
    resume: Optional[str] = typer.Option(
        None, "--resume",
        help="Path to checkpoint to resume from"
    ),
):
    """
    Train a model using GRPO for Chain-of-Thought reasoning.
    
    Example:
        reasoning-rl train --model Qwen/Qwen2.5-7B --dataset gsm8k --wandb my-project
    """
    console.print(Panel.fit(
        "[bold blue]Reasoning-RL Training[/bold blue]\n"
        "GRPO for Chain-of-Thought Emergence",
        border_style="blue"
    ))
    
    # Import here to avoid slow startup
    from reasoning_rl.trainer import GRPOConfig, GRPOTrainer
    from reasoning_rl.data import load_gsm8k, load_math, MixedDataset
    
    # Load config from file or create from args
    if config:
        grpo_config = GRPOConfig.from_yaml(config)
        console.print(f"[cyan]Loaded config from {config}[/cyan]")
    else:
        grpo_config = GRPOConfig(
            model_name=model,
            output_dir=output_dir,
            num_epochs=epochs,
            batch_size=batch_size,
            group_size=group_size,
            learning_rate=learning_rate,
            use_lora=use_lora,
            wandb_project=wandb_project,
            train_dataset=dataset,
        )
    
    # Display config
    _display_config(grpo_config)
    
    # Load datasets
    console.print("\n[bold]Loading datasets...[/bold]")
    
    if dataset == "gsm8k":
        train_dataset = load_gsm8k("train")
        eval_dataset = load_gsm8k("test", max_samples=500)
    elif dataset == "math":
        train_dataset = load_math("train")
        eval_dataset = load_math("test", max_samples=500)
    elif dataset == "both":
        gsm8k_train = load_gsm8k("train")
        math_train = load_math("train")
        train_dataset = MixedDataset(
            [gsm8k_train, math_train],
            weights=[0.6, 0.4]  # More GSM8K (easier)
        )
        eval_dataset = load_gsm8k("test", max_samples=500)
    else:
        console.print(f"[red]Unknown dataset: {dataset}[/red]")
        raise typer.Exit(1)
    
    # Create trainer
    console.print("\n[bold]Initializing trainer...[/bold]")
    trainer = GRPOTrainer(
        config=grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    
    # Resume if specified
    if resume:
        trainer.load_checkpoint(resume)
    
    # Train
    console.print("\n[bold green]Starting training...[/bold green]")
    trainer.train()
    
    console.print("\n[bold green]✓ Training complete![/bold green]")


@app.command()
def evaluate(
    checkpoint: str = typer.Argument(
        ..., help="Path to model checkpoint"
    ),
    dataset: str = typer.Option(
        "gsm8k", "--dataset", "-d",
        help="Dataset to evaluate on"
    ),
    split: str = typer.Option(
        "test", "--split",
        help="Dataset split"
    ),
    max_samples: int = typer.Option(
        500, "--max-samples", "-n",
        help="Maximum samples to evaluate"
    ),
    output_file: Optional[str] = typer.Option(
        None, "--output", "-o",
        help="Output file for results"
    ),
    temperature: float = typer.Option(
        0.0, "--temperature", "-t",
        help="Sampling temperature (0 for greedy)"
    ),
):
    """
    Evaluate a trained model on a dataset.
    
    Example:
        reasoning-rl evaluate ./outputs/best --dataset gsm8k
    """
    console.print(Panel.fit(
        "[bold blue]Model Evaluation[/bold blue]",
        border_style="blue"
    ))
    
    from reasoning_rl.evaluation import Evaluator
    from reasoning_rl.data import load_gsm8k, load_math
    
    # Load dataset
    console.print(f"[cyan]Loading {dataset} {split} split...[/cyan]")
    
    if dataset == "gsm8k":
        eval_dataset = load_gsm8k(split, max_samples=max_samples)
    elif dataset == "math":
        eval_dataset = load_math(split, max_samples=max_samples)
    else:
        console.print(f"[red]Unknown dataset: {dataset}[/red]")
        raise typer.Exit(1)
    
    # Create evaluator
    evaluator = Evaluator(
        model_path=checkpoint,
        temperature=temperature,
    )
    
    # Run evaluation
    console.print("\n[bold]Running evaluation...[/bold]")
    results = evaluator.evaluate(eval_dataset)
    
    # Display results
    _display_results(results)
    
    # Save if output specified
    if output_file:
        import json
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        console.print(f"\n[green]Results saved to {output_file}[/green]")


@app.command()
def demo(
    checkpoint: str = typer.Argument(
        ..., help="Path to model checkpoint"
    ),
    question: Optional[str] = typer.Option(
        None, "--question", "-q",
        help="Question to solve (interactive if not provided)"
    ),
    temperature: float = typer.Option(
        0.7, "--temperature", "-t",
        help="Sampling temperature"
    ),
    num_samples: int = typer.Option(
        1, "--samples", "-n",
        help="Number of samples to generate"
    ),
):
    """
    Interactive demo of a trained model.
    
    Example:
        reasoning-rl demo ./outputs/best -q "What is 25 * 4?"
    """
    console.print(Panel.fit(
        "[bold blue]Reasoning-RL Demo[/bold blue]",
        border_style="blue"
    ))
    
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from reasoning_rl.rollout import ParallelRolloutGenerator
    
    # Load model
    console.print(f"[cyan]Loading model from {checkpoint}...[/cyan]")
    
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype="auto",
        device_map="auto",
    )
    
    generator = ParallelRolloutGenerator(model=model, tokenizer=tokenizer)
    
    if question:
        # Single question mode
        _solve_question(generator, question, temperature, num_samples)
    else:
        # Interactive mode
        console.print("\n[bold]Interactive mode. Type 'quit' to exit.[/bold]\n")
        
        while True:
            question = console.input("[bold cyan]Question:[/bold cyan] ")
            
            if question.lower() in ["quit", "exit", "q"]:
                break
            
            _solve_question(generator, question, temperature, num_samples)
            console.print()


@app.command()
def visualize(
    log_dir: str = typer.Argument(
        ..., help="Path to training logs/outputs"
    ),
    output: str = typer.Option(
        "./plots", "--output", "-o",
        help="Output directory for plots"
    ),
):
    """
    Visualize training metrics and results.
    
    Example:
        reasoning-rl visualize ./outputs --output ./plots
    """
    console.print("[cyan]Generating visualizations...[/cyan]")
    
    from reasoning_rl.visualization import TrainingVisualizer
    
    visualizer = TrainingVisualizer(log_dir)
    visualizer.generate_all(output)
    
    console.print(f"[green]Plots saved to {output}[/green]")


def _display_config(config):
    """Display configuration in a table."""
    table = Table(title="Training Configuration")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Model", config.model_name)
    table.add_row("Output Dir", config.output_dir)
    table.add_row("Epochs", str(config.num_epochs))
    table.add_row("Batch Size", str(config.batch_size))
    table.add_row("Group Size", str(config.group_size))
    table.add_row("Learning Rate", f"{config.learning_rate:.2e}")
    table.add_row("KL Coefficient", str(config.kl_coef))
    table.add_row("LoRA", str(config.use_lora))
    table.add_row("W&B Project", config.wandb_project or "Disabled")
    
    console.print(table)


def _display_results(results):
    """Display evaluation results."""
    table = Table(title="Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    for key, value in results.items():
        if isinstance(value, float):
            table.add_row(key, f"{value:.4f}")
        else:
            table.add_row(key, str(value))
    
    console.print(table)


def _solve_question(generator, question, temperature, num_samples):
    """Solve a question and display results."""
    console.print(f"\n[bold]Solving:[/bold] {question}\n")
    
    completions, _ = generator.generate(
        prompt=question,
        num_samples=num_samples,
        temperature=temperature,
    )
    
    for i, completion in enumerate(completions):
        if num_samples > 1:
            console.print(f"[bold cyan]Solution {i+1}:[/bold cyan]")
        console.print(Panel(completion, border_style="green"))


if __name__ == "__main__":
    app()

