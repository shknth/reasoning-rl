"""
Benchmark Runner for comprehensive model evaluation.

Runs evaluation across multiple datasets and conditions,
generating comprehensive reports.
"""

import json
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from reasoning_rl.evaluation.evaluator import Evaluator
from reasoning_rl.data import load_gsm8k, load_math

console = Console()


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark run."""
    model_path: str
    output_dir: str = "./benchmark_results"
    
    # Datasets to evaluate
    datasets: List[str] = None  # ["gsm8k", "math"]
    
    # Evaluation settings
    num_samples: int = 1  # For pass@k
    max_eval_samples: int = 500
    temperature: float = 0.0
    
    # Comparison
    baseline_path: Optional[str] = None
    
    def __post_init__(self):
        if self.datasets is None:
            self.datasets = ["gsm8k"]


@dataclass
class BenchmarkResult:
    """Results from a benchmark run."""
    model_path: str
    timestamp: str
    datasets: Dict[str, Dict[str, Any]]
    summary: Dict[str, Any]
    comparison: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)


class BenchmarkRunner:
    """
    Run comprehensive benchmarks on trained models.
    
    Features:
    - Multi-dataset evaluation
    - Baseline comparison
    - Detailed reports
    - Result persistence
    """
    
    def __init__(self, config: BenchmarkConfig):
        """
        Initialize benchmark runner.
        
        Args:
            config: Benchmark configuration
        """
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize evaluator
        self.evaluator = Evaluator(
            model_path=config.model_path,
            temperature=config.temperature,
        )
        
        # Load baseline evaluator if specified
        self.baseline_evaluator = None
        if config.baseline_path:
            console.print(f"[cyan]Loading baseline model: {config.baseline_path}[/cyan]")
            self.baseline_evaluator = Evaluator(
                model_path=config.baseline_path,
                temperature=config.temperature,
            )
    
    def run(self) -> BenchmarkResult:
        """
        Run the full benchmark suite.
        
        Returns:
            BenchmarkResult with all metrics
        """
        console.print(Panel.fit(
            "[bold blue]Running Benchmark Suite[/bold blue]",
            border_style="blue"
        ))
        
        timestamp = datetime.now().isoformat()
        dataset_results = {}
        
        for dataset_name in self.config.datasets:
            console.print(f"\n[bold]Evaluating on {dataset_name}...[/bold]")
            
            # Load dataset
            dataset = self._load_dataset(dataset_name)
            
            # Run evaluation
            results = self.evaluator.evaluate(
                dataset=dataset,
                num_samples=self.config.num_samples,
                show_progress=True,
            )
            
            dataset_results[dataset_name] = results
            
            # Display results
            self._display_dataset_results(dataset_name, results)
        
        # Compute summary
        summary = self._compute_summary(dataset_results)
        
        # Run baseline comparison if available
        comparison = None
        if self.baseline_evaluator:
            comparison = self._run_comparison(dataset_results)
        
        # Create result object
        result = BenchmarkResult(
            model_path=self.config.model_path,
            timestamp=timestamp,
            datasets=dataset_results,
            summary=summary,
            comparison=comparison,
        )
        
        # Save results
        self._save_results(result)
        
        # Display summary
        self._display_summary(result)
        
        return result
    
    def _load_dataset(self, name: str):
        """Load a dataset by name."""
        if name == "gsm8k":
            return load_gsm8k("test", max_samples=self.config.max_eval_samples)
        elif name == "math":
            return load_math("test", max_samples=self.config.max_eval_samples)
        else:
            raise ValueError(f"Unknown dataset: {name}")
    
    def _compute_summary(self, dataset_results: Dict[str, Dict]) -> Dict[str, Any]:
        """Compute summary statistics across datasets."""
        accuracies = [r["accuracy"] for r in dataset_results.values()]
        rewards = [r["mean_reward"] for r in dataset_results.values()]
        
        return {
            "mean_accuracy": sum(accuracies) / len(accuracies) if accuracies else 0.0,
            "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
            "num_datasets": len(dataset_results),
            "total_samples": sum(r["total_samples"] for r in dataset_results.values()),
        }
    
    def _run_comparison(self, model_results: Dict[str, Dict]) -> Dict[str, Any]:
        """Run comparison against baseline."""
        console.print("\n[bold]Running baseline comparison...[/bold]")
        
        comparison = {}
        
        for dataset_name in self.config.datasets:
            dataset = self._load_dataset(dataset_name)
            
            baseline_results = self.baseline_evaluator.evaluate(
                dataset=dataset,
                num_samples=1,
                show_progress=True,
            )
            
            model_acc = model_results[dataset_name]["accuracy"]
            baseline_acc = baseline_results["accuracy"]
            
            from reasoning_rl.evaluation.metrics import compute_improvement_over_baseline
            improvement = compute_improvement_over_baseline(model_acc, baseline_acc)
            
            comparison[dataset_name] = {
                "model_accuracy": model_acc,
                "baseline_accuracy": baseline_acc,
                **improvement,
            }
        
        return comparison
    
    def _display_dataset_results(self, name: str, results: Dict):
        """Display results for a single dataset."""
        table = Table(title=f"{name.upper()} Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Accuracy", f"{results['accuracy']:.2%}")
        table.add_row("Pass@1", f"{results['pass_at_1']:.2%}")
        table.add_row("Self-Correction Rate", f"{results['self_correction_rate']:.2%}")
        table.add_row("Mean Reward", f"{results['mean_reward']:.4f}")
        
        console.print(table)
    
    def _display_summary(self, result: BenchmarkResult):
        """Display final benchmark summary."""
        console.print("\n")
        console.print(Panel.fit(
            "[bold green]Benchmark Complete[/bold green]",
            border_style="green"
        ))
        
        # Summary table
        table = Table(title="Benchmark Summary")
        table.add_column("Dataset", style="cyan")
        table.add_column("Accuracy", style="green")
        table.add_column("Pass@1", style="green")
        table.add_column("Self-Correction", style="yellow")
        
        for name, results in result.datasets.items():
            table.add_row(
                name.upper(),
                f"{results['accuracy']:.2%}",
                f"{results['pass_at_1']:.2%}",
                f"{results['self_correction_rate']:.2%}",
            )
        
        console.print(table)
        
        # Comparison table if available
        if result.comparison:
            comp_table = Table(title="Improvement over Baseline")
            comp_table.add_column("Dataset", style="cyan")
            comp_table.add_column("Model", style="green")
            comp_table.add_column("Baseline", style="yellow")
            comp_table.add_column("Improvement", style="blue")
            
            for name, comp in result.comparison.items():
                comp_table.add_row(
                    name.upper(),
                    f"{comp['model_accuracy']:.2%}",
                    f"{comp['baseline_accuracy']:.2%}",
                    f"+{comp['percentage_improvement']:.1f}%",
                )
            
            console.print(comp_table)
    
    def _save_results(self, result: BenchmarkResult):
        """Save benchmark results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.output_dir / f"benchmark_{timestamp}.json"
        
        with open(output_file, "w") as f:
            json.dump(result.to_dict(), f, indent=2, default=str)
        
        console.print(f"\n[green]Results saved to {output_file}[/green]")
        
        # Also save a summary markdown
        md_file = self.output_dir / f"benchmark_{timestamp}.md"
        self._save_markdown_report(result, md_file)
    
    def _save_markdown_report(self, result: BenchmarkResult, path: Path):
        """Save a markdown report."""
        lines = [
            "# Benchmark Report",
            "",
            f"**Model:** {result.model_path}",
            f"**Date:** {result.timestamp}",
            "",
            "## Results",
            "",
        ]
        
        for name, results in result.datasets.items():
            lines.extend([
                f"### {name.upper()}",
                "",
                f"- **Accuracy:** {results['accuracy']:.2%}",
                f"- **Pass@1:** {results['pass_at_1']:.2%}",
                f"- **Self-Correction Rate:** {results['self_correction_rate']:.2%}",
                f"- **Mean Reward:** {results['mean_reward']:.4f}",
                "",
            ])
        
        if result.comparison:
            lines.extend([
                "## Comparison with Baseline",
                "",
            ])
            
            for name, comp in result.comparison.items():
                lines.extend([
                    f"### {name.upper()}",
                    "",
                    f"- **Model:** {comp['model_accuracy']:.2%}",
                    f"- **Baseline:** {comp['baseline_accuracy']:.2%}",
                    f"- **Improvement:** +{comp['percentage_improvement']:.1f}%",
                    "",
                ])
        
        with open(path, "w") as f:
            f.write("\n".join(lines))

