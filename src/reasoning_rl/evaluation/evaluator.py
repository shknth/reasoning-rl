"""
Model Evaluator for Reasoning-RL.

Provides comprehensive evaluation of trained models on mathematical
reasoning benchmarks, including:
- Accuracy metrics
- Pass@k evaluation
- Self-correction analysis
- Error categorization
"""

import json
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import defaultdict
import time

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from rich.console import Console
from rich.table import Table
from rich.progress import Progress

from reasoning_rl.rewards import VerifiableRewardFunction
from reasoning_rl.rollout import ParallelRolloutGenerator

console = Console()


@dataclass
class EvaluationResult:
    """Results from a single evaluation sample."""
    prompt: str
    ground_truth: str
    prediction: str
    extracted_answer: Optional[str]
    is_correct: bool
    reward: float
    has_self_correction: bool
    generation_time: float
    num_tokens: int


@dataclass
class EvaluationMetrics:
    """Aggregated evaluation metrics."""
    accuracy: float
    pass_at_1: float
    pass_at_5: float
    pass_at_10: float
    self_correction_rate: float
    self_correction_success_rate: float
    mean_reward: float
    mean_generation_time: float
    mean_tokens: float
    total_samples: int
    correct_samples: int
    
    # Per-difficulty metrics (for MATH)
    accuracy_by_level: Dict[int, float] = None
    
    # Per-subject metrics
    accuracy_by_subject: Dict[str, float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class Evaluator:
    """
    Comprehensive evaluator for reasoning models.
    
    Supports:
    - Single-sample greedy evaluation
    - Multi-sample pass@k evaluation
    - Self-correction analysis
    - Stratified metrics by difficulty/subject
    """
    
    def __init__(
        self,
        model_path: str,
        temperature: float = 0.0,
        max_new_tokens: int = 1024,
        device: str = "auto",
    ):
        """
        Initialize the evaluator.
        
        Args:
            model_path: Path to model checkpoint
            temperature: Sampling temperature (0 for greedy)
            max_new_tokens: Maximum tokens to generate
            device: Device to use
        """
        self.model_path = model_path
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        
        console.print(f"[cyan]Loading model from {model_path}...[/cyan]")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="flash_attention_2",
        )
        self.model.eval()
        
        # Initialize components
        self.generator = ParallelRolloutGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
        )
        self.reward_fn = VerifiableRewardFunction()
        
        console.print("[green]Model loaded successfully[/green]")
    
    def evaluate(
        self,
        dataset: Dataset,
        num_samples: int = 1,
        batch_size: int = 1,
        show_progress: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate model on a dataset.
        
        Args:
            dataset: Dataset to evaluate on
            num_samples: Samples per prompt (for pass@k)
            batch_size: Batch size for evaluation
            show_progress: Show progress bar
            
        Returns:
            Dictionary with evaluation metrics
        """
        results: List[EvaluationResult] = []
        pass_at_k_data = []  # For computing pass@k
        
        # Stratified tracking
        by_level = defaultdict(lambda: {"correct": 0, "total": 0})
        by_subject = defaultdict(lambda: {"correct": 0, "total": 0})
        
        # Self-correction tracking
        self_corrections = {"attempted": 0, "successful": 0}
        
        iterator = range(len(dataset))
        if show_progress:
            iterator = tqdm(iterator, desc="Evaluating")
        
        for idx in iterator:
            sample = dataset[idx]
            prompt = sample["prompt"]
            ground_truth = sample["answer"]
            level = sample.get("level", None)
            subject = sample.get("subject", None)
            
            # Generate completions
            start_time = time.time()
            
            completions, completion_ids = self.generator.generate(
                prompt=prompt,
                num_samples=num_samples,
                temperature=self.temperature if num_samples > 1 else 0.0,
            )
            
            generation_time = time.time() - start_time
            
            # Evaluate each completion
            sample_correct = []
            
            for i, completion in enumerate(completions):
                # Compute reward and check correctness
                reward, breakdown = self.reward_fn.compute_reward(
                    completion=completion,
                    ground_truth=ground_truth,
                    return_breakdown=True,
                )
                
                is_correct = breakdown.is_correct
                sample_correct.append(is_correct)
                
                # Check for self-correction
                has_self_correction = breakdown.self_correction_info["has_correction"]
                if has_self_correction:
                    self_corrections["attempted"] += 1
                    if is_correct:
                        self_corrections["successful"] += 1
                
                # Store result (only first for main metrics)
                if i == 0:
                    num_tokens = len(completion_ids[i]) if completion_ids else 0
                    
                    results.append(EvaluationResult(
                        prompt=prompt,
                        ground_truth=ground_truth,
                        prediction=completion,
                        extracted_answer=breakdown.extracted_answer,
                        is_correct=is_correct,
                        reward=reward,
                        has_self_correction=has_self_correction,
                        generation_time=generation_time,
                        num_tokens=num_tokens,
                    ))
                    
                    # Update stratified metrics
                    if level is not None:
                        by_level[level]["total"] += 1
                        if is_correct:
                            by_level[level]["correct"] += 1
                    
                    if subject is not None:
                        by_subject[subject]["total"] += 1
                        if is_correct:
                            by_subject[subject]["correct"] += 1
            
            # Store for pass@k
            pass_at_k_data.append(sample_correct)
        
        # Compute metrics
        metrics = self._compute_metrics(
            results=results,
            pass_at_k_data=pass_at_k_data,
            by_level=by_level,
            by_subject=by_subject,
            self_corrections=self_corrections,
        )
        
        return metrics
    
    def _compute_metrics(
        self,
        results: List[EvaluationResult],
        pass_at_k_data: List[List[bool]],
        by_level: Dict,
        by_subject: Dict,
        self_corrections: Dict,
    ) -> Dict[str, Any]:
        """Compute aggregated metrics from results."""
        from reasoning_rl.evaluation.metrics import compute_pass_at_k
        
        total = len(results)
        correct = sum(1 for r in results if r.is_correct)
        
        # Basic metrics
        accuracy = correct / total if total > 0 else 0.0
        mean_reward = sum(r.reward for r in results) / total if total > 0 else 0.0
        mean_time = sum(r.generation_time for r in results) / total if total > 0 else 0.0
        mean_tokens = sum(r.num_tokens for r in results) / total if total > 0 else 0.0
        
        # Pass@k metrics
        pass_at_1 = accuracy  # Same as accuracy for k=1
        pass_at_5 = compute_pass_at_k(pass_at_k_data, k=5)
        pass_at_10 = compute_pass_at_k(pass_at_k_data, k=10)
        
        # Self-correction metrics
        sc_rate = self_corrections["attempted"] / total if total > 0 else 0.0
        sc_success = (
            self_corrections["successful"] / self_corrections["attempted"]
            if self_corrections["attempted"] > 0 else 0.0
        )
        
        # Stratified accuracy
        accuracy_by_level = {
            level: data["correct"] / data["total"] if data["total"] > 0 else 0.0
            for level, data in by_level.items()
        }
        
        accuracy_by_subject = {
            subject: data["correct"] / data["total"] if data["total"] > 0 else 0.0
            for subject, data in by_subject.items()
        }
        
        return {
            "accuracy": accuracy,
            "pass_at_1": pass_at_1,
            "pass_at_5": pass_at_5,
            "pass_at_10": pass_at_10,
            "self_correction_rate": sc_rate,
            "self_correction_success_rate": sc_success,
            "mean_reward": mean_reward,
            "mean_generation_time": mean_time,
            "mean_tokens": mean_tokens,
            "total_samples": total,
            "correct_samples": correct,
            "accuracy_by_level": accuracy_by_level,
            "accuracy_by_subject": accuracy_by_subject,
        }
    
    def evaluate_single(
        self,
        prompt: str,
        ground_truth: str,
        num_samples: int = 1,
    ) -> EvaluationResult:
        """
        Evaluate a single prompt.
        
        Args:
            prompt: The question
            ground_truth: Correct answer
            num_samples: Number of samples to generate
            
        Returns:
            EvaluationResult
        """
        start_time = time.time()
        
        completions, completion_ids = self.generator.generate(
            prompt=prompt,
            num_samples=num_samples,
            temperature=self.temperature,
        )
        
        generation_time = time.time() - start_time
        
        # Use first completion
        completion = completions[0]
        reward, breakdown = self.reward_fn.compute_reward(
            completion=completion,
            ground_truth=ground_truth,
            return_breakdown=True,
        )
        
        return EvaluationResult(
            prompt=prompt,
            ground_truth=ground_truth,
            prediction=completion,
            extracted_answer=breakdown.extracted_answer,
            is_correct=breakdown.is_correct,
            reward=reward,
            has_self_correction=breakdown.self_correction_info["has_correction"],
            generation_time=generation_time,
            num_tokens=len(completion_ids[0]) if completion_ids else 0,
        )
    
    def save_results(
        self,
        results: Dict[str, Any],
        output_path: str,
    ):
        """Save evaluation results to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        console.print(f"[green]Results saved to {output_path}[/green]")
    
    def display_results(self, results: Dict[str, Any]):
        """Display results in a formatted table."""
        table = Table(title="Evaluation Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        # Main metrics
        table.add_row("Accuracy", f"{results['accuracy']:.2%}")
        table.add_row("Pass@1", f"{results['pass_at_1']:.2%}")
        table.add_row("Pass@5", f"{results['pass_at_5']:.2%}")
        table.add_row("Pass@10", f"{results['pass_at_10']:.2%}")
        table.add_row("", "")
        table.add_row("Self-Correction Rate", f"{results['self_correction_rate']:.2%}")
        table.add_row("SC Success Rate", f"{results['self_correction_success_rate']:.2%}")
        table.add_row("", "")
        table.add_row("Mean Reward", f"{results['mean_reward']:.4f}")
        table.add_row("Mean Gen Time", f"{results['mean_generation_time']:.2f}s")
        table.add_row("Mean Tokens", f"{results['mean_tokens']:.0f}")
        table.add_row("", "")
        table.add_row("Total Samples", str(results['total_samples']))
        table.add_row("Correct", str(results['correct_samples']))
        
        console.print(table)
        
        # Show per-level accuracy if available
        if results.get("accuracy_by_level"):
            level_table = Table(title="Accuracy by Difficulty Level")
            level_table.add_column("Level", style="cyan")
            level_table.add_column("Accuracy", style="green")
            
            for level in sorted(results["accuracy_by_level"].keys()):
                acc = results["accuracy_by_level"][level]
                level_table.add_row(f"Level {level}", f"{acc:.2%}")
            
            console.print(level_table)
        
        # Show per-subject accuracy if available
        if results.get("accuracy_by_subject"):
            subject_table = Table(title="Accuracy by Subject")
            subject_table.add_column("Subject", style="cyan")
            subject_table.add_column("Accuracy", style="green")
            
            for subject, acc in sorted(
                results["accuracy_by_subject"].items(),
                key=lambda x: x[1],
                reverse=True
            ):
                subject_table.add_row(subject, f"{acc:.2%}")
            
            console.print(subject_table)

