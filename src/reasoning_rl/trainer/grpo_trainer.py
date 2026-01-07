"""
GRPO (Group Relative Policy Optimization) Trainer

This implements the core GRPO algorithm for training language models to produce
Chain-of-Thought reasoning. The key insight is using group-relative advantages
computed from multiple rollouts per prompt to stabilize policy updates.

Key Features:
- Group sampling: Generate G completions per prompt
- Relative advantages: Normalize rewards within each group
- KL regularization: Prevent policy collapse via reference model
- Self-correction emergence: Reward structure encourages re-evaluation

Reference: DeepSeek-R1 and related work on RL for reasoning
"""

import os
import math
import time
from typing import Optional, Dict, Any, List, Tuple, Union
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    get_scheduler,
)
from accelerate import Accelerator
from accelerate.utils import set_seed, gather_object
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

import wandb
from tqdm import tqdm
from rich.console import Console
from rich.table import Table

from reasoning_rl.trainer.grpo_config import GRPOConfig
from reasoning_rl.rewards import VerifiableRewardFunction
from reasoning_rl.rollout import ParallelRolloutGenerator

console = Console()


@dataclass
class GRPOBatch:
    """A batch of data for GRPO training."""
    prompts: List[str]
    prompt_ids: torch.Tensor
    prompt_attention_mask: torch.Tensor
    completions: List[List[str]]  # [batch_size, group_size]
    completion_ids: torch.Tensor  # [batch_size * group_size, seq_len]
    completion_attention_mask: torch.Tensor
    rewards: torch.Tensor  # [batch_size, group_size]
    advantages: torch.Tensor  # [batch_size, group_size]
    old_log_probs: torch.Tensor  # [batch_size * group_size, seq_len]
    ref_log_probs: torch.Tensor  # [batch_size * group_size, seq_len]
    ground_truths: List[str]


class GRPOTrainer:
    """
    Group Relative Policy Optimization Trainer.
    
    GRPO trains language models to produce Chain-of-Thought reasoning by:
    1. Generating multiple completions (group) per prompt
    2. Computing rewards for each completion using verifiable reward functions
    3. Computing group-relative advantages (normalized within group)
    4. Updating policy with clipped objective + KL regularization
    
    This approach naturally leads to emergence of:
    - Step-by-step reasoning
    - Self-correction behaviors
    - Improved mathematical accuracy
    """
    
    def __init__(
        self,
        config: GRPOConfig,
        train_dataset: Optional[Any] = None,
        eval_dataset: Optional[Any] = None,
        reward_fn: Optional[VerifiableRewardFunction] = None,
    ):
        self.config = config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        
        # Set seed for reproducibility
        set_seed(config.seed)
        
        # Initialize accelerator for distributed training
        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            mixed_precision="bf16" if config.bf16 else "no",
            log_with="wandb" if config.wandb_project else None,
        )
        
        # Load models and tokenizer
        self._setup_models()
        
        # Initialize reward function
        self.reward_fn = reward_fn or VerifiableRewardFunction(config)
        
        # Initialize rollout generator
        self.rollout_generator = ParallelRolloutGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
            config=config,
        )
        
        # Setup optimizer and scheduler
        self._setup_optimizer()
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_eval_accuracy = 0.0
        
        # Initialize W&B
        if self.accelerator.is_main_process and config.wandb_project:
            self._init_wandb()
    
    def _setup_models(self):
        """Load policy model, reference model, and tokenizer."""
        config = self.config
        
        console.print(f"[bold blue]Loading model: {config.model_name}[/bold blue]")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            padding_side="left",  # For batch generation
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Model loading kwargs
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16 if config.bf16 else torch.float32,
            "device_map": "auto" if not config.use_lora else None,
        }
        
        if config.use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        
        # Load policy model
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            **model_kwargs,
        )
        
        # Apply LoRA if configured
        if config.use_lora:
            console.print("[yellow]Applying LoRA configuration[/yellow]")
            lora_config = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=config.lora_target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
        
        # Enable gradient checkpointing
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        
        # Load reference model (frozen)
        console.print(f"[bold blue]Loading reference model: {config.ref_model_name}[/bold blue]")
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            config.ref_model_name,
            **model_kwargs,
        )
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        console.print("[green]✓ Models loaded successfully[/green]")
    
    def _setup_optimizer(self):
        """Setup optimizer and learning rate scheduler."""
        config = self.config
        
        # Separate parameters for weight decay
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if "bias" in name or "LayerNorm" in name or "layer_norm" in name:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
        
        optimizer_grouped_params = [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        
        self.optimizer = AdamW(
            optimizer_grouped_params,
            lr=config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        
        # Calculate total steps
        if self.train_dataset:
            steps_per_epoch = len(self.train_dataset) // (
                config.batch_size * config.gradient_accumulation_steps
            )
            self.total_steps = steps_per_epoch * config.num_epochs
        else:
            self.total_steps = config.max_steps if config.max_steps > 0 else 10000
        
        # Warmup steps
        warmup_steps = config.warmup_steps
        if warmup_steps == 0:
            warmup_steps = int(self.total_steps * config.warmup_ratio)
        
        # Create scheduler
        self.scheduler = get_scheduler(
            "cosine",
            optimizer=self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=self.total_steps,
        )
        
        console.print(f"[cyan]Total steps: {self.total_steps}, Warmup: {warmup_steps}[/cyan]")
    
    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        wandb.init(
            project=self.config.wandb_project,
            name=self.config.wandb_run_name,
            entity=self.config.wandb_entity,
            config=self.config.to_dict(),
            resume="allow",
        )
    
    def compute_log_probs(
        self,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-token log probabilities for a sequence.
        
        Args:
            model: The language model
            input_ids: Input token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            labels: Target token IDs [batch, seq_len]
            
        Returns:
            log_probs: Per-token log probabilities [batch, seq_len]
        """
        with torch.cuda.amp.autocast(dtype=torch.bfloat16 if self.config.bf16 else torch.float32):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
        
        logits = outputs.logits[:, :-1, :]  # [batch, seq_len-1, vocab]
        labels = labels[:, 1:]  # [batch, seq_len-1]
        
        log_probs = F.log_softmax(logits, dim=-1)
        
        # Gather log probs for actual tokens
        token_log_probs = torch.gather(
            log_probs, dim=-1, index=labels.unsqueeze(-1)
        ).squeeze(-1)
        
        # Mask out padding
        mask = (labels != self.tokenizer.pad_token_id).float()
        token_log_probs = token_log_probs * mask
        
        return token_log_probs
    
    def compute_advantages(
        self,
        rewards: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Compute group-relative advantages.
        
        For GRPO, advantages are computed relative to the group mean:
        A_i = R_i - mean(R_group)
        
        Optionally normalize by group std for stability.
        
        Args:
            rewards: Reward tensor [batch_size, group_size]
            normalize: Whether to normalize by std
            
        Returns:
            advantages: Advantage tensor [batch_size, group_size]
        """
        # Compute group statistics
        group_mean = rewards.mean(dim=1, keepdim=True)
        advantages = rewards - group_mean
        
        if normalize:
            group_std = rewards.std(dim=1, keepdim=True) + 1e-8
            advantages = advantages / group_std
        
        return advantages
    
    def compute_grpo_loss(
        self,
        batch: GRPOBatch,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the GRPO loss.
        
        The loss consists of:
        1. Clipped policy gradient loss (PPO-style)
        2. KL divergence penalty from reference model
        
        L = -E[min(r(θ) * A, clip(r(θ), 1-ε, 1+ε) * A)] + β * KL(π || π_ref)
        
        Args:
            batch: GRPOBatch containing all necessary data
            
        Returns:
            loss: Scalar loss tensor
            metrics: Dictionary of training metrics
        """
        config = self.config
        
        # Get current policy log probs
        current_log_probs = self.compute_log_probs(
            self.model,
            batch.completion_ids,
            batch.completion_attention_mask,
            batch.completion_ids,
        )
        
        # Compute policy ratio
        # r(θ) = π(a|s) / π_old(a|s) = exp(log π - log π_old)
        log_ratio = current_log_probs - batch.old_log_probs
        ratio = torch.exp(log_ratio.sum(dim=1))  # Sum over sequence
        
        # Reshape advantages for loss computation
        batch_size = len(batch.prompts)
        group_size = config.group_size
        advantages_flat = batch.advantages.view(-1)  # [batch_size * group_size]
        
        # Clipped surrogate objective
        surr1 = ratio * advantages_flat
        surr2 = torch.clamp(ratio, 1 - config.clip_range, 1 + config.clip_range) * advantages_flat
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # KL divergence penalty
        kl_div = (batch.old_log_probs - batch.ref_log_probs).sum(dim=1).mean()
        kl_loss = config.kl_coef * kl_div
        
        # Total loss
        loss = policy_loss + kl_loss
        
        # Compute metrics
        with torch.no_grad():
            clip_fraction = ((ratio - 1).abs() > config.clip_range).float().mean()
            approx_kl = ((ratio - 1) - log_ratio.sum(dim=1)).mean()
            
        metrics = {
            "loss/total": loss.item(),
            "loss/policy": policy_loss.item(),
            "loss/kl": kl_loss.item(),
            "policy/ratio_mean": ratio.mean().item(),
            "policy/ratio_std": ratio.std().item(),
            "policy/clip_fraction": clip_fraction.item(),
            "policy/approx_kl": approx_kl.item(),
            "rewards/mean": batch.rewards.mean().item(),
            "rewards/std": batch.rewards.std().item(),
            "advantages/mean": batch.advantages.mean().item(),
            "advantages/std": batch.advantages.std().item(),
        }
        
        return loss, metrics
    
    def generate_rollouts(
        self,
        prompts: List[str],
        ground_truths: List[str],
    ) -> GRPOBatch:
        """
        Generate rollouts for a batch of prompts.
        
        For each prompt, generates G completions, computes rewards,
        and prepares data for policy update.
        
        Args:
            prompts: List of input prompts
            ground_truths: List of ground truth answers
            
        Returns:
            GRPOBatch with all data needed for training
        """
        config = self.config
        batch_size = len(prompts)
        
        # Generate completions using rollout generator
        all_completions = []
        all_completion_ids = []
        
        for prompt in prompts:
            completions, completion_ids = self.rollout_generator.generate(
                prompt=prompt,
                num_samples=config.group_size,
            )
            all_completions.append(completions)
            all_completion_ids.extend(completion_ids)
        
        # Stack completion tensors
        completion_ids = torch.nn.utils.rnn.pad_sequence(
            all_completion_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        completion_attention_mask = (completion_ids != self.tokenizer.pad_token_id).long()
        
        # Compute rewards for each completion
        rewards = torch.zeros(batch_size, config.group_size)
        for i, (comps, gt) in enumerate(zip(all_completions, ground_truths)):
            for j, comp in enumerate(comps):
                rewards[i, j] = self.reward_fn.compute_reward(
                    completion=comp,
                    ground_truth=gt,
                )
        
        # Compute group-relative advantages
        advantages = self.compute_advantages(
            rewards,
            normalize=config.normalize_advantages,
        )
        
        # Compute old log probs (for importance sampling)
        with torch.no_grad():
            old_log_probs = self.compute_log_probs(
                self.model,
                completion_ids.to(self.model.device),
                completion_attention_mask.to(self.model.device),
                completion_ids.to(self.model.device),
            )
            
            ref_log_probs = self.compute_log_probs(
                self.ref_model,
                completion_ids.to(self.ref_model.device),
                completion_attention_mask.to(self.ref_model.device),
                completion_ids.to(self.ref_model.device),
            )
        
        # Tokenize prompts
        prompt_encodings = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        
        return GRPOBatch(
            prompts=prompts,
            prompt_ids=prompt_encodings["input_ids"],
            prompt_attention_mask=prompt_encodings["attention_mask"],
            completions=all_completions,
            completion_ids=completion_ids,
            completion_attention_mask=completion_attention_mask,
            rewards=rewards.to(self.model.device),
            advantages=advantages.to(self.model.device),
            old_log_probs=old_log_probs,
            ref_log_probs=ref_log_probs,
            ground_truths=ground_truths,
        )
    
    def train_step(self, batch: GRPOBatch) -> Dict[str, float]:
        """
        Perform a single training step.
        
        Args:
            batch: GRPOBatch with rollout data
            
        Returns:
            metrics: Dictionary of training metrics
        """
        self.model.train()
        
        # Compute loss
        loss, metrics = self.compute_grpo_loss(batch)
        
        # Backward pass
        self.accelerator.backward(loss)
        
        # Gradient clipping
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm,
            )
        
        # Optimizer step
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()
        
        # Add learning rate to metrics
        metrics["lr"] = self.scheduler.get_last_lr()[0]
        
        return metrics
    
    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate the model on the evaluation dataset.
        
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        if self.eval_dataset is None:
            return {}
        
        self.model.eval()
        
        correct = 0
        total = 0
        all_rewards = []
        
        eval_samples = min(
            len(self.eval_dataset),
            self.config.max_eval_samples or len(self.eval_dataset)
        )
        
        with torch.no_grad():
            for i in tqdm(range(eval_samples), desc="Evaluating"):
                sample = self.eval_dataset[i]
                prompt = sample["prompt"]
                ground_truth = sample["answer"]
                
                # Generate single completion (greedy)
                completion, _ = self.rollout_generator.generate(
                    prompt=prompt,
                    num_samples=1,
                    temperature=0.0,  # Greedy
                )
                
                # Compute reward
                reward = self.reward_fn.compute_reward(
                    completion=completion[0],
                    ground_truth=ground_truth,
                )
                all_rewards.append(reward)
                
                # Check correctness
                is_correct = self.reward_fn.check_correctness(
                    completion=completion[0],
                    ground_truth=ground_truth,
                )
                if is_correct:
                    correct += 1
                total += 1
        
        accuracy = correct / total if total > 0 else 0
        
        metrics = {
            "eval/accuracy": accuracy,
            "eval/mean_reward": sum(all_rewards) / len(all_rewards) if all_rewards else 0,
            "eval/samples": total,
        }
        
        return metrics
    
    def train(self):
        """
        Main training loop.
        
        Implements the full GRPO training procedure:
        1. Sample batch of prompts
        2. Generate group rollouts
        3. Compute rewards and advantages
        4. Update policy with GRPO objective
        5. Log metrics and save checkpoints
        """
        config = self.config
        
        console.print("[bold green]Starting GRPO Training[/bold green]")
        console.print(f"  Model: {config.model_name}")
        console.print(f"  Group Size: {config.group_size}")
        console.print(f"  Batch Size: {config.batch_size}")
        console.print(f"  Learning Rate: {config.learning_rate}")
        console.print(f"  KL Coefficient: {config.kl_coef}")
        
        # Prepare dataloader
        dataloader = DataLoader(
            self.train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )
        
        # Prepare with accelerator
        self.model, self.optimizer, dataloader = self.accelerator.prepare(
            self.model, self.optimizer, dataloader
        )
        
        # Training loop
        progress_bar = tqdm(
            total=self.total_steps,
            desc="Training",
            disable=not self.accelerator.is_main_process,
        )
        
        accumulated_metrics = {}
        
        for epoch in range(config.num_epochs):
            self.epoch = epoch
            
            for batch_idx, batch_data in enumerate(dataloader):
                prompts = batch_data["prompt"]
                ground_truths = batch_data["answer"]
                
                # Generate rollouts
                grpo_batch = self.generate_rollouts(prompts, ground_truths)
                
                # Training step
                metrics = self.train_step(grpo_batch)
                
                # Accumulate metrics
                for k, v in metrics.items():
                    if k not in accumulated_metrics:
                        accumulated_metrics[k] = []
                    accumulated_metrics[k].append(v)
                
                self.global_step += 1
                progress_bar.update(1)
                
                # Logging
                if self.global_step % config.log_every_n_steps == 0:
                    avg_metrics = {
                        k: sum(v) / len(v) for k, v in accumulated_metrics.items()
                    }
                    
                    if self.accelerator.is_main_process:
                        if config.wandb_project:
                            wandb.log(avg_metrics, step=self.global_step)
                        
                        self._log_metrics(avg_metrics)
                    
                    accumulated_metrics = {}
                
                # Evaluation
                if self.global_step % config.eval_every_n_steps == 0:
                    eval_metrics = self.evaluate()
                    
                    if self.accelerator.is_main_process:
                        if config.wandb_project:
                            wandb.log(eval_metrics, step=self.global_step)
                        
                        console.print(f"\n[cyan]Eval @ step {self.global_step}:[/cyan]")
                        for k, v in eval_metrics.items():
                            console.print(f"  {k}: {v:.4f}")
                        
                        # Save best model
                        if eval_metrics.get("eval/accuracy", 0) > self.best_eval_accuracy:
                            self.best_eval_accuracy = eval_metrics["eval/accuracy"]
                            self.save_checkpoint("best")
                
                # Checkpointing
                if self.global_step % config.save_every_n_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step}")
                
                # Check max steps
                if config.max_steps > 0 and self.global_step >= config.max_steps:
                    break
            
            if config.max_steps > 0 and self.global_step >= config.max_steps:
                break
        
        progress_bar.close()
        
        # Final save
        self.save_checkpoint("final")
        
        if self.accelerator.is_main_process and config.wandb_project:
            wandb.finish()
        
        console.print("[bold green]Training complete![/bold green]")
    
    def _log_metrics(self, metrics: Dict[str, float]):
        """Log metrics to console in a formatted table."""
        table = Table(title=f"Step {self.global_step}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        for k, v in metrics.items():
            table.add_row(k, f"{v:.4f}")
        
        console.print(table)
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        if not self.accelerator.is_main_process:
            return
        
        save_path = Path(self.config.output_dir) / name
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        # Save training state
        torch.save({
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_eval_accuracy": self.best_eval_accuracy,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }, save_path / "training_state.pt")
        
        # Save config
        self.config.to_yaml(str(save_path / "config.yaml"))
        
        console.print(f"[green]Checkpoint saved to {save_path}[/green]")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        load_path = Path(path)
        
        # Load training state
        state = torch.load(load_path / "training_state.pt")
        self.global_step = state["global_step"]
        self.epoch = state["epoch"]
        self.best_eval_accuracy = state["best_eval_accuracy"]
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        
        console.print(f"[green]Checkpoint loaded from {load_path}[/green]")
        console.print(f"  Resuming from step {self.global_step}")

