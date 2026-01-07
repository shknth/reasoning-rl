"""
Configuration for GRPO (Group Relative Policy Optimization) Trainer.

GRPO is designed to train language models to produce Chain-of-Thought reasoning
by using group-relative advantages computed from multiple rollouts per prompt.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Literal
from pathlib import Path


@dataclass
class GRPOConfig:
    """
    Configuration for Group Relative Policy Optimization.
    
    GRPO generates multiple completions per prompt, computes rewards for each,
    and uses the group statistics to compute relative advantages. This approach
    stabilizes training and encourages diverse reasoning paths.
    
    Attributes:
        model_name: HuggingFace model identifier or local path
        output_dir: Directory to save checkpoints and logs
        
        # Group Sampling Parameters
        group_size: Number of completions to generate per prompt (G in paper)
        temperature: Sampling temperature for rollout generation
        top_p: Nucleus sampling probability
        max_new_tokens: Maximum tokens to generate per completion
        
        # Training Hyperparameters  
        learning_rate: Peak learning rate for AdamW optimizer
        batch_size: Number of prompts per training batch
        gradient_accumulation_steps: Steps to accumulate before optimizer step
        num_epochs: Total training epochs
        warmup_ratio: Fraction of steps for linear warmup
        weight_decay: L2 regularization coefficient
        max_grad_norm: Gradient clipping threshold
        
        # GRPO-Specific Parameters
        kl_coef: KL divergence penalty coefficient (β in paper)
        clip_range: PPO-style clipping range for policy ratio
        value_clip_range: Clipping range for value function updates
        gamma: Discount factor for reward computation
        gae_lambda: GAE lambda for advantage estimation
        normalize_advantages: Whether to normalize advantages within groups
        
        # Reward Configuration
        format_reward_weight: Weight for CoT format compliance reward
        correctness_reward_weight: Weight for final answer correctness
        length_penalty: Penalty coefficient for overly long responses
        
        # Infrastructure
        num_gpus: Number of GPUs for distributed training
        use_flash_attention: Enable Flash Attention 2
        gradient_checkpointing: Enable gradient checkpointing for memory
        bf16: Use bfloat16 mixed precision
        
        # Logging & Checkpointing
        wandb_project: Weights & Biases project name
        wandb_run_name: Optional run name
        log_every_n_steps: Logging frequency
        save_every_n_steps: Checkpoint frequency
        eval_every_n_steps: Evaluation frequency
    """
    
    # Model Configuration
    model_name: str = "Qwen/Qwen2.5-7B"
    ref_model_name: Optional[str] = None  # If None, uses model_name
    output_dir: str = "./outputs"
    
    # Group Sampling Parameters
    group_size: int = 8  # G: completions per prompt
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 50
    max_new_tokens: int = 1024
    min_new_tokens: int = 64
    
    # Training Hyperparameters
    learning_rate: float = 1e-6
    batch_size: int = 4  # Prompts per batch
    gradient_accumulation_steps: int = 4
    num_epochs: int = 3
    max_steps: int = -1  # -1 means use num_epochs
    warmup_ratio: float = 0.1
    warmup_steps: int = 0  # Overrides warmup_ratio if > 0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    # GRPO-Specific Parameters
    kl_coef: float = 0.05  # β: KL penalty coefficient
    clip_range: float = 0.2  # ε: PPO clipping range
    value_clip_range: float = 0.2
    gamma: float = 1.0  # Discount factor (1.0 for episodic)
    gae_lambda: float = 0.95
    normalize_advantages: bool = True
    advantage_whitening: bool = True  # Whiten advantages across batch
    
    # Reward Configuration
    format_reward_weight: float = 0.1
    correctness_reward_weight: float = 1.0
    length_penalty: float = 0.001
    min_response_length: int = 50
    max_response_length: int = 2048
    
    # Self-Correction Incentives
    self_correction_bonus: float = 0.2  # Bonus for successful self-correction
    intermediate_step_reward: float = 0.05  # Small reward for valid steps
    
    # Infrastructure
    num_gpus: int = 1
    use_flash_attention: bool = True
    gradient_checkpointing: bool = True
    bf16: bool = True
    tf32: bool = True
    seed: int = 42
    
    # LoRA Configuration (optional)
    use_lora: bool = False
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    
    # Logging & Checkpointing
    wandb_project: str = "reasoning-rl"
    wandb_run_name: Optional[str] = None
    wandb_entity: Optional[str] = None
    log_every_n_steps: int = 10
    save_every_n_steps: int = 500
    eval_every_n_steps: int = 250
    save_total_limit: int = 3
    
    # Dataset Configuration
    train_dataset: str = "gsm8k"
    eval_dataset: str = "gsm8k"
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = 500
    
    # Prompt Template
    system_prompt: str = """You are a helpful assistant that solves math problems step by step.
Think through the problem carefully, showing your reasoning at each step.
Use <think>...</think> tags to show your reasoning process.
After your reasoning, provide the final answer in the format: #### [answer]"""
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.ref_model_name is None:
            self.ref_model_name = self.model_name
            
        # Ensure output directory exists
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Validate parameters
        assert self.group_size >= 2, "group_size must be at least 2 for GRPO"
        assert 0 < self.temperature <= 2.0, "temperature must be in (0, 2]"
        assert 0 < self.kl_coef <= 1.0, "kl_coef should be in (0, 1]"
        assert 0 < self.clip_range <= 1.0, "clip_range should be in (0, 1]"
    
    @classmethod
    def from_yaml(cls, path: str) -> "GRPOConfig":
        """Load configuration from YAML file."""
        import yaml
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        import yaml
        from dataclasses import asdict
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        from dataclasses import asdict
        return asdict(self)

