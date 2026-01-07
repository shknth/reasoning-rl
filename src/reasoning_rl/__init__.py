"""
Reasoning-RL: Mathematical CoT Emergence via GRPO

A Mini-o1 implementation using Group Relative Policy Optimization (GRPO)
to incentivize Chain-of-Thought behaviors in language models without SFT data.
"""

__version__ = "0.1.0"
__author__ = "Shashikanth Bokka"

from reasoning_rl.trainer import GRPOTrainer
from reasoning_rl.rewards import VerifiableRewardFunction
from reasoning_rl.rollout import ParallelRolloutGenerator

__all__ = [
    "GRPOTrainer",
    "VerifiableRewardFunction", 
    "ParallelRolloutGenerator",
]

