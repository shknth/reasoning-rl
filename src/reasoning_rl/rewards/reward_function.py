"""
Verifiable Reward Function for Mathematical Reasoning.

This module implements the sparse, objective reward function that provides
feedback on:
1. Final answer correctness (primary signal)
2. CoT format compliance (secondary signal)
3. Self-correction behavior (bonus signal)

The reward is designed to be verifiable - we can objectively determine
correctness using symbolic parsing rather than relying on learned reward models.
"""

from typing import Optional, Dict, Tuple, Any
from dataclasses import dataclass

from reasoning_rl.rewards.symbolic_parser import SymbolicMathParser
from reasoning_rl.rewards.format_checker import CoTFormatChecker, SelfCorrectionDetector


@dataclass
class RewardBreakdown:
    """Detailed breakdown of reward components."""
    correctness_reward: float
    format_reward: float
    self_correction_bonus: float
    length_penalty: float
    total_reward: float
    
    is_correct: bool
    extracted_answer: Optional[str]
    ground_truth: str
    
    format_analysis: Any  # FormatAnalysis
    self_correction_info: Dict


class VerifiableRewardFunction:
    """
    Verifiable Reward Function for GRPO training.
    
    The reward combines:
    1. Correctness (R_correct): Binary reward for correct final answer
    2. Format (R_format): Reward for proper CoT structure
    3. Self-correction (R_sc): Bonus for successful self-correction
    4. Length penalty (R_len): Small penalty for excessive length
    
    Total: R = w1*R_correct + w2*R_format + w3*R_sc - w4*R_len
    
    The correctness reward is sparse (0 or 1) which encourages the model
    to explore diverse reasoning paths to find the correct answer.
    """
    
    def __init__(
        self,
        config: Optional[Any] = None,
        correctness_weight: float = 1.0,
        format_weight: float = 0.1,
        self_correction_bonus: float = 0.2,
        length_penalty: float = 0.001,
        max_length: int = 2048,
        require_thinking_tags: bool = True,
    ):
        """
        Initialize the reward function.
        
        Args:
            config: Optional GRPOConfig for settings
            correctness_weight: Weight for correctness reward
            format_weight: Weight for format compliance
            self_correction_bonus: Bonus for self-correction
            length_penalty: Penalty coefficient per token over max
            max_length: Maximum expected response length
            require_thinking_tags: Whether to require <think> tags
        """
        # Use config if provided
        if config is not None:
            self.correctness_weight = config.correctness_reward_weight
            self.format_weight = config.format_reward_weight
            self.self_correction_bonus = config.self_correction_bonus
            self.length_penalty = config.length_penalty
            self.max_length = config.max_response_length
        else:
            self.correctness_weight = correctness_weight
            self.format_weight = format_weight
            self.self_correction_bonus = self_correction_bonus
            self.length_penalty = length_penalty
            self.max_length = max_length
        
        # Initialize components
        self.parser = SymbolicMathParser()
        self.format_checker = CoTFormatChecker(
            require_thinking_tags=require_thinking_tags
        )
        self.self_correction_detector = SelfCorrectionDetector()
    
    def compute_reward(
        self,
        completion: str,
        ground_truth: str,
        return_breakdown: bool = False,
    ) -> float | Tuple[float, RewardBreakdown]:
        """
        Compute the total reward for a completion.
        
        Args:
            completion: The model's generated completion
            ground_truth: The correct answer
            return_breakdown: Whether to return detailed breakdown
            
        Returns:
            Total reward (float), or (reward, breakdown) if return_breakdown
        """
        # 1. Extract and verify answer
        extracted = self.parser.extract_answer(completion)
        is_correct, similarity = self.parser.compare(
            extracted or "", ground_truth
        )
        
        # Correctness reward (sparse)
        correctness_reward = 1.0 if is_correct else 0.0
        
        # 2. Format compliance
        format_analysis = self.format_checker.analyze(completion)
        format_reward = format_analysis.score
        
        # 3. Self-correction bonus
        sc_info = self.self_correction_detector.detect(completion)
        
        # Only give bonus if self-correction led to correct answer
        if is_correct and sc_info["is_genuine"]:
            sc_bonus = self.self_correction_bonus
        elif sc_info["has_correction"]:
            # Partial bonus for attempting correction
            sc_bonus = self.self_correction_bonus * 0.3
        else:
            sc_bonus = 0.0
        
        # 4. Length penalty
        length = len(completion)
        if length > self.max_length:
            len_penalty = self.length_penalty * (length - self.max_length)
        else:
            len_penalty = 0.0
        
        # Compute total reward
        total = (
            self.correctness_weight * correctness_reward
            + self.format_weight * format_reward
            + sc_bonus
            - len_penalty
        )
        
        # Clip to reasonable range
        total = max(-1.0, min(2.0, total))
        
        if return_breakdown:
            breakdown = RewardBreakdown(
                correctness_reward=correctness_reward,
                format_reward=format_reward,
                self_correction_bonus=sc_bonus,
                length_penalty=len_penalty,
                total_reward=total,
                is_correct=is_correct,
                extracted_answer=extracted,
                ground_truth=ground_truth,
                format_analysis=format_analysis,
                self_correction_info=sc_info,
            )
            return total, breakdown
        
        return total
    
    def check_correctness(
        self,
        completion: str,
        ground_truth: str,
    ) -> bool:
        """
        Check if a completion has the correct answer.
        
        Args:
            completion: The model's completion
            ground_truth: The correct answer
            
        Returns:
            True if answer is correct
        """
        extracted = self.parser.extract_answer(completion)
        is_correct, _ = self.parser.compare(extracted or "", ground_truth)
        return is_correct
    
    def batch_compute_rewards(
        self,
        completions: list[str],
        ground_truths: list[str],
    ) -> list[float]:
        """
        Compute rewards for a batch of completions.
        
        Args:
            completions: List of completions
            ground_truths: List of ground truth answers
            
        Returns:
            List of rewards
        """
        return [
            self.compute_reward(comp, gt)
            for comp, gt in zip(completions, ground_truths)
        ]


class IntermediateStepRewarder:
    """
    Optional: Reward for correct intermediate steps.
    
    This provides denser reward signal by checking intermediate
    calculations within the reasoning trace.
    
    Note: This is more complex and may require problem-specific logic.
    """
    
    def __init__(self, step_reward: float = 0.05):
        self.step_reward = step_reward
        self.parser = SymbolicMathParser()
    
    def extract_equations(self, text: str) -> list[Tuple[str, str]]:
        """Extract equations of form 'expression = result'."""
        import re
        
        # Pattern for equations
        pattern = r"([^=\n]+)\s*=\s*([^\n=]+)"
        matches = re.findall(pattern, text)
        
        equations = []
        for lhs, rhs in matches:
            lhs = lhs.strip()
            rhs = rhs.strip()
            
            # Skip if either side is too long or looks like text
            if len(lhs) > 100 or len(rhs) > 50:
                continue
            if any(word in lhs.lower() for word in ["the", "is", "are", "be"]):
                continue
            
            equations.append((lhs, rhs))
        
        return equations
    
    def verify_equations(self, text: str) -> Tuple[int, int, float]:
        """
        Verify intermediate equations in the reasoning.
        
        Returns:
            (correct_count, total_count, reward)
        """
        equations = self.extract_equations(text)
        
        if not equations:
            return 0, 0, 0.0
        
        correct = 0
        total = len(equations)
        
        for lhs, rhs in equations:
            # Try to evaluate and compare
            lhs_expr = self.parser.parse_expression(lhs)
            rhs_expr = self.parser.parse_expression(rhs)
            
            if lhs_expr is not None and rhs_expr is not None:
                try:
                    from sympy import simplify, N
                    
                    # Check symbolic equality
                    diff = simplify(lhs_expr - rhs_expr)
                    if diff == 0:
                        correct += 1
                        continue
                    
                    # Check numerical equality
                    lhs_val = complex(N(lhs_expr))
                    rhs_val = complex(N(rhs_expr))
                    
                    if abs(lhs_val - rhs_val) < 1e-6:
                        correct += 1
                except Exception:
                    pass
        
        reward = (correct / total) * self.step_reward if total > 0 else 0.0
        
        return correct, total, reward

