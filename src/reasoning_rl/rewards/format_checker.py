"""
Chain-of-Thought Format Checker.

Validates that model outputs follow proper CoT formatting,
rewarding structured reasoning and penalizing malformed outputs.
"""

import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FormatAnalysis:
    """Results of format analysis."""
    has_thinking_tags: bool
    has_final_answer: bool
    step_count: int
    has_numbered_steps: bool
    has_self_correction: bool
    reasoning_length: int
    issues: List[str]
    score: float


class CoTFormatChecker:
    """
    Checker for Chain-of-Thought format compliance.
    
    Rewards:
    - Proper use of thinking tags (<think>...</think>)
    - Clear step-by-step reasoning
    - Final answer in expected format (#### answer)
    - Self-correction patterns (reconsidering, checking, etc.)
    
    Penalizes:
    - Missing reasoning
    - Malformed structure
    - Incomplete responses
    """
    
    # Patterns for format detection
    PATTERNS = {
        "thinking_open": r"<think>",
        "thinking_close": r"</think>",
        "step_markers": r"(?:step\s*\d+|first|second|third|then|next|finally)[:\s]",
        "numbered_list": r"^\s*\d+[\.\)]\s+",
        "self_correction": r"(?:wait|actually|let me (?:re)?check|i made (?:a|an) (?:error|mistake)|correction|reconsider|on second thought)",
        "final_answer_gsm8k": r"####\s*",
        "final_answer_boxed": r"\\boxed\{",
        "final_answer_text": r"(?:the\s+)?(?:final\s+)?answer\s+is[:\s]",
        "calculation": r"[=\+\-\*\/\^]",
        "equation": r"\d+\s*[=\+\-\*\/]\s*\d+",
    }
    
    def __init__(
        self,
        require_thinking_tags: bool = True,
        min_steps: int = 2,
        min_reasoning_length: int = 50,
    ):
        """
        Initialize the format checker.
        
        Args:
            require_thinking_tags: Whether <think> tags are required
            min_steps: Minimum number of reasoning steps expected
            min_reasoning_length: Minimum character length for reasoning
        """
        self.require_thinking_tags = require_thinking_tags
        self.min_steps = min_steps
        self.min_reasoning_length = min_reasoning_length
    
    def analyze(self, text: str) -> FormatAnalysis:
        """
        Analyze the format of a completion.
        
        Args:
            text: The model's completion
            
        Returns:
            FormatAnalysis with detailed breakdown
        """
        issues = []
        
        # Check thinking tags
        has_open = bool(re.search(self.PATTERNS["thinking_open"], text, re.IGNORECASE))
        has_close = bool(re.search(self.PATTERNS["thinking_close"], text, re.IGNORECASE))
        has_thinking_tags = has_open and has_close
        
        if self.require_thinking_tags:
            if has_open and not has_close:
                issues.append("Missing closing </think> tag")
            elif has_close and not has_open:
                issues.append("Missing opening <think> tag")
            elif not has_thinking_tags:
                issues.append("Missing thinking tags")
        
        # Check final answer
        has_final_answer = any(
            re.search(self.PATTERNS[p], text, re.IGNORECASE)
            for p in ["final_answer_gsm8k", "final_answer_boxed", "final_answer_text"]
        )
        
        if not has_final_answer:
            issues.append("No clear final answer marker")
        
        # Count reasoning steps
        step_markers = re.findall(self.PATTERNS["step_markers"], text, re.IGNORECASE)
        numbered_steps = re.findall(self.PATTERNS["numbered_list"], text, re.MULTILINE)
        step_count = max(len(step_markers), len(numbered_steps))
        has_numbered_steps = len(numbered_steps) > 0
        
        if step_count < self.min_steps:
            issues.append(f"Insufficient reasoning steps ({step_count} < {self.min_steps})")
        
        # Check for self-correction
        has_self_correction = bool(
            re.search(self.PATTERNS["self_correction"], text, re.IGNORECASE)
        )
        
        # Measure reasoning length
        # Extract content between thinking tags if present
        if has_thinking_tags:
            think_match = re.search(
                r"<think>(.*?)</think>",
                text,
                re.DOTALL | re.IGNORECASE
            )
            reasoning_content = think_match.group(1) if think_match else text
        else:
            reasoning_content = text
        
        reasoning_length = len(reasoning_content.strip())
        
        if reasoning_length < self.min_reasoning_length:
            issues.append(f"Reasoning too short ({reasoning_length} chars)")
        
        # Compute overall score
        score = self._compute_score(
            has_thinking_tags=has_thinking_tags,
            has_final_answer=has_final_answer,
            step_count=step_count,
            has_numbered_steps=has_numbered_steps,
            has_self_correction=has_self_correction,
            reasoning_length=reasoning_length,
            issues=issues,
        )
        
        return FormatAnalysis(
            has_thinking_tags=has_thinking_tags,
            has_final_answer=has_final_answer,
            step_count=step_count,
            has_numbered_steps=has_numbered_steps,
            has_self_correction=has_self_correction,
            reasoning_length=reasoning_length,
            issues=issues,
            score=score,
        )
    
    def _compute_score(
        self,
        has_thinking_tags: bool,
        has_final_answer: bool,
        step_count: int,
        has_numbered_steps: bool,
        has_self_correction: bool,
        reasoning_length: int,
        issues: List[str],
    ) -> float:
        """
        Compute format compliance score.
        
        Returns a score in [0, 1] based on format quality.
        """
        score = 0.0
        
        # Thinking tags (0.2)
        if has_thinking_tags:
            score += 0.2
        elif not self.require_thinking_tags:
            score += 0.1  # Partial credit if not required
        
        # Final answer (0.3)
        if has_final_answer:
            score += 0.3
        
        # Step count (0.2)
        step_score = min(step_count / self.min_steps, 1.0) * 0.2
        score += step_score
        
        # Numbered steps bonus (0.1)
        if has_numbered_steps:
            score += 0.1
        
        # Self-correction bonus (0.1)
        if has_self_correction:
            score += 0.1
        
        # Reasoning length (0.1)
        length_ratio = min(reasoning_length / self.min_reasoning_length, 1.0)
        score += length_ratio * 0.1
        
        return min(score, 1.0)
    
    def check_format(self, text: str) -> Tuple[bool, float]:
        """
        Quick check if format is acceptable.
        
        Args:
            text: The model's completion
            
        Returns:
            (is_valid, score)
        """
        analysis = self.analyze(text)
        is_valid = len(analysis.issues) == 0
        return is_valid, analysis.score


class SelfCorrectionDetector:
    """
    Detect self-correction patterns in reasoning.
    
    Self-correction is when the model:
    1. Makes an initial attempt
    2. Recognizes an error
    3. Corrects the approach
    4. Arrives at a different (hopefully correct) answer
    """
    
    CORRECTION_PATTERNS = [
        # Explicit error recognition
        r"(?:wait|hold on|actually)[,\s]",
        r"(?:i|let me)\s+(?:re)?check",
        r"(?:that's|that is)\s+(?:not right|wrong|incorrect)",
        r"i\s+(?:made|have)\s+(?:a|an)\s+(?:error|mistake)",
        r"let me\s+(?:reconsider|rethink|recalculate)",
        r"on\s+second\s+thought",
        r"correction:",
        
        # Implicit reconsideration
        r"but\s+wait",
        r"hmm,?\s+(?:that|this)",
        r"no,?\s+(?:that|this|wait)",
        r"(?:let's|let me)\s+(?:try|think)\s+(?:again|differently)",
        
        # Verification
        r"(?:let's|let me)\s+verify",
        r"(?:double[- ])?check(?:ing)?",
        r"to\s+confirm",
    ]
    
    def __init__(self):
        self.patterns = [
            re.compile(p, re.IGNORECASE) for p in self.CORRECTION_PATTERNS
        ]
    
    def detect(self, text: str) -> Dict[str, any]:
        """
        Detect self-correction in text.
        
        Returns:
            Dictionary with detection results
        """
        matches = []
        
        for pattern in self.patterns:
            for match in pattern.finditer(text):
                matches.append({
                    "pattern": pattern.pattern,
                    "match": match.group(),
                    "position": match.start(),
                })
        
        # Sort by position
        matches.sort(key=lambda x: x["position"])
        
        # Determine if this is genuine self-correction
        # (correction should lead to different reasoning)
        has_correction = len(matches) > 0
        
        # Check if there are calculations before and after correction
        if has_correction and matches:
            first_correction = matches[0]["position"]
            before = text[:first_correction]
            after = text[first_correction:]
            
            # Look for calculations in both parts
            calc_pattern = r"\d+\s*[=\+\-\*\/]\s*\d+"
            has_calc_before = bool(re.search(calc_pattern, before))
            has_calc_after = bool(re.search(calc_pattern, after))
            
            is_genuine = has_calc_before and has_calc_after
        else:
            is_genuine = False
        
        return {
            "has_correction": has_correction,
            "is_genuine": is_genuine,
            "correction_count": len(matches),
            "matches": matches,
        }
    
    def score(self, text: str) -> float:
        """
        Score the quality of self-correction.
        
        Returns:
            Score in [0, 1] where higher means better self-correction
        """
        result = self.detect(text)
        
        if not result["has_correction"]:
            return 0.0
        
        if result["is_genuine"]:
            # Genuine self-correction gets full credit
            return 1.0
        else:
            # Partial credit for correction patterns
            return 0.5

