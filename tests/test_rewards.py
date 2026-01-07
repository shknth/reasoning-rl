"""Tests for reward functions."""

import pytest
from reasoning_rl.rewards import (
    VerifiableRewardFunction,
    SymbolicMathParser,
    CoTFormatChecker,
)


class TestSymbolicMathParser:
    """Tests for the symbolic math parser."""
    
    def setup_method(self):
        self.parser = SymbolicMathParser()
    
    def test_extract_gsm8k_answer(self):
        """Test extraction of GSM8K-style answers."""
        text = "The total is 5 + 3 = 8.\n#### 8"
        answer = self.parser.extract_answer(text)
        assert answer == "8"
    
    def test_extract_boxed_answer(self):
        """Test extraction of LaTeX boxed answers."""
        text = r"Therefore, the answer is \boxed{42}."
        answer = self.parser.extract_answer(text)
        assert answer == "42"
    
    def test_extract_answer_is_pattern(self):
        """Test extraction of 'answer is' pattern."""
        text = "After calculation, the answer is 15."
        answer = self.parser.extract_answer(text)
        assert answer == "15"
    
    def test_compare_exact_match(self):
        """Test exact string match."""
        is_correct, similarity = self.parser.compare("42", "42")
        assert is_correct
        assert similarity == 1.0
    
    def test_compare_numeric_equivalence(self):
        """Test numeric equivalence."""
        is_correct, _ = self.parser.compare("42.0", "42")
        assert is_correct
    
    def test_compare_fraction(self):
        """Test fraction comparison."""
        is_correct, _ = self.parser.compare("0.5", "1/2")
        assert is_correct
    
    def test_compare_with_commas(self):
        """Test numbers with comma separators."""
        is_correct, _ = self.parser.compare("1000", "1,000")
        assert is_correct
    
    def test_compare_different_values(self):
        """Test different values are not equal."""
        is_correct, _ = self.parser.compare("41", "42")
        assert not is_correct


class TestCoTFormatChecker:
    """Tests for the CoT format checker."""
    
    def setup_method(self):
        self.checker = CoTFormatChecker()
    
    def test_valid_format_with_tags(self):
        """Test valid format with thinking tags."""
        text = """<think>
        Step 1: Calculate 5 + 3 = 8
        Step 2: Multiply by 2 = 16
        </think>
        #### 16"""
        
        analysis = self.checker.analyze(text)
        assert analysis.has_thinking_tags
        assert analysis.has_final_answer
        assert analysis.step_count >= 2
    
    def test_missing_closing_tag(self):
        """Test detection of missing closing tag."""
        text = """<think>
        Step 1: Calculate something
        #### 42"""
        
        analysis = self.checker.analyze(text)
        assert not analysis.has_thinking_tags
        assert "Missing closing </think> tag" in analysis.issues
    
    def test_no_final_answer(self):
        """Test detection of missing final answer."""
        text = """<think>
        Let me think about this...
        </think>"""
        
        analysis = self.checker.analyze(text)
        assert not analysis.has_final_answer
        assert "No clear final answer marker" in analysis.issues
    
    def test_numbered_steps(self):
        """Test detection of numbered steps."""
        text = """<think>
        1. First step
        2. Second step
        3. Third step
        </think>
        #### 42"""
        
        analysis = self.checker.analyze(text)
        assert analysis.has_numbered_steps
        assert analysis.step_count >= 3


class TestVerifiableRewardFunction:
    """Tests for the main reward function."""
    
    def setup_method(self):
        self.reward_fn = VerifiableRewardFunction()
    
    def test_correct_answer_reward(self):
        """Test reward for correct answer."""
        completion = """<think>
        5 + 3 = 8
        8 * 2 = 16
        </think>
        #### 16"""
        
        reward = self.reward_fn.compute_reward(completion, "16")
        assert reward > 0.5  # Should get significant reward
    
    def test_incorrect_answer_reward(self):
        """Test reward for incorrect answer."""
        completion = """<think>
        5 + 3 = 9  # Wrong!
        </think>
        #### 9"""
        
        reward = self.reward_fn.compute_reward(completion, "8")
        assert reward < 0.5  # Should get low reward
    
    def test_format_bonus(self):
        """Test that good format increases reward."""
        good_format = """<think>
        Step 1: Add 5 + 3 = 8
        Step 2: Verify: 8 is correct
        </think>
        #### 8"""
        
        bad_format = "8"
        
        reward_good = self.reward_fn.compute_reward(good_format, "8")
        reward_bad = self.reward_fn.compute_reward(bad_format, "8")
        
        assert reward_good > reward_bad
    
    def test_check_correctness(self):
        """Test correctness checking."""
        completion = "The answer is #### 42"
        
        assert self.reward_fn.check_correctness(completion, "42")
        assert not self.reward_fn.check_correctness(completion, "41")
    
    def test_breakdown_return(self):
        """Test that breakdown is returned correctly."""
        completion = """<think>
        Calculate: 2 + 2 = 4
        </think>
        #### 4"""
        
        reward, breakdown = self.reward_fn.compute_reward(
            completion, "4", return_breakdown=True
        )
        
        assert breakdown.is_correct
        assert breakdown.extracted_answer == "4"
        assert breakdown.correctness_reward == 1.0


class TestSelfCorrectionDetection:
    """Tests for self-correction detection."""
    
    def setup_method(self):
        from reasoning_rl.rewards.format_checker import SelfCorrectionDetector
        self.detector = SelfCorrectionDetector()
    
    def test_detect_wait_correction(self):
        """Test detection of 'wait' correction."""
        text = """
        5 + 3 = 9
        Wait, that's wrong.
        5 + 3 = 8
        """
        
        result = self.detector.detect(text)
        assert result["has_correction"]
    
    def test_detect_let_me_check(self):
        """Test detection of 'let me check' pattern."""
        text = """
        The answer is 10.
        Let me check: 5 * 2 = 10. Yes, correct.
        """
        
        result = self.detector.detect(text)
        assert result["has_correction"]
    
    def test_no_correction(self):
        """Test text without correction."""
        text = """
        Step 1: 5 + 3 = 8
        Step 2: 8 * 2 = 16
        The answer is 16.
        """
        
        result = self.detector.detect(text)
        assert not result["has_correction"]

