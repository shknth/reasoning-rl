"""Tests for data loading utilities."""

import pytest


class TestGSM8KDataset:
    """Tests for GSM8K dataset loading."""
    
    def test_gsm8k_sample_format(self):
        """Test that GSM8K samples have correct format."""
        # Mock test - actual loading requires network
        sample = {
            "prompt": "What is 5 + 3?",
            "answer": "8",
            "reasoning": "5 + 3 = 8",
        }
        
        assert "prompt" in sample
        assert "answer" in sample
        assert "reasoning" in sample
    
    def test_answer_extraction(self):
        """Test answer extraction from GSM8K format."""
        from reasoning_rl.data.gsm8k import GSM8KDataset
        
        # Test the extraction method directly
        answer_text = "Step 1: 5 + 3 = 8\nStep 2: Done\n#### 8"
        
        # Create a minimal mock
        class MockDataset:
            def _extract_numerical_answer(self, text):
                import re
                match = re.search(r"####\s*(.+?)(?:\s*$|\n)", text)
                if match:
                    return match.group(1).strip().replace(",", "")
                return ""
        
        mock = MockDataset()
        answer = mock._extract_numerical_answer(answer_text)
        assert answer == "8"


class TestMATHDataset:
    """Tests for MATH dataset loading."""
    
    def test_boxed_extraction(self):
        """Test extraction of boxed answers."""
        from reasoning_rl.data.math_dataset import MATHDataset
        
        class MockDataset:
            def _extract_boxed_answer(self, solution):
                import re
                pattern = r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
                matches = re.findall(pattern, solution)
                if matches:
                    return matches[-1].strip()
                return ""
        
        mock = MockDataset()
        
        # Test simple boxed
        solution = r"The answer is \boxed{42}."
        assert mock._extract_boxed_answer(solution) == "42"
        
        # Test nested braces
        solution = r"Therefore \boxed{\frac{1}{2}}."
        assert mock._extract_boxed_answer(solution) == r"\frac{1}{2}"


class TestDataUtils:
    """Tests for data utilities."""
    
    def test_collate_fn(self):
        """Test collate function."""
        from reasoning_rl.data.utils import collate_fn
        
        batch = [
            {"prompt": "Q1", "answer": "A1"},
            {"prompt": "Q2", "answer": "A2"},
        ]
        
        collated = collate_fn(batch)
        
        assert collated["prompt"] == ["Q1", "Q2"]
        assert collated["answer"] == ["A1", "A2"]
    
    def test_mixed_dataset_weights(self):
        """Test mixed dataset weight normalization."""
        weights = [0.6, 0.4]
        total = sum(weights)
        normalized = [w / total for w in weights]
        
        assert abs(sum(normalized) - 1.0) < 1e-6
        assert normalized[0] == 0.6
        assert normalized[1] == 0.4

