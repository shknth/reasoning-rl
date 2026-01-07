"""
Evaluation metrics for mathematical reasoning.

Includes:
- Accuracy computation
- Pass@k metrics
- Self-correction analysis
- Error categorization
"""

import math
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
import numpy as np


def compute_accuracy(
    predictions: List[str],
    ground_truths: List[str],
    comparator: Optional[callable] = None,
) -> float:
    """
    Compute accuracy of predictions.
    
    Args:
        predictions: List of predicted answers
        ground_truths: List of correct answers
        comparator: Optional function to compare answers
        
    Returns:
        Accuracy as a float
    """
    if not predictions or not ground_truths:
        return 0.0
    
    if comparator is None:
        from reasoning_rl.rewards import SymbolicMathParser
        parser = SymbolicMathParser()
        comparator = lambda p, g: parser.compare(p, g)[0]
    
    correct = sum(
        1 for p, g in zip(predictions, ground_truths)
        if comparator(p, g)
    )
    
    return correct / len(predictions)


def compute_pass_at_k(
    results: List[List[bool]],
    k: int,
) -> float:
    """
    Compute pass@k metric.
    
    Pass@k measures the probability that at least one of k samples
    is correct. Uses the unbiased estimator from the Codex paper.
    
    Args:
        results: List of [is_correct_1, is_correct_2, ...] per sample
        k: Number of samples to consider
        
    Returns:
        Pass@k score
    """
    if not results:
        return 0.0
    
    pass_at_k_scores = []
    
    for sample_results in results:
        n = len(sample_results)  # Total samples generated
        c = sum(sample_results)  # Number correct
        
        if n < k:
            # If we have fewer samples than k, just check if any correct
            score = 1.0 if c > 0 else 0.0
        elif c == 0:
            score = 0.0
        elif n - c < k:
            score = 1.0
        else:
            # Unbiased estimator: 1 - C(n-c, k) / C(n, k)
            score = 1.0 - _comb(n - c, k) / _comb(n, k)
        
        pass_at_k_scores.append(score)
    
    return sum(pass_at_k_scores) / len(pass_at_k_scores)


def _comb(n: int, k: int) -> float:
    """Compute binomial coefficient C(n, k)."""
    if k > n or k < 0:
        return 0
    if k == 0 or k == n:
        return 1
    
    # Use log for numerical stability
    log_result = (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    )
    return math.exp(log_result)


def compute_self_correction_rate(
    completions: List[str],
    ground_truths: List[str],
) -> Dict[str, float]:
    """
    Analyze self-correction patterns in completions.
    
    Args:
        completions: List of model completions
        ground_truths: List of correct answers
        
    Returns:
        Dictionary with self-correction metrics
    """
    from reasoning_rl.rewards import VerifiableRewardFunction
    
    reward_fn = VerifiableRewardFunction()
    
    total = len(completions)
    with_correction = 0
    correction_helped = 0  # Correct after self-correction
    correction_hurt = 0    # Would have been correct without
    
    for completion, gt in zip(completions, ground_truths):
        _, breakdown = reward_fn.compute_reward(
            completion=completion,
            ground_truth=gt,
            return_breakdown=True,
        )
        
        has_sc = breakdown.self_correction_info["has_correction"]
        is_correct = breakdown.is_correct
        
        if has_sc:
            with_correction += 1
            if is_correct:
                correction_helped += 1
    
    return {
        "self_correction_rate": with_correction / total if total > 0 else 0.0,
        "correction_success_rate": correction_helped / with_correction if with_correction > 0 else 0.0,
        "total_with_correction": with_correction,
        "successful_corrections": correction_helped,
    }


def categorize_errors(
    completions: List[str],
    ground_truths: List[str],
    predictions: List[str],
) -> Dict[str, int]:
    """
    Categorize errors by type.
    
    Error categories:
    - extraction_error: Answer present but not extracted
    - calculation_error: Wrong calculation
    - reasoning_error: Wrong approach/logic
    - format_error: Malformed response
    - no_answer: No answer provided
    
    Args:
        completions: Model completions
        ground_truths: Correct answers
        predictions: Extracted predictions
        
    Returns:
        Dictionary with error counts
    """
    from reasoning_rl.rewards import SymbolicMathParser, CoTFormatChecker
    
    parser = SymbolicMathParser()
    format_checker = CoTFormatChecker()
    
    errors = Counter()
    
    for completion, gt, pred in zip(completions, ground_truths, predictions):
        is_correct, _ = parser.compare(pred or "", gt)
        
        if is_correct:
            continue
        
        # Check error type
        if pred is None or pred == "":
            # Check if answer is in completion but not extracted
            if gt.lower() in completion.lower():
                errors["extraction_error"] += 1
            else:
                errors["no_answer"] += 1
        else:
            # Check format
            format_analysis = format_checker.analyze(completion)
            if not format_analysis.has_final_answer:
                errors["format_error"] += 1
            elif format_analysis.step_count < 2:
                errors["reasoning_error"] += 1
            else:
                errors["calculation_error"] += 1
    
    return dict(errors)


def compute_consistency(
    multi_completions: List[List[str]],
    ground_truths: List[str],
) -> Dict[str, float]:
    """
    Compute consistency metrics across multiple samples.
    
    Measures how consistent the model's answers are when
    sampling multiple times for the same prompt.
    
    Args:
        multi_completions: List of [completion_1, completion_2, ...] per prompt
        ground_truths: List of correct answers
        
    Returns:
        Dictionary with consistency metrics
    """
    from reasoning_rl.rewards import SymbolicMathParser
    
    parser = SymbolicMathParser()
    
    total_prompts = len(multi_completions)
    all_same = 0
    majority_correct = 0
    
    for completions, gt in zip(multi_completions, ground_truths):
        # Extract answers
        answers = [parser.extract_answer(c) for c in completions]
        
        # Check if all same
        unique_answers = set(a for a in answers if a)
        if len(unique_answers) <= 1:
            all_same += 1
        
        # Check majority vote
        answer_counts = Counter(a for a in answers if a)
        if answer_counts:
            majority_answer = answer_counts.most_common(1)[0][0]
            is_correct, _ = parser.compare(majority_answer, gt)
            if is_correct:
                majority_correct += 1
    
    return {
        "consistency_rate": all_same / total_prompts if total_prompts > 0 else 0.0,
        "majority_vote_accuracy": majority_correct / total_prompts if total_prompts > 0 else 0.0,
    }


def compute_calibration(
    confidences: List[float],
    correctness: List[bool],
    num_bins: int = 10,
) -> Dict[str, Any]:
    """
    Compute calibration metrics.
    
    Measures how well model confidence correlates with accuracy.
    
    Args:
        confidences: List of confidence scores
        correctness: List of correctness labels
        num_bins: Number of bins for calibration
        
    Returns:
        Dictionary with calibration metrics
    """
    if not confidences or not correctness:
        return {"ece": 0.0, "mce": 0.0, "bins": []}
    
    # Bin by confidence
    bins = [[] for _ in range(num_bins)]
    
    for conf, correct in zip(confidences, correctness):
        bin_idx = min(int(conf * num_bins), num_bins - 1)
        bins[bin_idx].append((conf, correct))
    
    # Compute ECE and MCE
    ece = 0.0
    mce = 0.0
    bin_data = []
    
    for i, bin_items in enumerate(bins):
        if not bin_items:
            continue
        
        bin_conf = sum(c for c, _ in bin_items) / len(bin_items)
        bin_acc = sum(1 for _, correct in bin_items if correct) / len(bin_items)
        bin_size = len(bin_items)
        
        gap = abs(bin_conf - bin_acc)
        ece += gap * bin_size / len(confidences)
        mce = max(mce, gap)
        
        bin_data.append({
            "bin": i,
            "confidence": bin_conf,
            "accuracy": bin_acc,
            "count": bin_size,
        })
    
    return {
        "ece": ece,  # Expected Calibration Error
        "mce": mce,  # Maximum Calibration Error
        "bins": bin_data,
    }


def compute_improvement_over_baseline(
    model_accuracy: float,
    baseline_accuracy: float,
) -> Dict[str, float]:
    """
    Compute improvement metrics over a baseline.
    
    Args:
        model_accuracy: Trained model accuracy
        baseline_accuracy: Baseline (e.g., zero-shot) accuracy
        
    Returns:
        Dictionary with improvement metrics
    """
    absolute_improvement = model_accuracy - baseline_accuracy
    
    if baseline_accuracy > 0:
        relative_improvement = absolute_improvement / baseline_accuracy
    else:
        relative_improvement = float('inf') if model_accuracy > 0 else 0.0
    
    return {
        "absolute_improvement": absolute_improvement,
        "relative_improvement": relative_improvement,
        "percentage_improvement": relative_improvement * 100,
    }

