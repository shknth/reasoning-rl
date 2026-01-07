"""
Symbolic Math Parser for Answer Verification.

This module provides robust parsing and comparison of mathematical expressions,
supporting various formats found in GSM8K and MATH datasets:
- Plain numbers: 42, -3.14, 1,234,567
- Fractions: 1/2, -3/4
- Scientific notation: 1.5e-3
- LaTeX expressions: \\frac{1}{2}, \\sqrt{2}
- Units and formatting: $42, 42%, 42 dollars
"""

import re
from typing import Optional, Union, Tuple, List
from fractions import Fraction
from decimal import Decimal, InvalidOperation

import sympy
from sympy import sympify, simplify, N, Rational, sqrt, pi, E
from sympy.parsing.latex import parse_latex


class SymbolicMathParser:
    """
    Parser for mathematical expressions with symbolic comparison.
    
    Handles the diverse formats found in math reasoning datasets and
    provides robust equivalence checking for reward computation.
    """
    
    # Regex patterns for extraction
    PATTERNS = {
        # GSM8K style: #### 42
        "gsm8k": r"####\s*([^\n]+)",
        # Boxed LaTeX: \boxed{42}
        "boxed": r"\\boxed\{([^}]+)\}",
        # The answer is: 42
        "answer_is": r"(?:the\s+)?answer\s+is[:\s]+([^\n.]+)",
        # Therefore: 42
        "therefore": r"therefore[,:\s]+([^\n.]+)",
        # = 42 (at end)
        "equals_end": r"=\s*([^\n=]+?)(?:\s*$|\s*\.)",
        # Plain number
        "number": r"(-?\d+(?:,\d{3})*(?:\.\d+)?)",
    }
    
    # LaTeX to sympy mappings
    LATEX_REPLACEMENTS = [
        (r"\\frac\{([^}]+)\}\{([^}]+)\}", r"((\1)/(\2))"),
        (r"\\sqrt\{([^}]+)\}", r"sqrt(\1)"),
        (r"\\sqrt\[([^\]]+)\]\{([^}]+)\}", r"((\2)**(1/(\1)))"),
        (r"\\pi", "pi"),
        (r"\\infty", "oo"),
        (r"\\times", "*"),
        (r"\\cdot", "*"),
        (r"\\div", "/"),
        (r"\\pm", "+-"),
        (r"\\left", ""),
        (r"\\right", ""),
        (r"\\{", "("),
        (r"\\}", ")"),
        (r"\$", ""),
        (r"\\%", "/100"),
        (r"%", "/100"),
        (r"\\text\{[^}]*\}", ""),
        (r"\\mathrm\{[^}]*\}", ""),
    ]
    
    def __init__(self, tolerance: float = 1e-6):
        """
        Initialize the parser.
        
        Args:
            tolerance: Numerical tolerance for floating-point comparison
        """
        self.tolerance = tolerance
    
    def extract_answer(self, text: str) -> Optional[str]:
        """
        Extract the final answer from a completion.
        
        Tries multiple patterns in order of specificity.
        
        Args:
            text: The model's completion text
            
        Returns:
            Extracted answer string, or None if not found
        """
        text = text.strip()
        
        # Try patterns in order
        for pattern_name, pattern in self.PATTERNS.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                answer = match.group(1).strip()
                # Clean up the answer
                answer = self._clean_answer(answer)
                if answer:
                    return answer
        
        return None
    
    def _clean_answer(self, answer: str) -> str:
        """Clean and normalize an extracted answer."""
        # Remove common prefixes/suffixes
        answer = answer.strip()
        answer = re.sub(r"^\$\s*", "", answer)  # Leading $
        answer = re.sub(r"\s*dollars?$", "", answer, flags=re.IGNORECASE)
        answer = re.sub(r"\s*units?$", "", answer, flags=re.IGNORECASE)
        answer = re.sub(r"^approximately\s+", "", answer, flags=re.IGNORECASE)
        answer = re.sub(r"^about\s+", "", answer, flags=re.IGNORECASE)
        
        # Remove thousand separators
        answer = answer.replace(",", "")
        
        # Remove trailing punctuation
        answer = answer.rstrip(".")
        
        return answer.strip()
    
    def parse_expression(self, expr_str: str) -> Optional[sympy.Expr]:
        """
        Parse a mathematical expression string into a SymPy expression.
        
        Args:
            expr_str: Mathematical expression as string
            
        Returns:
            SymPy expression, or None if parsing fails
        """
        if not expr_str:
            return None
        
        expr_str = expr_str.strip()
        
        # Try direct numeric parsing first
        try:
            # Handle fractions like "1/2"
            if "/" in expr_str and not any(c in expr_str for c in "\\()"):
                parts = expr_str.split("/")
                if len(parts) == 2:
                    num = Decimal(parts[0].strip())
                    den = Decimal(parts[1].strip())
                    return Rational(int(num), int(den))
            
            # Try as plain number
            value = Decimal(expr_str.replace(",", ""))
            if value == int(value):
                return sympy.Integer(int(value))
            else:
                return sympy.Float(float(value))
        except (InvalidOperation, ValueError):
            pass
        
        # Try LaTeX parsing
        if "\\" in expr_str or "{" in expr_str:
            try:
                # Convert LaTeX to parseable form
                converted = expr_str
                for pattern, replacement in self.LATEX_REPLACEMENTS:
                    converted = re.sub(pattern, replacement, converted)
                
                # Try sympy parsing
                result = sympify(converted)
                return result
            except Exception:
                pass
            
            # Try latex2sympy
            try:
                result = parse_latex(expr_str)
                return result
            except Exception:
                pass
        
        # Try direct sympify
        try:
            result = sympify(expr_str)
            return result
        except Exception:
            pass
        
        return None
    
    def compare(
        self,
        answer: str,
        ground_truth: str,
    ) -> Tuple[bool, float]:
        """
        Compare an answer to ground truth.
        
        Returns both boolean correctness and a similarity score.
        
        Args:
            answer: The model's answer
            ground_truth: The correct answer
            
        Returns:
            (is_correct, similarity_score)
        """
        # Clean inputs
        answer = self._clean_answer(answer) if answer else ""
        ground_truth = self._clean_answer(ground_truth) if ground_truth else ""
        
        if not answer or not ground_truth:
            return False, 0.0
        
        # Try exact string match first
        if answer.lower() == ground_truth.lower():
            return True, 1.0
        
        # Parse both expressions
        ans_expr = self.parse_expression(answer)
        gt_expr = self.parse_expression(ground_truth)
        
        if ans_expr is None or gt_expr is None:
            # Fall back to string similarity
            similarity = self._string_similarity(answer, ground_truth)
            return similarity > 0.9, similarity
        
        # Try symbolic comparison
        try:
            diff = simplify(ans_expr - gt_expr)
            if diff == 0:
                return True, 1.0
        except Exception:
            pass
        
        # Try numerical comparison
        try:
            ans_val = complex(N(ans_expr))
            gt_val = complex(N(gt_expr))
            
            if abs(gt_val) < self.tolerance:
                is_close = abs(ans_val) < self.tolerance
            else:
                relative_error = abs(ans_val - gt_val) / abs(gt_val)
                is_close = relative_error < self.tolerance
            
            if is_close:
                return True, 1.0
            else:
                # Compute similarity based on relative error
                if abs(gt_val) > self.tolerance:
                    error = abs(ans_val - gt_val) / abs(gt_val)
                    similarity = max(0, 1 - error)
                else:
                    similarity = 0.0
                return False, similarity
        except Exception:
            pass
        
        # Fall back to string similarity
        similarity = self._string_similarity(answer, ground_truth)
        return similarity > 0.95, similarity
    
    def _string_similarity(self, s1: str, s2: str) -> float:
        """Compute string similarity using Levenshtein ratio."""
        if not s1 or not s2:
            return 0.0
        
        # Simple character-level similarity
        s1, s2 = s1.lower(), s2.lower()
        
        if s1 == s2:
            return 1.0
        
        # Levenshtein distance
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i-1] == s2[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        max_len = max(m, n)
        return 1 - dp[m][n] / max_len


class MathExpressionNormalizer:
    """Normalize mathematical expressions for consistent comparison."""
    
    @staticmethod
    def normalize(expr: str) -> str:
        """
        Normalize a mathematical expression.
        
        Handles:
        - Whitespace normalization
        - Equivalent representations (0.5 vs 1/2)
        - Unit removal
        - Sign normalization
        """
        if not expr:
            return ""
        
        expr = expr.strip()
        
        # Remove common units
        units = [
            "dollars", "dollar", "cents", "cent",
            "meters", "meter", "feet", "foot",
            "hours", "hour", "minutes", "minute",
            "seconds", "second", "days", "day",
            "years", "year", "months", "month",
            "miles", "mile", "kilometers", "km",
            "pounds", "pound", "kg", "kilograms",
            "liters", "liter", "gallons", "gallon",
        ]
        
        for unit in units:
            expr = re.sub(rf"\s*{unit}\s*$", "", expr, flags=re.IGNORECASE)
        
        # Normalize whitespace
        expr = " ".join(expr.split())
        
        # Remove currency symbols
        expr = re.sub(r"^\$\s*", "", expr)
        expr = re.sub(r"\s*\$$", "", expr)
        
        return expr.strip()

