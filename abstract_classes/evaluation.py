"""
Abstract Evaluation

Base class for evaluation methods that compare model outputs
against expected outputs.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List
import re


@dataclass
class EvaluationResult:
    """Result from evaluating a single output"""
    is_correct: bool
    
    # Detailed metrics
    exact_match: bool = False
    numeric_match: bool = False
    semantic_similarity: float = 0.0
    
    # LLM judge results
    llm_judge_correct: Optional[bool] = None
    llm_judge_reasoning: str = ""
    llm_judge_confidence: float = 0.0
    
    # Additional details
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AbstractEvaluation(ABC):
    """
    Abstract base class for evaluation methods.
    
    Evaluations compare model outputs to expected outputs and
    determine correctness using various methods:
    - Exact string match
    - Numeric comparison
    - Semantic similarity
    - LLM-based judging
    
    Subclasses should implement:
    - evaluate(): Main evaluation method
    
    Built-in methods:
    - exact_match(): Check exact string equality
    - numeric_match(): Check numeric equivalence
    - normalize_string(): Normalize for comparison
    """
    
    def __init__(
        self,
        use_llm_judge: bool = False,
        llm_client = None,
        judge_model: str = "gpt-4o-mini"
    ):
        """
        Initialize evaluation.
        
        Args:
            use_llm_judge: Whether to use LLM for judging
            llm_client: LLM client for judging
            judge_model: Model to use for judging
        """
        self.use_llm_judge = use_llm_judge
        self.llm_client = llm_client
        self.judge_model = judge_model
    
    @abstractmethod
    def evaluate(
        self,
        actual: Any,
        expected: Any,
        context: Dict[str, Any] = None
    ) -> EvaluationResult:
        """
        Evaluate model output against expected.
        
        Args:
            actual: Model's output
            expected: Expected output
            context: Optional context (question, document, etc.)
            
        Returns:
            EvaluationResult with correctness and details
        """
        pass
    
    def exact_match(self, actual: str, expected: str) -> bool:
        """
        Check if strings match exactly (after normalization).
        
        Args:
            actual: Actual output
            expected: Expected output
            
        Returns:
            True if strings match
        """
        return self.normalize_string(actual) == self.normalize_string(expected)
    
    def normalize_string(self, s: str) -> str:
        """
        Normalize string for comparison.
        
        Override for custom normalization.
        Default: lowercase, strip whitespace, remove punctuation.
        """
        if not isinstance(s, str):
            s = str(s)
        s = s.lower().strip()
        s = re.sub(r'[^\w\s.-]', '', s)
        s = re.sub(r'\s+', ' ', s)
        return s
    
    def numeric_match(
        self,
        actual: Any,
        expected: Any,
        tolerance: float = 0.01
    ) -> bool:
        """
        Check if values are numerically equivalent.
        
        Args:
            actual: Actual value
            expected: Expected value
            tolerance: Relative tolerance for comparison
            
        Returns:
            True if values match within tolerance
        """
        actual_num = self.extract_number(actual)
        expected_num = self.extract_number(expected)
        
        if actual_num is None or expected_num is None:
            return False
        
        if expected_num == 0:
            return abs(actual_num) < tolerance
        
        return abs(actual_num - expected_num) / abs(expected_num) < tolerance
    
    def extract_number(self, value: Any) -> Optional[float]:
        """
        Extract numeric value from string or number.
        
        Handles:
        - Plain numbers: "42", "3.14"
        - Percentages: "15%", "15 percent"
        - Currency: "$100", "100 dollars"
        - Negative: "-5", "(5)"
        """
        if isinstance(value, (int, float)):
            return float(value)
        
        if not isinstance(value, str):
            return None
        
        s = value.strip()
        
        # Handle percentages
        if '%' in s or 'percent' in s.lower():
            s = s.replace('%', '').replace('percent', '').strip()
        
        # Handle currency
        s = re.sub(r'[$€£¥]', '', s)
        s = s.replace(',', '')
        
        # Handle parentheses as negative
        if s.startswith('(') and s.endswith(')'):
            s = '-' + s[1:-1]
        
        # Extract number
        match = re.search(r'-?\d+\.?\d*', s)
        if match:
            try:
                return float(match.group())
            except ValueError:
                pass
        
        return None
    
    def llm_judge(
        self,
        actual: str,
        expected: str,
        question: str = "",
        context: str = ""
    ) -> Dict[str, Any]:
        """
        Use LLM to judge if answer is correct.
        
        Args:
            actual: Model's answer
            expected: Expected answer
            question: The question asked
            context: Document context
            
        Returns:
            Dict with 'is_correct', 'reasoning', 'confidence'
        """
        if not self.llm_client:
            return {
                'is_correct': False,
                'reasoning': "LLM judge not available",
                'confidence': 0.0
            }
        
        prompt = f"""You are an expert evaluator. Determine if the MODEL ANSWER correctly answers the QUESTION compared to the EXPECTED ANSWER.

QUESTION: {question}

EXPECTED ANSWER: {expected}

MODEL ANSWER: {actual}

EVALUATION CRITERIA:
1. The model answer should convey the same meaning/value as the expected answer
2. Minor formatting differences are acceptable (e.g., "15%" vs "15 percent")
3. Rounding differences within 1% are acceptable for numerical answers
4. Additional correct context is acceptable, but the key answer must be present

Respond in this exact JSON format:
{{"is_correct": true/false, "reasoning": "brief explanation", "confidence": 0.0-1.0}}

Only output the JSON, nothing else."""

        try:
            if hasattr(self.llm_client, 'complete'):
                response = self.llm_client.complete(
                    prompt=prompt,
                    model_name=self.judge_model,
                    max_tokens=256,
                    temperature=0.0
                )
            else:
                # Assume it's a callable
                response = self.llm_client(prompt)
            
            if response:
                import json
                # Clean response
                response = response.strip()
                if response.startswith('```'):
                    response = response.split('\n', 1)[1]
                if response.endswith('```'):
                    response = response.rsplit('\n', 1)[0]
                
                result = json.loads(response.strip())
                return {
                    'is_correct': result.get('is_correct', False),
                    'reasoning': result.get('reasoning', ''),
                    'confidence': result.get('confidence', 0.0)
                }
        except Exception as e:
            pass
        
        return {
            'is_correct': False,
            'reasoning': "Judge evaluation failed",
            'confidence': 0.0
        }
    
    def batch_evaluate(
        self,
        pairs: List[tuple],
        contexts: List[Dict[str, Any]] = None
    ) -> List[EvaluationResult]:
        """
        Evaluate multiple output pairs.
        
        Args:
            pairs: List of (actual, expected) tuples
            contexts: Optional list of context dicts
            
        Returns:
            List of EvaluationResult
        """
        contexts = contexts or [None] * len(pairs)
        return [
            self.evaluate(actual, expected, ctx)
            for (actual, expected), ctx in zip(pairs, contexts)
        ]


class ExactMatchEvaluation(AbstractEvaluation):
    """Simple exact match evaluation"""
    
    def evaluate(
        self,
        actual: Any,
        expected: Any,
        context: Dict[str, Any] = None
    ) -> EvaluationResult:
        exact = self.exact_match(str(actual), str(expected))
        return EvaluationResult(
            is_correct=exact,
            exact_match=exact
        )


class NumericEvaluation(AbstractEvaluation):
    """Evaluation for numeric answers with tolerance"""
    
    def __init__(self, tolerance: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.tolerance = tolerance
    
    def evaluate(
        self,
        actual: Any,
        expected: Any,
        context: Dict[str, Any] = None
    ) -> EvaluationResult:
        exact = self.exact_match(str(actual), str(expected))
        numeric = self.numeric_match(actual, expected, self.tolerance)
        
        is_correct = exact or numeric
        
        # Try LLM judge if enabled and not already correct
        llm_result = None
        if self.use_llm_judge and not is_correct:
            question = context.get('question', '') if context else ''
            llm_result = self.llm_judge(str(actual), str(expected), question)
            if llm_result.get('is_correct'):
                is_correct = True
        
        return EvaluationResult(
            is_correct=is_correct,
            exact_match=exact,
            numeric_match=numeric,
            llm_judge_correct=llm_result.get('is_correct') if llm_result else None,
            llm_judge_reasoning=llm_result.get('reasoning', '') if llm_result else '',
            llm_judge_confidence=llm_result.get('confidence', 0.0) if llm_result else 0.0
        )


class FlexibleEvaluation(AbstractEvaluation):
    """
    Flexible evaluation that tries multiple methods.
    
    Order: exact match -> numeric match -> LLM judge (if enabled)
    """
    
    def __init__(self, numeric_tolerance: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.numeric_tolerance = numeric_tolerance
    
    def evaluate(
        self,
        actual: Any,
        expected: Any,
        context: Dict[str, Any] = None
    ) -> EvaluationResult:
        actual_str = str(actual)
        expected_str = str(expected)
        
        # Try exact match
        exact = self.exact_match(actual_str, expected_str)
        if exact:
            return EvaluationResult(is_correct=True, exact_match=True)
        
        # Try numeric match
        numeric = self.numeric_match(actual, expected, self.numeric_tolerance)
        if numeric:
            return EvaluationResult(is_correct=True, numeric_match=True)
        
        # Try LLM judge
        llm_result = None
        if self.use_llm_judge:
            question = context.get('question', '') if context else ''
            llm_result = self.llm_judge(actual_str, expected_str, question)
        
        is_correct = llm_result.get('is_correct', False) if llm_result else False
        
        return EvaluationResult(
            is_correct=is_correct,
            exact_match=exact,
            numeric_match=numeric,
            llm_judge_correct=llm_result.get('is_correct') if llm_result else None,
            llm_judge_reasoning=llm_result.get('reasoning', '') if llm_result else '',
            llm_judge_confidence=llm_result.get('confidence', 0.0) if llm_result else 0.0
        )
