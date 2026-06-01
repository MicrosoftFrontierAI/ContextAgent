"""
DocFinQA Benchmark

Financial document question answering benchmark from Kensho.
Dataset: https://huggingface.co/datasets/kensho/DocFinQA

Contains SEC filings with numerical/analytical questions that often
require calculations to answer correctly.
"""

import os
import re
import json
from typing import Dict, Any, List, Optional
from pathlib import Path

from Experiments.benchmarks.base_benchmark import BaseBenchmark, BenchmarkResult


class DocFinQABenchmark(BaseBenchmark):
    """
    DocFinQA: Financial Document QA Benchmark
    
    Features:
    - SEC filing documents (10-K, 10-Q reports)
    - Numerical/financial questions
    - Python solution code for computing answers
    - Answers often require calculations (percentages, ratios, etc.)
    
    Dataset columns:
    - document: Full SEC filing text
    - question: Question about the document
    - python_solution: Python code to compute answer
    - answer: Ground truth answer
    """
    
    BENCHMARK_NAME = "docfinqa"
    
    def __init__(
        self,
        data_dir: str = None,
        cache_dir: str = None,
        max_examples: int = None,
        model_name: str = None,
        max_context_tokens: int = None,
        use_huggingface: bool = True,
        use_llm_judge: bool = False,
        judge_model: str = None
    ):
        """
        Initialize DocFinQA benchmark.
        
        Args:
            data_dir: Local data directory (if not using HuggingFace)
            cache_dir: Cache directory for downloaded data
            max_examples: Limit examples for testing
            model_name: LLM model to use
            max_context_tokens: Maximum context tokens
            use_huggingface: Whether to load from HuggingFace datasets
            use_llm_judge: Use LLM to judge answer correctness
            judge_model: Model to use for LLM judging
        """
        super().__init__(
            data_dir, cache_dir, max_examples, model_name, max_context_tokens,
            use_llm_judge=use_llm_judge, judge_model=judge_model
        )
        self.use_huggingface = use_huggingface
        self._dataset = None
    
    def get_task_prompt(self) -> str:
        """Get financial document QA task prompt"""
        return """You are a financial analyst expert answering questions about SEC filings and financial documents.

INSTRUCTIONS:
1. Analyze the document context carefully
2. Use available tools to search and explore the document if needed
3. Perform any required calculations (percentages, ratios, growth rates, etc.)

CRITICAL - ANSWER FORMAT:
- Your FINAL answer must be ONLY the value/number requested
- Do NOT include explanations, reasoning, or full sentences in your final answer
- Just output the raw answer value

EXAMPLES:
- Question: "What was the revenue growth rate?" → "15.3%"
- Question: "What is the total operating expense?" → "42.5"
- Question: "What percentage of revenue came from services?" → "34.2%"
- Question: "What was the net change?" → "94"

Remember: Final answer = just the value, nothing else.
"""
    
    def load_data(self, split: str = "train") -> List[Dict[str, Any]]:
        """
        Load DocFinQA dataset.
        
        Args:
            split: 'train', 'validation', or 'test'
                   Note: DocFinQA only has 'train' split
        
        Returns:
            List of examples
        """
        if self.use_huggingface:
            return self._load_from_huggingface(split)
        else:
            return self._load_from_local(split)
    
    def _load_from_huggingface(self, split: str) -> List[Dict[str, Any]]:
        """Load from HuggingFace datasets"""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "datasets library required. Install with: pip install datasets"
            )
        
        print(f"Loading DocFinQA from HuggingFace (split: {split})...")
        
        # DocFinQA has train/validation/test splits
        # Columns: Context, Question, Program, Answer
        dataset = load_dataset("kensho/DocFinQA", split=split)
        self._dataset = dataset
        
        # Convert to list of dicts with standardized names
        examples = []
        for i, item in enumerate(dataset):
            examples.append({
                'id': f"docfinqa_{split}_{i}",
                'document': item['Context'],  # Context contains the document
                'question': item['Question'],
                'python_solution': item.get('Program', ''),  # Program is the solution code
                'answer': item['Answer']
            })
        
        print(f"Loaded {len(examples)} examples from {split} split")
        return examples
    
    def _load_from_local(self, split: str) -> List[Dict[str, Any]]:
        """Load from local files"""
        data_file = self.data_dir / f"docfinqa_{split}.json"
        
        if not data_file.exists():
            raise FileNotFoundError(
                f"Data file not found: {data_file}\n"
                f"Either download the data or set use_huggingface=True"
            )
        
        with open(data_file) as f:
            examples = json.load(f)
        
        return examples
    
    def get_document(self, example: Dict[str, Any]) -> str:
        """Get document text for an example"""
        return example.get('document', '')
    
    def evaluate_answer(
        self, 
        model_answer: str, 
        expected_answer: str,
        example: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Evaluate model answer against expected answer.
        
        DocFinQA answers are often numerical, so we need special handling
        for numbers, percentages, currency, etc.
        """
        result = {
            'is_correct': False,
            'exact_match': False,
            'numeric_match': False,
            'semantic_similarity': 0.0
        }
        
        # Normalize both answers
        model_norm = self._normalize_answer(model_answer)
        expected_norm = self._normalize_answer(expected_answer)
        
        # Exact match (after normalization)
        if model_norm == expected_norm:
            result['exact_match'] = True
            result['is_correct'] = True
            result['semantic_similarity'] = 1.0
            return result
        
        # Numeric match - extract numbers and compare
        model_numbers = self._extract_numbers(model_answer)
        expected_numbers = self._extract_numbers(expected_answer)
        
        if model_numbers and expected_numbers:
            # Use the LAST number from model answer (final answer is usually at the end)
            # But use the FIRST number from expected answer (ground truth is concise)
            model_num = model_numbers[-1]  # Last number from model
            expected_num = expected_numbers[0]  # First number from expected
            
            if self._numbers_match(model_num, expected_num):
                result['numeric_match'] = True
                result['is_correct'] = True
                result['semantic_similarity'] = 0.9
                return result
            
            # Also try first number from model (in case it's a direct answer)
            if len(model_numbers) > 1 and self._numbers_match(model_numbers[0], expected_num):
                result['numeric_match'] = True
                result['is_correct'] = True
                result['semantic_similarity'] = 0.9
                return result
        
        # Check if expected answer is contained in model answer
        if expected_norm in model_norm or model_norm in expected_norm:
            result['is_correct'] = True
            result['semantic_similarity'] = 0.7
            return result
        
        # Fuzzy string matching
        similarity = self._string_similarity(model_norm, expected_norm)
        result['semantic_similarity'] = similarity
        
        if similarity > 0.8:
            result['is_correct'] = True
        
        return result
    
    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer for comparison"""
        if not answer:
            return ""
        
        # Convert to lowercase
        normalized = str(answer).lower().strip()
        
        # Remove common prefixes
        prefixes = ['the answer is', 'answer:', 'result:', 'therefore']
        for prefix in prefixes:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):].strip()
        
        # Remove currency symbols
        normalized = re.sub(r'[$€£¥]', '', normalized)
        
        # Normalize whitespace
        normalized = ' '.join(normalized.split())
        
        # Remove trailing periods
        normalized = normalized.rstrip('.')
        
        return normalized
    
    def _extract_numbers(self, text: str) -> List[float]:
        """Extract numerical values from text"""
        if not text:
            return []
        
        # First, normalize the text to handle commas in numbers
        # Replace commas in numbers (e.g., "4,612" -> "4612")
        text_clean = re.sub(r'(\d),(\d)', r'\1\2', str(text))
        
        # Pattern for numbers (including decimals, negatives, percentages)
        # Also handle numbers like "0.10039..." by capturing the numeric part
        pattern = r'-?\d+\.?\d*%?'
        matches = re.findall(pattern, text_clean)
        
        numbers = []
        for match in matches:
            try:
                # Remove percentage sign but note it
                is_percent = match.endswith('%')
                clean = match.rstrip('%')
                num = float(clean)
                numbers.append(num)
            except ValueError:
                continue
        
        return numbers
    
    def _numbers_match(self, num1: float, num2: float, tolerance: float = 0.01) -> bool:
        """Check if two numbers match within tolerance"""
        if num1 == num2:
            return True
        
        # Relative tolerance for larger numbers
        if abs(num2) > 1:
            rel_diff = abs(num1 - num2) / abs(num2)
            return rel_diff < tolerance
        
        # Absolute tolerance for small numbers
        return abs(num1 - num2) < tolerance
    
    def _string_similarity(self, s1: str, s2: str) -> float:
        """Compute string similarity (simple Jaccard)"""
        if not s1 or not s2:
            return 0.0
        
        # Word-level Jaccard similarity
        words1 = set(s1.split())
        words2 = set(s2.split())
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def get_question_type(self, example: Dict[str, Any]) -> str:
        """
        Classify the type of question.
        
        Returns one of:
        - 'numerical': Pure number extraction
        - 'calculation': Requires arithmetic
        - 'comparison': Comparing values
        - 'trend': Growth/change over time
        - 'other': Other types
        """
        question = example.get('question', '').lower()
        solution = example.get('python_solution', '')
        
        # Check for calculation indicators
        if any(op in solution for op in ['/', '*', '+', '-']) and solution:
            if 'percent' in question or '%' in question:
                return 'percentage_calculation'
            if 'growth' in question or 'change' in question:
                return 'trend'
            if 'ratio' in question:
                return 'ratio'
            return 'calculation'
        
        if any(word in question for word in ['compare', 'difference', 'more', 'less']):
            return 'comparison'
        
        if any(word in question for word in ['what is', 'what was', 'how much']):
            return 'numerical'
        
        return 'other'


def create_benchmark(
    max_examples: int = None,
    model_name: str = None,
    max_context_tokens: int = None,
    use_huggingface: bool = True,
    cache_dir: str = None
) -> DocFinQABenchmark:
    """Factory function to create DocFinQA benchmark
    
    Args:
        max_examples: Limit number of examples (for testing)
        model_name: LLM model to use (default: dev-gpt-4o)
        max_context_tokens: Max context tokens (default: 32000)
        use_huggingface: Load from HuggingFace datasets
        cache_dir: Cache directory
    """
    return DocFinQABenchmark(
        max_examples=max_examples,
        model_name=model_name,
        max_context_tokens=max_context_tokens,
        use_huggingface=use_huggingface,
        cache_dir=cache_dir
    )
