"""
Base Benchmark Class

Abstract base class for all benchmarks. Defines the interface
for loading data, running evaluations, and computing metrics.
"""

import os
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime
from pathlib import Path


@dataclass
class BenchmarkResult:
    """Result from a single benchmark example"""
    example_id: str
    question: str
    expected_answer: str
    model_answer: str
    is_correct: bool
    
    # Detailed metrics
    exact_match: bool = False
    numeric_match: bool = False
    semantic_similarity: float = 0.0
    
    # Performance metrics
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    
    # Strategy info
    strategy_name: str = ""
    strategy_config: Dict[str, Any] = field(default_factory=dict)
    
    # Full trajectory (tool calls, results, etc.)
    trajectory: Dict[str, Any] = field(default_factory=dict)
    
    # Error tracking
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass 
class BenchmarkRunSummary:
    """Summary statistics for a benchmark run"""
    benchmark_name: str
    strategy_name: str
    strategy_config: Dict[str, Any]
    
    # Counts
    total_examples: int
    correct_count: int
    error_count: int
    
    # Accuracy metrics
    accuracy: float
    exact_match_rate: float
    numeric_match_rate: float
    avg_semantic_similarity: float
    
    # Performance metrics
    avg_latency_ms: float
    total_latency_ms: float
    avg_input_tokens: float
    avg_output_tokens: float
    avg_tool_calls: float
    
    # Metadata
    run_timestamp: str
    run_duration_seconds: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseBenchmark(ABC):
    """
    Abstract base class for document QA benchmarks.
    
    Subclasses must implement:
    - load_data(): Load benchmark dataset
    - evaluate_answer(): Check if model answer is correct
    - get_document(): Get document for a given example
    - get_task_prompt(): Get task-specific system prompt
    """
    
    BENCHMARK_NAME = "base"
    DEFAULT_MODEL = "dev-gpt-4o-2024-05-13-chat-completions"
    DEFAULT_JUDGE_MODEL = "dev-gpt-4o-2024-05-13-chat-completions"  # Use gpt-4o (gpt-4o-mini not available on Substrate)
    DEFAULT_MAX_CONTEXT_TOKENS = 32000
    
    def __init__(
        self,
        data_dir: str = None,
        cache_dir: str = None,
        max_examples: int = None,
        model_name: str = None,
        max_context_tokens: int = None,
        use_llm_judge: bool = False,
        judge_model: str = None
    ):
        """
        Initialize benchmark.
        
        Args:
            data_dir: Directory containing benchmark data
            cache_dir: Directory for caching downloaded data
            max_examples: Limit number of examples (for testing)
            model_name: LLM model to use (default: dev-gpt-4o)
            max_context_tokens: Maximum context tokens to use (default: 32000)
            use_llm_judge: Use LLM to evaluate answer correctness instead of exact match
            judge_model: Model to use for LLM judging (default: gpt-4o-mini)
        """
        self.data_dir = Path(data_dir) if data_dir else Path("./benchmark_data")
        self.cache_dir = Path(cache_dir) if cache_dir else Path("./benchmark_cache")
        self.max_examples = max_examples
        self.model_name = model_name or self.DEFAULT_MODEL
        self.max_context_tokens = max_context_tokens or self.DEFAULT_MAX_CONTEXT_TOKENS
        self.use_llm_judge = use_llm_judge
        self.judge_model = judge_model or self.DEFAULT_JUDGE_MODEL
        self._llm_judge_client = None
        
        self._examples: List[Dict[str, Any]] = []
        self._loaded = False
    
    @abstractmethod
    def get_task_prompt(self) -> str:
        """
        Get task-specific system prompt for this benchmark.
        
        This prompt describes the task, expected answer format, and any
        domain-specific instructions (e.g., finance expertise for DocFinQA).
        
        Returns:
            Task prompt string to prepend to strategy's system prompt
        """
        pass
    
    @abstractmethod
    def load_data(self, split: str = "test") -> List[Dict[str, Any]]:
        """
        Load benchmark data.
        
        Args:
            split: Data split to load ('train', 'validation', 'test')
            
        Returns:
            List of examples, each with at minimum:
            - 'id': Unique identifier
            - 'question': The question to answer
            - 'answer': Ground truth answer
            - 'document' or 'document_id': The document context
        """
        pass
    
    @abstractmethod
    def get_document(self, example: Dict[str, Any]) -> str:
        """
        Get document text for an example.
        
        Args:
            example: Benchmark example dict
            
        Returns:
            Document text as string
        """
        pass
    
    @abstractmethod
    def evaluate_answer(
        self, 
        model_answer: str, 
        expected_answer: str,
        example: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Evaluate if model answer is correct.
        
        Args:
            model_answer: The model's answer
            expected_answer: Ground truth answer
            example: Full example dict for context
            
        Returns:
            Dict with evaluation results:
            - 'is_correct': bool
            - 'exact_match': bool
            - 'numeric_match': bool (if applicable)
            - 'semantic_similarity': float
        """
        pass
    
    def _init_llm_judge(self):
        """Initialize LLM client for judging if needed"""
        if self._llm_judge_client is None and self.use_llm_judge:
            try:
                from Experiments.llm_utils import init_llm_wrapper, LLMRetryConfig
                retry_config = LLMRetryConfig(max_retries=3, retry_delay_seconds=60)
                self._llm_judge_client = init_llm_wrapper(
                    default_model=self.judge_model,
                    retry_config=retry_config
                )
            except Exception as e:
                print(f"Warning: Could not initialize LLM judge: {e}")
                self.use_llm_judge = False
    
    def evaluate_with_llm_judge(
        self,
        question: str,
        expected_answer: str,
        model_answer: str,
        context: str = None
    ) -> Dict[str, Any]:
        """
        Use an LLM to judge if the model's answer is correct.
        
        Args:
            question: The original question
            expected_answer: Ground truth answer
            model_answer: The model's answer
            context: Optional context for better judgment
        
        Returns:
            Dict with 'is_correct', 'llm_reasoning', and confidence
        """
        self._init_llm_judge()
        
        if not self._llm_judge_client:
            return {
                'is_correct': False,
                'llm_reasoning': "LLM judge not available",
                'confidence': 0.0
            }
        
        judge_prompt = f"""You are an expert evaluator. Determine if the MODEL ANSWER correctly answers the QUESTION compared to the EXPECTED ANSWER.

QUESTION: {question}

EXPECTED ANSWER: {expected_answer}

MODEL ANSWER: {model_answer}

EVALUATION CRITERIA:
1. The model answer should convey the same meaning/value as the expected answer
2. Minor formatting differences (e.g., "15%" vs "15 percent" vs "0.15") are acceptable
3. Rounding differences within 1% are acceptable for numerical answers
4. The model answer can include additional correct context, but must contain the key answer
5. For numerical answers, the key number must match (allowing for unit variations)

Respond in this exact JSON format:
{{"is_correct": true/false, "reasoning": "brief explanation", "confidence": 0.0-1.0}}

Only output the JSON, nothing else."""

        try:
            response = self._llm_judge_client.complete(
                prompt=judge_prompt,
                max_tokens=256,
                temperature=0.0
            )
            
            if response:
                # Parse JSON response
                import json
                # Clean up response (remove markdown code blocks if present)
                response = response.strip()
                if response.startswith('```'):
                    response = response.split('\n', 1)[1]
                if response.endswith('```'):
                    response = response.rsplit('\n', 1)[0]
                response = response.strip()
                
                result = json.loads(response)
                return {
                    'is_correct': result.get('is_correct', False),
                    'llm_reasoning': result.get('reasoning', ''),
                    'confidence': result.get('confidence', 0.0)
                }
        except Exception as e:
            pass
        
        return {
            'is_correct': False,
            'llm_reasoning': f"Judge evaluation failed",
            'confidence': 0.0
        }
    
    def get_examples(self, split: str = "test") -> List[Dict[str, Any]]:
        """Get loaded examples, loading if necessary"""
        if not self._loaded:
            self._examples = self.load_data(split)
            if self.max_examples:
                self._examples = self._examples[:self.max_examples]
            self._loaded = True
        return self._examples
    
    def run_evaluation(
        self,
        strategy,
        model_callable: Callable,
        split: str = "test",
        verbose: bool = True,
        save_results: bool = True,
        output_dir: str = None
    ) -> BenchmarkRunSummary:
        """
        Run full benchmark evaluation.
        
        Args:
            strategy: Context strategy instance
            model_callable: Function that takes (system_prompt, context, question, tools) 
                          and returns model response
            split: Data split to evaluate on
            verbose: Print progress
            save_results: Save detailed results to file
            output_dir: Directory for output files
            
        Returns:
            BenchmarkRunSummary with aggregate metrics
        """
        examples = self.get_examples(split)
        results: List[BenchmarkResult] = []
        
        start_time = time.time()
        
        for i, example in enumerate(examples):
            if verbose:
                print(f"\n[{i+1}/{len(examples)}] Processing example {example.get('id', i)}...")
            
            try:
                result = self._evaluate_single(
                    example=example,
                    strategy=strategy,
                    model_callable=model_callable
                )
                results.append(result)
                
                if verbose:
                    status = "✓" if result.is_correct else "✗"
                    print(f"  {status} Expected: {result.expected_answer[:50]}...")
                    print(f"    Got: {result.model_answer[:50]}...")
                    
            except Exception as e:
                if verbose:
                    print(f"  ✗ Error: {e}")
                results.append(BenchmarkResult(
                    example_id=str(example.get('id', i)),
                    question=example.get('question', ''),
                    expected_answer=str(example.get('answer', '')),
                    model_answer="",
                    is_correct=False,
                    error=str(e),
                    strategy_name=strategy.STRATEGY_NAME if hasattr(strategy, 'STRATEGY_NAME') else ""
                ))
        
        end_time = time.time()
        
        # Compute summary
        summary = self._compute_summary(
            results=results,
            strategy=strategy,
            run_duration=end_time - start_time
        )
        
        # Save results
        if save_results:
            self._save_results(results, summary, output_dir)
        
        if verbose:
            print(f"\n{'='*50}")
            print(f"Benchmark: {self.BENCHMARK_NAME}")
            print(f"Strategy: {summary.strategy_name}")
            print(f"Accuracy: {summary.accuracy:.2%}")
            print(f"Exact Match: {summary.exact_match_rate:.2%}")
            print(f"Avg Latency: {summary.avg_latency_ms:.0f}ms")
            print(f"{'='*50}")
        
        return summary
    
    def _evaluate_single(
        self,
        example: Dict[str, Any],
        strategy,
        model_callable: Callable
    ) -> BenchmarkResult:
        """Evaluate a single example"""
        example_id = str(example.get('id', ''))
        question = example.get('question', '')
        expected_answer = str(example.get('answer', ''))
        
        # Get document and load into strategy
        document_text = self.get_document(example)
        
        # For strategies that need a file, we'd need to save temporarily
        # For now, assume strategy can work with text directly
        if hasattr(strategy, 'load_document_text'):
            strategy.load_document_text(document_text)
        elif hasattr(strategy, 'set_document_text'):
            strategy.set_document_text(document_text)
        
        # Prepare context
        if hasattr(strategy, 'prepare_for_query'):
            strategy.prepare_for_query(question)
        
        # Combine task prompt with strategy's system prompt
        task_prompt = self.get_task_prompt()
        strategy_prompt = strategy.get_system_prompt()
        system_prompt = f"{task_prompt}\n\n{strategy_prompt}"
        
        context = strategy.get_initial_context()
        tools = strategy.get_tools() if hasattr(strategy, 'get_tools') else []
        
        # Call model
        start_time = time.time()
        response = model_callable(
            system_prompt=system_prompt,
            context=context,
            question=question,
            tools=tools,
            strategy=strategy
        )
        latency_ms = (time.time() - start_time) * 1000
        
        # Extract answer from response
        model_answer = self._extract_answer(response)
        
        # Extract trajectory if available
        trajectory = {}
        if isinstance(response, dict):
            trajectory = response.get('trajectory', {})
        
        # Evaluate using standard method
        eval_result = self.evaluate_answer(model_answer, expected_answer, example)
        
        # If LLM judge is enabled and standard evaluation says incorrect, try LLM judge
        llm_judge_result = None
        if self.use_llm_judge:
            llm_judge_result = self.evaluate_with_llm_judge(
                question=question,
                expected_answer=expected_answer,
                model_answer=model_answer
            )
            # Use LLM judge result for is_correct (but keep exact_match from standard eval)
            if llm_judge_result.get('is_correct'):
                eval_result['is_correct'] = True
                eval_result['llm_judge'] = True
                eval_result['llm_reasoning'] = llm_judge_result.get('llm_reasoning', '')
                eval_result['llm_confidence'] = llm_judge_result.get('confidence', 0.0)
        
        return BenchmarkResult(
            example_id=example_id,
            question=question,
            expected_answer=expected_answer,
            model_answer=model_answer,
            is_correct=eval_result.get('is_correct', False),
            exact_match=eval_result.get('exact_match', False),
            numeric_match=eval_result.get('numeric_match', False),
            semantic_similarity=eval_result.get('semantic_similarity', 0.0),
            latency_ms=latency_ms,
            input_tokens=response.get('input_tokens', 0) if isinstance(response, dict) else 0,
            output_tokens=response.get('output_tokens', 0) if isinstance(response, dict) else 0,
            tool_calls=response.get('tool_calls', 0) if isinstance(response, dict) else 0,
            strategy_name=strategy.STRATEGY_NAME if hasattr(strategy, 'STRATEGY_NAME') else "",
            strategy_config=strategy.config.extra_options if hasattr(strategy, 'config') else {},
            trajectory=trajectory
        )
    
    def _extract_answer(self, response) -> str:
        """Extract answer string from model response"""
        if isinstance(response, str):
            return response
        if isinstance(response, dict):
            return response.get('answer', response.get('content', str(response)))
        return str(response)
    
    def _compute_summary(
        self,
        results: List[BenchmarkResult],
        strategy,
        run_duration: float
    ) -> BenchmarkRunSummary:
        """Compute summary statistics from results"""
        total = len(results)
        correct = sum(1 for r in results if r.is_correct)
        errors = sum(1 for r in results if r.error)
        exact_matches = sum(1 for r in results if r.exact_match)
        numeric_matches = sum(1 for r in results if r.numeric_match)
        
        avg_similarity = sum(r.semantic_similarity for r in results) / total if total else 0
        avg_latency = sum(r.latency_ms for r in results) / total if total else 0
        total_latency = sum(r.latency_ms for r in results)
        avg_input = sum(r.input_tokens for r in results) / total if total else 0
        avg_output = sum(r.output_tokens for r in results) / total if total else 0
        avg_tools = sum(r.tool_calls for r in results) / total if total else 0
        
        return BenchmarkRunSummary(
            benchmark_name=self.BENCHMARK_NAME,
            strategy_name=strategy.STRATEGY_NAME if hasattr(strategy, 'STRATEGY_NAME') else "",
            strategy_config=strategy.config.extra_options if hasattr(strategy, 'config') else {},
            total_examples=total,
            correct_count=correct,
            error_count=errors,
            accuracy=correct / total if total else 0,
            exact_match_rate=exact_matches / total if total else 0,
            numeric_match_rate=numeric_matches / total if total else 0,
            avg_semantic_similarity=avg_similarity,
            avg_latency_ms=avg_latency,
            total_latency_ms=total_latency,
            avg_input_tokens=avg_input,
            avg_output_tokens=avg_output,
            avg_tool_calls=avg_tools,
            run_timestamp=datetime.now().isoformat(),
            run_duration_seconds=run_duration
        )
    
    def _save_results(
        self,
        results: List[BenchmarkResult],
        summary: BenchmarkRunSummary,
        output_dir: str = None,
        save_individual_trajectories: bool = True
    ):
        """Save results to files with organized subfolder structure"""
        if output_dir is None:
            output_dir = self.cache_dir / "results"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{self.BENCHMARK_NAME}_{summary.strategy_name}_{timestamp}"
        
        # Create subfolders for organization
        results_dir = output_dir / "results"
        trajectories_dir = output_dir / "trajectories" / summary.strategy_name
        summaries_dir = output_dir / "summaries"
        
        results_dir.mkdir(parents=True, exist_ok=True)
        trajectories_dir.mkdir(parents=True, exist_ok=True)
        summaries_dir.mkdir(parents=True, exist_ok=True)
        
        # Save detailed results (without full trajectories for smaller file)
        results_file = results_dir / f"{base_name}_results.json"
        results_data = []
        for r in results:
            result_dict = r.to_dict()
            # Keep trajectory summary but not full details in main results
            if result_dict.get('trajectory'):
                traj = result_dict['trajectory']
                result_dict['trajectory_summary'] = {
                    'total_turns': len(traj.get('turns', [])),
                    'total_tool_calls': traj.get('total_tool_calls', 0),
                    'tools_used': traj.get('tools_available', [])
                }
                del result_dict['trajectory']
            results_data.append(result_dict)
        
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        # Save individual trajectories as separate files for easy inspection
        if save_individual_trajectories:
            for r in results:
                if r.trajectory:
                    traj_file = trajectories_dir / f"{r.example_id}_trajectory.json"
                    with open(traj_file, 'w') as f:
                        json.dump({
                            'example_id': r.example_id,
                            'question': r.question,
                            'expected_answer': r.expected_answer,
                            'model_answer': r.model_answer,
                            'is_correct': r.is_correct,
                            'trajectory': r.trajectory
                        }, f, indent=2)
        
        # Also save all trajectories in one file for batch analysis
        trajectories_file = trajectories_dir / f"{base_name}_all_trajectories.json"
        trajectories = []
        for r in results:
            if r.trajectory:
                trajectories.append({
                    'example_id': r.example_id,
                    'question': r.question,
                    'expected_answer': r.expected_answer,
                    'model_answer': r.model_answer,
                    'is_correct': r.is_correct,
                    'trajectory': r.trajectory
                })
        
        with open(trajectories_file, 'w') as f:
            json.dump(trajectories, f, indent=2)
        
        # Save summary
        summary_file = summaries_dir / f"{base_name}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary.to_dict(), f, indent=2)
        
        print(f"Results saved to {output_dir}")
        print(f"  - Results: {results_file}")
        print(f"  - Trajectories: {trajectories_dir}")
        print(f"  - Summary: {summary_file}")
