"""
Abstract Experiment

Base class for running experiments and benchmarks with configurable
strategies, models, and evaluation methods.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime
from pathlib import Path
import json
import time


@dataclass
class ExperimentConfig:
    """Configuration for an experiment"""
    name: str
    description: str = ""
    
    # Model settings
    model_name: str = "gpt-4"
    max_context_tokens: int = 32000
    
    # Evaluation settings
    use_llm_judge: bool = False
    judge_model: str = "gpt-4o-mini"
    
    # Run settings
    max_examples: int = None
    split: str = "test"
    verbose: bool = True
    save_results: bool = True
    output_dir: str = "./experiment_results"
    
    # Extra options
    extra_options: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentResult:
    """Result from a single experiment example"""
    example_id: str
    input_data: Dict[str, Any]
    expected_output: Any
    actual_output: Any
    
    # Evaluation
    is_correct: bool = False
    evaluation_details: Dict[str, Any] = field(default_factory=dict)
    
    # Performance
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    
    # Trajectory (full conversation history)
    trajectory: Dict[str, Any] = field(default_factory=dict)
    
    # Metadata
    strategy_name: str = ""
    model_name: str = ""
    timestamp: str = ""
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentSummary:
    """Summary statistics for an experiment run"""
    experiment_name: str
    strategy_name: str
    model_name: str
    config: Dict[str, Any]
    
    # Counts
    total_examples: int
    correct_count: int
    error_count: int
    
    # Metrics
    accuracy: float
    avg_latency_ms: float
    total_latency_ms: float
    avg_input_tokens: float
    avg_output_tokens: float
    avg_tool_calls: float
    
    # Custom metrics
    custom_metrics: Dict[str, float] = field(default_factory=dict)
    
    # Metadata
    run_timestamp: str = ""
    run_duration_seconds: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AbstractExperiment(ABC):
    """
    Abstract base class for experiments/benchmarks.
    
    An experiment:
    - Loads data (examples to evaluate)
    - Applies a strategy to prepare context
    - Calls a model to generate outputs
    - Evaluates the outputs
    - Aggregates and saves results
    
    Subclasses must implement:
    - load_data(): Load experiment data
    - get_task_prompt(): Get task-specific instructions
    - get_input_for_example(): Extract input from example
    - get_expected_output(): Extract expected output
    - evaluate_output(): Evaluate model output
    
    Optional overrides:
    - compute_custom_metrics(): Add custom aggregate metrics
    - format_output(): Format model output before evaluation
    """
    
    EXPERIMENT_NAME: str = "abstract"
    
    def __init__(self, config: ExperimentConfig = None):
        """
        Initialize experiment.
        
        Args:
            config: Experiment configuration
        """
        self.config = config or ExperimentConfig(name=self.EXPERIMENT_NAME)
        self._examples: List[Dict[str, Any]] = []
        self._loaded = False
    
    @abstractmethod
    def load_data(self, split: str = "test") -> List[Dict[str, Any]]:
        """
        Load experiment data.
        
        Args:
            split: Data split ('train', 'validation', 'test')
            
        Returns:
            List of example dicts
        """
        pass
    
    @abstractmethod
    def get_task_prompt(self) -> str:
        """
        Get task-specific system prompt/instructions.
        
        This describes what the model should do and how to format answers.
        
        Returns:
            Task prompt string
        """
        pass
    
    @abstractmethod
    def get_input_for_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract input data from an example.
        
        Args:
            example: Raw example dict
            
        Returns:
            Dict with at least 'document' and 'question' keys
        """
        pass
    
    @abstractmethod
    def get_expected_output(self, example: Dict[str, Any]) -> Any:
        """
        Extract expected output from an example.
        
        Args:
            example: Raw example dict
            
        Returns:
            Expected output (string, number, etc.)
        """
        pass
    
    @abstractmethod
    def evaluate_output(
        self,
        actual: Any,
        expected: Any,
        example: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Evaluate model output against expected.
        
        Args:
            actual: Model's output
            expected: Expected output
            example: Original example for context
            
        Returns:
            Dict with 'is_correct' and other evaluation details
        """
        pass
    
    def get_examples(self, split: str = None) -> List[Dict[str, Any]]:
        """Get loaded examples, loading if necessary"""
        if not self._loaded:
            split = split or self.config.split
            self._examples = self.load_data(split)
            if self.config.max_examples:
                self._examples = self._examples[:self.config.max_examples]
            self._loaded = True
        return self._examples
    
    def run(
        self,
        strategy,
        model_callable: Callable,
        evaluation_method = None
    ) -> ExperimentSummary:
        """
        Run the experiment.
        
        Args:
            strategy: Strategy instance to use
            model_callable: Function to call model
                Signature: (system_prompt, context, question, tools, strategy) -> response
            evaluation_method: Optional custom evaluation method
            
        Returns:
            ExperimentSummary with aggregate metrics
        """
        examples = self.get_examples()
        results: List[ExperimentResult] = []
        
        start_time = time.time()
        
        for i, example in enumerate(examples):
            if self.config.verbose:
                example_id = example.get('id', i)
                print(f"\n[{i+1}/{len(examples)}] Processing {example_id}...")
            
            try:
                result = self._run_single(
                    example=example,
                    strategy=strategy,
                    model_callable=model_callable,
                    evaluation_method=evaluation_method
                )
                results.append(result)
                
                if self.config.verbose:
                    status = "✓" if result.is_correct else "✗"
                    print(f"  {status} Expected: {str(result.expected_output)[:50]}...")
                    print(f"    Got: {str(result.actual_output)[:50]}...")
                    
            except Exception as e:
                if self.config.verbose:
                    print(f"  ✗ Error: {e}")
                results.append(ExperimentResult(
                    example_id=str(example.get('id', i)),
                    input_data={},
                    expected_output=self.get_expected_output(example),
                    actual_output="",
                    is_correct=False,
                    error=str(e),
                    strategy_name=getattr(strategy, 'STRATEGY_NAME', ''),
                    model_name=self.config.model_name
                ))
        
        end_time = time.time()
        
        # Compute summary
        summary = self._compute_summary(
            results=results,
            strategy=strategy,
            run_duration=end_time - start_time
        )
        
        # Save results
        if self.config.save_results:
            self._save_results(results, summary)
        
        if self.config.verbose:
            self._print_summary(summary)
        
        return summary
    
    def _run_single(
        self,
        example: Dict[str, Any],
        strategy,
        model_callable: Callable,
        evaluation_method = None
    ) -> ExperimentResult:
        """Run experiment on a single example"""
        example_id = str(example.get('id', ''))
        input_data = self.get_input_for_example(example)
        expected = self.get_expected_output(example)
        
        # Load document into strategy
        document = input_data.get('document', '')
        if hasattr(strategy, 'load_document_text'):
            strategy.load_document_text(document)
        
        # Prepare for query
        question = input_data.get('question', '')
        if hasattr(strategy, 'prepare_for_query'):
            strategy.prepare_for_query(question)
        
        # Build prompts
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
        
        # Extract output
        actual = self._extract_output(response)
        actual = self.format_output(actual)
        
        # Extract trajectory
        trajectory = {}
        if isinstance(response, dict):
            trajectory = response.get('trajectory', {})
        
        # Evaluate
        if evaluation_method:
            eval_result = evaluation_method(actual, expected, example)
        else:
            eval_result = self.evaluate_output(actual, expected, example)
        
        return ExperimentResult(
            example_id=example_id,
            input_data=input_data,
            expected_output=expected,
            actual_output=actual,
            is_correct=eval_result.get('is_correct', False),
            evaluation_details=eval_result,
            latency_ms=latency_ms,
            input_tokens=response.get('input_tokens', 0) if isinstance(response, dict) else 0,
            output_tokens=response.get('output_tokens', 0) if isinstance(response, dict) else 0,
            tool_calls=response.get('tool_calls', 0) if isinstance(response, dict) else 0,
            trajectory=trajectory,
            strategy_name=getattr(strategy, 'STRATEGY_NAME', ''),
            model_name=self.config.model_name,
            timestamp=datetime.now().isoformat()
        )
    
    def _extract_output(self, response) -> str:
        """Extract output string from model response"""
        if isinstance(response, str):
            return response
        if isinstance(response, dict):
            return response.get('answer', response.get('content', str(response)))
        return str(response)
    
    def format_output(self, output: str) -> str:
        """
        Format model output before evaluation.
        Override for custom formatting.
        """
        return output.strip()
    
    def compute_custom_metrics(
        self,
        results: List[ExperimentResult]
    ) -> Dict[str, float]:
        """
        Compute custom aggregate metrics.
        Override to add experiment-specific metrics.
        
        Returns:
            Dict of metric_name -> value
        """
        return {}
    
    def _compute_summary(
        self,
        results: List[ExperimentResult],
        strategy,
        run_duration: float
    ) -> ExperimentSummary:
        """Compute summary statistics"""
        total = len(results)
        correct = sum(1 for r in results if r.is_correct)
        errors = sum(1 for r in results if r.error)
        
        avg_latency = sum(r.latency_ms for r in results) / total if total else 0
        total_latency = sum(r.latency_ms for r in results)
        avg_input = sum(r.input_tokens for r in results) / total if total else 0
        avg_output = sum(r.output_tokens for r in results) / total if total else 0
        avg_tools = sum(r.tool_calls for r in results) / total if total else 0
        
        custom_metrics = self.compute_custom_metrics(results)
        
        return ExperimentSummary(
            experiment_name=self.EXPERIMENT_NAME,
            strategy_name=getattr(strategy, 'STRATEGY_NAME', ''),
            model_name=self.config.model_name,
            config=self.config.to_dict(),
            total_examples=total,
            correct_count=correct,
            error_count=errors,
            accuracy=correct / total if total else 0,
            avg_latency_ms=avg_latency,
            total_latency_ms=total_latency,
            avg_input_tokens=avg_input,
            avg_output_tokens=avg_output,
            avg_tool_calls=avg_tools,
            custom_metrics=custom_metrics,
            run_timestamp=datetime.now().isoformat(),
            run_duration_seconds=run_duration
        )
    
    def _save_results(
        self,
        results: List[ExperimentResult],
        summary: ExperimentSummary
    ):
        """Save results to files"""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{self.EXPERIMENT_NAME}_{summary.strategy_name}_{timestamp}"
        
        # Save results (without full trajectories)
        results_file = output_dir / f"{base_name}_results.json"
        results_data = []
        for r in results:
            result_dict = r.to_dict()
            if result_dict.get('trajectory'):
                result_dict['trajectory_summary'] = {
                    'total_turns': len(result_dict['trajectory'].get('turns', [])),
                    'total_tool_calls': result_dict['trajectory'].get('total_tool_calls', 0)
                }
                del result_dict['trajectory']
            results_data.append(result_dict)
        
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        # Save trajectories separately
        trajectories_file = output_dir / f"{base_name}_trajectories.json"
        trajectories = [
            {
                'example_id': r.example_id,
                'expected': r.expected_output,
                'actual': r.actual_output,
                'is_correct': r.is_correct,
                'trajectory': r.trajectory
            }
            for r in results if r.trajectory
        ]
        
        with open(trajectories_file, 'w') as f:
            json.dump(trajectories, f, indent=2)
        
        # Save summary
        summary_file = output_dir / f"{base_name}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary.to_dict(), f, indent=2)
        
        print(f"Results saved to {output_dir}")
    
    def _print_summary(self, summary: ExperimentSummary):
        """Print summary to console"""
        print(f"\n{'='*50}")
        print(f"Experiment: {summary.experiment_name}")
        print(f"Strategy: {summary.strategy_name}")
        print(f"Model: {summary.model_name}")
        print(f"Accuracy: {summary.accuracy:.2%}")
        print(f"Avg Latency: {summary.avg_latency_ms:.0f}ms")
        print(f"Avg Tool Calls: {summary.avg_tool_calls:.1f}")
        if summary.custom_metrics:
            for name, value in summary.custom_metrics.items():
                print(f"{name}: {value:.4f}")
        print(f"{'='*50}")
