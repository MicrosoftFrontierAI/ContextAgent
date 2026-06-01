"""
Batch Experiment Runner for DocFinQA

Runs multiple strategies with ablations on the DocFinQA benchmark.
Organizes results in neat subfolders with full trajectory logging.
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from Experiments.benchmarks.docfinqa import DocFinQABenchmark
from Experiments.strategies.strategy_full_compressed import FullDocumentCompressedStrategy
from Experiments.strategies.strategy_rag_chunked import RAGStrategy
from Experiments.strategies.strategy_full_with_tools import FullDocumentWithToolsStrategy
from Experiments.strategies.strategy_outline_with_tools import OutlineWithToolsStrategy
from Experiments.strategies.base_strategy import StrategyConfig
from Experiments.llm_utils import send_request_with_retry, LLMRetryConfig

# Import the TextDocumentStrategy from run_docfinqa
from Experiments.benchmarks.run_docfinqa import TextDocumentStrategy, create_model_callable

# Import LLM client
try:
    from Agents.substrate import LLMClient
    HAS_LLM = True
except ImportError:
    HAS_LLM = False
    print("Warning: LLMClient not available")


# ============================================================
# AVAILABLE MODELS
# ============================================================

AVAILABLE_MODELS = {
    # GPT-4o models (default, good balance of speed/quality)
    'gpt-4o': 'dev-gpt-4o-2024-05-13-chat-completions',
    'gpt-4o-mini': 'dev-gpt-4o-mini-2024-07-18-chat-completions',
    
    # GPT-4.1 LongCo (200k context)
    'gpt-41-longco': 'dev-gpt-41-longco-2025-04-14',
    
    # GPT-5 models
    'gpt-5': 'dev-gpt-5-chat-jj',
    
    # Anthropic Claude models
    'claude-opus': 'dev-anthropic-claude-opus-4-1',
    'claude-sonnet': 'dev-anthropic-claude-sonnet-4-5',
    'claude-haiku': 'dev-anthropic-claude-haiku-4-5',
    
    # GPT-4 Turbo
    'gpt-4-turbo': 'dev-gpt-4-turbo-chat-completions',
}

# Default model
DEFAULT_MODEL = 'gpt-4o'


# ============================================================
# EXPERIMENT CONFIGURATIONS
# ============================================================

# Available strategies
STRATEGIES = {
    'full_compressed': {
        'class': FullDocumentCompressedStrategy,
        'description': 'Full document text without tools',
        'ablations': [
            {'name': 'baseline', 'options': {}},
        ]
    },
    'rag_chunked': {
        'class': RAGStrategy,
        'description': 'RAG with semantic chunking',
        'ablations': [
            {'name': 'baseline', 'options': {}},
            {'name': 'with_tools', 'options': {'tools_mode': True}},
        ]
    },
    'full_with_tools': {
        'class': FullDocumentWithToolsStrategy,
        'description': 'Full document with line-based tools',
        'ablations': [
            {'name': 'baseline', 'options': {}},
        ]
    },
    'outline_with_tools': {
        'class': OutlineWithToolsStrategy,
        'description': 'Outline overview with section tools',
        'ablations': [
            {'name': 'context_upfront', 'options': {'no_context_upfront': False}},
            {'name': 'no_context_upfront', 'options': {'no_context_upfront': True}},
        ]
    }
}

# Default experiment configuration
DEFAULT_CONFIG = {
    'max_examples': 100,
    'max_context_tokens': 32000,
    'model': 'dev-gpt-4o-2024-05-13-chat-completions',
    'split': 'test',
    'use_llm_judge': True,
    'judge_model': 'dev-gpt-4o-2024-05-13-chat-completions'  # Use gpt-4o (gpt-4o-mini not available on Substrate)
}


def create_strategy(strategy_name: str, max_context_tokens: int, extra_options: dict = None):
    """Create a strategy by name with configurable max context tokens"""
    if strategy_name not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(STRATEGIES.keys())}")
    
    strategy_info = STRATEGIES[strategy_name]
    strategy_class = strategy_info['class']
    
    config = StrategyConfig(
        name=strategy_name,
        description=strategy_info['description'],
        max_context_tokens=max_context_tokens,
        extra_options=extra_options or {}
    )
    
    base_strategy = strategy_class(config)
    return TextDocumentStrategy(base_strategy, max_context_tokens=max_context_tokens)


def setup_output_directories(base_output_dir: str, experiment_name: str) -> Dict[str, Path]:
    """Setup organized output directory structure"""
    base_path = Path(base_output_dir)
    experiment_path = base_path / experiment_name
    
    # Create directory structure
    dirs = {
        'root': experiment_path,
        'results': experiment_path / 'results',
        'trajectories': experiment_path / 'trajectories',
        'summaries': experiment_path / 'summaries',
        'ablations': experiment_path / 'ablations'
    }
    
    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)
    
    return dirs


def save_experiment_config(dirs: Dict[str, Path], config: Dict[str, Any]):
    """Save experiment configuration"""
    config_file = dirs['root'] / 'experiment_config.json'
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Saved experiment config to {config_file}")


def run_single_experiment(
    benchmark: DocFinQABenchmark,
    strategy,
    model_callable,
    strategy_name: str,
    ablation_name: str,
    dirs: Dict[str, Path],
    verbose: bool = True
) -> Dict[str, Any]:
    """Run a single experiment (strategy + ablation) and save results"""
    
    full_name = f"{strategy_name}_{ablation_name}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"\n{'='*60}")
    print(f"Running: {full_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    # Create strategy-specific output directory
    strategy_output_dir = dirs['root'] / full_name
    strategy_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run evaluation with proper output directory
    summary = benchmark.run_evaluation(
        strategy=strategy,
        model_callable=model_callable,
        split='test',
        verbose=verbose,
        save_results=True,
        output_dir=str(strategy_output_dir)
    )
    
    run_duration = time.time() - start_time
    
    # Create result data
    result_data = {
        'strategy': strategy_name,
        'ablation': ablation_name,
        'full_name': full_name,
        'summary': summary.to_dict(),
        'timestamp': timestamp,
        'run_duration_seconds': run_duration,
        'output_dir': str(strategy_output_dir)
    }
    
    # Also save a copy to the summaries folder for easy comparison
    summary_file = dirs['summaries'] / f"{full_name}_{timestamp}_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary.to_dict(), f, indent=2)
    
    print(f"\nStrategy output saved to: {strategy_output_dir}")
    
    return result_data


def run_batch_experiments(
    strategies: List[str] = None,
    max_examples: int = 100,
    max_context_tokens: int = 32000,
    model: str = 'dev-gpt-4o-2024-05-13-chat-completions',
    split: str = 'test',
    output_dir: str = './experiment_runs',
    use_llm_judge: bool = True,
    judge_model: str = 'dev-gpt-4o-2024-05-13-chat-completions',  # Use gpt-4o (gpt-4o-mini not available)
    verbose: bool = True,
    skip_strategies: List[str] = None
):
    """
    Run batch experiments on multiple strategies with ablations.
    
    Args:
        strategies: List of strategies to run (default: all)
        max_examples: Number of examples to evaluate
        max_context_tokens: Maximum context window
        model: LLM model to use
        split: Data split
        output_dir: Base output directory
        use_llm_judge: Use LLM for flexible evaluation
        judge_model: Model for LLM judge
        verbose: Print progress
        skip_strategies: Strategies to skip
    """
    
    if not HAS_LLM:
        print("Error: LLMClient not available")
        return
    
    # Use all strategies if not specified
    strategies_to_run = strategies or list(STRATEGIES.keys())
    skip_strategies = skip_strategies or []
    strategies_to_run = [s for s in strategies_to_run if s not in skip_strategies]
    
    # Create experiment name with timestamp
    experiment_name = f"batch_{max_examples}ex_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Setup output directories
    dirs = setup_output_directories(output_dir, experiment_name)
    
    # Save experiment configuration
    config = {
        'strategies': strategies_to_run,
        'max_examples': max_examples,
        'max_context_tokens': max_context_tokens,
        'model': model,
        'split': split,
        'use_llm_judge': use_llm_judge,
        'judge_model': judge_model,
        'experiment_name': experiment_name,
        'started_at': datetime.now().isoformat()
    }
    save_experiment_config(dirs, config)
    
    # Create LLM client and model callable
    llm_client = LLMClient(use_dev_capacity=True)
    model_callable = create_model_callable(llm_client, model)
    
    # Track all results
    all_results = []
    ablation_comparison = {}
    
    # Run experiments for each strategy
    for strategy_name in strategies_to_run:
        strategy_info = STRATEGIES[strategy_name]
        ablations = strategy_info['ablations']
        
        print(f"\n{'#'*60}")
        print(f"# Strategy: {strategy_name}")
        print(f"# Description: {strategy_info['description']}")
        print(f"# Ablations: {[a['name'] for a in ablations]}")
        print(f"{'#'*60}")
        
        strategy_results = []
        
        for ablation in ablations:
            ablation_name = ablation['name']
            ablation_options = ablation['options']
            
            # Create benchmark (fresh for each run to reset state)
            benchmark = DocFinQABenchmark(
                max_examples=max_examples,
                model_name=model,
                max_context_tokens=max_context_tokens,
                use_huggingface=True,
                use_llm_judge=use_llm_judge,
                judge_model=judge_model
            )
            
            # Create strategy with ablation options
            extra_options = {
                'max_context_tokens': max_context_tokens,
                **ablation_options
            }
            
            strategy = create_strategy(
                strategy_name,
                max_context_tokens=max_context_tokens,
                extra_options=extra_options
            )
            
            # Run experiment
            try:
                result = run_single_experiment(
                    benchmark=benchmark,
                    strategy=strategy,
                    model_callable=model_callable,
                    strategy_name=strategy_name,
                    ablation_name=ablation_name,
                    dirs=dirs,
                    verbose=verbose
                )
                
                strategy_results.append(result)
                all_results.append(result)
                
                # Track for ablation comparison
                key = f"{strategy_name}_{ablation_name}"
                ablation_comparison[key] = {
                    'accuracy': result['summary']['accuracy'],
                    'exact_match': result['summary']['exact_match_rate'],
                    'numeric_match': result['summary']['numeric_match_rate'],
                    'avg_latency_ms': result['summary']['avg_latency_ms'],
                    'avg_tool_calls': result['summary']['avg_tool_calls']
                }
                
            except Exception as e:
                print(f"Error running {strategy_name}/{ablation_name}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Save strategy-level comparison
        if strategy_results:
            strategy_summary_file = dirs['ablations'] / f"{strategy_name}_ablation_comparison.json"
            with open(strategy_summary_file, 'w') as f:
                json.dump(strategy_results, f, indent=2)
    
    # Save overall comparison
    comparison_file = dirs['root'] / 'overall_comparison.json'
    with open(comparison_file, 'w') as f:
        json.dump({
            'config': config,
            'results': ablation_comparison,
            'completed_at': datetime.now().isoformat()
        }, f, indent=2)
    
    # Print final summary
    print(f"\n{'='*60}")
    print("BATCH EXPERIMENT COMPLETE")
    print(f"{'='*60}")
    print(f"\nResults saved to: {dirs['root']}")
    print(f"\nStrategy Comparison:")
    print("-" * 80)
    print(f"{'Strategy':<35} {'Accuracy':>10} {'Exact':>10} {'Latency':>12}")
    print("-" * 80)
    
    for key, metrics in sorted(ablation_comparison.items()):
        print(f"{key:<35} {metrics['accuracy']:>9.1%} {metrics['exact_match']:>9.1%} {metrics['avg_latency_ms']:>10.0f}ms")
    
    print("-" * 80)
    
    return dirs['root'], all_results


def main():
    parser = argparse.ArgumentParser(description="Run batch DocFinQA experiments")
    
    parser.add_argument("--strategies", type=str, nargs='+',
                       default=None,
                       help="Strategies to run (default: all)")
    parser.add_argument("--skip", type=str, nargs='+',
                       default=None,
                       help="Strategies to skip")
    parser.add_argument("--max-examples", type=int, default=100,
                       help="Maximum examples to evaluate (default: 100)")
    parser.add_argument("--max-context-tokens", type=int, default=32000,
                       help="Maximum context tokens (default: 32000)")
    parser.add_argument("--model", type=str, 
                       default=None,
                       help=f"Single model to use. Shortcuts: {', '.join(AVAILABLE_MODELS.keys())}. Or use full model name.")
    parser.add_argument("--models", type=str, nargs='+',
                       default=None,
                       help="Multiple models to run. Use shortcuts or full names. Use 'all' for all models.")
    parser.add_argument("--list-models", action="store_true",
                       help="List available model shortcuts and exit")
    parser.add_argument("--split", type=str, default="test",
                       help="Data split to use")
    parser.add_argument("--output-dir", type=str, default="./experiment_runs",
                       help="Output directory for results")
    parser.add_argument("--no-llm-judge", action="store_true",
                       help="Disable LLM judge (use exact match only)")
    parser.add_argument("--judge-model", type=str,
                       default="dev-gpt-4o-2024-05-13-chat-completions",
                       help="Model for LLM judge (default: gpt-4o)")
    parser.add_argument("--quiet", action="store_true",
                       help="Reduce output verbosity")
    
    args = parser.parse_args()
    
    # Handle --list-models
    if args.list_models:
        print("\nAvailable Model Shortcuts:")
        print("=" * 60)
        for shortcut, full_name in AVAILABLE_MODELS.items():
            print(f"  {shortcut:15} -> {full_name}")
        print("\nUsage: --model <shortcut> or --model <full-model-name>")
        print("       --models <shortcut1> <shortcut2> ... or --models all")
        print("=" * 60)
        sys.exit(0)
    
    # Determine which models to run
    models_to_run = []
    
    if args.models:
        # Multiple models specified
        if 'all' in args.models:
            models_to_run = list(AVAILABLE_MODELS.keys())
        else:
            models_to_run = args.models
    elif args.model:
        # Single model specified
        models_to_run = [args.model]
    else:
        # Default to gpt-4o
        models_to_run = [DEFAULT_MODEL]
    
    # Resolve model names and display
    resolved_models = []
    for m in models_to_run:
        if m in AVAILABLE_MODELS:
            resolved_models.append((m, AVAILABLE_MODELS[m]))
        else:
            resolved_models.append((m, m))
    
    print(f"{'='*60}")
    print("DocFinQA Batch Experiment Runner")
    print(f"{'='*60}")
    print(f"Strategies: {args.strategies or 'all'}")
    print(f"Skip: {args.skip or 'none'}")
    print(f"Max Examples: {args.max_examples}")
    print(f"Max Context Tokens: {args.max_context_tokens}")
    print(f"Models ({len(resolved_models)}):")
    for shortcut, full_name in resolved_models:
        print(f"  - {shortcut} -> {full_name}")
    print(f"LLM Judge: {not args.no_llm_judge}")
    print(f"{'='*60}")
    
    # Run experiments for each model
    all_model_results = {}
    
    for model_shortcut, model_name in resolved_models:
        print(f"\n{'#'*60}")
        print(f"# RUNNING MODEL: {model_shortcut}")
        print(f"# Full name: {model_name}")
        print(f"{'#'*60}")
        
        # Create model-specific output directory
        model_output_dir = f"{args.output_dir}/{model_shortcut}"
        
        try:
            result_path, results = run_batch_experiments(
                strategies=args.strategies,
                max_examples=args.max_examples,
                max_context_tokens=args.max_context_tokens,
                model=model_name,
                split=args.split,
                output_dir=model_output_dir,
                use_llm_judge=not args.no_llm_judge,
                judge_model=args.judge_model,
                verbose=not args.quiet,
                skip_strategies=args.skip
            )
            all_model_results[model_shortcut] = {
                'model_name': model_name,
                'result_path': str(result_path),
                'status': 'success'
            }
        except Exception as e:
            print(f"\n❌ Error running model {model_shortcut}: {e}")
            all_model_results[model_shortcut] = {
                'model_name': model_name,
                'error': str(e),
                'status': 'failed'
            }
    
    # Print cross-model summary if multiple models were run
    if len(resolved_models) > 1:
        print(f"\n{'='*60}")
        print("CROSS-MODEL SUMMARY")
        print(f"{'='*60}")
        for model_shortcut, result in all_model_results.items():
            status = "✓" if result['status'] == 'success' else "✗"
            print(f"  {status} {model_shortcut}: {result['status']}")
            if result['status'] == 'success':
                print(f"      Results: {result['result_path']}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
