"""
Display ALL cross-model comparison results including RAG
"""
import json
from pathlib import Path

base_results_dir = Path(__file__).parent

# Collect all results from all directories
all_results = {}

# Directories to check
result_dirs = [
    base_results_dir / 'all_models_comparison',
    base_results_dir / 'rag_comparison',
    base_results_dir / 'full_with_tools_comparison',
    base_results_dir / 'outline_comparison',
    base_results_dir / 'remaining_strategies',
]

for results_dir in result_dirs:
    if not results_dir.exists():
        continue
    
    for model_dir in results_dir.iterdir():
        if model_dir.is_dir():
            model_name = model_dir.name
            if model_name not in all_results:
                all_results[model_name] = {}
            
            for batch_dir in model_dir.iterdir():
                if batch_dir.is_dir():
                    comp_file = batch_dir / 'overall_comparison.json'
                    if comp_file.exists():
                        with open(comp_file) as f:
                            data = json.load(f)
                            # Merge results
                            for key, value in data.get('results', {}).items():
                                all_results[model_name][key] = value

# Filter out models with all 0% accuracy (they had errors)
working_models = {}
for model, results in all_results.items():
    has_working = False
    for key, r in results.items():
        if r.get('accuracy', 0) > 0:
            has_working = True
            break
    if has_working:
        working_models[model] = results

# Print table
print('='*110)
print('COMPLETE CROSS-MODEL COMPARISON - DocFinQA Benchmark (50 examples)')
print('='*110)
print()

# Get all unique strategies across all models
all_strategies = set()
for results in working_models.values():
    all_strategies.update(results.keys())

strategies_order = [
    'full_compressed_baseline',
    'rag_chunked_baseline',
    'rag_chunked_with_tools',
    'full_with_tools_baseline',
    'outline_with_tools_context_upfront',
    'outline_with_tools_no_context_upfront',
]

# Print results by strategy
for strategy in strategies_order:
    if strategy not in all_strategies:
        continue
    
    print(f'\nSTRATEGY: {strategy}')
    print('-'*100)
    
    has_tools = 'tools' in strategy.lower()
    if has_tools:
        print(f"{'Model':<18} {'Accuracy':>10} {'Exact':>10} {'Numeric':>10} {'Latency':>12} {'Tool Calls':>12}")
    else:
        print(f"{'Model':<18} {'Accuracy':>10} {'Exact':>10} {'Numeric':>10} {'Latency':>12}")
    print('-'*100)
    
    # Collect and sort by accuracy
    strategy_results = []
    for model, results in working_models.items():
        if strategy in results:
            r = results[strategy]
            acc = r.get('accuracy', 0) * 100
            strategy_results.append((model, acc, r))
    
    strategy_results.sort(key=lambda x: -x[1])
    
    for model, acc, r in strategy_results:
        exact = r.get('exact_match', 0) * 100
        numeric = r.get('numeric_match', 0) * 100
        latency = r.get('avg_latency_ms', 0)
        
        if has_tools:
            tools = r.get('avg_tool_calls', 0)
            print(f"{model:<18} {acc:>9.1f}% {exact:>9.1f}% {numeric:>9.1f}% {latency:>10.0f}ms {tools:>11.1f}")
        else:
            print(f"{model:<18} {acc:>9.1f}% {exact:>9.1f}% {numeric:>9.1f}% {latency:>10.0f}ms")

# Summary table - best accuracy per model across all strategies
print('\n' + '='*110)
print('SUMMARY: Best Accuracy per Model (across all strategies)')
print('='*110)
print(f"{'Model':<18} {'Best Strategy':<40} {'Accuracy':>10}")
print('-'*70)

for model in sorted(working_models.keys()):
    results = working_models[model]
    best_strategy = None
    best_acc = 0
    for strategy, r in results.items():
        acc = r.get('accuracy', 0) * 100
        if acc > best_acc:
            best_acc = acc
            best_strategy = strategy
    if best_strategy:
        print(f"{model:<18} {best_strategy:<40} {best_acc:>9.1f}%")

# Overall best
print('\n' + '-'*70)
overall_best = None
overall_best_acc = 0
overall_best_model = None
for model, results in working_models.items():
    for strategy, r in results.items():
        acc = r.get('accuracy', 0) * 100
        if acc > overall_best_acc:
            overall_best_acc = acc
            overall_best = strategy
            overall_best_model = model

print(f"OVERALL BEST: {overall_best_model} + {overall_best} = {overall_best_acc:.1f}%")
print('='*110)
