"""
Display cross-model comparison results
"""
import json
from pathlib import Path

results_dir = Path(__file__).parent / 'all_models_comparison'

# Collect all results
all_results = {}

for model_dir in sorted(results_dir.iterdir()):
    if model_dir.is_dir():
        model_name = model_dir.name
        for batch_dir in model_dir.iterdir():
            if batch_dir.is_dir():
                comp_file = batch_dir / 'overall_comparison.json'
                if comp_file.exists():
                    with open(comp_file) as f:
                        data = json.load(f)
                        all_results[model_name] = data.get('results', {})

# Filter out models with 0% accuracy (they had errors)
working_models = {}
for model, results in all_results.items():
    if 'full_compressed_baseline' in results:
        if results['full_compressed_baseline'].get('accuracy', 0) > 0:
            working_models[model] = results

# Print table
print('='*100)
print('CROSS-MODEL COMPARISON - DocFinQA Benchmark (50 examples)')
print('='*100)
print()
print(f"Working models: {len(working_models)} / {len(all_results)}")
print(f"Failed models: {set(all_results.keys()) - set(working_models.keys())}")
print()

# Print full_compressed results
print('STRATEGY: full_compressed (no tools)')
print('-'*90)
print(f"{'Model':<20} {'Accuracy':>12} {'Exact Match':>14} {'Numeric':>12} {'Latency (ms)':>14}")
print('-'*90)

fc_results = []
for model, results in sorted(working_models.items()):
    if 'full_compressed_baseline' in results:
        r = results['full_compressed_baseline']
        acc = r.get('accuracy', 0) * 100
        fc_results.append((model, acc, r))

# Sort by accuracy
fc_results.sort(key=lambda x: -x[1])
for model, acc, r in fc_results:
    print(f"{model:<20} {acc:>11.1f}% {r.get('exact_match',0)*100:>13.1f}% {r.get('numeric_match',0)*100:>11.1f}% {r.get('avg_latency_ms',0):>13.0f}")

print()

# Print outline_with_tools results
print('STRATEGY: outline_with_tools (with tool calling)')
print('-'*105)
print(f"{'Model':<20} {'Accuracy':>12} {'Exact Match':>14} {'Numeric':>12} {'Latency (ms)':>14} {'Tool Calls':>12}")
print('-'*105)

owt_results = []
for model, results in sorted(working_models.items()):
    if 'outline_with_tools_context_upfront' in results:
        r = results['outline_with_tools_context_upfront']
        acc = r.get('accuracy', 0) * 100
        owt_results.append((model, acc, r))

# Sort by accuracy
owt_results.sort(key=lambda x: -x[1])
for model, acc, r in owt_results:
    print(f"{model:<20} {acc:>11.1f}% {r.get('exact_match',0)*100:>13.1f}% {r.get('numeric_match',0)*100:>11.1f}% {r.get('avg_latency_ms',0):>13.0f} {r.get('avg_tool_calls',0):>11.1f}")

print()
print('='*100)

# Summary
print()
print('KEY FINDINGS:')
print('-'*50)

if fc_results:
    best_fc = fc_results[0]  # Already sorted
    print(f"Best full_compressed: {best_fc[0]} ({best_fc[1]:.1f}%)")

if owt_results:
    best_owt = owt_results[0]  # Already sorted
    print(f"Best outline_with_tools: {best_owt[0]} ({best_owt[1]:.1f}%)")

# Compare strategies
print()
print("Strategy comparison (same model):")
for model in working_models:
    fc = working_models[model].get('full_compressed_baseline', {}).get('accuracy', 0) * 100
    owt = working_models[model].get('outline_with_tools_context_upfront', {}).get('accuracy', 0) * 100
    diff = owt - fc
    sign = '+' if diff > 0 else ''
    print(f"  {model:<18}: full_compressed={fc:.0f}%, outline_with_tools={owt:.0f}% ({sign}{diff:.0f}%)")

print()
