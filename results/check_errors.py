"""Check errors for models with 0% accuracy"""
import json
from pathlib import Path

models_to_check = ['gpt-4-turbo', 'gpt-4o-mini']

for model in models_to_check:
    print(f"\n{'='*60}")
    print(f"MODEL: {model}")
    print('='*60)
    
    results_dir = Path(__file__).parent / 'all_models_comparison' / model
    
    # Find the results file
    for batch_dir in results_dir.iterdir():
        if batch_dir.is_dir():
            for strategy_dir in batch_dir.iterdir():
                if strategy_dir.is_dir() and 'full_compressed' in strategy_dir.name:
                    results_subdir = strategy_dir / 'results'
                    if results_subdir.exists():
                        for f in results_subdir.glob('*.json'):
                            with open(f) as fp:
                                data = json.load(fp)
                            
                            if isinstance(data, list) and len(data) > 0:
                                first = data[0]
                                if 'error' in first:
                                    err = first.get('error', {})
                                    if isinstance(err, dict):
                                        print(f"Error: {err.get('error', err).get('message', err)[:200]}")
                                    else:
                                        print(f"Error: {str(err)[:200]}")
                                else:
                                    print("No error in first result")
                            break
