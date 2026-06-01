"""
Script to review LLM judge decisions for manual verification.
Looks for potentially incorrect judgements.
"""

import json
import os
from pathlib import Path

def load_results(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def print_example(ex, category):
    """Print a single example for review"""
    print(f"\n{'='*80}")
    print(f"CATEGORY: {category}")
    print(f"Example ID: {ex['example_id']}")
    print(f"{'='*80}")
    print(f"\n📝 QUESTION: {ex['question']}")
    print(f"\n✅ EXPECTED ANSWER: {ex['expected_answer']}")
    print(f"\n🤖 MODEL ANSWER (truncated):")
    answer = ex['model_answer']
    # Show last 500 chars which usually has the final answer
    if len(answer) > 600:
        print(f"   ...{answer[-500:]}")
    else:
        print(f"   {answer}")
    print(f"\n📊 JUDGEMENT:")
    print(f"   - is_correct: {ex['is_correct']}")
    print(f"   - exact_match: {ex['exact_match']}")
    print(f"   - numeric_match: {ex['numeric_match']}")
    print(f"   - semantic_similarity: {ex.get('semantic_similarity', 'N/A')}")
    print()

def analyze_judgements(results):
    """Find potentially problematic judgements"""
    
    suspicious = {
        'false_positives': [],  # Marked correct but might be wrong
        'false_negatives': [],  # Marked incorrect but might be right
        'edge_cases': []        # Close calls
    }
    
    for ex in results:
        expected = str(ex['expected_answer']).lower().strip()
        model_ans = str(ex['model_answer']).lower().strip()
        is_correct = ex['is_correct']
        
        # Check for potential false negatives (marked incorrect but contains answer)
        if not is_correct:
            # Check if expected answer appears in model answer
            if expected in model_ans:
                suspicious['false_negatives'].append(ex)
            # Check for numeric equivalents (e.g., "10%" vs "10.0%")
            elif expected.replace('%', '').replace('$', '').replace(',', '').strip() in model_ans:
                suspicious['false_negatives'].append(ex)
        
        # Check for potential false positives (marked correct but answer seems wrong)
        if is_correct:
            # If model says "unable to determine" but marked correct
            if 'unable to determine' in model_ans or 'cannot determine' in model_ans:
                suspicious['false_positives'].append(ex)
            # If semantic similarity is very low but marked correct
            if ex.get('semantic_similarity', 1.0) < 0.3 and not ex['exact_match'] and not ex['numeric_match']:
                suspicious['false_positives'].append(ex)
    
    return suspicious

def main():
    _base = Path(__file__).parent
    results_dirs = [
        str(_base / 'all_models_comparison'),
        str(_base / 'rag_comparison'),
    ]
    
    all_suspicious = {
        'false_positives': [],
        'false_negatives': [],
        'edge_cases': []
    }
    
    # Collect results from all experiments
    for base_dir in results_dirs:
        if not os.path.exists(base_dir):
            continue
            
        for model_dir in Path(base_dir).iterdir():
            if not model_dir.is_dir():
                continue
            for batch_dir in model_dir.iterdir():
                if not batch_dir.is_dir():
                    continue
                for strategy_dir in batch_dir.iterdir():
                    if not strategy_dir.is_dir():
                        continue
                    results_dir = strategy_dir / 'results'
                    if not results_dir.exists():
                        continue
                    for results_file in results_dir.glob('*.json'):
                        try:
                            results = load_results(results_file)
                            suspicious = analyze_judgements(results)
                            for cat in suspicious:
                                for ex in suspicious[cat]:
                                    ex['_source'] = str(results_file)
                                    all_suspicious[cat].append(ex)
                        except Exception as e:
                            print(f"Error loading {results_file}: {e}")

    # Print summary
    print("\n" + "="*80)
    print("JUDGEMENT REVIEW SUMMARY")
    print("="*80)
    print(f"\nPotential False Positives (marked correct, might be wrong): {len(all_suspicious['false_positives'])}")
    print(f"Potential False Negatives (marked incorrect, might be right): {len(all_suspicious['false_negatives'])}")
    
    # Show examples of each category
    print("\n" + "="*80)
    print("POTENTIAL FALSE POSITIVES (first 5)")
    print("="*80)
    for ex in all_suspicious['false_positives'][:5]:
        print_example(ex, "FALSE POSITIVE?")
    
    print("\n" + "="*80)
    print("POTENTIAL FALSE NEGATIVES (first 10)")
    print("="*80)
    for ex in all_suspicious['false_negatives'][:10]:
        print_example(ex, "FALSE NEGATIVE?")

if __name__ == "__main__":
    main()
