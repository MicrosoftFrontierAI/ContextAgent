"""Check specific judgement cases - both correct and incorrect"""
import json
from pathlib import Path

_RESULTS_DIR = Path(__file__).parent

# Load a result file and look at specific cases
with open(_RESULTS_DIR / 'rag_comparison' / 'claude-sonnet' / 'batch_50ex_20260104_105428' / 'rag_chunked_with_tools' / 'results' / 'docfinqa_rag_chunked_20260104_114350_results.json', 'r') as f:
    results = json.load(f)

print("="*80)
print("SAMPLE OF CORRECT JUDGEMENTS")
print("="*80)
correct_count = 0
for r in results:
    if r['is_correct'] and correct_count < 3:
        print(f"\nExample: {r['example_id']}")
        print(f'Question: {r["question"]}')
        print(f'Expected: {r["expected_answer"]}')
        ans = r['model_answer']
        print(f'Model (last 150 chars): ...{ans[-150:] if len(ans) > 150 else ans}')
        print(f'is_correct: {r["is_correct"]}')
        print(f'exact_match: {r["exact_match"]}')
        print(f'numeric_match: {r["numeric_match"]}')
        print(f'semantic_similarity: {r.get("semantic_similarity", "N/A")}')
        print(f'llm_judge: {r.get("llm_judge", "N/A")}')
        correct_count += 1

print("\n" + "="*80)
print("SAMPLE OF INCORRECT JUDGEMENTS (close answers)")
print("="*80)
for r in results:
    exp = str(r['expected_answer']).lower()
    ans = str(r['model_answer']).lower()
    if not r['is_correct'] and (exp in ans or exp.replace('%','') in ans):
        print(f"\nExample: {r['example_id']}")
        print(f'Question: {r["question"]}')
        print(f'Expected: {r["expected_answer"]}')
        ans_full = r['model_answer']
        print(f'Model (last 200 chars): ...{ans_full[-200:] if len(ans_full) > 200 else ans_full}')
        print(f'is_correct: {r["is_correct"]}')
        print(f'exact_match: {r["exact_match"]}')  
        print(f'numeric_match: {r["numeric_match"]}')
        print(f'llm_judge: {r.get("llm_judge", "N/A")}')
