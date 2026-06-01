"""
Analyze TAT-QA dataset for paper statistics
"""

import json
import requests
from collections import Counter

def main():
    # Download test file directly (avoids HuggingFace datasets library issues)
    url = 'https://huggingface.co/datasets/next-tat/TAT-QA/resolve/main/tatqa_dataset_test.json'
    print('Downloading TAT-QA test set...')
    
    response = requests.get(url)
    data = response.json()
    
    print(f'\n{"="*60}')
    print('TAT-QA Dataset Statistics')
    print(f'{"="*60}')
    
    print(f'\nNumber of documents: {len(data)}')
    
    # Count questions and analyze
    total_questions = 0
    answer_types = Counter()
    derivations = Counter()
    scale_types = Counter()
    
    table_rows = []
    paragraph_counts = []
    
    for doc in data:
        # Count table info
        if 'table' in doc and doc['table']:
            table_rows.append(len(doc['table']))
        
        # Count paragraphs
        if 'paragraphs' in doc:
            paragraph_counts.append(len(doc['paragraphs']))
        
        # Count questions
        if 'questions' in doc:
            for q in doc['questions']:
                total_questions += 1
                
                if 'answer_type' in q:
                    answer_types[q['answer_type']] += 1
                
                if 'derivation' in q:
                    derivations[q['derivation'][:50] if q['derivation'] else 'none'] += 1
                
                if 'scale' in q:
                    scale_types[q['scale']] += 1
    
    print(f'Total questions: {total_questions}')
    print(f'Questions per document: {total_questions/len(data):.1f}')
    
    if table_rows:
        print(f'\nTable Statistics:')
        print(f'  Documents with tables: {len(table_rows)}')
        print(f'  Avg rows per table: {sum(table_rows)/len(table_rows):.1f}')
        print(f'  Max rows: {max(table_rows)}')
    
    if paragraph_counts:
        print(f'\nParagraph Statistics:')
        print(f'  Avg paragraphs per doc: {sum(paragraph_counts)/len(paragraph_counts):.1f}')
    
    print(f'\n{"="*60}')
    print('Answer Type Distribution')
    print(f'{"="*60}')
    for at, count in answer_types.most_common():
        print(f'  {at}: {count} ({100*count/total_questions:.1f}%)')
    
    print(f'\n{"="*60}')
    print('Scale Distribution')
    print(f'{"="*60}')
    for scale, count in scale_types.most_common(10):
        print(f'  {scale if scale else "none"}: {count} ({100*count/total_questions:.1f}%)')
    
    # Sample structure
    print(f'\n{"="*60}')
    print('Sample Document Structure')
    print(f'{"="*60}')
    sample = data[0]
    print(f'Document keys: {list(sample.keys())}')
    
    if 'questions' in sample and sample['questions']:
        q = sample['questions'][0]
        print(f'\nSample Question:')
        print(f'  Keys: {list(q.keys())}')
        print(f'  Question: {q.get("question", "N/A")}')
        print(f'  Answer: {q.get("answer", "N/A")}')
        print(f'  Answer type: {q.get("answer_type", "N/A")}')
        print(f'  Scale: {q.get("scale", "N/A")}')

    # Also try to load train/dev for full stats
    print(f'\n{"="*60}')
    print('Loading other splits for full statistics...')
    print(f'{"="*60}')
    
    splits = {
        'train': 'https://huggingface.co/datasets/next-tat/TAT-QA/resolve/main/tatqa_dataset_train.json',
        'dev': 'https://huggingface.co/datasets/next-tat/TAT-QA/resolve/main/tatqa_dataset_dev.json',
        'test': url
    }
    
    for split_name, split_url in splits.items():
        try:
            resp = requests.get(split_url)
            split_data = resp.json()
            q_count = sum(len(doc.get('questions', [])) for doc in split_data)
            print(f'  {split_name}: {len(split_data)} docs, {q_count} questions')
        except Exception as e:
            print(f'  {split_name}: Error - {e}')

if __name__ == '__main__':
    main()
