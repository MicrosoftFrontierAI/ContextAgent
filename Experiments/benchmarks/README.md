# Document Context Benchmarks

This directory contains benchmarks for evaluating different context representation strategies for document understanding tasks.

## Overview

The benchmarks test how different strategies for representing document context to LLMs affect their ability to answer questions accurately. The primary focus is on financial documents (SEC filings), but the framework supports Word, PowerPoint, and Excel files.

## Available Benchmarks

### DocFinQA

A financial document question-answering benchmark based on SEC filings.

- **Dataset**: [kensho/DocFinQA](https://huggingface.co/datasets/kensho/DocFinQA) from HuggingFace
- **Task**: Answer questions about financial documents, often requiring numerical calculations
- **Splits**: train (5,735), validation (780), test (922)

## Strategies

Four main context representation strategies are available:

| Strategy | Description | Tools |
|----------|-------------|-------|
| `full_compressed` | Full document text, optionally compressed via summarization | No |
| `rag_chunked` | RAG-based chunking with semantic retrieval | Optional |
| `full_with_tools` | Full document with section/line-based exploration tools | Yes |
| `outline_with_tools` | Document outline with tools to read sections on demand | Yes |

## Installation

### Prerequisites

```bash
# Install required packages
pip install datasets python-docx python-pptx pandas openpyxl
```

### LLM Client

The benchmarks use the internal `LLMClient` from `Agents/substrate.py`. Ensure you have:
1. Valid Azure certificate authentication configured
2. Access to the required models

## Usage

### Running DocFinQA Benchmark

```bash
# Basic usage (defaults: 10 examples, 32K context, GPT-4o model)
python Experiments/benchmarks/run_docfinqa.py

# Customize parameters
python Experiments/benchmarks/run_docfinqa.py \
    --strategy full_with_tools \
    --max-examples 100 \
    --max-context-tokens 32000 \
    --model dev-gpt-4o-2024-05-13-chat-completions \
    --split test

# Try different strategies
python Experiments/benchmarks/run_docfinqa.py --strategy full_compressed
python Experiments/benchmarks/run_docfinqa.py --strategy rag_chunked --tools-mode
python Experiments/benchmarks/run_docfinqa.py --strategy outline_with_tools --no-context-upfront

# Use LLM judge for more lenient evaluation
python Experiments/benchmarks/run_docfinqa.py --llm-judge
python Experiments/benchmarks/run_docfinqa.py --llm-judge --judge-model dev-gpt-4o-mini-2024-07-18-chat-completions
```

### Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--strategy` | `full_with_tools` | Strategy to use |
| `--max-examples` | `10` | Maximum examples to evaluate |
| `--max-context-tokens` | `32000` | Maximum context tokens (truncates if exceeded) |
| `--model` | `dev-gpt-4o-2024-05-13-chat-completions` | LLM model to use |
| `--split` | `test` | Dataset split (train/validation/test) |
| `--output-dir` | `./benchmark_results` | Output directory for results |
| `--tools-mode` | `false` | Enable tools for RAG strategy |
| `--no-context-upfront` | `false` | No initial context for outline strategy |
| `--llm-judge` | `false` | Use LLM to judge answer correctness |
| `--judge-model` | `dev-gpt-4o-mini-...` | Model for LLM judging |

### Example Output

```
============================================================
DocFinQA Benchmark
Strategy: full_with_tools
Model: dev-gpt-4o-2024-05-13-chat-completions
Max Examples: 5
Max Context Tokens: 32000
============================================================
Loading DocFinQA from HuggingFace (split: test)...
Loaded 922 examples from test split

[1/5] Processing example docfinqa_test_0...
  ✗ Expected: 94...
    Got: 226,704...

[2/5] Processing example docfinqa_test_1...
  ✓ Correct!
...

============================================================
FINAL RESULTS
============================================================
Accuracy: 20.00%
Exact Match: 20.00%
Numeric Match: 20.00%
Avg Latency: 14849ms
Avg Tool Calls: 10.8
Total Time: 74.3s
```

## Results Output

Results are saved to `benchmark_results/` directory with three files per run:

### Output Files

| File | Contents |
|------|----------|
| `*_results.json` | Per-example results with metrics (compact) |
| `*_trajectories.json` | Full conversation history with all tool calls |
| `*_summary.json` | Aggregate statistics |

### Trajectory Format

Each trajectory includes:
- System prompt used
- Initial context length
- Question asked
- Tools available
- Turn-by-turn conversation:
  - Assistant responses
  - Tool calls with arguments
  - Tool results (truncated for storage)
- Final answer
- Token usage

Example trajectory:
```json
{
  "example_id": "docfinqa_test_0",
  "question": "What was the net change in revenue?",
  "trajectory": {
    "model": "dev-gpt-4o-2024-05-13-chat-completions",
    "tools_available": ["search_document", "read_section"],
    "turns": [
      {
        "turn": 1,
        "tool_calls": [
          {
            "tool_name": "search_document",
            "arguments": {"query": "revenue"},
            "result": "Found in Section 3...",
            "result_length": 1523
          }
        ]
      },
      {
        "turn": 2,
        "assistant_content": "94",
        "final_response": true
      }
    ],
    "total_tool_calls": 3,
    "total_input_tokens": 15234,
    "total_output_tokens": 89
  }
}
```

### Result Fields

- **accuracy**: Percentage of correct answers (using fuzzy matching or LLM judge)
- **exact_match_rate**: Percentage of exact string matches
- **numeric_match_rate**: Percentage of numerically equivalent answers
- **avg_latency_ms**: Average response time per example
- **avg_tool_calls**: Average number of tool calls per example

## LLM Judge

The `--llm-judge` flag enables a more lenient evaluation using a smaller LLM to judge correctness:

- Uses GPT-4o-mini by default (cheap and fast)
- Considers semantic equivalence, not just exact match
- Handles formatting differences (e.g., "15%" vs "15 percent")
- Accepts numerical rounding within 1%

This is useful when:
- Answers have different formats but same meaning
- Model provides correct answer with additional context
- Numerical precision varies

## Rate Limiting

The benchmark automatically handles rate limiting:

- **Automatic Retry**: Waits 60 seconds and retries on rate limit errors
- **Max Retries**: 3 attempts per request
- **Centralized Logic**: All LLM calls use the same retry mechanism

Rate limit handling is built into `Experiments/llm_utils.py` and can be used by any strategy:

```python
from Experiments.llm_utils import send_request_with_retry, LLMRetryConfig

config = LLMRetryConfig(max_retries=3, retry_delay_seconds=60)
response = send_request_with_retry(llm_client, model_name, request, retry_config=config)
```

## Architecture

```
Experiments/
├── llm_utils.py              # Centralized LLM utilities with retry logic
├── benchmarks/
│   ├── __init__.py
│   ├── base_benchmark.py     # Base class with evaluation loop, LLM judge
│   ├── docfinqa.py           # DocFinQA benchmark implementation
│   ├── run_docfinqa.py       # CLI runner script
│   └── README.md             # This file
└── strategies/
    ├── base_strategy.py           # Base strategy class
    ├── strategy_full_compressed.py    # Full document strategy
    ├── strategy_rag_chunked.py       # RAG chunking strategy
    ├── strategy_full_with_tools.py   # Full doc + tools strategy
    └── strategy_outline_with_tools.py # Outline + tools strategy
```

## Adding New Benchmarks

1. Create a new benchmark class inheriting from `BaseBenchmark`
2. Implement required methods:
   - `load_data(split)`: Load dataset
   - `get_task_prompt()`: Return task-specific prompt
   - `evaluate_answer(expected, actual)`: Evaluate answer correctness
   - `get_document(example)`: Get document text for an example

```python
from Experiments.benchmarks.base_benchmark import BaseBenchmark

class MyBenchmark(BaseBenchmark):
    BENCHMARK_NAME = "my_benchmark"
    
    def get_task_prompt(self) -> str:
        return "Your task-specific instructions..."
    
    def load_data(self, split: str):
        # Load your dataset
        pass
    
    def get_document(self, example: dict) -> str:
        # Return document text
        return example.get('document', '')
    
    def evaluate_answer(self, expected: str, actual: str, example: dict = None) -> dict:
        # Return {"is_correct": bool, "exact_match": bool, ...}
        pass
```

## Troubleshooting

### Rate limit errors
- The benchmark automatically retries with 60 second delays
- If persistent, reduce `--max-examples` or wait longer between runs

### Context too long
- Reduce `--max-context-tokens` (default: 32000)
- Use `outline_with_tools` strategy for very long documents

### Dataset not loading
- Ensure `datasets` package is installed
- Check internet connection for HuggingFace download
- Cached data is stored in `~/.cache/huggingface/datasets/`

### Low accuracy
- Try `--llm-judge` for more lenient evaluation
- Check trajectories to understand model behavior
- Financial QA is challenging; model may need task-specific fine-tuning

## License

Internal use only.
