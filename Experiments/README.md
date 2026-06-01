# Context Representation Experiments

Experimental framework for testing different ways of representing document context to Large Language Models (LLMs).

## Overview

This framework compares 4 main strategies for providing document context to an LLM:

1. **Full Document Compressed** (`strategy_full_compressed.py`)
   - Provides the entire document in the context
   - Compresses/summarizes if exceeds token limit
   - No tools required

2. **RAG Chunked** (`strategy_rag_chunked.py`)
   - Splits document into overlapping chunks
   - Creates embeddings and retrieves relevant chunks on query
   - Scales to very large documents

3. **Full Document with Tools** (`strategy_full_with_tools.py`)
   - Provides full document (or compressed) in context
   - Adds search and read tools for verification
   - Best of both worlds approach

4. **Outline with Tools** (`strategy_outline_with_tools.py`)
   - Provides only document structure/outline
   - Model must use tools to access any content
   - Maximum scalability, minimum upfront context

## Ablation Studies

The framework supports systematic ablation studies:

- **Summary Ablation**: Test with/without initial document summary
- **Tool Ablation**: Test with/without basic read tool
- **Chunk Size Ablation**: Test different RAG chunk sizes
- **Top-K Ablation**: Test different numbers of retrieved chunks
- **Context Length Ablation**: Test at different context window limits

## Installation

```bash
# Install required dependencies
pip install pandas openpyxl python-docx python-pptx numpy
```

## Usage

### Quick Comparison

```bash
# Compare all strategies on a single query
python run_experiments.py document.xlsx --query "What is the total revenue?"
```

### Full Ablation Study

```bash
# Run all combinations of strategies and ablations
python run_experiments.py document.xlsx --ablation full -o results.json
```

### RAG-Specific Ablation

```bash
# Test different chunk sizes and top-k values
python run_experiments.py document.xlsx --ablation rag -q "Summarize the document"
```

### Analyze Results

```bash
# Generate analysis report from saved results
python run_experiments.py --analyze results.json --csv results.csv
```

### Python API

```python
from Experiments.experiment_runner import ExperimentRunner, ExperimentConfig

# Create runner
runner = ExperimentRunner()
runner.load_document("path/to/document.xlsx")

# Run single experiment
result = runner.run_experiment(
    strategy_name="full_compressed",
    query="What is the total revenue?",
    config=ExperimentConfig(
        name="test_experiment",
        include_initial_summary=True,
        include_basic_read_tool=False
    )
)

# Run ablation study
results = runner.run_ablation_study(
    query="Summarize the key findings",
    strategies=["full_compressed", "rag_chunked"]
)

# Save and analyze
runner.save_results("results.json")
print(runner.get_comparison_summary())
```

## Supported Document Types

- **Excel** (`.xlsx`, `.xls`): Full support with sheet-level tools
- **Word** (`.docx`): Full support with section-level tools
- **PowerPoint** (`.pptx`): Full support with slide-level tools

## Directory Structure

```
Experiments/
├── __init__.py
├── document_parser.py       # Document parsing utilities
├── experiment_runner.py     # Main experiment orchestrator
├── ablation_configs.py      # Pre-defined ablation configurations
├── evaluation.py            # Metrics and analysis utilities
├── run_experiments.py       # CLI entry point
├── strategies/
│   ├── __init__.py
│   ├── base_strategy.py     # Base class for strategies
│   ├── strategy_full_compressed.py
│   ├── strategy_rag_chunked.py
│   ├── strategy_full_with_tools.py
│   └── strategy_outline_with_tools.py
└── README.md
```

## Metrics Collected

- **Response Time**: Total time from query to response
- **Tool Calls**: Number of tool invocations
- **Token Usage**: Estimated input/output tokens
- **Success Rate**: Whether the query was answered successfully
- **Quality Scores**: Relevance, completeness, accuracy, coherence (optional LLM-as-judge)

## Configuration

See `ablation_configs.py` for pre-defined configurations:

- `BASIC_STRATEGY_COMPARISON`: Compare all strategies without ablations
- `SUMMARY_ABLATION`: Test impact of initial summary
- `TOOL_ABLATION`: Test impact of basic read tool
- `RAG_CHUNK_ABLATION`: Test chunk sizes (250-4000)
- `RAG_TOPK_ABLATION`: Test top-k values (3-30)
- `CONTEXT_LENGTH_ABLATION`: Test context limits (4k-128k)

## Extending

### Add a New Strategy

1. Create a new file in `strategies/` inheriting from `BaseContextStrategy`
2. Implement required methods: `get_system_prompt()`, `get_initial_context()`, `get_tools()`, `execute_tool()`
3. Add to `ExperimentRunner.STRATEGIES` dictionary

### Add New Document Type

1. Create a new parser class in `document_parser.py` inheriting from `BaseDocumentParser`
2. Implement required methods: `get_full_text()`, `get_outline()`, `get_section()`, `search_content()`, `get_chunks()`
3. Add to the `get_parser()` factory function

## Notes

- This framework uses the Substrate LLM API (see `Agents/substrate.py`)
- Rate limiting is handled automatically with retries
- Results are saved in JSON format for easy analysis
- CSV export available for spreadsheet analysis
