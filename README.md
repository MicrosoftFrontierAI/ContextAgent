# ContextAgent: Agentic Context Strategies for Multi-Format Document QA

This repository contains the code, experiments, and paper artifacts for our work on document question answering with tool-augmented LLMs across Word, Excel, and PowerPoint documents. Accepted in the ACL Industry Track.

## What this project studies

We compare passive and agentic ways to provide context to LLMs on financial-document benchmarks:

- Full Compressed (full document, no tools)
- RAG Chunked (retrieval only)
- Full + Tools (full context plus tool use)
- Outline + Tools (structure-first, tool-driven exploration)

Paper and code show that tool-augmented strategies substantially improve performance, especially for long-document numerical reasoning.

## Key findings (from paper)

- RAG + Tools strongly outperforms RAG-only on DocFinQA (46% vs 6%).
- Tool gains are consistent across formats (Word, Excel, PowerPoint).
- Claude Sonnet 4.5 is the strongest model in reported runs.
- No-context-upfront with tools can match or exceed upfront-context setups.

See [paper/paper.tex](paper/paper.tex) for full methodology and results.

## Repo layout

- [Experiments](Experiments): experiment framework, strategies, benchmark runners
- [Agents](Agents): Substrate LLM client and agent logic
- [results](results): result analysis scripts and outputs
- [paper](paper): ACL paper source

## Quick start

1. Install dependencies (minimum):

```bash
pip install -r requirements.txt
```

2. Configure credentials in [.env](.env)

3. Run benchmark experiments (example):

```bash
python Experiments/benchmarks/run_batch_experiments.py --max-examples 50 --strategies full_compressed rag_chunked full_with_tools outline_with_tools --models gpt-4o gpt-41-longco gpt-5 claude-opus claude-sonnet claude-haiku --output-dir results/v2_fixed_eval
```

4. Run generic experiment entrypoint (single document mode):

```bash
python Experiments/run_experiments.py path/to/document.xlsx --ablation basic
```

## Poster

- PDF: [Poster (ACL Industry Track)](Resources/Poster.pdf)

<object data="Resources/Poster.pdf" type="application/pdf" width="100%" height="700">
	<p>Poster preview is not supported in this markdown viewer. Open the PDF here: <a href="Resources/Poster.pdf">Resources/Poster.pdf</a>.</p>
</object>

