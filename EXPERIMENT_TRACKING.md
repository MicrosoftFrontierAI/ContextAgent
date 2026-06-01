# Experiment Tracking - DocFinQA Benchmark

## Overview
This file tracks all experiment configurations that need to be run and their status.

**Benchmark**: DocFinQA (922 test examples)

---

## ⚠️ Evaluation Fix 

1. **Judge model issue**: `gpt-4o-mini` was not available on Substrate, so LLM judge was silently failing
2. **Number extraction bug**: Commas in numbers (e.g., `4,612`) were parsed incorrectly
3. **First vs Last number**: Was using first number from model answer instead of last (final answer)

**Fixes applied**:
- Changed judge model to `gpt-4o` (available on Substrate)
- Fixed comma handling in number extraction
- Now uses LAST number from model answer for matching

**All previous results need to be re-run with fixed evaluation.**

---

## Models Available

| Model Shortcut | Full Name | Status |
|----------------|-----------|--------|
| gpt-4o | dev-gpt-4o-2024-05-13-chat-completions | ✅ Working |
| gpt-4o-mini | dev-gpt-4o-mini-2024-07-18-chat-completions | ❌ Not available on Substrate |
| gpt-41-longco | dev-gpt-41-longco-2025-04-14 | ✅ Working |
| gpt-5 | dev-gpt-5-chat-jj | ✅ Working |
| claude-opus | dev-anthropic-claude-opus-4-1 | ✅ Working |
| claude-sonnet | dev-anthropic-claude-sonnet-4-5 | ✅ Working |
| claude-haiku | dev-anthropic-claude-haiku-4-5 | ✅ Working |
| gpt-4-turbo | dev-gpt-4-turbo-chat-completions | ❌ Not available on Substrate |

**Working Models**: 6
**Failed Models**: 2 (gpt-4o-mini, gpt-4-turbo)

---

## Strategies & Ablations

### 1. full_compressed
- **Description**: Full document text without tools
- **Ablations**:
  - [ ] baseline - Default configuration

### 2. rag_chunked
- **Description**: RAG with semantic chunking
- **Ablations**:
  - [ ] baseline - Default RAG
  - [ ] with_tools - Adds tools_mode=True

### 3. full_with_tools
- **Description**: Full document with line-based tools
- **Ablations**:
  - [ ] baseline - All tools enabled

### 4. outline_with_tools
- **Description**: Outline overview with section tools
- **Ablations**:
  - [ ] context_upfront - no_context_upfront=False (outline in initial context)
  - [ ] no_context_upfront - no_context_upfront=True (must request outline via tool)

---

## Experiment Matrix - V2 (Fixed Evaluation)

### Pending Runs (Need to re-run ALL with fixed evaluation)

#### full_compressed baseline (6 runs) ✅ COMPLETED
| Model | Strategy | Ablation | Accuracy | Numeric | Latency | Status |
|-------|----------|----------|----------|---------|---------|--------|
| claude-haiku | full_compressed | baseline | 22.0% | 12.0% | 3,196ms | ✅ Done |
| gpt-4o | full_compressed | baseline | 20.0% | 6.0% | 2,259ms | ✅ Done |
| claude-opus | full_compressed | baseline | 20.0% | 14.0% | 8,285ms | ✅ Done |
| claude-sonnet | full_compressed | baseline | 18.0% | 16.0% | 7,041ms | ✅ Done |
| gpt-5 | full_compressed | baseline | 18.0% | 4.0% | 1,619ms | ✅ Done |
| gpt-41-longco | full_compressed | baseline | 16.0% | 4.0% | 1,634ms | ✅ Done |

#### rag_chunked baseline (6 runs) ✅ COMPLETED
| Model | Strategy | Ablation | Accuracy | Numeric | Latency | Status |
|-------|----------|----------|----------|---------|---------|--------|
| gpt-5 | rag_chunked | baseline | 6.0% | 2.0% | 1,115ms | ✅ Done |
| gpt-4o | rag_chunked | baseline | 4.0% | 2.0% | 1,003ms | ✅ Done |
| gpt-41-longco | rag_chunked | baseline | 4.0% | 2.0% | 1,573ms | ✅ Done |
| claude-opus | rag_chunked | baseline | 4.0% | 2.0% | 6,059ms | ✅ Done |
| claude-sonnet | rag_chunked | baseline | 2.0% | 2.0% | 5,686ms | ✅ Done |
| claude-haiku | rag_chunked | baseline | 2.0% | 2.0% | 2,547ms | ✅ Done |

#### rag_chunked with_tools (6 runs) ✅ COMPLETED
| Model | Strategy | Ablation | Accuracy | Numeric | Latency | ToolCalls | Status |
|-------|----------|----------|----------|---------|---------|-----------|--------|
| claude-sonnet | rag_chunked | with_tools | 46.0% | 36.0% | 47,858ms | 12.62 | ✅ Done |
| claude-opus | rag_chunked | with_tools | 40.0% | 32.0% | 52,227ms | 10.28 | ✅ Done |
| gpt-4o | rag_chunked | with_tools | 28.0% | 8.0% | 12,680ms | 9.76 | ✅ Done |
| claude-haiku | rag_chunked | with_tools | 22.0% | 20.0% | 27,034ms | 16.44 | ✅ Done |
| gpt-41-longco | rag_chunked | with_tools | 18.0% | 4.0% | 14,255ms | 8.22 | ✅ Done |
| gpt-5 | rag_chunked | with_tools | 16.0% | 8.0% | 7,502ms | 6.24 | ✅ Done |

#### full_with_tools baseline (6 runs) ✅ COMPLETED
| Model | Strategy | Ablation | Accuracy | Numeric | Latency | ToolCalls | Status |
|-------|----------|----------|----------|---------|---------|-----------|--------|
| claude-opus | full_with_tools | baseline | 40.0% | 30.0% | 48,741ms | 10.32 | ✅ Done |
| claude-sonnet | full_with_tools | baseline | 30.0% | 22.0% | 51,538ms | 11.20 | ✅ Done |
| gpt-4o | full_with_tools | baseline | 26.0% | 4.0% | 18,166ms | 10.68 | ✅ Done |
| claude-haiku | full_with_tools | baseline | 26.0% | 20.0% | 30,153ms | 13.04 | ✅ Done |
| gpt-41-longco | full_with_tools | baseline | 22.0% | 6.0% | 19,935ms | 11.72 | ✅ Done |
| gpt-5 | full_with_tools | baseline | 18.0% | 4.0% | 7,395ms | 4.70 | ✅ Done |

#### outline_with_tools context_upfront (6 runs) ✅ COMPLETED
| Model | Strategy | Ablation | Accuracy | Numeric | Latency | ToolCalls | Status |
|-------|----------|----------|----------|---------|---------|-----------|--------|
| claude-sonnet | outline_with_tools | context_upfront | 42.0% | 38.0% | 46,073ms | 12.86 | ✅ Done |
| claude-opus | outline_with_tools | context_upfront | 30.0% | 20.0% | 49,109ms | 11.18 | ✅ Done |
| gpt-41-longco | outline_with_tools | context_upfront | 28.0% | 6.0% | 17,789ms | 11.52 | ✅ Done |
| gpt-4o | outline_with_tools | context_upfront | 20.0% | 4.0% | 12,780ms | 10.16 | ✅ Done |
| claude-haiku | outline_with_tools | context_upfront | 20.0% | 18.0% | 26,071ms | 13.96 | ✅ Done |
| gpt-5 | outline_with_tools | context_upfront | 14.0% | 2.0% | 8,586ms | 7.54 | ✅ Done |

#### outline_with_tools no_context_upfront (6 runs) ✅ COMPLETED
| Model | Strategy | Ablation | Accuracy | Numeric | Latency | ToolCalls | Status |
|-------|----------|----------|----------|---------|---------|-----------|--------|
| claude-opus | outline_with_tools | no_context_upfront | 42.0% | 36.0% | 51,203ms | 11.34 | ✅ Done |
| claude-sonnet | outline_with_tools | no_context_upfront | 40.0% | 34.0% | 54,868ms | 12.32 | ✅ Done |
| claude-haiku | outline_with_tools | no_context_upfront | 32.0% | 28.0% | 28,631ms | 13.10 | ✅ Done |
| gpt-41-longco | outline_with_tools | no_context_upfront | 26.0% | 10.0% | 17,282ms | 12.28 | ✅ Done |
| gpt-5 | outline_with_tools | no_context_upfront | 26.0% | 8.0% | 12,517ms | 10.32 | ✅ Done |
| gpt-4o | outline_with_tools | no_context_upfront | 22.0% | 2.0% | 14,639ms | 12.50 | ✅ Done |

**Total Completed**: 36/36 experiment runs ✅ ALL DONE!

---

## Commands to Run All Experiments (V2 - Fixed Evaluation)

### Run ALL strategies on all models (comprehensive)
```powershell
python c:\Users\singhmukul\Documents\ContextAgent\Experiments\benchmarks\run_batch_experiments.py `
  --max-examples 50 `
  --strategies full_compressed rag_chunked full_with_tools outline_with_tools `
  --models gpt-4o gpt-41-longco gpt-5 claude-opus claude-sonnet claude-haiku `
  --output-dir c:\Users\singhmukul\Documents\ContextAgent\results\v2_fixed_eval
```

### Or run individually:

#### 1. full_compressed
```powershell
python c:\Users\singhmukul\Documents\ContextAgent\Experiments\benchmarks\run_batch_experiments.py `
  --max-examples 50 --strategies full_compressed `
  --models gpt-4o gpt-41-longco gpt-5 claude-opus claude-sonnet claude-haiku `
  --output-dir c:\Users\singhmukul\Documents\ContextAgent\results\v2_fixed_eval
```

#### 2. rag_chunked
```powershell
python c:\Users\singhmukul\Documents\ContextAgent\Experiments\benchmarks\run_batch_experiments.py `
  --max-examples 50 --strategies rag_chunked `
  --models gpt-4o gpt-41-longco gpt-5 claude-opus claude-sonnet claude-haiku `
  --output-dir c:\Users\singhmukul\Documents\ContextAgent\results\v2_fixed_eval
```

#### 3. full_with_tools
```powershell
python c:\Users\singhmukul\Documents\ContextAgent\Experiments\benchmarks\run_batch_experiments.py `
  --max-examples 50 --strategies full_with_tools `
  --models gpt-4o gpt-41-longco gpt-5 claude-opus claude-sonnet claude-haiku `
  --output-dir c:\Users\singhmukul\Documents\ContextAgent\results\v2_fixed_eval
```

#### 4. outline_with_tools
```powershell
python c:\Users\singhmukul\Documents\ContextAgent\Experiments\benchmarks\run_batch_experiments.py `
  --max-examples 50 --strategies outline_with_tools `
  --models gpt-4o gpt-41-longco gpt-5 claude-opus claude-sonnet claude-haiku `
  --output-dir c:\Users\singhmukul\Documents\ContextAgent\results\v2_fixed_eval
```

---

## Notes
- **Judge Model**: `gpt-4o` (changed from gpt-4o-mini which was unavailable)
- **Evaluation**: Fixed number extraction (commas, last number)
- Results saved to `results\`
- Use `show_all_results.py` to view formatted results

---

## Previous Results (V1 - Buggy Evaluation) - For Reference Only

⚠️ **These results are unreliable due to evaluation bugs**

| Strategy | Best Model (old) | Accuracy (old) |
|----------|-----------------|----------------|
| full_compressed | gpt-5 | 18.0% |
| rag_chunked_with_tools | claude-sonnet | 28.0% |
| outline_with_tools | claude-sonnet | 24.0% |
