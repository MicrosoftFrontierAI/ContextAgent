"""
Run DocFinQA Benchmark

Script to run the DocFinQA benchmark on different strategies.
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from Experiments.benchmarks.docfinqa import DocFinQABenchmark
from Experiments.strategies.strategy_full_compressed import FullDocumentCompressedStrategy
from Experiments.strategies.strategy_rag_chunked import RAGStrategy
from Experiments.strategies.strategy_full_with_tools import FullDocumentWithToolsStrategy
from Experiments.strategies.strategy_outline_with_tools import OutlineWithToolsStrategy
from Experiments.strategies.base_strategy import StrategyConfig
from Experiments.llm_utils import send_request_with_retry, LLMRetryConfig
from Experiments.anthropic_adapter import is_anthropic_model

# Import LLM client
try:
    from Agents.substrate import LLMClient
    HAS_LLM = True
except ImportError:
    HAS_LLM = False
    print("Warning: LLMClient not available")


class TextDocumentStrategy:
    """
    Adapter to use strategies with raw text instead of files.
    DocFinQA provides documents as text, not files.
    """
    
    def __init__(self, base_strategy, max_context_tokens: int = 32000):
        self.base_strategy = base_strategy
        self.max_context_tokens = max_context_tokens
        self._document_text = None
        self._document_lines = None
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough estimate: ~4 characters per token"""
        return len(text) // 4
    
    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to approximately max_tokens"""
        # Rough estimate: 4 chars per token
        max_chars = max_tokens * 4
        if len(text) <= max_chars:
            return text
        
        # Truncate and add indicator
        truncated = text[:max_chars - 100]
        # Try to truncate at a sentence or paragraph boundary
        last_newline = truncated.rfind('\n')
        last_period = truncated.rfind('.')
        
        cut_point = max(last_newline, last_period)
        if cut_point > max_chars * 0.8:
            truncated = truncated[:cut_point + 1]
        
        return truncated + "\n\n[Document truncated due to length limits]"
    
    def load_document_text(self, text: str):
        """Load document from text instead of file"""
        self._document_text = text
        self._document_lines = text.split('\n')
        
        # Create a mock parser-like interface
        class TextParser:
            def __init__(self, text, lines):
                self._text = text
                self._lines = lines
                self._sections = self._create_sections()
            
            def _create_sections(self):
                """Create sections from text (every ~50 lines)"""
                from Experiments.document_parser import DocumentSection
                sections = []
                lines_per_section = 50
                
                for i in range(0, len(self._lines), lines_per_section):
                    chunk = self._lines[i:i + lines_per_section]
                    section_num = i // lines_per_section
                    
                    # Use first non-empty line as title
                    title = "Section"
                    for line in chunk:
                        if line.strip():
                            title = line.strip()[:80]
                            break
                    
                    sections.append(DocumentSection(
                        title=f"Section {section_num + 1}: {title}",
                        content='\n'.join(chunk),
                        level=1,
                        section_type="text",
                        metadata={"section_idx": section_num}
                    ))
                
                return sections
            
            def get_full_text(self) -> str:
                return self._text
            
            def get_outline(self):
                from Experiments.document_parser import DocumentOutline
                return DocumentOutline(
                    title="Document",
                    sections=[{
                        "id": str(i),
                        "title": s.title,
                        "level": s.level
                    } for i, s in enumerate(self._sections)],
                    total_words=len(self._text.split()),
                    total_pages=len(self._text) // 3000 + 1,
                    document_type="text"
                )
            
            def get_section(self, section_id: str):
                idx = int(section_id)
                if 0 <= idx < len(self._sections):
                    return self._sections[idx]
                raise ValueError(f"Section {section_id} not found")
            
            def search_content(self, query: str, max_results: int = 10):
                query_lower = query.lower()
                results = []
                
                for i, section in enumerate(self._sections):
                    if query_lower in section.content.lower():
                        pos = section.content.lower().find(query_lower)
                        start = max(0, pos - 100)
                        end = min(len(section.content), pos + len(query) + 100)
                        
                        results.append({
                            "section_id": str(i),
                            "section_title": section.title,
                            "snippet": f"...{section.content[start:end]}...",
                            "section_type": section.section_type
                        })
                        
                        if len(results) >= max_results:
                            break
                
                return results
            
            def get_chunks(self, chunk_size: int = 1000, overlap: int = 200):
                chunks = []
                start = 0
                chunk_id = 0
                
                while start < len(self._text):
                    end = start + chunk_size
                    chunk_text = self._text[start:end]
                    
                    if end < len(self._text):
                        last_period = chunk_text.rfind('.')
                        if last_period > chunk_size // 2:
                            chunk_text = chunk_text[:last_period + 1]
                            end = start + last_period + 1
                    
                    chunks.append({
                        "chunk_id": chunk_id,
                        "text": chunk_text,
                        "start_char": start,
                        "end_char": end
                    })
                    
                    chunk_id += 1
                    start = end - overlap
                
                return chunks
        
        self.base_strategy.parser = TextParser(text, self._document_lines)
        
        # For RAG strategy, create embeddings
        if isinstance(self.base_strategy, RAGStrategy):
            self.base_strategy._chunks = self.base_strategy.parser.get_chunks(
                chunk_size=self.base_strategy.config.extra_options.get('chunk_size', 1000),
                overlap=self.base_strategy.config.extra_options.get('chunk_overlap', 200)
            )
            for i, chunk in enumerate(self.base_strategy._chunks):
                chunk['embedding_id'] = i
    
    def prepare_for_query(self, query: str):
        """Prepare strategy for a query"""
        if hasattr(self.base_strategy, 'prepare_for_query'):
            self.base_strategy.prepare_for_query(query)
        elif isinstance(self.base_strategy, RAGStrategy):
            self.base_strategy.retrieve_chunks(query)
    
    def get_system_prompt(self) -> str:
        return self.base_strategy.get_system_prompt()
    
    def get_initial_context(self) -> str:
        """Get initial context with truncation to max_context_tokens"""
        context = self.base_strategy.get_initial_context()
        
        # Apply truncation if needed
        estimated_tokens = self._estimate_tokens(context)
        if estimated_tokens > self.max_context_tokens:
            context = self._truncate_to_tokens(context, self.max_context_tokens)
        
        return context
    
    def get_tools(self):
        return self.base_strategy.get_tools()
    
    def execute_tool(self, tool_name: str, arguments: dict) -> str:
        return self.base_strategy.execute_tool(tool_name, arguments)
    
    @property
    def STRATEGY_NAME(self):
        return self.base_strategy.STRATEGY_NAME
    
    @property
    def config(self):
        return self.base_strategy.config


# Retry configuration for all LLM calls
RETRY_CONFIG = LLMRetryConfig(max_retries=3, retry_delay_seconds=60, verbose=True)


def create_model_callable(llm_client, model_name: str = "dev-gpt-4o-2024-05-13-chat-completions"):
    """Create a model callable for the benchmark"""
    
    # Check if this is an Anthropic model (for logging purposes)
    use_anthropic = is_anthropic_model(model_name)
    
    def call_model(system_prompt: str, context: str, question: str, tools: list, strategy=None):
        """Call the LLM and handle tool calls. Returns answer and full trajectory.
        
        Note: Substrate API handles Anthropic format conversion internally,
        so we use OpenAI format for all models.
        """
        
        # Initialize trajectory tracking
        trajectory = {
            "system_prompt": system_prompt,
            "initial_context_length": len(context),
            "question": question,
            "tools_available": [t.get('function', {}).get('name', '') for t in (tools or [])],
            "turns": [],
            "final_answer": None,
            "total_tool_calls": 0,
            "model": model_name,
            "is_anthropic": use_anthropic
        }
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{context}\n\nQuestion: {question}"}
        ]
        
        # Build request - using OpenAI format for all models
        # Substrate API handles Anthropic conversion internally
        request = {
            "messages": messages,
            "max_tokens": 4096 if use_anthropic else 2048,  # Anthropic models may need more tokens
            "temperature": 0.0
        }
        
        if tools:
            request["tools"] = tools
        
        tool_call_count = 0
        max_tool_calls = 20  # Increased limit for complex documents
        max_turns = 15  # Maximum conversation turns
        turn_count = 0
        last_content = None
        total_input_tokens = 0
        total_output_tokens = 0
        
        while tool_call_count < max_tool_calls and turn_count < max_turns:
            turn_count += 1
            turn_data = {"turn": turn_count, "tool_calls": []}
            
            response = send_request_with_retry(llm_client, model_name, request, retry_config=RETRY_CONFIG)
            
            # Substrate API returns OpenAI-compatible format for all models
            if not response or 'choices' not in response:
                trajectory["error"] = f"No response from model. Raw: {str(response)[:200] if response else 'None'}"
                return {
                    "answer": "Error: No response", 
                    "tool_calls": tool_call_count,
                    "trajectory": trajectory
                }
            
            # Track token usage
            usage = response.get('usage', {})
            total_input_tokens += usage.get('prompt_tokens', 0)
            total_output_tokens += usage.get('completion_tokens', 0)
            
            choice = response['choices'][0]
            message = choice.get('message', {})
            
            # Save content in case we need it later
            if message.get('content'):
                last_content = message.get('content')
                turn_data["assistant_content"] = message.get('content')
            
            # Check for tool calls
            tool_calls = message.get('tool_calls', [])
            
            if not tool_calls:
                # No more tool calls, return answer
                turn_data["final_response"] = True
                trajectory["turns"].append(turn_data)
                trajectory["final_answer"] = message.get('content', '')
                trajectory["total_tool_calls"] = tool_call_count
                trajectory["total_input_tokens"] = total_input_tokens
                trajectory["total_output_tokens"] = total_output_tokens
                
                return {
                    "answer": message.get('content', ''),
                    "tool_calls": tool_call_count,
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "trajectory": trajectory
                }
            
            # Execute tool calls
            messages.append(message)
            
            for tool_call in tool_calls:
                tool_name = tool_call['function']['name']
                try:
                    args = json.loads(tool_call['function']['arguments'])
                except json.JSONDecodeError:
                    args = {}
                
                # Execute tool
                if strategy and hasattr(strategy, 'execute_tool'):
                    result = strategy.execute_tool(tool_name, args)
                else:
                    result = f"Tool {tool_name} not available"
                
                # Track tool call in trajectory
                tool_call_data = {
                    "tool_name": tool_name,
                    "arguments": args,
                    "result": result[:500] + "..." if len(result) > 500 else result,  # Truncate for storage
                    "result_length": len(result)
                }
                turn_data["tool_calls"].append(tool_call_data)
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call['id'],
                    "content": result
                })
                
                tool_call_count += 1
            
            trajectory["turns"].append(turn_data)
            
            # Update request messages - Substrate uses OpenAI format for all models
            request["messages"] = messages
        
        # Max tool calls or turns reached - try to get final answer
        final_turn = {"turn": turn_count + 1, "forced_final": True}
        
        messages.append({
            "role": "user", 
            "content": "Please provide your final answer now based on the information gathered."
        })
        
        # Update request - Substrate uses OpenAI format for all models
        request["messages"] = messages
        
        # Remove tools to force a text response
        if "tools" in request:
            del request["tools"]
        
        response = send_request_with_retry(llm_client, model_name, request, retry_config=RETRY_CONFIG)
        
        # Substrate API returns OpenAI-compatible format for all models
        if response and 'choices' in response:
            usage = response.get('usage', {})
            total_input_tokens += usage.get('prompt_tokens', 0)
            total_output_tokens += usage.get('completion_tokens', 0)
            
            final_answer = response['choices'][0].get('message', {}).get('content', '')
            final_turn["assistant_content"] = final_answer
            trajectory["turns"].append(final_turn)
            trajectory["final_answer"] = final_answer
            trajectory["total_tool_calls"] = tool_call_count
            trajectory["total_input_tokens"] = total_input_tokens
            trajectory["total_output_tokens"] = total_output_tokens
            
            if final_answer:
                return {
                    "answer": final_answer,
                    "tool_calls": tool_call_count,
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "trajectory": trajectory
                }
        
        # Fall back to last content if available
        trajectory["final_answer"] = last_content or "Could not determine answer"
        trajectory["total_tool_calls"] = tool_call_count
        
        return {
            "answer": last_content or "Could not determine answer",
            "tool_calls": tool_call_count,
            "trajectory": trajectory
        }
    
    return call_model


def create_strategy(strategy_name: str, max_context_tokens: int = 32000, extra_options: dict = None):
    """Create a strategy by name with configurable max context tokens"""
    strategies = {
        'full_compressed': FullDocumentCompressedStrategy,
        'rag_chunked': RAGStrategy,
        'full_with_tools': FullDocumentWithToolsStrategy,
        'outline_with_tools': OutlineWithToolsStrategy
    }
    
    if strategy_name not in strategies:
        raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(strategies.keys())}")
    
    # Build extra_options dict for the strategy
    strategy_extra_options = extra_options or {}
    
    config = StrategyConfig(
        name=strategy_name,
        description=f"{strategy_name} strategy",
        max_context_tokens=max_context_tokens,
        extra_options=strategy_extra_options
    )
    
    base_strategy = strategies[strategy_name](config)
    return TextDocumentStrategy(base_strategy, max_context_tokens=max_context_tokens)


def main():
    parser = argparse.ArgumentParser(description="Run DocFinQA benchmark")
    parser.add_argument("--strategy", type=str, default="full_with_tools",
                       choices=['full_compressed', 'rag_chunked', 'full_with_tools', 'outline_with_tools'],
                       help="Strategy to use")
    parser.add_argument("--max-examples", type=int, default=10,
                       help="Maximum examples to evaluate")
    parser.add_argument("--max-context-tokens", type=int, default=32000,
                       help="Maximum context tokens to use (default: 32000)")
    parser.add_argument("--split", type=str, default="test",
                       help="Data split to use")
    parser.add_argument("--model", type=str, default="dev-gpt-4o-2024-05-13-chat-completions",
                       help="Model to use")
    parser.add_argument("--output-dir", type=str, default="./benchmark_results",
                       help="Output directory for results")
    parser.add_argument("--tools-mode", action="store_true",
                       help="Enable tools mode for RAG strategy")
    parser.add_argument("--no-context-upfront", action="store_true",
                       help="No context upfront for outline strategy")
    parser.add_argument("--llm-judge", action="store_true",
                       help="Use LLM to judge answer correctness instead of exact match")
    parser.add_argument("--judge-model", type=str, default="dev-gpt-4o-mini-2024-07-18-chat-completions",
                       help="Model to use for LLM judging (default: gpt-4o-mini)")
    
    args = parser.parse_args()
    
    if not HAS_LLM:
        print("Error: LLMClient not available")
        return
    
    print(f"=" * 60)
    print(f"DocFinQA Benchmark")
    print(f"Strategy: {args.strategy}")
    print(f"Model: {args.model}")
    print(f"Max Examples: {args.max_examples}")
    print(f"Max Context Tokens: {args.max_context_tokens}")
    if args.llm_judge:
        print(f"LLM Judge: {args.judge_model}")
    print(f"=" * 60)
    
    # Create benchmark with model and context settings
    benchmark = DocFinQABenchmark(
        max_examples=args.max_examples,
        model_name=args.model,
        max_context_tokens=args.max_context_tokens,
        use_huggingface=True,
        use_llm_judge=args.llm_judge,
        judge_model=args.judge_model
    )
    
    # Create strategy with options - pass max_context_tokens to strategy
    extra_options = {
        'max_context_tokens': args.max_context_tokens
    }
    if args.strategy == 'rag_chunked' and args.tools_mode:
        extra_options['tools_mode'] = True
    if args.strategy == 'outline_with_tools' and args.no_context_upfront:
        extra_options['no_context_upfront'] = True
    
    strategy = create_strategy(
        args.strategy,
        max_context_tokens=args.max_context_tokens,
        extra_options=extra_options
    )
    
    # Create LLM client and model callable
    llm_client = LLMClient(use_dev_capacity=True)
    model_callable = create_model_callable(llm_client, args.model)
    
    # Run evaluation
    summary = benchmark.run_evaluation(
        strategy=strategy,
        model_callable=model_callable,
        split=args.split,
        verbose=True,
        save_results=True,
        output_dir=args.output_dir
    )
    
    print(f"\n{'=' * 60}")
    print("FINAL RESULTS")
    print(f"{'=' * 60}")
    print(f"Accuracy: {summary.accuracy:.2%}")
    print(f"Exact Match: {summary.exact_match_rate:.2%}")
    print(f"Numeric Match: {summary.numeric_match_rate:.2%}")
    print(f"Avg Latency: {summary.avg_latency_ms:.0f}ms")
    print(f"Avg Tool Calls: {summary.avg_tool_calls:.1f}")
    print(f"Total Time: {summary.run_duration_seconds:.1f}s")


if __name__ == "__main__":
    main()
