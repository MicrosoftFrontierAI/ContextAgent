"""
Experiment Runner

Main orchestrator for running context representation experiments.
Handles:
- Loading documents
- Running strategies
- Executing model queries
- Collecting metrics
- Comparing results
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, asdict, field

# Add parent dir for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Agents.substrate import LLMClient

from Experiments.strategies.base_strategy import BaseContextStrategy, StrategyConfig
from Experiments.strategies.strategy_full_compressed import FullDocumentCompressedStrategy
from Experiments.strategies.strategy_rag_chunked import RAGStrategy
from Experiments.strategies.strategy_full_with_tools import FullDocumentWithToolsStrategy
from Experiments.strategies.strategy_outline_with_tools import OutlineWithToolsStrategy


@dataclass
class ExperimentConfig:
    """Configuration for an experiment run"""
    name: str
    description: str
    
    # Model settings
    model_name: str = "dev-gpt-4o-2024-05-13-chat-completions"
    max_tokens: int = 4096
    temperature: float = 0.0
    
    # Experiment settings
    max_tool_iterations: int = 20
    timeout_seconds: int = 300
    
    # Ablation flags
    include_initial_summary: bool = False
    include_basic_read_tool: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass  
class ExperimentResult:
    """Results from a single experiment run"""
    experiment_name: str
    strategy_name: str
    document_path: str
    query: str
    
    # Response
    response: str
    success: bool
    
    # Metrics
    total_time_seconds: float
    num_tool_calls: int
    input_tokens_estimate: int
    output_tokens_estimate: int
    
    # Detailed metrics
    tool_call_log: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None
    
    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    config: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperimentRunner:
    """
    Runs experiments comparing different context representation strategies.
    
    Usage:
        runner = ExperimentRunner()
        runner.load_document("path/to/document.xlsx")
        
        results = runner.run_experiment(
            strategy_name="full_compressed",
            query="What is the total revenue?",
            config=ExperimentConfig(name="test1")
        )
    """
    
    STRATEGIES = {
        "full_compressed": FullDocumentCompressedStrategy,
        "rag_chunked": RAGStrategy,
        "full_with_tools": FullDocumentWithToolsStrategy,
        "outline_with_tools": OutlineWithToolsStrategy
    }
    
    def __init__(self, use_dev_capacity: bool = True):
        self.client = LLMClient(use_dev_capacity=use_dev_capacity)
        self.document_path: Optional[str] = None
        self.strategies: Dict[str, BaseContextStrategy] = {}
        self.results: List[ExperimentResult] = []
    
    def load_document(self, file_path: str):
        """Load a document for experiments"""
        self.document_path = file_path
        self.strategies = {}  # Reset strategies
        print(f"📄 Loaded document: {file_path}")
    
    def get_strategy(
        self, 
        strategy_name: str, 
        include_summary: bool = False,
        include_read_tool: bool = False
    ) -> BaseContextStrategy:
        """Get or create a strategy instance"""
        
        cache_key = f"{strategy_name}_{include_summary}_{include_read_tool}"
        
        if cache_key not in self.strategies:
            if strategy_name not in self.STRATEGIES:
                raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(self.STRATEGIES.keys())}")
            
            strategy_class = self.STRATEGIES[strategy_name]
            config = StrategyConfig(
                name=strategy_name,
                description=f"Strategy: {strategy_name}",
                include_initial_summary=include_summary,
                include_read_tool=include_read_tool
            )
            
            strategy = strategy_class(config)
            strategy.load_document(self.document_path)
            
            # For RAG strategy, create embeddings
            if isinstance(strategy, RAGStrategy):
                strategy.create_embeddings()
            
            self.strategies[cache_key] = strategy
        
        return self.strategies[cache_key]
    
    def run_experiment(
        self,
        strategy_name: str,
        query: str,
        config: ExperimentConfig = None
    ) -> ExperimentResult:
        """Run a single experiment with a given strategy and query"""
        
        if self.document_path is None:
            raise ValueError("No document loaded. Call load_document() first.")
        
        if config is None:
            config = ExperimentConfig(name="default")
        
        print(f"\n{'='*60}")
        print(f"🧪 Running experiment: {config.name}")
        print(f"📊 Strategy: {strategy_name}")
        print(f"❓ Query: {query[:100]}...")
        print(f"{'='*60}")
        
        start_time = time.time()
        tool_call_log = []
        
        try:
            # Get strategy
            strategy = self.get_strategy(
                strategy_name,
                include_summary=config.include_initial_summary,
                include_read_tool=config.include_basic_read_tool
            )
            
            # Prepare context
            context = strategy.prepare_for_query(query)
            
            # Build messages
            messages = [
                {"role": "system", "content": context["system_prompt"]}
            ]
            
            # Add summary if included
            if context.get("summary"):
                messages.append({
                    "role": "user",
                    "content": f"Document Summary:\n{context['summary']}"
                })
                messages.append({
                    "role": "assistant", 
                    "content": "I have the document summary. What would you like to know?"
                })
            
            # Add initial context
            messages.append({
                "role": "user",
                "content": f"{context['initial_context']}\n\nQuestion: {query}"
            })
            
            # Get tools
            tools = context.get("tools", [])
            
            # Run conversation loop
            iteration = 0
            response_text = ""
            
            while iteration < config.max_tool_iterations:
                iteration += 1
                print(f"  🔄 Iteration {iteration}")
                
                # Build request
                request = {
                    "messages": messages,
                    "max_tokens": config.max_tokens,
                    "temperature": config.temperature
                }
                
                if tools:
                    request["tools"] = tools
                    request["tool_choice"] = "auto"
                
                # Send request
                response = self.client.send_request(
                    model_name=config.model_name,
                    request=request,
                    endpoint="chat"
                )
                
                if not response or 'choices' not in response:
                    raise ValueError(f"Invalid response: {response}")
                
                choice = response['choices'][0]
                message = choice['message']
                finish_reason = choice.get('finish_reason', '')
                
                # Handle tool calls
                if message.get('tool_calls'):
                    tool_calls = message['tool_calls']
                    print(f"  📞 {len(tool_calls)} tool call(s)")
                    
                    # Add assistant message
                    messages.append(message)
                    
                    # Execute tools
                    for tool_call in tool_calls:
                        tool_name = tool_call['function']['name']
                        try:
                            arguments = json.loads(tool_call['function']['arguments'])
                        except:
                            arguments = {}
                        
                        print(f"    🔧 {tool_name}: {str(arguments)[:50]}...")
                        
                        # Execute tool
                        tool_start = time.time()
                        result = strategy.execute_tool(tool_name, arguments)
                        tool_time = time.time() - tool_start
                        
                        # Log tool call
                        tool_call_log.append({
                            "iteration": iteration,
                            "tool_name": tool_name,
                            "arguments": arguments,
                            "result_length": len(result),
                            "time_seconds": tool_time
                        })
                        
                        # Add tool result to messages
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call['id'],
                            "content": result
                        })
                    
                    continue  # Continue conversation
                
                # No tool calls - we have a response
                response_text = message.get('content', '')
                print(f"  ✅ Got response ({len(response_text)} chars)")
                break
            
            # Calculate metrics
            total_time = time.time() - start_time
            
            # Estimate tokens (rough)
            input_text = json.dumps(messages)
            input_tokens = len(input_text) // 4
            output_tokens = len(response_text) // 4
            
            result = ExperimentResult(
                experiment_name=config.name,
                strategy_name=strategy_name,
                document_path=self.document_path,
                query=query,
                response=response_text,
                success=True,
                total_time_seconds=total_time,
                num_tool_calls=len(tool_call_log),
                input_tokens_estimate=input_tokens,
                output_tokens_estimate=output_tokens,
                tool_call_log=tool_call_log,
                config=config.to_dict()
            )
            
        except Exception as e:
            total_time = time.time() - start_time
            print(f"  ❌ Error: {e}")
            
            result = ExperimentResult(
                experiment_name=config.name,
                strategy_name=strategy_name,
                document_path=self.document_path,
                query=query,
                response="",
                success=False,
                total_time_seconds=total_time,
                num_tool_calls=len(tool_call_log),
                input_tokens_estimate=0,
                output_tokens_estimate=0,
                tool_call_log=tool_call_log,
                error_message=str(e),
                config=config.to_dict()
            )
        
        self.results.append(result)
        return result
    
    def run_ablation_study(
        self,
        query: str,
        strategies: List[str] = None,
        base_config: ExperimentConfig = None
    ) -> List[ExperimentResult]:
        """
        Run ablation study across strategies and configurations.
        
        Tests each strategy with combinations of:
        - With/without initial summary
        - With/without basic read tool (where applicable)
        """
        
        if strategies is None:
            strategies = list(self.STRATEGIES.keys())
        
        if base_config is None:
            base_config = ExperimentConfig(name="ablation")
        
        results = []
        ablation_configs = [
            {"summary": False, "read_tool": False, "suffix": "base"},
            {"summary": True, "read_tool": False, "suffix": "with_summary"},
            {"summary": False, "read_tool": True, "suffix": "with_read_tool"},
            {"summary": True, "read_tool": True, "suffix": "full_ablation"},
        ]
        
        for strategy_name in strategies:
            for ablation in ablation_configs:
                config = ExperimentConfig(
                    name=f"{base_config.name}_{strategy_name}_{ablation['suffix']}",
                    description=f"{strategy_name} with summary={ablation['summary']}, read_tool={ablation['read_tool']}",
                    model_name=base_config.model_name,
                    max_tokens=base_config.max_tokens,
                    temperature=base_config.temperature,
                    include_initial_summary=ablation['summary'],
                    include_basic_read_tool=ablation['read_tool']
                )
                
                try:
                    result = self.run_experiment(strategy_name, query, config)
                    results.append(result)
                except Exception as e:
                    print(f"⚠️ Skipped {config.name}: {e}")
        
        return results
    
    def save_results(self, output_path: str):
        """Save all results to JSON file"""
        results_data = [r.to_dict() for r in self.results]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, default=str)
        
        print(f"💾 Saved {len(results_data)} results to {output_path}")
    
    def get_comparison_summary(self) -> Dict[str, Any]:
        """Get summary comparison of all results"""
        if not self.results:
            return {"error": "No results to compare"}
        
        summary = {
            "total_experiments": len(self.results),
            "successful": sum(1 for r in self.results if r.success),
            "failed": sum(1 for r in self.results if not r.success),
            "by_strategy": {}
        }
        
        for result in self.results:
            strategy = result.strategy_name
            if strategy not in summary["by_strategy"]:
                summary["by_strategy"][strategy] = {
                    "count": 0,
                    "avg_time": 0,
                    "avg_tool_calls": 0,
                    "success_rate": 0
                }
            
            stats = summary["by_strategy"][strategy]
            stats["count"] += 1
            stats["avg_time"] = (stats["avg_time"] * (stats["count"]-1) + result.total_time_seconds) / stats["count"]
            stats["avg_tool_calls"] = (stats["avg_tool_calls"] * (stats["count"]-1) + result.num_tool_calls) / stats["count"]
            if result.success:
                stats["success_rate"] = (stats["success_rate"] * (stats["count"]-1) + 1) / stats["count"]
        
        return summary


def run_quick_comparison(
    document_path: str,
    query: str,
    strategies: List[str] = None
) -> Dict[str, ExperimentResult]:
    """
    Quick utility to run one query against all strategies and compare.
    
    Usage:
        results = run_quick_comparison(
            "path/to/doc.xlsx",
            "What is the total revenue?"
        )
    """
    runner = ExperimentRunner()
    runner.load_document(document_path)
    
    if strategies is None:
        strategies = list(ExperimentRunner.STRATEGIES.keys())
    
    results = {}
    for strategy in strategies:
        try:
            result = runner.run_experiment(
                strategy_name=strategy,
                query=query,
                config=ExperimentConfig(name=f"quick_{strategy}")
            )
            results[strategy] = result
        except Exception as e:
            print(f"⚠️ {strategy} failed: {e}")
    
    # Print comparison
    print("\n" + "="*60)
    print("📊 QUICK COMPARISON RESULTS")
    print("="*60)
    
    for strategy, result in results.items():
        print(f"\n{strategy}:")
        print(f"  Time: {result.total_time_seconds:.2f}s")
        print(f"  Tool calls: {result.num_tool_calls}")
        print(f"  Response: {result.response[:200]}...")
    
    return results


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Run context representation experiments")
    parser.add_argument("document", help="Path to document (xlsx, docx, pptx)")
    parser.add_argument("--query", "-q", default="Summarize the main content of this document",
                       help="Query to test")
    parser.add_argument("--strategies", "-s", nargs="+", 
                       choices=list(ExperimentRunner.STRATEGIES.keys()),
                       help="Strategies to test (default: all)")
    parser.add_argument("--output", "-o", help="Output JSON file for results")
    
    args = parser.parse_args()
    
    results = run_quick_comparison(
        document_path=args.document,
        query=args.query,
        strategies=args.strategies
    )
    
    if args.output:
        runner = ExperimentRunner()
        runner.results = list(results.values())
        runner.save_results(args.output)
