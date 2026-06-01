"""
Ablation Study Configurations

Pre-defined experiment configurations for systematic ablation studies.
Each configuration tests specific aspects of context representation.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any
from enum import Enum


class AblationType(Enum):
    """Types of ablation studies"""
    STRATEGY_COMPARISON = "strategy_comparison"
    SUMMARY_ABLATION = "summary_ablation"
    TOOL_ABLATION = "tool_ablation"
    CHUNK_SIZE_ABLATION = "chunk_size_ablation"
    TOP_K_ABLATION = "top_k_ablation"
    CONTEXT_LENGTH_ABLATION = "context_length_ablation"
    TOOL_MODE_ABLATION = "tool_mode_ablation"  # New: section vs line-based tools
    SECTIONING_ABLATION = "sectioning_ablation"  # New: heuristic vs LLM sectioning


@dataclass
class AblationConfig:
    """Configuration for an ablation study"""
    name: str
    description: str
    ablation_type: AblationType
    
    # Strategies to test
    strategies: List[str] = field(default_factory=lambda: [
        "full_compressed", "rag_chunked", "full_with_tools", "outline_with_tools"
    ])
    
    # Ablation parameters
    test_with_summary: List[bool] = field(default_factory=lambda: [False, True])
    test_with_read_tool: List[bool] = field(default_factory=lambda: [False, True])
    
    # RAG-specific ablations
    chunk_sizes: List[int] = field(default_factory=lambda: [500, 1000, 2000])
    chunk_overlaps: List[int] = field(default_factory=lambda: [100, 200, 400])
    top_k_values: List[int] = field(default_factory=lambda: [5, 10, 20])
    
    # Context length ablations
    max_context_tokens: List[int] = field(default_factory=lambda: [8000, 32000, 128000])
    
    # Tool mode ablations (section vs line-based)
    tool_modes: List[str] = field(default_factory=lambda: ["section", "line"])
    
    # Sectioning method ablations
    sectioning_methods: List[str] = field(default_factory=lambda: ["heuristic", "llm"])
    
    # Model settings
    model_name: str = "dev-gpt-4o-2024-05-13-chat-completions"
    temperature: float = 0.0
    max_response_tokens: int = 4096
    
    def get_experiment_matrix(self) -> List[Dict[str, Any]]:
        """Generate all experiment configurations from this ablation config"""
        experiments = []
        
        if self.ablation_type == AblationType.STRATEGY_COMPARISON:
            # Basic comparison across all strategies
            for strategy in self.strategies:
                experiments.append({
                    "name": f"{self.name}_{strategy}",
                    "strategy": strategy,
                    "include_summary": False,
                    "include_read_tool": False,
                    "extra_params": {}
                })
        
        elif self.ablation_type == AblationType.SUMMARY_ABLATION:
            # Test with/without summary for each strategy
            for strategy in self.strategies:
                for with_summary in self.test_with_summary:
                    suffix = "with_summary" if with_summary else "no_summary"
                    experiments.append({
                        "name": f"{self.name}_{strategy}_{suffix}",
                        "strategy": strategy,
                        "include_summary": with_summary,
                        "include_read_tool": False,
                        "extra_params": {}
                    })
        
        elif self.ablation_type == AblationType.TOOL_ABLATION:
            # Test with/without read tool (for strategies that support it)
            for strategy in self.strategies:
                for with_tool in self.test_with_read_tool:
                    suffix = "with_read_tool" if with_tool else "no_read_tool"
                    experiments.append({
                        "name": f"{self.name}_{strategy}_{suffix}",
                        "strategy": strategy,
                        "include_summary": False,
                        "include_read_tool": with_tool,
                        "extra_params": {}
                    })
        
        elif self.ablation_type == AblationType.CHUNK_SIZE_ABLATION:
            # RAG-specific: test different chunk sizes
            for chunk_size in self.chunk_sizes:
                for overlap in self.chunk_overlaps:
                    if overlap < chunk_size:  # Valid combination
                        experiments.append({
                            "name": f"{self.name}_chunk{chunk_size}_overlap{overlap}",
                            "strategy": "rag_chunked",
                            "include_summary": False,
                            "include_read_tool": False,
                            "extra_params": {
                                "chunk_size": chunk_size,
                                "chunk_overlap": overlap
                            }
                        })
        
        elif self.ablation_type == AblationType.TOP_K_ABLATION:
            # RAG-specific: test different top-k values
            for top_k in self.top_k_values:
                experiments.append({
                    "name": f"{self.name}_topk{top_k}",
                    "strategy": "rag_chunked",
                    "include_summary": False,
                    "include_read_tool": False,
                    "extra_params": {
                        "top_k": top_k
                    }
                })
        
        elif self.ablation_type == AblationType.CONTEXT_LENGTH_ABLATION:
            # Test different max context lengths
            for strategy in self.strategies:
                for max_tokens in self.max_context_tokens:
                    experiments.append({
                        "name": f"{self.name}_{strategy}_ctx{max_tokens}",
                        "strategy": strategy,
                        "include_summary": False,
                        "include_read_tool": False,
                        "extra_params": {
                            "max_context_tokens": max_tokens
                        }
                    })
        
        elif self.ablation_type == AblationType.TOOL_MODE_ABLATION:
            # Test section-based vs line-based tools
            for tool_mode in self.tool_modes:
                experiments.append({
                    "name": f"{self.name}_full_with_tools_{tool_mode}_mode",
                    "strategy": "full_with_tools",
                    "include_summary": False,
                    "include_read_tool": False,
                    "extra_params": {
                        "tool_mode": tool_mode
                    }
                })
        
        elif self.ablation_type == AblationType.SECTIONING_ABLATION:
            # Test heuristic vs LLM-based sectioning for initial context
            for method in self.sectioning_methods:
                use_llm = method == "llm"
                experiments.append({
                    "name": f"{self.name}_full_with_tools_{method}_sectioning",
                    "strategy": "full_with_tools",
                    "include_summary": False,
                    "include_read_tool": False,
                    "extra_params": {
                        "use_llm_sectioning": use_llm,  # For initial context structure
                        "sectioning_method": method
                    }
                })
        
        return experiments


# Pre-defined ablation configurations

BASIC_STRATEGY_COMPARISON = AblationConfig(
    name="basic_comparison",
    description="Compare all 4 strategies without any ablations",
    ablation_type=AblationType.STRATEGY_COMPARISON
)

SUMMARY_ABLATION = AblationConfig(
    name="summary_ablation",
    description="Test impact of providing initial document summary",
    ablation_type=AblationType.SUMMARY_ABLATION
)

TOOL_ABLATION = AblationConfig(
    name="tool_ablation", 
    description="Test impact of providing basic read tool",
    ablation_type=AblationType.TOOL_ABLATION
)

RAG_CHUNK_ABLATION = AblationConfig(
    name="rag_chunk_ablation",
    description="Test different RAG chunk sizes and overlaps",
    ablation_type=AblationType.CHUNK_SIZE_ABLATION,
    chunk_sizes=[250, 500, 1000, 2000, 4000],
    chunk_overlaps=[50, 100, 200, 500]
)

RAG_TOPK_ABLATION = AblationConfig(
    name="rag_topk_ablation",
    description="Test different numbers of retrieved chunks",
    ablation_type=AblationType.TOP_K_ABLATION,
    top_k_values=[3, 5, 10, 15, 20, 30]
)

CONTEXT_LENGTH_ABLATION = AblationConfig(
    name="context_length_ablation",
    description="Test strategies at different context window sizes",
    ablation_type=AblationType.CONTEXT_LENGTH_ABLATION,
    max_context_tokens=[4000, 8000, 16000, 32000, 64000, 128000]
)

# New ablation: Tool mode (section vs line-based)
TOOL_MODE_ABLATION = AblationConfig(
    name="tool_mode_ablation",
    description="Compare section-based tools vs line-based tools (regex/keyword search + read by line)",
    ablation_type=AblationType.TOOL_MODE_ABLATION,
    tool_modes=["section", "line"]
)

# New ablation: Sectioning method (heuristic vs LLM)
SECTIONING_ABLATION = AblationConfig(
    name="sectioning_ablation",
    description="Compare heuristic section detection vs LLM-based section inference",
    ablation_type=AblationType.SECTIONING_ABLATION,
    sectioning_methods=["heuristic", "llm"]
)


def get_initial_context_ablation_matrix() -> List[Dict[str, Any]]:
    """
    Generate ablation matrix comparing different levels of initial context:
    - Full document (full_with_tools)
    - Outline only (outline_with_tools)
    - No context - outline is a tool (outline_with_tools + no_context_upfront)
    """
    experiments = [
        {
            "name": "context_level_full",
            "strategy": "full_with_tools",
            "include_summary": False,
            "include_read_tool": False,
            "extra_params": {}
        },
        {
            "name": "context_level_outline",
            "strategy": "outline_with_tools",
            "include_summary": False,
            "include_read_tool": False,
            "extra_params": {
                "no_context_upfront": False  # Outline provided in initial context
            }
        },
        {
            "name": "context_level_none",
            "strategy": "outline_with_tools",
            "include_summary": False,
            "include_read_tool": False,
            "extra_params": {
                "no_context_upfront": True  # Zero context, outline is a tool
            }
        }
    ]
    return experiments

# Comprehensive ablation combining summary and tool
FULL_ABLATION = AblationConfig(
    name="full_ablation",
    description="Full 2x2 ablation: summary x read_tool for each strategy",
    ablation_type=AblationType.STRATEGY_COMPARISON  # Custom handling below
)


def get_full_ablation_matrix() -> List[Dict[str, Any]]:
    """
    Generate complete ablation matrix: 
    4 strategies x 2 summary conditions x 2 tool conditions = 16 experiments
    """
    strategies = ["full_compressed", "rag_chunked", "full_with_tools", "outline_with_tools"]
    experiments = []
    
    for strategy in strategies:
        for with_summary in [False, True]:
            for with_tool in [False, True]:
                summary_str = "sum" if with_summary else "nosum"
                tool_str = "tool" if with_tool else "notool"
                
                experiments.append({
                    "name": f"full_ablation_{strategy}_{summary_str}_{tool_str}",
                    "strategy": strategy,
                    "include_summary": with_summary,
                    "include_read_tool": with_tool,
                    "extra_params": {}
                })
    
    return experiments


def get_tool_comparison_matrix() -> List[Dict[str, Any]]:
    """
    Generate ablation matrix comparing tool types:
    - Section-based tools (search sections, read sections)
    - Line-based tools (regex search, keyword search, read by line numbers)
    - With/without LLM sectioning
    """
    experiments = []
    
    # Section-based vs Line-based tool modes
    for tool_mode in ["section", "line"]:
        for with_summary in [False, True]:
            summary_str = "sum" if with_summary else "nosum"
            experiments.append({
                "name": f"tool_comparison_{tool_mode}_{summary_str}",
                "strategy": "full_with_tools",
                "include_summary": with_summary,
                "include_read_tool": False,
                "extra_params": {
                    "tool_mode": tool_mode,
                    "use_llm_sectioning": False
                }
            })
    
    # With LLM sectioning in initial context
    for tool_mode in ["section", "line"]:
        experiments.append({
            "name": f"tool_comparison_{tool_mode}_llm_sectioning",
            "strategy": "full_with_tools", 
            "include_summary": False,
            "include_read_tool": False,
            "extra_params": {
                "tool_mode": tool_mode,
                "use_llm_sectioning": True  # LLM infers structure for initial context
            }
        })
    
    return experiments


def get_sectioning_comparison_matrix() -> List[Dict[str, Any]]:
    """
    Generate ablation matrix comparing sectioning methods for initial context:
    - No structure (just document content)
    - Heuristic sectioning (bold, font size, patterns)
    - LLM-based sectioning (LLM infers logical structure)
    """
    experiments = []
    
    sectioning_configs = [
        ("none", {"use_llm_sectioning": False}),
        ("heuristic", {"use_llm_sectioning": False}),  # Uses parser's built-in detection
        ("llm", {"use_llm_sectioning": True}),  # LLM infers structure for initial context
    ]
    
    for method_name, extra_params in sectioning_configs:
        experiments.append({
            "name": f"sectioning_{method_name}",
            "strategy": "full_with_tools",
            "include_summary": False,
            "include_read_tool": False,
            "extra_params": extra_params
        })
    
    return experiments


def get_rag_tools_ablation_matrix() -> List[Dict[str, Any]]:
    """
    Generate ablation matrix for RAG with/without tools:
    - RAG only (top-k chunks, no tools)
    - RAG + basic read tool (can retrieve more chunks)
    - RAG + full tools (search_similar, search_keyword, get_chunk_context, etc.)
    """
    experiments = [
        {
            "name": "rag_no_tools",
            "strategy": "rag_chunked",
            "include_summary": False,
            "include_read_tool": False,
            "extra_params": {
                "tools_mode": False
            }
        },
        {
            "name": "rag_basic_read_tool",
            "strategy": "rag_chunked",
            "include_summary": False,
            "include_read_tool": True,
            "extra_params": {
                "tools_mode": False
            }
        },
        {
            "name": "rag_full_tools",
            "strategy": "rag_chunked",
            "include_summary": False,
            "include_read_tool": False,
            "extra_params": {
                "tools_mode": True
            }
        },
        {
            "name": "rag_full_tools_with_summary",
            "strategy": "rag_chunked",
            "include_summary": True,
            "include_read_tool": False,
            "extra_params": {
                "tools_mode": True
            }
        }
    ]
    return experiments


# Query sets for different evaluation scenarios

FACTUAL_QUERIES = [
    "What is the total revenue mentioned in this document?",
    "List all the people/entities mentioned in this document.",
    "What dates are referenced in this document?",
    "What is the main topic of this document?",
]

ANALYTICAL_QUERIES = [
    "Summarize the key findings or conclusions.",
    "What are the main arguments or points made?",
    "Compare and contrast the different sections.",
    "What recommendations are made?",
]

DETAIL_QUERIES = [
    "What specific numbers or metrics are mentioned?",
    "Describe the methodology or approach discussed.",
    "What are the limitations or challenges mentioned?",
    "List all action items or next steps.",
]

SYNTHESIS_QUERIES = [
    "Based on this document, what would you recommend?",
    "What are the implications of the findings?",
    "How does this relate to [topic]?",
    "What questions remain unanswered?",
]


def get_standard_query_set() -> List[Dict[str, Any]]:
    """Get standard set of test queries with metadata"""
    queries = []
    
    for q in FACTUAL_QUERIES:
        queries.append({"query": q, "type": "factual", "difficulty": "easy"})
    
    for q in ANALYTICAL_QUERIES:
        queries.append({"query": q, "type": "analytical", "difficulty": "medium"})
    
    for q in DETAIL_QUERIES:
        queries.append({"query": q, "type": "detail", "difficulty": "medium"})
    
    for q in SYNTHESIS_QUERIES:
        queries.append({"query": q, "type": "synthesis", "difficulty": "hard"})
    
    return queries
