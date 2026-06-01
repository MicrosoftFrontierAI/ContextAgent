"""
Abstract Strategy

Base class for context representation strategies that define how documents
are presented to LLMs.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional


@dataclass
class StrategyConfig:
    """Configuration for a context strategy"""
    name: str
    description: str = ""
    
    # Context limits
    max_context_tokens: int = 128000
    
    # Ablation options
    include_initial_summary: bool = False
    include_read_tool: bool = False
    
    # Strategy-specific options
    extra_options: Dict[str, Any] = field(default_factory=dict)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get an option from extra_options"""
        return self.extra_options.get(key, default)


@dataclass
class StrategyResult:
    """Result from applying a strategy to a document"""
    system_prompt: str
    initial_context: str
    tools: List[Dict[str, Any]]
    
    # Metadata
    context_tokens_estimate: int = 0
    strategy_name: str = ""
    document_info: Dict[str, Any] = field(default_factory=dict)


class AbstractStrategy(ABC):
    """
    Abstract base class for context representation strategies.
    
    A strategy defines how a document is presented to an LLM:
    - What system prompt to use
    - What initial context to provide
    - What tools (if any) are available for exploration
    
    Subclasses must implement:
    - get_system_prompt(): Return the system prompt
    - get_initial_context(): Return the initial context string
    - get_tools(): Return list of tool definitions
    - execute_tool(): Execute a tool and return result
    
    Optional overrides:
    - load_document(): Custom document loading
    - prepare_for_query(): Prepare strategy for a specific query
    """
    
    STRATEGY_NAME: str = "abstract"
    
    def __init__(self, config: StrategyConfig = None):
        """
        Initialize strategy with configuration.
        
        Args:
            config: Strategy configuration. If None, uses defaults.
        """
        self.config = config or StrategyConfig(name=self.STRATEGY_NAME)
        self._document_loaded = False
        self._document_path: Optional[str] = None
        self._document_text: Optional[str] = None
    
    def load_document(self, file_path: str) -> None:
        """
        Load a document from file path.
        
        Override this method for custom document loading.
        Default implementation reads the file as text.
        
        Args:
            file_path: Path to the document file
        """
        self._document_path = file_path
        with open(file_path, 'r', encoding='utf-8') as f:
            self._document_text = f.read()
        self._document_loaded = True
        self._on_document_loaded()
    
    def load_document_text(self, text: str) -> None:
        """
        Load a document from raw text.
        
        Args:
            text: Document text content
        """
        self._document_text = text
        self._document_path = None
        self._document_loaded = True
        self._on_document_loaded()
    
    def _on_document_loaded(self) -> None:
        """
        Called after document is loaded.
        Override for custom initialization after document loading.
        """
        pass
    
    def prepare_for_query(self, query: str) -> None:
        """
        Prepare the strategy for a specific query.
        
        Override this for strategies that need query-specific preparation
        (e.g., RAG strategies that retrieve relevant chunks).
        
        Args:
            query: The query/question to prepare for
        """
        pass
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """
        Get the system prompt for this strategy.
        
        Returns:
            System prompt string
        """
        pass
    
    @abstractmethod
    def get_initial_context(self) -> str:
        """
        Get the initial context to provide to the model.
        
        This is the document content/representation that will be
        included in the first user message.
        
        Returns:
            Initial context string
        """
        pass
    
    @abstractmethod
    def get_tools(self) -> List[Dict[str, Any]]:
        """
        Get tool definitions for this strategy.
        
        Returns:
            List of tool definitions in OpenAI function calling format.
            Return empty list if strategy doesn't use tools.
        """
        pass
    
    @abstractmethod
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Execute a tool call and return the result.
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Tool arguments as a dict
            
        Returns:
            Tool execution result as a string
        """
        pass
    
    def get_strategy_result(self) -> StrategyResult:
        """
        Get the complete strategy result for the current document.
        
        Returns:
            StrategyResult with all context components
        """
        context = self.get_initial_context()
        return StrategyResult(
            system_prompt=self.get_system_prompt(),
            initial_context=context,
            tools=self.get_tools(),
            context_tokens_estimate=len(context) // 4,  # Rough estimate
            strategy_name=self.STRATEGY_NAME,
            document_info={
                'path': self._document_path,
                'loaded': self._document_loaded
            }
        )
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        
        Default uses ~4 chars per token heuristic.
        Override for more accurate estimation.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        return len(text) // 4
    
    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """
        Truncate text to approximately max_tokens.
        
        Args:
            text: Text to truncate
            max_tokens: Maximum tokens
            
        Returns:
            Truncated text
        """
        max_chars = max_tokens * 4
        if len(text) <= max_chars:
            return text
        
        truncated = text[:max_chars - 100]
        
        # Try to truncate at a natural boundary
        last_newline = truncated.rfind('\n')
        last_period = truncated.rfind('.')
        cut_point = max(last_newline, last_period)
        
        if cut_point > max_chars * 0.8:
            truncated = truncated[:cut_point + 1]
        
        return truncated + "\n\n[Content truncated due to length limits]"
