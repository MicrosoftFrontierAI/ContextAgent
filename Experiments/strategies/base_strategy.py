"""
Base Context Strategy

Abstract base class for all context representation strategies.
Each strategy defines how document content is presented to the LLM.
"""

import os
import sys
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

# Add parent dir for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Experiments.document_parser import BaseDocumentParser, get_parser


@dataclass
class StrategyConfig:
    """Configuration for a context strategy"""
    name: str
    description: str
    
    # Ablation options
    include_initial_summary: bool = False
    include_read_tool: bool = False
    max_context_tokens: int = 128000
    
    # Strategy-specific options
    extra_options: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.extra_options is None:
            self.extra_options = {}


class BaseContextStrategy(ABC):
    """Base class for context representation strategies"""
    
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.parser: Optional[BaseDocumentParser] = None
        self.document_path: Optional[str] = None
    
    def load_document(self, file_path: str):
        """Load a document for processing"""
        self.document_path = file_path
        self.parser = get_parser(file_path)
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the system prompt for this strategy"""
        pass
    
    @abstractmethod
    def get_initial_context(self) -> str:
        """Get the initial context to provide to the model"""
        pass
    
    @abstractmethod
    def get_tools(self) -> List[Dict[str, Any]]:
        """Get tool definitions for this strategy (empty if no tools)"""
        pass
    
    @abstractmethod
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute a tool call and return result"""
        pass
    
    def get_summary(self) -> str:
        """Get document summary if enabled"""
        if not self.config.include_initial_summary:
            return ""
        
        outline = self.parser.get_outline()
        summary_parts = [
            f"Document: {outline.title}",
            f"Type: {outline.document_type}",
            f"Total words: ~{outline.total_words}",
            f"Sections/Pages: {outline.total_pages}",
            "\nStructure:",
        ]
        
        for section in outline.sections[:20]:  # Limit to first 20 sections
            indent = "  " * section.get('level', 1)
            summary_parts.append(f"{indent}- {section.get('title', 'Untitled')}")
        
        return "\n".join(summary_parts)
    
    def prepare_for_query(self, query: str) -> Dict[str, Any]:
        """Prepare context for a specific query"""
        return {
            "system_prompt": self.get_system_prompt(),
            "initial_context": self.get_initial_context(),
            "tools": self.get_tools(),
            "summary": self.get_summary() if self.config.include_initial_summary else None,
            "query": query
        }
