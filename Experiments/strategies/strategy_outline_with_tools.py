"""
Strategy 4: High-Level Outline with Query Tools

This strategy:
1. Provides only a high-level outline/structure
2. Model must use tools to query specific content
3. Forces active exploration of the document

Minimal upfront context, maximum tool usage.
"""

import os
import sys
import json
from typing import Dict, Any, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Experiments.strategies.base_strategy import BaseContextStrategy, StrategyConfig
from Experiments.document_parser import count_tokens_estimate


class OutlineWithToolsStrategy(BaseContextStrategy):
    """
    Strategy: High-level outline only, tools for everything else
    
    Approach:
    - Provide only document structure/outline
    - Model must use tools to access any content
    - Tools for searching, reading sections, getting previews
    
    Pros:
    - Very scalable to large documents
    - Low initial context cost
    - Forces targeted exploration
    
    Cons:
    - Higher latency (more tool calls)
    - May miss context if model doesn't explore enough
    - Requires good tool usage by model
    """
    
    STRATEGY_NAME = "outline_with_tools"
    
    def __init__(self, config: StrategyConfig = None):
        if config is None:
            config = StrategyConfig(
                name=self.STRATEGY_NAME,
                description="High-level outline with query tools"
            )
        super().__init__(config)
        self._outline_cache = None
        # Ablation: no context upfront, outline is also a tool
        self._no_context_mode = config.extra_options.get('no_context_upfront', False) if config else False
    
    def get_system_prompt(self) -> str:
        if self._no_context_mode:
            # Zero context mode - must use tools for everything including outline
            prompt = """You are a helpful assistant that answers questions about documents.

You have NO document content or structure provided upfront. You MUST use tools to explore the document.

Available tools:
- get_document_outline: Get the document structure and section list (START HERE)
- search_document: Find content matching a search query
- read_section: Read full content of a specific section
- get_section_preview: Get a preview of a section

Guidelines:
1. FIRST call get_document_outline to understand what's in the document
2. Use search_document to find relevant sections
3. Use read_section to get detailed content
4. Synthesize information from multiple sections if needed
5. Be thorough - make multiple tool calls if necessary"""
        else:
            prompt = """You are a helpful assistant that answers questions about documents.

You have been provided with the document structure/outline. You MUST use the provided tools to access the actual content.

Available tools:
- search_document: Find content matching a search query
- read_section: Read full content of a specific section
- get_section_preview: Get a preview of a section
- list_all_sections: Get all section IDs and titles

Guidelines:
1. First understand what information you need
2. Use search_document to find relevant sections
3. Use read_section to get detailed content
4. Synthesize information from multiple sections if needed
5. Be thorough - make multiple tool calls if necessary"""
        
        if self.config.include_initial_summary:
            prompt += "\n\nYou have a summary to help guide your exploration."
        
        return prompt
    
    def get_initial_context(self) -> str:
        """Get only the document outline (or nothing in no-context mode)"""
        if self.parser is None:
            raise ValueError("No document loaded. Call load_document() first.")
        
        # Cache outline for tool use
        self._outline_cache = self.parser.get_outline()
        
        # No context upfront mode - return minimal message
        if self._no_context_mode:
            return "A document has been loaded. Use the get_document_outline tool to see its structure, then explore with other tools."
        
        # Normal mode - return outline
        outline = self._outline_cache
        
        context_parts = [
            f"=== DOCUMENT OUTLINE ===",
            f"Document: {outline.title}",
            f"Type: {outline.document_type}",
            f"Estimated words: {outline.total_words}",
            f"Sections/Pages: {outline.total_pages}",
            "",
            "Structure:"
        ]
        
        for section in outline.sections:
            level = section.get('level', 1)
            indent = "  " * level
            section_id = section.get('id', '?')
            title = section.get('title', 'Untitled')
            
            # Add preview if available
            preview = section.get('content_preview', '')
            if preview:
                context_parts.append(f"{indent}[{section_id}] {title}: {preview[:50]}...")
            else:
                # For Excel, show column info
                columns = section.get('columns', [])
                if columns:
                    cols_str = ", ".join(str(c) for c in columns[:5])
                    if len(columns) > 5:
                        cols_str += f"... (+{len(columns)-5} more)"
                    context_parts.append(f"{indent}[{section_id}] {title} ({section.get('rows', '?')} rows): {cols_str}")
                else:
                    context_parts.append(f"{indent}[{section_id}] {title}")
        
        context_parts.append("")
        context_parts.append("Use tools to access section content. Call search_document or read_section to get details.")
        context_parts.append("=== END OUTLINE ===")
        
        return "\n".join(context_parts)
    
    def get_tools(self) -> List[Dict[str, Any]]:
        """Get comprehensive tool set for document exploration"""
        tools = []
        
        # In no-context mode, add get_document_outline as a tool
        if self._no_context_mode:
            tools.append({
                "type": "function",
                "function": {
                    "name": "get_document_outline",
                    "description": "Get the document structure, outline, and list of all sections. Call this first to understand what's in the document.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            })
        
        # Standard tools
        tools.extend([
            {
                "type": "function",
                "function": {
                    "name": "search_document",
                    "description": "Search the document for content matching a query. Returns matching snippets with section IDs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query to find in the document"
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Maximum number of results to return (default: 10)",
                                "default": 10
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_section",
                    "description": "Read the full content of a specific section. Use section IDs from the outline or search results.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "section_id": {
                                "type": "string",
                                "description": "The section ID to read"
                            }
                        },
                        "required": ["section_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_section_preview",
                    "description": "Get a preview (first part) of a section without reading the full content",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "section_id": {
                                "type": "string",
                                "description": "The section ID to preview"
                            },
                            "max_chars": {
                                "type": "integer",
                                "description": "Maximum characters to return (default: 500)",
                                "default": 500
                            }
                        },
                        "required": ["section_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "list_all_sections",
                    "description": "Get a list of all section IDs and titles in the document",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_document_stats",
                    "description": "Get statistics about the document (word count, section count, etc.)",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
        ])
        
        # Add Excel-specific tools
        if hasattr(self.parser, 'get_sheet_preview'):
            tools.extend([
                {
                    "type": "function",
                    "function": {
                        "name": "get_sheet_data",
                        "description": "Get data from a specific sheet in the Excel file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "sheet_name": {
                                    "type": "string",
                                    "description": "Name of the sheet"
                                },
                                "start_row": {
                                    "type": "integer",
                                    "description": "Starting row number (default: 0)",
                                    "default": 0
                                },
                                "num_rows": {
                                    "type": "integer",
                                    "description": "Number of rows to return (default: 20)",
                                    "default": 20
                                },
                                "columns": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Specific columns to include (optional, all if not specified)"
                                }
                            },
                            "required": ["sheet_name"]
                        }
                    }
                },
                {
                    "type": "function", 
                    "function": {
                        "name": "get_column_values",
                        "description": "Get all unique values in a specific column",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "sheet_name": {
                                    "type": "string",
                                    "description": "Name of the sheet"
                                },
                                "column_name": {
                                    "type": "string",
                                    "description": "Name of the column"
                                }
                            },
                            "required": ["sheet_name", "column_name"]
                        }
                    }
                }
            ])
        
        # Add basic read tool if ablation enabled
        if self.config.include_read_tool:
            # Already included above
            pass
        
        return tools
    
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute tool call"""
        try:
            if tool_name == "get_document_outline":
                # Return the full outline (same as initial context in normal mode)
                outline = self._outline_cache or self.parser.get_outline()
                
                parts = [
                    f"=== DOCUMENT OUTLINE ===",
                    f"Document: {outline.title}",
                    f"Type: {outline.document_type}",
                    f"Estimated words: {outline.total_words}",
                    f"Sections/Pages: {outline.total_pages}",
                    "",
                    "Structure:"
                ]
                
                for section in outline.sections:
                    level = section.get('level', 1)
                    indent = "  " * level
                    section_id = section.get('id', '?')
                    title = section.get('title', 'Untitled')
                    
                    preview = section.get('content_preview', '')
                    if preview:
                        parts.append(f"{indent}[{section_id}] {title}: {preview[:50]}...")
                    else:
                        columns = section.get('columns', [])
                        if columns:
                            cols_str = ", ".join(str(c) for c in columns[:5])
                            if len(columns) > 5:
                                cols_str += f"... (+{len(columns)-5} more)"
                            parts.append(f"{indent}[{section_id}] {title} ({section.get('rows', '?')} rows): {cols_str}")
                        else:
                            parts.append(f"{indent}[{section_id}] {title}")
                
                return "\n".join(parts)
            
            elif tool_name == "search_document":
                query = arguments.get('query', '')
                max_results = arguments.get('max_results', 10)
                results = self.parser.search_content(query, max_results)
                
                if not results:
                    return f"No results found for query: '{query}'"
                
                return json.dumps(results, indent=2)
            
            elif tool_name == "read_section":
                section_id = arguments.get('section_id', '0')
                section = self.parser.get_section(section_id)
                return f"""Section ID: {section_id}
Title: {section.title}
Type: {section.section_type}
Level: {section.level}

Content:
{section.content}"""
            
            elif tool_name == "get_section_preview":
                section_id = arguments.get('section_id', '0')
                max_chars = arguments.get('max_chars', 500)
                section = self.parser.get_section(section_id)
                preview = section.content[:max_chars]
                if len(section.content) > max_chars:
                    preview += f"\n... [{len(section.content) - max_chars} more characters]"
                return f"Preview of section {section_id} ({section.title}):\n\n{preview}"
            
            elif tool_name == "list_all_sections":
                outline = self._outline_cache or self.parser.get_outline()
                sections_list = []
                for s in outline.sections:
                    sections_list.append({
                        "id": s.get('id', '?'),
                        "title": s.get('title', 'Untitled'),
                        "level": s.get('level', 1)
                    })
                return json.dumps(sections_list, indent=2)
            
            elif tool_name == "get_document_stats":
                outline = self._outline_cache or self.parser.get_outline()
                stats = {
                    "title": outline.title,
                    "type": outline.document_type,
                    "total_words": outline.total_words,
                    "total_sections": len(outline.sections),
                    "total_pages": outline.total_pages
                }
                return json.dumps(stats, indent=2)
            
            elif tool_name == "get_sheet_data":
                sheet_name = arguments.get('sheet_name', '')
                start_row = arguments.get('start_row', 0)
                num_rows = arguments.get('num_rows', 20)
                columns = arguments.get('columns', None)
                
                # Use the parser's sheet preview functionality
                preview = self.parser.get_sheet_preview(sheet_name, start_row + num_rows)
                
                if 'error' in preview:
                    return json.dumps(preview)
                
                # Filter rows
                data = preview.get('preview', [])
                if start_row > 0:
                    data = data[start_row:]
                data = data[:num_rows]
                
                # Filter columns if specified
                if columns:
                    data = [{k: v for k, v in row.items() if k in columns} for row in data]
                
                return json.dumps({
                    "sheet": sheet_name,
                    "rows_returned": len(data),
                    "total_rows": preview.get('total_rows', 0),
                    "columns": columns or preview.get('columns', []),
                    "data": data
                }, indent=2, default=str)
            
            elif tool_name == "get_column_values":
                sheet_name = arguments.get('sheet_name', '')
                column_name = arguments.get('column_name', '')
                
                section = self.parser.get_section(sheet_name)
                # Parse the content to get unique values (simplified)
                # In real implementation, would access DataFrame directly
                
                return json.dumps({
                    "sheet": sheet_name,
                    "column": column_name,
                    "note": "Use read_section to see the full sheet data"
                })
            
            else:
                return f"Unknown tool: {tool_name}"
                
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"


def create_strategy(
    include_summary: bool = False,
    max_tokens: int = 128000
) -> OutlineWithToolsStrategy:
    """Factory function to create configured strategy"""
    config = StrategyConfig(
        name=OutlineWithToolsStrategy.STRATEGY_NAME,
        description="High-level outline with query tools",
        include_initial_summary=include_summary,
        include_read_tool=True,  # Always has tools
        max_context_tokens=max_tokens
    )
    return OutlineWithToolsStrategy(config)
