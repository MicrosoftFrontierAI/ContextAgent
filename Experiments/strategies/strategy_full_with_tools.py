"""
Strategy 3: Full Document with Tools to Search and Read

This strategy:
1. Provides the full document in context (if fits) or a summary/compressed version
2. Gives the model tools to search and read specific sections
3. Model can actively explore the document

Combines context with active retrieval tools.

Compression methods for large documents:
- 'truncate': Simple truncation (fast, may lose end content)
- 'llm_summarize': LLM-based semantic summarization
- 'llm_hierarchical': Hierarchical summarization preserving structure
"""

import os
import sys
import json
from typing import Dict, Any, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Experiments.strategies.base_strategy import BaseContextStrategy, StrategyConfig
from Experiments.document_parser import count_tokens_estimate, truncate_to_tokens

# Try to import LLM client for summarization
try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from Agents.substrate import LLMClient
    HAS_LLM_CLIENT = True
except ImportError:
    HAS_LLM_CLIENT = False


class FullDocumentWithToolsStrategy(BaseContextStrategy):
    """
    Strategy: Full document in context plus search/read tools
    
    Approach:
    - Provide full document (or compressed version) in context
    - Add tools for searching and reading specific sections
    - Model can verify/explore content with tools
    
    Pros:
    - Best of both worlds: full context + targeted access
    - Model can verify information
    - Good for complex queries
    
    Cons:
    - Higher latency from tool calls
    - More expensive (tokens + tool calls)
    - May be overkill for simple queries
    """
    
    STRATEGY_NAME = "full_document_with_tools"
    
    def __init__(self, config: StrategyConfig = None, llm_client=None):
        if config is None:
            config = StrategyConfig(
                name=self.STRATEGY_NAME,
                description="Full document in context with search/read tools"
            )
        super().__init__(config)
        self._llm_client = llm_client
        self._summary_cache = {}
    
    def get_system_prompt(self) -> str:
        prompt = """You are a helpful assistant that answers questions about documents.

You have been provided with the document content and have tools to search and read specific sections.

Guidelines:
- First check the provided content for answers
- Use search_document to find specific information
- Use read_section to get detailed content from a section
- Use get_document_structure to understand the document layout
- Reference specific sections when answering
- Be thorough and accurate"""
        
        if self.config.include_initial_summary:
            prompt += "\n\nYou also have a document summary/outline at the start."
        
        return prompt
    
    def get_initial_context(self) -> str:
        """Get document content (full or compressed via LLM summarization)"""
        if self.parser is None:
            raise ValueError("No document loaded. Call load_document() first.")
        
        full_text = self.parser.get_full_text()
        token_estimate = count_tokens_estimate(full_text)
        
        # Reserve more tokens for tool interactions
        available_tokens = self.config.max_context_tokens - 20000
        
        context_parts = []
        
        # Optionally include LLM-inferred document structure
        if self.config.extra_options.get('use_llm_sectioning', False):
            structure = self._get_llm_inferred_structure()
            context_parts.append(f"=== DOCUMENT STRUCTURE (LLM-Inferred) ===\n{structure}\n")
        
        # Include document content
        if token_estimate <= available_tokens:
            context_parts.append(f"=== DOCUMENT CONTENT ===\n\n{full_text}\n\n=== END DOCUMENT ===")
        else:
            # Document too large - apply compression strategy
            compression_method = self.config.extra_options.get('compression_method', 'truncate')
            
            if compression_method == 'llm_summarize':
                compressed = self._llm_summarize(full_text, available_tokens)
            elif compression_method == 'llm_hierarchical':
                compressed = self._llm_hierarchical_summarize(available_tokens)
            else:
                # Default: truncation
                compressed = truncate_to_tokens(full_text, available_tokens)
            
            context_parts.append(f"""=== DOCUMENT CONTENT (Compressed - use tools for full access) ===
Note: This document was compressed to fit context limits. Use search_document and read_section tools to access full content.

{compressed}

=== END DOCUMENT ===""")
        
        return "\n\n".join(context_parts)
    
    def _get_llm_inferred_structure(self) -> str:
        """Use LLM to infer and return document structure"""
        cache_key = "llm_structure"
        if cache_key in self._summary_cache:
            return self._summary_cache[cache_key]
        
        print("  📑 Inferring document structure with LLM...")
        sections = self._llm_infer_sections()
        
        # Format as readable structure
        lines = ["The document contains the following logical sections:\n"]
        for i, section in enumerate(sections, 1):
            title = section.get('title', f'Section {i}')
            desc = section.get('description', '')
            start_line = section.get('start_line', '?')
            lines.append(f"{i}. **{title}** (starts at line {start_line})")
            if desc:
                lines.append(f"   {desc}")
        
        structure = "\n".join(lines)
        self._summary_cache[cache_key] = structure
        return structure
    
    def _get_llm_client(self):
        """Get or create LLM client for summarization"""
        if self._llm_client is not None:
            return self._llm_client
        
        if not HAS_LLM_CLIENT:
            raise ValueError("LLM client not available for summarization")
        
        self._llm_client = LLMClient(use_dev_capacity=True)
        return self._llm_client
    
    def _call_llm_for_summary(self, text: str, max_tokens: int, context: str = "") -> str:
        """Call LLM to generate a summary"""
        client = self._get_llm_client()
        
        input_tokens = count_tokens_estimate(text)
        target_output = min(max_tokens, input_tokens // 4)
        target_output = max(target_output, 200)
        
        prompt = f"""Summarize the following document content concisely while preserving key information.

{f'Context: {context}' if context else ''}

Guidelines:
- Preserve specific numbers, dates, names, and key facts
- Maintain document structure with clear sections
- Note that the reader has access to tools to read full sections if needed
- Aim for approximately {target_output} tokens

CONTENT TO SUMMARIZE:
{text}

SUMMARY:"""

        try:
            response = client.send_request(
                model_name=self.config.extra_options.get('summarization_model', 'dev-gpt-41-longco-2025-04-14'),
                request={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": target_output + 100,
                    "temperature": 0.0
                },
                endpoint="chat"
            )
            
            if response and 'choices' in response:
                return response['choices'][0]['message']['content']
        except Exception as e:
            print(f"⚠️ LLM summarization error: {e}")
        
        return truncate_to_tokens(text, max_tokens)
    
    def _llm_summarize(self, full_text: str, target_tokens: int) -> str:
        """LLM-based semantic summarization"""
        cache_key = f"full_{target_tokens}"
        if cache_key in self._summary_cache:
            return self._summary_cache[cache_key]
        
        input_tokens = count_tokens_estimate(full_text)
        max_input_per_call = 100000
        
        if input_tokens <= max_input_per_call:
            summary = self._call_llm_for_summary(full_text, target_tokens)
        else:
            # Chunk and summarize
            chunk_size = max_input_per_call * 4
            chunks = [full_text[i:i + chunk_size] for i in range(0, len(full_text), chunk_size)]
            
            chunk_summaries = []
            tokens_per_chunk = target_tokens // len(chunks)
            
            print(f"  📝 Summarizing {len(chunks)} chunks...")
            for i, chunk in enumerate(chunks):
                chunk_summary = self._call_llm_for_summary(
                    chunk, tokens_per_chunk,
                    context=f"Part {i+1} of {len(chunks)}"
                )
                chunk_summaries.append(f"[Part {i+1}]\n{chunk_summary}")
            
            combined = "\n\n".join(chunk_summaries)
            if count_tokens_estimate(combined) > target_tokens:
                summary = self._call_llm_for_summary(combined, target_tokens, "Combine these summaries")
            else:
                summary = combined
        
        result = f"[Summarized: ~{input_tokens} → ~{count_tokens_estimate(summary)} tokens]\n\n{summary}"
        self._summary_cache[cache_key] = result
        return result
    
    def _llm_hierarchical_summarize(self, target_tokens: int) -> str:
        """Hierarchical summarization preserving document structure"""
        cache_key = f"hierarchical_{target_tokens}"
        if cache_key in self._summary_cache:
            return self._summary_cache[cache_key]
        
        outline = self.parser.get_outline()
        num_sections = len(outline.sections)
        
        if num_sections == 0:
            return self._llm_summarize(self.parser.get_full_text(), target_tokens)
        
        tokens_per_section = (target_tokens - 500) // num_sections
        tokens_per_section = max(tokens_per_section, 100)
        
        print(f"  📝 Hierarchical summarization of {num_sections} sections...")
        
        section_summaries = []
        for i, section_info in enumerate(outline.sections):
            section_id = section_info.get('id', '0')
            section_title = section_info.get('title', f'Section {i+1}')
            
            try:
                section = self.parser.get_section(section_id)
                section_tokens = count_tokens_estimate(section.content)
                
                if section_tokens <= tokens_per_section:
                    section_text = section.content
                else:
                    section_text = self._call_llm_for_summary(
                        section.content, tokens_per_section,
                        context=f"Section: {section_title}"
                    )
                
                section_summaries.append(f"## {section_title}\n{section_text}")
            except:
                section_summaries.append(f"## {section_title}\n[Use read_section tool for details]")
        
        combined = f"# {outline.title}\n\n" + "\n\n".join(section_summaries)
        
        if count_tokens_estimate(combined) > target_tokens:
            combined = self._call_llm_for_summary(combined, target_tokens, "Compress while preserving structure")
        
        self._summary_cache[cache_key] = combined
        return combined
    
    def _get_document_lines(self) -> List[str]:
        """Get document as list of lines (cached)"""
        if not hasattr(self, '_lines_cache') or self._lines_cache is None:
            full_text = self.parser.get_full_text()
            self._lines_cache = full_text.split('\n')
        return self._lines_cache
    
    def _search_by_regex(self, pattern: str, max_results: int = 20) -> List[Dict[str, Any]]:
        """Search document by regex pattern, return line numbers and snippets"""
        import re
        lines = self._get_document_lines()
        results = []
        
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return [{"error": f"Invalid regex: {e}"}]
        
        for line_num, line in enumerate(lines, 1):
            matches = list(compiled.finditer(line))
            if matches:
                for match in matches:
                    # Get context (few chars before and after)
                    start = max(0, match.start() - 30)
                    end = min(len(line), match.end() + 30)
                    snippet = line[start:end]
                    if start > 0:
                        snippet = "..." + snippet
                    if end < len(line):
                        snippet = snippet + "..."
                    
                    results.append({
                        "line_number": line_num,
                        "match": match.group(),
                        "snippet": snippet,
                        "column": match.start()
                    })
                    
                    if len(results) >= max_results:
                        return results
        
        return results
    
    def _search_by_keywords(self, keywords: List[str], max_results: int = 20, match_all: bool = False) -> List[Dict[str, Any]]:
        """Search document by keywords, return line numbers"""
        lines = self._get_document_lines()
        results = []
        
        keywords_lower = [k.lower() for k in keywords]
        
        for line_num, line in enumerate(lines, 1):
            line_lower = line.lower()
            
            if match_all:
                # All keywords must be present
                if all(kw in line_lower for kw in keywords_lower):
                    matched = [kw for kw in keywords if kw.lower() in line_lower]
                    results.append({
                        "line_number": line_num,
                        "matched_keywords": matched,
                        "snippet": line[:150] + ("..." if len(line) > 150 else "")
                    })
            else:
                # Any keyword matches
                matched = [kw for kw in keywords if kw.lower() in line_lower]
                if matched:
                    results.append({
                        "line_number": line_num,
                        "matched_keywords": matched,
                        "snippet": line[:150] + ("..." if len(line) > 150 else "")
                    })
            
            if len(results) >= max_results:
                break
        
        return results
    
    def _read_lines(self, start_line: int, end_line: int) -> str:
        """Read specific line range from document"""
        lines = self._get_document_lines()
        total_lines = len(lines)
        
        # Validate and clamp line numbers
        start_line = max(1, start_line)
        end_line = min(total_lines, end_line)
        
        if start_line > end_line:
            return f"Invalid range: start ({start_line}) > end ({end_line})"
        
        # Extract lines (convert to 0-indexed)
        selected = lines[start_line - 1:end_line]
        
        # Format with line numbers
        formatted = []
        for i, line in enumerate(selected, start_line):
            formatted.append(f"{i:5d} | {line}")
        
        return f"Lines {start_line}-{end_line} of {total_lines}:\n\n" + "\n".join(formatted)
    
    def _llm_infer_sections(self, chunk_size: int = 50000) -> List[Dict[str, Any]]:
        """Use LLM to infer logical sections from document chunks"""
        cache_key = "llm_sections"
        if cache_key in self._summary_cache:
            return self._summary_cache[cache_key]
        
        full_text = self.parser.get_full_text()
        lines = self._get_document_lines()
        
        # Process in chunks
        all_sections = []
        current_pos = 0
        chunk_num = 0
        
        while current_pos < len(full_text):
            chunk_end = min(current_pos + chunk_size, len(full_text))
            chunk = full_text[current_pos:chunk_end]
            
            # Find line numbers for this chunk
            chars_before = len(full_text[:current_pos])
            start_line = full_text[:current_pos].count('\n') + 1
            end_line = full_text[:chunk_end].count('\n') + 1
            
            print(f"  📝 Analyzing chunk {chunk_num + 1} (lines {start_line}-{end_line})...")
            
            sections = self._llm_identify_sections_in_chunk(
                chunk, start_line, end_line, chunk_num
            )
            all_sections.extend(sections)
            
            current_pos = chunk_end
            chunk_num += 1
        
        self._summary_cache[cache_key] = all_sections
        return all_sections
    
    def _llm_identify_sections_in_chunk(
        self, chunk: str, start_line: int, end_line: int, chunk_num: int
    ) -> List[Dict[str, Any]]:
        """Use LLM to identify section boundaries in a chunk"""
        client = self._get_llm_client()
        
        prompt = f"""Analyze this document chunk and identify logical sections/topics.
For each section, provide:
1. A descriptive title
2. The approximate starting line number
3. A brief description of the content

This is chunk {chunk_num + 1}, covering lines {start_line} to {end_line}.

DOCUMENT CHUNK:
{chunk[:30000]}  

Respond in JSON format:
{{
  "sections": [
    {{"title": "Section Title", "start_line": {start_line}, "description": "Brief description"}},
    ...
  ]
}}

Identify 2-6 logical sections in this chunk. Focus on major topic changes."""

        try:
            response = client.send_request(
                model_name=self.config.extra_options.get('summarization_model', 'dev-gpt-41-longco-2025-04-14'),
                request={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1000,
                    "temperature": 0.0
                },
                endpoint="chat"
            )
            
            if response and 'choices' in response:
                content = response['choices'][0]['message']['content']
                # Extract JSON from response
                import re
                json_match = re.search(r'\{[\s\S]*\}', content)
                if json_match:
                    data = json.loads(json_match.group())
                    return data.get('sections', [])
        except Exception as e:
            print(f"  ⚠️ LLM sectioning error: {e}")
        
        # Fallback: return single section for this chunk
        return [{
            "title": f"Chunk {chunk_num + 1}",
            "start_line": start_line,
            "description": f"Content from lines {start_line}-{end_line}"
        }]
    
    def get_tools(self) -> List[Dict[str, Any]]:
        """Get search and read tools"""
        
        # Check which tool mode to use
        tool_mode = self.config.extra_options.get('tool_mode', 'section')  # 'section' or 'line'
        
        # Common tools
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_document_structure",
                    "description": "Get the structure/outline of the document including all section titles and their hierarchy",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
        ]
        
        if tool_mode == 'line':
            # Line-based tools (ablation)
            tools.extend([
                {
                    "type": "function",
                    "function": {
                        "name": "search_regex",
                        "description": "Search the document using a regex pattern. Returns matching line numbers and snippets.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "pattern": {
                                    "type": "string",
                                    "description": "Regex pattern to search for (case-insensitive)"
                                },
                                "max_results": {
                                    "type": "integer",
                                    "description": "Maximum number of results (default: 20)",
                                    "default": 20
                                }
                            },
                            "required": ["pattern"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search_keywords",
                        "description": "Search for lines containing specific keywords. Returns line numbers.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "keywords": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "List of keywords to search for"
                                },
                                "match_all": {
                                    "type": "boolean",
                                    "description": "If true, all keywords must be on the same line. If false, any keyword matches.",
                                    "default": False
                                },
                                "max_results": {
                                    "type": "integer",
                                    "description": "Maximum number of results (default: 20)",
                                    "default": 20
                                }
                            },
                            "required": ["keywords"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "read_lines",
                        "description": "Read specific lines from the document by line number range.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "start_line": {
                                    "type": "integer",
                                    "description": "Starting line number (1-indexed)"
                                },
                                "end_line": {
                                    "type": "integer",
                                    "description": "Ending line number (inclusive)"
                                }
                            },
                            "required": ["start_line", "end_line"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_line_count",
                        "description": "Get the total number of lines in the document",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "required": []
                        }
                    }
                }
            ])
        else:
            # Section-based tools (default)
            tools.extend([
                {
                    "type": "function",
                    "function": {
                        "name": "search_document",
                        "description": "Search the document for content matching a query. Returns snippets with section IDs.",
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
                        "description": "Read the full content of a specific section by ID",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "section_id": {
                                    "type": "string",
                                    "description": "The section ID to read (from document structure or search results)"
                                }
                            },
                            "required": ["section_id"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_section_around",
                        "description": "Get sections around a given section (context before/after)",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "section_id": {
                                    "type": "string",
                                    "description": "The center section ID"
                                },
                                "context_sections": {
                                    "type": "integer",
                                    "description": "Number of sections to include before and after (default: 2)",
                                    "default": 2
                                }
                            },
                            "required": ["section_id"]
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
                        "name": "list_sheets",
                        "description": "List all sheets in the Excel workbook",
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
                        "name": "get_sheet_preview",
                        "description": "Get a preview of data from a specific sheet",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "sheet_name": {
                                    "type": "string",
                                    "description": "Name of the sheet to preview"
                                },
                                "num_rows": {
                                    "type": "integer",
                                    "description": "Number of rows to show (default: 10)",
                                    "default": 10
                                }
                            },
                            "required": ["sheet_name"]
                        }
                    }
                }
            ])
        
        return tools
    
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute tool call"""
        try:
            # Document structure
            if tool_name == "get_document_structure":
                outline = self.parser.get_outline()
                return json.dumps(outline.to_dict(), indent=2)
            
            # === Line-based tools ===
            elif tool_name == "search_regex":
                pattern = arguments.get('pattern', '')
                max_results = arguments.get('max_results', 20)
                results = self._search_by_regex(pattern, max_results)
                if not results:
                    return f"No matches found for pattern: {pattern}"
                return json.dumps(results, indent=2)
            
            elif tool_name == "search_keywords":
                keywords = arguments.get('keywords', [])
                match_all = arguments.get('match_all', False)
                max_results = arguments.get('max_results', 20)
                results = self._search_by_keywords(keywords, max_results, match_all)
                if not results:
                    return f"No matches found for keywords: {keywords}"
                return json.dumps(results, indent=2)
            
            elif tool_name == "read_lines":
                start_line = arguments.get('start_line', 1)
                end_line = arguments.get('end_line', start_line + 50)
                return self._read_lines(start_line, end_line)
            
            elif tool_name == "get_line_count":
                lines = self._get_document_lines()
                return json.dumps({"total_lines": len(lines)})
            
            # === Section-based tools ===
            elif tool_name == "search_document":
                query = arguments.get('query', '')
                max_results = arguments.get('max_results', 10)
                results = self.parser.search_content(query, max_results)
                return json.dumps(results, indent=2)
            
            elif tool_name == "read_section":
                section_id = arguments.get('section_id', '0')
                section = self.parser.get_section(section_id)
                return f"Section: {section.title}\nType: {section.section_type}\n\n{section.content}"
            
            elif tool_name == "get_section_around":
                section_id = arguments.get('section_id', '0')
                context_count = arguments.get('context_sections', 2)
                
                try:
                    idx = int(section_id)
                    sections_text = []
                    
                    for i in range(max(0, idx - context_count), idx + context_count + 1):
                        try:
                            section = self.parser.get_section(str(i))
                            marker = " <<< TARGET" if i == idx else ""
                            sections_text.append(f"--- Section {i}{marker} ---\n{section.title}\n{section.content[:500]}")
                        except:
                            pass
                    
                    return "\n\n".join(sections_text)
                except:
                    return f"Could not get context around section {section_id}"
            
            # === Excel tools ===
            elif tool_name == "list_sheets":
                outline = self.parser.get_outline()
                sheets = [{"name": s.get('id', s.get('title')), 
                          "columns": s.get('columns', []),
                          "rows": s.get('rows', 0)} 
                         for s in outline.sections]
                return json.dumps(sheets, indent=2)
            
            elif tool_name == "get_sheet_preview":
                sheet_name = arguments.get('sheet_name', '')
                num_rows = arguments.get('num_rows', 10)
                preview = self.parser.get_sheet_preview(sheet_name, num_rows)
                return json.dumps(preview, indent=2, default=str)
            
            else:
                return f"Unknown tool: {tool_name}"
                
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"


def create_strategy(
    include_summary: bool = False,
    max_tokens: int = 128000,
    compression_method: str = 'llm_hierarchical',
    summarization_model: str = 'dev-gpt-41-longco-2025-04-14',
    llm_client=None
) -> FullDocumentWithToolsStrategy:
    """
    Factory function to create configured strategy.
    
    Args:
        include_summary: Whether to include initial document summary
        max_tokens: Maximum context tokens available
        compression_method: How to handle large documents
            - 'truncate': Simple truncation (fast, loses end content)
            - 'llm_summarize': LLM semantic summarization
            - 'llm_hierarchical': Hierarchical summarization (preserves structure)
        summarization_model: Model to use for LLM summarization
        llm_client: Optional pre-configured LLM client
    
    Returns:
        Configured FullDocumentWithToolsStrategy instance
    """
    config = StrategyConfig(
        name=FullDocumentWithToolsStrategy.STRATEGY_NAME,
        description="Full document in context with search/read tools",
        include_initial_summary=include_summary,
        include_read_tool=True,  # Always has tools
        max_context_tokens=max_tokens,
        extra_options={
            'compression_method': compression_method,
            'summarization_model': summarization_model
        }
    )
    return FullDocumentWithToolsStrategy(config, llm_client=llm_client)
