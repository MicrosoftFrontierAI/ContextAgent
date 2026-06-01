"""
Strategy 1: Full Document Compressed/Summarized

This strategy provides the entire document to the model, either:
- Full text (if within context limit)
- Compressed/summarized version (if too large)

The model receives all content upfront with no tools.

Compression methods:
- truncate: Simple truncation at token limit
- section_summary: Truncate each section to fixed length
- key_sections: Distribute tokens evenly across sections
- llm_summarize: Use LLM to semantically summarize content
- llm_hierarchical: Summarize sections, then summarize summaries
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


class FullDocumentCompressedStrategy(BaseContextStrategy):
    """
    Strategy: Full document compressed/summarized
    
    Approach:
    - Extract full document text
    - If within token limit, provide as-is
    - If exceeds limit, apply compression/summarization
    
    Pros:
    - Model has complete context
    - No tool calling overhead
    - Good for smaller documents
    
    Cons:
    - May hit context limits
    - Expensive for large documents
    - Compression may lose important details
    
    Compression Methods:
    - 'truncate': Simple truncation (fast, may lose end content)
    - 'section_summary': Fixed-length preview per section
    - 'key_sections': Even token distribution across sections
    - 'llm_summarize': LLM-based semantic summarization
    - 'llm_hierarchical': Hierarchical summarization (sections then combine)
    """
    
    STRATEGY_NAME = "full_document_compressed"
    
    def __init__(self, config: StrategyConfig = None, llm_client=None):
        if config is None:
            config = StrategyConfig(
                name=self.STRATEGY_NAME,
                description="Full document provided in context, compressed if needed"
            )
        super().__init__(config)
        self._compressed_content = None
        self._llm_client = llm_client
        self._summary_cache = {}  # Cache summaries to avoid re-computation
    
    def get_system_prompt(self) -> str:
        prompt = """You are a helpful assistant that answers questions about documents.

You have been provided with the full content of a document. Use this content to answer the user's questions accurately.

Guidelines:
- Reference specific parts of the document when answering
- If information is not in the document, say so
- Be concise but thorough"""
        
        if self.config.include_initial_summary:
            prompt += "\n\nYou also have a document summary/outline to help navigate the content."
        
        return prompt
    
    def get_initial_context(self) -> str:
        """Get full document content, compressed if needed"""
        if self.parser is None:
            raise ValueError("No document loaded. Call load_document() first.")
        
        full_text = self.parser.get_full_text()
        token_estimate = count_tokens_estimate(full_text)
        
        # Reserve tokens for system prompt, query, and response
        available_tokens = self.config.max_context_tokens - 10000
        
        if token_estimate <= available_tokens:
            # Document fits, return as-is
            self._compressed_content = full_text
            return f"=== DOCUMENT CONTENT ===\n\n{full_text}\n\n=== END DOCUMENT ==="
        
        # Document too large, apply compression strategies
        compressed = self._compress_content(full_text, available_tokens)
        self._compressed_content = compressed
        
        return f"""=== DOCUMENT CONTENT (Compressed) ===
Note: This document was compressed to fit context limits. Some details may be summarized.

{compressed}

=== END DOCUMENT ==="""
    
    def _compress_content(self, full_text: str, target_tokens: int) -> str:
        """Apply compression strategies to fit content in token limit"""
        compression_methods = self.config.extra_options.get('compression_methods', ['truncate'])
        
        # Method 1: Simple truncation with note
        if 'truncate' in compression_methods:
            return truncate_to_tokens(full_text, target_tokens)
        
        # Method 2: Section-based compression (fixed length per section)
        if 'section_summary' in compression_methods:
            return self._section_based_compression(target_tokens)
        
        # Method 3: Extract key sections only (even distribution)
        if 'key_sections' in compression_methods:
            return self._key_sections_only(target_tokens)
        
        # Method 4: LLM-based semantic summarization
        if 'llm_summarize' in compression_methods:
            return self._llm_summarize(full_text, target_tokens)
        
        # Method 5: Hierarchical LLM summarization
        if 'llm_hierarchical' in compression_methods:
            return self._llm_hierarchical_summarize(target_tokens)
        
        # Default: truncate
        return truncate_to_tokens(full_text, target_tokens)
    
    def _section_based_compression(self, target_tokens: int) -> str:
        """Compress by summarizing each section"""
        outline = self.parser.get_outline()
        parts = [f"Document: {outline.title}\n"]
        
        for section_info in outline.sections:
            section_id = section_info.get('id', '0')
            try:
                section = self.parser.get_section(section_id)
                # Keep first 500 chars of each section
                preview = section.content[:500]
                if len(section.content) > 500:
                    preview += "..."
                parts.append(f"\n## {section.title}\n{preview}")
            except:
                parts.append(f"\n## {section_info.get('title', 'Section')}")
        
        result = "\n".join(parts)
        return truncate_to_tokens(result, target_tokens)
    
    def _key_sections_only(self, target_tokens: int) -> str:
        """Include only key sections (headings + first paragraphs)"""
        outline = self.parser.get_outline()
        parts = [f"Document: {outline.title}\n"]
        
        tokens_used = count_tokens_estimate(parts[0])
        tokens_per_section = (target_tokens - tokens_used) // max(len(outline.sections), 1)
        
        for section_info in outline.sections:
            section_id = section_info.get('id', '0')
            try:
                section = self.parser.get_section(section_id)
                section_text = truncate_to_tokens(section.content, tokens_per_section)
                parts.append(f"\n## {section.title}\n{section_text}")
            except:
                pass
        
        return "\n".join(parts)
    
    def _get_llm_client(self):
        """Get or create LLM client for summarization"""
        if self._llm_client is not None:
            return self._llm_client
        
        if not HAS_LLM_CLIENT:
            raise ValueError(
                "LLM client not available. Install required dependencies or pass llm_client to constructor."
            )
        
        self._llm_client = LLMClient(use_dev_capacity=True)
        return self._llm_client
    
    def _call_llm_for_summary(self, text: str, max_tokens: int, context: str = "") -> str:
        """Call LLM to generate a summary of the given text"""
        client = self._get_llm_client()
        
        # Calculate target summary length (aim for ~25% compression ratio)
        input_tokens = count_tokens_estimate(text)
        target_output = min(max_tokens, input_tokens // 4)
        target_output = max(target_output, 200)  # Minimum 200 tokens
        
        prompt = f"""Summarize the following document content concisely while preserving all key information, facts, numbers, and important details.

{f'Context: {context}' if context else ''}

Guidelines:
- Preserve specific numbers, dates, names, and key facts
- Maintain the document's structure with clear sections
- Keep technical terms and important vocabulary
- Aim for approximately {target_output} tokens

CONTENT TO SUMMARIZE:
{text}

SUMMARY:"""

        try:
            response = client.send_request(
                model_name=self.config.extra_options.get('summarization_model', 'dev-gpt-41-longco-2025-04-14'),
                request={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": target_output + 100,  # Buffer for completion
                    "temperature": 0.0  # Deterministic for consistency
                },
                endpoint="chat"
            )
            
            if response and 'choices' in response:
                return response['choices'][0]['message']['content']
            else:
                print(f"⚠️ LLM summarization failed, falling back to truncation")
                return truncate_to_tokens(text, max_tokens)
                
        except Exception as e:
            print(f"⚠️ LLM summarization error: {e}, falling back to truncation")
            return truncate_to_tokens(text, max_tokens)
    
    def _llm_summarize(self, full_text: str, target_tokens: int) -> str:
        """
        Use LLM to create a semantic summary of the entire document.
        
        For very large documents, chunks the text and summarizes each chunk,
        then combines the summaries.
        """
        # Check cache
        cache_key = f"full_{target_tokens}"
        if cache_key in self._summary_cache:
            return self._summary_cache[cache_key]
        
        input_tokens = count_tokens_estimate(full_text)
        
        # If document fits in a single LLM call (with buffer for prompt)
        max_input_per_call = 100000  # ~100k tokens per call
        
        if input_tokens <= max_input_per_call:
            # Single-pass summarization
            summary = self._call_llm_for_summary(full_text, target_tokens)
        else:
            # Multi-pass: chunk and summarize, then combine
            chunk_size = max_input_per_call * 4  # Characters (4 chars per token estimate)
            chunks = []
            
            for i in range(0, len(full_text), chunk_size):
                chunks.append(full_text[i:i + chunk_size])
            
            # Summarize each chunk
            chunk_summaries = []
            tokens_per_chunk = target_tokens // len(chunks)
            
            print(f"  📝 Summarizing {len(chunks)} chunks...")
            for i, chunk in enumerate(chunks):
                print(f"    Chunk {i+1}/{len(chunks)}...")
                chunk_summary = self._call_llm_for_summary(
                    chunk, 
                    tokens_per_chunk,
                    context=f"This is part {i+1} of {len(chunks)} of the document"
                )
                chunk_summaries.append(f"[Part {i+1}]\n{chunk_summary}")
            
            # Combine summaries
            combined = "\n\n".join(chunk_summaries)
            
            # If combined still too large, summarize again
            if count_tokens_estimate(combined) > target_tokens:
                print(f"    Combining summaries...")
                summary = self._call_llm_for_summary(
                    combined, 
                    target_tokens,
                    context="These are summaries of different parts of the document. Combine into a coherent summary."
                )
            else:
                summary = combined
        
        # Add metadata header
        result = f"""[Document summarized using LLM - Original ~{input_tokens} tokens, Compressed to ~{count_tokens_estimate(summary)} tokens]

{summary}"""
        
        self._summary_cache[cache_key] = result
        return result
    
    def _llm_hierarchical_summarize(self, target_tokens: int) -> str:
        """
        Hierarchical summarization: summarize each section, then combine.
        
        Better preserves document structure compared to flat summarization.
        """
        # Check cache
        cache_key = f"hierarchical_{target_tokens}"
        if cache_key in self._summary_cache:
            return self._summary_cache[cache_key]
        
        outline = self.parser.get_outline()
        num_sections = len(outline.sections)
        
        if num_sections == 0:
            # Fall back to flat summarization
            return self._llm_summarize(self.parser.get_full_text(), target_tokens)
        
        # Allocate tokens per section (reserve some for headers and final combination)
        reserved_tokens = 500 + (50 * num_sections)  # Headers, structure
        tokens_per_section = (target_tokens - reserved_tokens) // num_sections
        tokens_per_section = max(tokens_per_section, 100)  # Minimum per section
        
        print(f"  📝 Hierarchical summarization of {num_sections} sections...")
        
        section_summaries = []
        for i, section_info in enumerate(outline.sections):
            section_id = section_info.get('id', '0')
            section_title = section_info.get('title', f'Section {i+1}')
            
            try:
                section = self.parser.get_section(section_id)
                section_tokens = count_tokens_estimate(section.content)
                
                if section_tokens <= tokens_per_section:
                    # Section fits, keep as-is
                    section_text = section.content
                else:
                    # Summarize this section
                    print(f"    Summarizing: {section_title[:50]}...")
                    section_text = self._call_llm_for_summary(
                        section.content,
                        tokens_per_section,
                        context=f"This is the '{section_title}' section of the document"
                    )
                
                section_summaries.append(f"## {section_title}\n{section_text}")
                
            except Exception as e:
                print(f"    ⚠️ Could not process section {section_id}: {e}")
                section_summaries.append(f"## {section_title}\n[Section could not be processed]")
        
        # Combine all section summaries
        combined = f"# {outline.title}\n\n" + "\n\n".join(section_summaries)
        
        # Check if we need to compress further
        combined_tokens = count_tokens_estimate(combined)
        if combined_tokens > target_tokens:
            print(f"    Final compression ({combined_tokens} -> {target_tokens} tokens)...")
            combined = self._call_llm_for_summary(
                combined,
                target_tokens,
                context="This is a structured summary of a document. Compress while preserving structure."
            )
        
        # Add metadata
        original_tokens = count_tokens_estimate(self.parser.get_full_text())
        result = f"""[Hierarchical summary - Original ~{original_tokens} tokens, Compressed to ~{count_tokens_estimate(combined)} tokens]

{combined}"""
        
        self._summary_cache[cache_key] = result
        return result
    
    def get_tools(self) -> List[Dict[str, Any]]:
        """No tools for this strategy (unless read tool ablation enabled)"""
        tools = []
        
        if self.config.include_read_tool:
            tools.append({
                "type": "function",
                "function": {
                    "name": "read_section",
                    "description": "Read a specific section of the document in more detail",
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
            })
        
        return tools
    
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute tool call (only for read_tool ablation)"""
        if tool_name == "read_section" and self.config.include_read_tool:
            section_id = arguments.get('section_id', '0')
            try:
                section = self.parser.get_section(section_id)
                return f"Section: {section.title}\n\n{section.content}"
            except Exception as e:
                return f"Error reading section: {e}"
        
        return f"Unknown tool: {tool_name}"


def create_strategy(
    include_summary: bool = False,
    include_read_tool: bool = False,
    max_tokens: int = 128000,
    compression_method: str = 'truncate',
    summarization_model: str = 'dev-gpt-41-longco-2025-04-14',
    llm_client=None
) -> FullDocumentCompressedStrategy:
    """
    Factory function to create configured strategy.
    
    Args:
        include_summary: Whether to include initial document summary
        include_read_tool: Whether to provide a read tool for sections
        max_tokens: Maximum context tokens available
        compression_method: Method to compress documents that exceed limit
            - 'truncate': Simple truncation (fast, may lose end content)
            - 'section_summary': Fixed-length preview per section
            - 'key_sections': Even token distribution across sections
            - 'llm_summarize': LLM-based semantic summarization
            - 'llm_hierarchical': Hierarchical summarization (best for structured docs)
        summarization_model: Model to use for LLM summarization
        llm_client: Optional pre-configured LLM client
    
    Returns:
        Configured FullDocumentCompressedStrategy instance
    """
    config = StrategyConfig(
        name=FullDocumentCompressedStrategy.STRATEGY_NAME,
        description="Full document in context, compressed if needed",
        include_initial_summary=include_summary,
        include_read_tool=include_read_tool,
        max_context_tokens=max_tokens,
        extra_options={
            'compression_methods': [compression_method],
            'summarization_model': summarization_model
        }
    )
    return FullDocumentCompressedStrategy(config, llm_client=llm_client)


# Convenience functions for specific compression strategies

def create_truncate_strategy(**kwargs) -> FullDocumentCompressedStrategy:
    """Create strategy with simple truncation (fastest)"""
    return create_strategy(compression_method='truncate', **kwargs)


def create_llm_summarize_strategy(**kwargs) -> FullDocumentCompressedStrategy:
    """Create strategy with LLM-based semantic summarization"""
    return create_strategy(compression_method='llm_summarize', **kwargs)


def create_hierarchical_strategy(**kwargs) -> FullDocumentCompressedStrategy:
    """Create strategy with hierarchical LLM summarization (best for structured docs)"""
    return create_strategy(compression_method='llm_hierarchical', **kwargs)
