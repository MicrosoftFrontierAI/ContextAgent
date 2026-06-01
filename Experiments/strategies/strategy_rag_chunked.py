"""
Strategy 2: Chunked and Embedded with RAG

This strategy:
1. Splits document into chunks
2. Creates embeddings for each chunk
3. On query, retrieves relevant chunks via similarity search
4. Provides retrieved chunks as context

Uses vector similarity to find relevant content.
"""

import os
import sys
import json
from typing import Dict, Any, List, Optional
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Experiments.strategies.base_strategy import BaseContextStrategy, StrategyConfig
from Experiments.document_parser import count_tokens_estimate


class RAGStrategy(BaseContextStrategy):
    """
    Strategy: Chunked document with RAG retrieval
    
    Approach:
    - Split document into overlapping chunks
    - Create embeddings for each chunk
    - On query, embed query and find similar chunks
    - Provide top-k chunks as context
    
    Pros:
    - Scales to very large documents
    - Focuses on relevant content
    - Lower cost per query
    
    Cons:
    - May miss relevant context not in top-k
    - Requires embedding infrastructure
    - Quality depends on chunking strategy
    """
    
    STRATEGY_NAME = "rag_chunked"
    
    def __init__(self, config: StrategyConfig = None):
        if config is None:
            config = StrategyConfig(
                name=self.STRATEGY_NAME,
                description="Document chunked and retrieved via RAG",
                extra_options={
                    'chunk_size': 1000,
                    'chunk_overlap': 200,
                    'top_k': 10,
                    'embedding_model': 'text-embedding-ada-002'
                }
            )
        super().__init__(config)
        
        self._chunks: List[Dict[str, Any]] = []
        self._embeddings: Optional[np.ndarray] = None
        self._current_query: Optional[str] = None
        self._retrieved_chunks: List[Dict[str, Any]] = []
    
    def load_document(self, file_path: str):
        """Load and chunk document"""
        super().load_document(file_path)
        
        chunk_size = self.config.extra_options.get('chunk_size', 1000)
        chunk_overlap = self.config.extra_options.get('chunk_overlap', 200)
        
        self._chunks = self.parser.get_chunks(chunk_size, chunk_overlap)
        
        # Add metadata to chunks
        for i, chunk in enumerate(self._chunks):
            chunk['embedding_id'] = i
    
    def create_embeddings(self, embedding_func=None):
        """Create embeddings for all chunks
        
        Args:
            embedding_func: Function that takes list of texts and returns embeddings
                           If None, uses simple TF-IDF based similarity
        """
        if embedding_func:
            texts = [chunk['text'] for chunk in self._chunks]
            self._embeddings = np.array(embedding_func(texts))
        else:
            # Fallback: Simple keyword-based "embeddings" (bag of words)
            self._create_simple_embeddings()
    
    def _create_simple_embeddings(self):
        """Create simple TF-IDF style embeddings without external dependencies"""
        from collections import Counter
        import math
        
        # Build vocabulary
        all_words = set()
        chunk_word_counts = []
        
        for chunk in self._chunks:
            words = chunk['text'].lower().split()
            word_count = Counter(words)
            chunk_word_counts.append(word_count)
            all_words.update(words)
        
        # Create vocabulary mapping
        vocab = {word: i for i, word in enumerate(sorted(all_words))}
        
        # Calculate IDF
        doc_freq = Counter()
        for word_count in chunk_word_counts:
            for word in word_count:
                doc_freq[word] += 1
        
        num_docs = len(self._chunks)
        idf = {word: math.log(num_docs / (freq + 1)) for word, freq in doc_freq.items()}
        
        # Create TF-IDF vectors
        embeddings = []
        for word_count in chunk_word_counts:
            vec = np.zeros(len(vocab))
            total_words = sum(word_count.values())
            for word, count in word_count.items():
                if word in vocab:
                    tf = count / total_words
                    vec[vocab[word]] = tf * idf.get(word, 0)
            # Normalize
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        
        self._embeddings = np.array(embeddings)
        self._vocab = vocab
        self._idf = idf
    
    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a query string"""
        if hasattr(self, '_vocab'):
            # Use same TF-IDF approach
            from collections import Counter
            words = query.lower().split()
            word_count = Counter(words)
            
            vec = np.zeros(len(self._vocab))
            total_words = len(words)
            for word, count in word_count.items():
                if word in self._vocab:
                    tf = count / total_words
                    vec[self._vocab[word]] = tf * self._idf.get(word, 0)
            
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec
        
        raise ValueError("No embeddings created. Call create_embeddings() first.")
    
    def retrieve_chunks(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """Retrieve most relevant chunks for a query"""
        if self._embeddings is None:
            self.create_embeddings()
        
        if top_k is None:
            top_k = self.config.extra_options.get('top_k', 10)
        
        # Ensure we don't request more chunks than exist
        if not self._chunks:
            self._retrieved_chunks = []
            return self._retrieved_chunks
        
        top_k = min(top_k, len(self._chunks))
        
        query_embedding = self._embed_query(query)
        
        # Cosine similarity
        similarities = np.dot(self._embeddings, query_embedding)
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        self._retrieved_chunks = []
        for idx in top_indices:
            if idx < len(self._chunks):  # Extra safety check
                chunk = self._chunks[idx].copy()
                chunk['similarity_score'] = float(similarities[idx])
                self._retrieved_chunks.append(chunk)
        
        self._current_query = query
        return self._retrieved_chunks
    
    def get_system_prompt(self) -> str:
        # Check if we're in tools mode
        tools_mode = self.config.extra_options.get('tools_mode', False)
        
        if tools_mode:
            prompt = """You are a helpful assistant that answers questions about documents.

You have been provided with relevant excerpts from a document that were retrieved based on semantic similarity. You also have tools to explore the document further.

Available tools:
- search_similar: Find more excerpts similar to a query
- search_keyword: Search for specific keywords/phrases
- get_chunk_context: Get surrounding content for a chunk
- get_document_structure: See the document outline

Guidelines:
- Start with the provided excerpts
- Use tools if you need more context or different information
- Reference which excerpt/chunk contains relevant information
- Be thorough - make multiple tool calls if needed"""
        else:
            prompt = """You are a helpful assistant that answers questions about documents.

You have been provided with relevant excerpts from a document that were retrieved based on your query. Use these excerpts to answer the user's question.

Guidelines:
- Focus on the provided excerpts
- If the excerpts don't contain enough information, say so
- Reference which excerpt/chunk contains relevant information
- Be concise but thorough"""
        
        if self.config.include_initial_summary:
            prompt += "\n\nYou also have a document summary/outline for broader context."
        
        if self.config.include_read_tool and not tools_mode:
            prompt += "\n\nYou can use the read_more_chunks tool to retrieve additional relevant content if needed."
        
        return prompt
    
    def get_initial_context(self) -> str:
        """Get retrieved chunks as context"""
        if not self._retrieved_chunks:
            return "No chunks retrieved. Please call retrieve_chunks() with a query first."
        
        context_parts = [f"=== RETRIEVED DOCUMENT EXCERPTS (Query: {self._current_query}) ===\n"]
        
        for i, chunk in enumerate(self._retrieved_chunks):
            score = chunk.get('similarity_score', 0)
            context_parts.append(f"\n--- Excerpt {i+1} (relevance: {score:.3f}) ---")
            
            # Add location metadata if available
            if 'sheet' in chunk:
                context_parts.append(f"[Sheet: {chunk['sheet']}, Rows: {chunk.get('start_row', '?')}-{chunk.get('end_row', '?')}]")
            elif 'slides' in chunk:
                context_parts.append(f"[Slides: {chunk['slides']}]")
            
            context_parts.append(chunk['text'])
        
        context_parts.append("\n=== END EXCERPTS ===")
        
        return "\n".join(context_parts)
    
    def get_tools(self) -> List[Dict[str, Any]]:
        """Get tools (basic read_more or full tools mode)"""
        tools = []
        tools_mode = self.config.extra_options.get('tools_mode', False)
        
        if tools_mode:
            # Full tools mode - comprehensive tool set
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "search_similar",
                        "description": "Find document excerpts semantically similar to a query using embeddings",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Query to find similar content"
                                },
                                "num_results": {
                                    "type": "integer",
                                    "description": "Number of results (default: 5)",
                                    "default": 5
                                }
                            },
                            "required": ["query"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search_keyword",
                        "description": "Search for exact keyword or phrase matches in the document",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "keyword": {
                                    "type": "string",
                                    "description": "Keyword or phrase to search for"
                                },
                                "max_results": {
                                    "type": "integer",
                                    "description": "Maximum results (default: 10)",
                                    "default": 10
                                }
                            },
                            "required": ["keyword"]
                        }
                    }
                },
                {
                    "type": "function", 
                    "function": {
                        "name": "get_chunk_context",
                        "description": "Get surrounding chunks for context around a specific chunk",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "chunk_id": {
                                    "type": "integer",
                                    "description": "The chunk ID to get context for"
                                },
                                "context_chunks": {
                                    "type": "integer",
                                    "description": "Number of chunks before/after to include (default: 2)",
                                    "default": 2
                                }
                            },
                            "required": ["chunk_id"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_document_structure",
                        "description": "Get the document outline/structure with section titles",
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
                        "name": "read_section",
                        "description": "Read full content of a specific section by ID",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "section_id": {
                                    "type": "string",
                                    "description": "Section ID from document structure"
                                }
                            },
                            "required": ["section_id"]
                        }
                    }
                }
            ]
        elif self.config.include_read_tool:
            # Basic read_more tool only
            tools.append({
                "type": "function",
                "function": {
                    "name": "read_more_chunks",
                    "description": "Retrieve additional document excerpts using a different search query",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query to find relevant excerpts"
                            },
                            "num_results": {
                                "type": "integer",
                                "description": "Number of excerpts to retrieve (default: 5)",
                                "default": 5
                            }
                        },
                        "required": ["query"]
                    }
                }
            })
        
        return tools
    
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute tool call"""
        try:
            # === Semantic search tools ===
            if tool_name == "search_similar":
                query = arguments.get('query', '')
                num_results = arguments.get('num_results', 5)
                chunks = self.retrieve_chunks(query, top_k=num_results)
                
                result_parts = [f"Found {len(chunks)} similar excerpts:\n"]
                for i, chunk in enumerate(chunks):
                    score = chunk.get('similarity_score', 0)
                    result_parts.append(f"\n--- Chunk {chunk.get('chunk_id', i)} (similarity: {score:.3f}) ---")
                    result_parts.append(chunk['text'][:800])
                    if len(chunk['text']) > 800:
                        result_parts.append(f"... [{len(chunk['text'])-800} more chars]")
                return "\n".join(result_parts)
            
            elif tool_name == "read_more_chunks":
                # Legacy tool - same as search_similar
                query = arguments.get('query', '')
                num_results = arguments.get('num_results', 5)
                chunks = self.retrieve_chunks(query, top_k=num_results)
                
                result_parts = [f"Retrieved {len(chunks)} excerpts for query: '{query}'\n"]
                for i, chunk in enumerate(chunks):
                    result_parts.append(f"\n--- Excerpt {i+1} ---")
                    result_parts.append(chunk['text'][:500])
                    if len(chunk['text']) > 500:
                        result_parts.append("...")
                return "\n".join(result_parts)
            
            # === Keyword search ===
            elif tool_name == "search_keyword":
                keyword = arguments.get('keyword', '').lower()
                max_results = arguments.get('max_results', 10)
                
                matches = []
                for chunk in self._chunks:
                    if keyword in chunk['text'].lower():
                        # Find snippet around keyword
                        text_lower = chunk['text'].lower()
                        pos = text_lower.find(keyword)
                        start = max(0, pos - 100)
                        end = min(len(chunk['text']), pos + len(keyword) + 100)
                        snippet = chunk['text'][start:end]
                        
                        matches.append({
                            'chunk_id': chunk.get('chunk_id', chunk.get('embedding_id', '?')),
                            'snippet': f"...{snippet}..."
                        })
                        
                        if len(matches) >= max_results:
                            break
                
                if not matches:
                    return f"No matches found for '{keyword}'"
                
                return json.dumps(matches, indent=2)
            
            # === Context retrieval ===
            elif tool_name == "get_chunk_context":
                chunk_id = arguments.get('chunk_id', 0)
                context_chunks = arguments.get('context_chunks', 2)
                
                start_idx = max(0, chunk_id - context_chunks)
                end_idx = min(len(self._chunks), chunk_id + context_chunks + 1)
                
                result_parts = [f"Chunks {start_idx} to {end_idx-1} (target: {chunk_id}):\n"]
                for i in range(start_idx, end_idx):
                    marker = " <<< TARGET" if i == chunk_id else ""
                    result_parts.append(f"\n--- Chunk {i}{marker} ---")
                    result_parts.append(self._chunks[i]['text'][:600])
                    if len(self._chunks[i]['text']) > 600:
                        result_parts.append("...")
                
                return "\n".join(result_parts)
            
            # === Document structure ===
            elif tool_name == "get_document_structure":
                outline = self.parser.get_outline()
                return json.dumps(outline.to_dict(), indent=2)
            
            elif tool_name == "read_section":
                section_id = arguments.get('section_id', '0')
                section = self.parser.get_section(section_id)
                return f"Section: {section.title}\nType: {section.section_type}\n\n{section.content}"
            
            else:
                return f"Unknown tool: {tool_name}"
                
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"
    
    def prepare_for_query(self, query: str) -> Dict[str, Any]:
        """Prepare context by retrieving relevant chunks"""
        # Retrieve chunks based on query
        self.retrieve_chunks(query)
        
        return super().prepare_for_query(query)


def create_strategy(
    include_summary: bool = False,
    include_read_tool: bool = False,
    max_tokens: int = 128000,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    top_k: int = 10,
    tools_mode: bool = False
) -> RAGStrategy:
    """Factory function to create configured strategy
    
    Args:
        include_summary: Include document summary in context
        include_read_tool: Include basic read_more_chunks tool
        max_tokens: Max context window
        chunk_size: Size of each chunk in characters
        chunk_overlap: Overlap between chunks
        top_k: Number of chunks to retrieve initially
        tools_mode: Enable full tool set (search_similar, search_keyword, 
                   get_chunk_context, get_document_structure, read_section)
    """
    config = StrategyConfig(
        name=RAGStrategy.STRATEGY_NAME,
        description="Document chunked and retrieved via RAG",
        include_initial_summary=include_summary,
        include_read_tool=include_read_tool,
        max_context_tokens=max_tokens,
        extra_options={
            'chunk_size': chunk_size,
            'chunk_overlap': chunk_overlap,
            'top_k': top_k,
            'tools_mode': tools_mode
        }
    )
    return RAGStrategy(config)
