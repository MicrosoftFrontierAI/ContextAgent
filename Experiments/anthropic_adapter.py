"""
Anthropic API Adapter

Handles detection of Anthropic models and provides conversion utilities between 
OpenAI and Anthropic tool/message formats.

NOTE: The Substrate LLM API handles format conversion internally for Anthropic models,
returning OpenAI-compatible responses. This adapter is primarily useful for:
1. Detecting whether a model is Anthropic (for logging, token limits, etc.)
2. Manual conversion when using direct Anthropic API (not Substrate)
3. Future compatibility if Substrate behavior changes
"""

import json
import uuid
from typing import Dict, List, Any, Optional


def is_anthropic_model(model_name: str) -> bool:
    """Check if the model is an Anthropic Claude model"""
    return 'anthropic' in model_name.lower() or 'claude' in model_name.lower()


def convert_tools_to_anthropic(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert OpenAI tool format to Substrate Anthropic tool format.
    
    Note: Substrate's Anthropic API appears to use OpenAI-compatible tool format,
    requiring "type": "function" wrapper.
    
    OpenAI format:
    {
        "type": "function",
        "function": {
            "name": "...",
            "description": "...",
            "parameters": {...}
        }
    }
    
    For Substrate Anthropic, we keep the same format but ensure it's properly structured.
    """
    if not tools:
        return []
    
    anthropic_tools = []
    for tool in tools:
        if tool.get('type') == 'function' and 'function' in tool:
            # Already in correct format
            anthropic_tools.append(tool)
        elif 'name' in tool:
            # Convert to OpenAI function format (which Substrate Anthropic expects)
            anthropic_tool = {
                "type": "function",
                "function": {
                    "name": tool.get('name', ''),
                    "description": tool.get('description', ''),
                    "parameters": tool.get('input_schema', tool.get('parameters', {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }))
                }
            }
            anthropic_tools.append(anthropic_tool)
    
    return anthropic_tools


def convert_messages_to_anthropic(messages: List[Dict[str, Any]]) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """
    Convert OpenAI message format to Anthropic message format.
    
    Returns:
        tuple: (system_prompt, messages)
        
    Key differences:
    - Anthropic separates system prompt from messages
    - Anthropic uses 'user' and 'assistant' roles
    - Tool results are sent as user messages with tool_result content blocks
    - Assistant messages with tool calls use tool_use content blocks
    """
    if not messages:
        return None, []
    
    system_prompt = None
    anthropic_messages = []
    
    # Track pending tool results to batch them
    pending_tool_results = []
    
    for i, msg in enumerate(messages):
        role = msg.get('role', '')
        
        if role == 'system':
            # Extract system prompt (Anthropic handles it separately)
            system_prompt = msg.get('content', '')
            
        elif role == 'user':
            # Flush any pending tool results first as a user message
            if pending_tool_results:
                anthropic_messages.append({
                    "role": "user",
                    "content": pending_tool_results
                })
                pending_tool_results = []
            
            # Regular user message
            content = msg.get('content', '')
            if isinstance(content, str):
                anthropic_messages.append({
                    "role": "user",
                    "content": content
                })
            else:
                # Already structured content
                anthropic_messages.append({
                    "role": "user", 
                    "content": content
                })
                
        elif role == 'assistant':
            # Flush any pending tool results first
            if pending_tool_results:
                anthropic_messages.append({
                    "role": "user",
                    "content": pending_tool_results
                })
                pending_tool_results = []
            
            # Check for tool calls (OpenAI format)
            tool_calls = msg.get('tool_calls', [])
            
            if tool_calls:
                # Convert to Anthropic tool_use format
                content_blocks = []
                
                # Add text content if present
                if msg.get('content'):
                    content_blocks.append({
                        "type": "text",
                        "text": msg['content']
                    })
                
                # Add tool use blocks
                for tc in tool_calls:
                    try:
                        tool_input = json.loads(tc['function']['arguments']) if isinstance(tc['function']['arguments'], str) else tc['function']['arguments']
                    except (json.JSONDecodeError, KeyError):
                        tool_input = {}
                    
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc.get('id', f"toolu_{uuid.uuid4().hex[:24]}"),
                        "name": tc['function']['name'],
                        "input": tool_input
                    })
                
                anthropic_messages.append({
                    "role": "assistant",
                    "content": content_blocks
                })
            else:
                # Regular assistant message
                content = msg.get('content', '')
                if content:
                    anthropic_messages.append({
                        "role": "assistant",
                        "content": content
                    })
                    
        elif role == 'tool':
            # Tool result - collect for batching
            tool_call_id = msg.get('tool_call_id', f"toolu_{uuid.uuid4().hex[:24]}")
            result_content = msg.get('content', '')
            
            pending_tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_call_id,
                "content": result_content
            })
    
    # Flush any remaining tool results
    if pending_tool_results:
        anthropic_messages.append({
            "role": "user",
            "content": pending_tool_results
        })
    
    return system_prompt, anthropic_messages


def convert_anthropic_response_to_openai(response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert Anthropic API response to OpenAI format.
    
    Anthropic response structure:
    {
        "id": "...",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "..."},
            {"type": "tool_use", "id": "...", "name": "...", "input": {...}}
        ],
        "stop_reason": "end_turn" | "tool_use" | "max_tokens",
        "usage": {"input_tokens": ..., "output_tokens": ...}
    }
    
    OpenAI response structure:
    {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "...",
                "tool_calls": [{"id": "...", "function": {"name": "...", "arguments": "..."}}]
            },
            "finish_reason": "stop" | "tool_calls"
        }],
        "usage": {"prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ...}
    }
    """
    content_blocks = response.get('content', [])
    
    text_content = ""
    tool_calls = []
    
    for block in content_blocks:
        if block.get('type') == 'text':
            text_content += block.get('text', '')
        elif block.get('type') == 'tool_use':
            tool_calls.append({
                "id": block.get('id', f"call_{uuid.uuid4().hex[:24]}"),
                "type": "function",
                "function": {
                    "name": block.get('name', ''),
                    "arguments": json.dumps(block.get('input', {}))
                }
            })
    
    # Build OpenAI-compatible message
    message = {
        "role": "assistant",
        "content": text_content if text_content else None
    }
    
    if tool_calls:
        message["tool_calls"] = tool_calls
    
    # Map stop reasons
    stop_reason = response.get('stop_reason', 'end_turn')
    finish_reason_map = {
        'end_turn': 'stop',
        'tool_use': 'tool_calls',
        'max_tokens': 'length',
        'stop_sequence': 'stop'
    }
    finish_reason = finish_reason_map.get(stop_reason, 'stop')
    
    # Build OpenAI-compatible response
    openai_response = {
        "id": response.get('id', f"chatcmpl-{uuid.uuid4().hex[:29]}"),
        "object": "chat.completion",
        "model": response.get('model', ''),
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": response.get('usage', {}).get('input_tokens', 0),
            "completion_tokens": response.get('usage', {}).get('output_tokens', 0),
            "total_tokens": (
                response.get('usage', {}).get('input_tokens', 0) + 
                response.get('usage', {}).get('output_tokens', 0)
            )
        }
    }
    
    return openai_response


def prepare_anthropic_request(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    model: str = "",
    **kwargs
) -> Dict[str, Any]:
    """
    Prepare a complete Anthropic API request from OpenAI-formatted inputs.
    
    Args:
        messages: OpenAI-formatted messages
        tools: OpenAI-formatted tools (optional)
        model: Model name
        **kwargs: Additional parameters (max_tokens, temperature, etc.)
    
    Returns:
        Dict ready to send to Anthropic API
    """
    system_prompt, anthropic_messages = convert_messages_to_anthropic(messages)
    
    request = {
        "model": model,
        "messages": anthropic_messages,
        "max_tokens": kwargs.get('max_tokens', 4096)
    }
    
    if system_prompt:
        request["system"] = system_prompt
    
    if tools:
        request["tools"] = convert_tools_to_anthropic(tools)
    
    # Add optional parameters
    if 'temperature' in kwargs:
        request["temperature"] = kwargs['temperature']
    if 'top_p' in kwargs:
        request["top_p"] = kwargs['top_p']
    if 'stop' in kwargs:
        request["stop_sequences"] = kwargs['stop'] if isinstance(kwargs['stop'], list) else [kwargs['stop']]
    
    return request


class AnthropicAdapter:
    """
    Adapter class that wraps around an LLM client to automatically handle
    Anthropic format conversions.
    """
    
    def __init__(self, llm_client):
        """
        Args:
            llm_client: The underlying LLM client (e.g., LLMClient from substrate)
        """
        self.client = llm_client
    
    def send_request(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Send a request, automatically converting formats for Anthropic models.
        
        Args:
            messages: OpenAI-formatted messages
            model: Model name
            tools: OpenAI-formatted tools (optional)
            **kwargs: Additional parameters
        
        Returns:
            OpenAI-formatted response (converted from Anthropic if needed)
        """
        if is_anthropic_model(model):
            # Prepare Anthropic request
            request = prepare_anthropic_request(messages, tools, model, **kwargs)
            
            # Send to Anthropic endpoint
            response = self.client.send_anthropic_request(request)
            
            # Convert response back to OpenAI format
            return convert_anthropic_response_to_openai(response)
        else:
            # Regular OpenAI-compatible request
            request = {
                "model": model,
                "messages": messages,
                **kwargs
            }
            if tools:
                request["tools"] = tools
            
            return self.client.send_request(request)


# Utility function for direct use in existing code
def adapt_request_for_model(
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Adapt a request for the specified model type.
    
    Returns a request dict appropriate for the model type.
    For OpenAI models, returns OpenAI format.
    For Anthropic models, returns Anthropic format.
    """
    if is_anthropic_model(model):
        return prepare_anthropic_request(messages, tools, model, **kwargs)
    else:
        request = {
            "model": model,
            "messages": messages,
            **kwargs
        }
        if tools:
            request["tools"] = tools
        return request
