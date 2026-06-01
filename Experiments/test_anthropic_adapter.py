"""
Test Anthropic Adapter

Quick test to verify the anthropic adapter works correctly.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from Experiments.anthropic_adapter import (
    is_anthropic_model,
    convert_tools_to_anthropic,
    convert_messages_to_anthropic,
    convert_anthropic_response_to_openai
)

def test_is_anthropic_model():
    """Test model detection"""
    print("Testing model detection...")
    
    # Anthropic models
    assert is_anthropic_model("dev-anthropic-claude-sonnet-4-5") == True
    assert is_anthropic_model("anthropic-claude-opus") == True
    assert is_anthropic_model("claude-haiku") == True
    
    # OpenAI models
    assert is_anthropic_model("dev-gpt-4o-2024-05-13-chat-completions") == False
    assert is_anthropic_model("gpt-4-turbo") == False
    
    print("  ✓ Model detection works correctly")


def test_tool_conversion():
    """Test OpenAI to Anthropic tool format conversion"""
    print("Testing tool format conversion...")
    
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "search_document",
                "description": "Search the document for content",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum results",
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
                "description": "Read a specific section",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "section_id": {
                            "type": "string",
                            "description": "The section ID"
                        }
                    },
                    "required": ["section_id"]
                }
            }
        }
    ]
    
    anthropic_tools = convert_tools_to_anthropic(openai_tools)
    
    # Verify conversion
    assert len(anthropic_tools) == 2
    assert anthropic_tools[0]["name"] == "search_document"
    assert anthropic_tools[0]["description"] == "Search the document for content"
    assert "input_schema" in anthropic_tools[0]
    assert anthropic_tools[0]["input_schema"]["type"] == "object"
    assert "query" in anthropic_tools[0]["input_schema"]["properties"]
    
    print("  ✓ Tool conversion works correctly")
    print(f"  Example converted tool: {anthropic_tools[0]}")


def test_message_conversion():
    """Test OpenAI to Anthropic message format conversion"""
    print("Testing message format conversion...")
    
    openai_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the revenue?"},
        {
            "role": "assistant",
            "content": "Let me search for that.",
            "tool_calls": [
                {
                    "id": "call_123",
                    "function": {
                        "name": "search_document",
                        "arguments": '{"query": "revenue"}'
                    }
                }
            ]
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "content": "Revenue was $1 million"
        }
    ]
    
    system_prompt, anthropic_messages = convert_messages_to_anthropic(openai_messages)
    
    # Verify conversion
    assert system_prompt == "You are a helpful assistant."
    assert len(anthropic_messages) >= 2
    
    # First message should be user
    assert anthropic_messages[0]["role"] == "user"
    
    # Check assistant message with tool use
    assistant_msg = anthropic_messages[1]
    assert assistant_msg["role"] == "assistant"
    assert isinstance(assistant_msg["content"], list)
    
    # Find tool_use block
    tool_use_block = None
    for block in assistant_msg["content"]:
        if block.get("type") == "tool_use":
            tool_use_block = block
            break
    
    assert tool_use_block is not None
    assert tool_use_block["name"] == "search_document"
    assert tool_use_block["input"] == {"query": "revenue"}
    
    # Check tool result message
    tool_result_msg = anthropic_messages[2]
    assert tool_result_msg["role"] == "user"
    assert isinstance(tool_result_msg["content"], list)
    assert tool_result_msg["content"][0]["type"] == "tool_result"
    
    print("  ✓ Message conversion works correctly")
    print(f"  System prompt: {system_prompt}")
    print(f"  Converted {len(openai_messages)} messages to {len(anthropic_messages)} Anthropic messages")


def test_response_conversion():
    """Test Anthropic to OpenAI response format conversion"""
    print("Testing response format conversion...")
    
    # Anthropic response with tool use
    anthropic_response = {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me look that up."},
            {
                "type": "tool_use",
                "id": "toolu_456",
                "name": "search_document",
                "input": {"query": "revenue"}
            }
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 100, "output_tokens": 50}
    }
    
    openai_response = convert_anthropic_response_to_openai(anthropic_response)
    
    # Verify conversion
    assert "choices" in openai_response
    assert len(openai_response["choices"]) == 1
    
    message = openai_response["choices"][0]["message"]
    assert message["role"] == "assistant"
    assert message["content"] == "Let me look that up."
    assert "tool_calls" in message
    assert len(message["tool_calls"]) == 1
    
    tool_call = message["tool_calls"][0]
    assert tool_call["id"] == "toolu_456"
    assert tool_call["function"]["name"] == "search_document"
    
    # Check finish reason mapping
    assert openai_response["choices"][0]["finish_reason"] == "tool_calls"
    
    # Check usage
    assert openai_response["usage"]["prompt_tokens"] == 100
    assert openai_response["usage"]["completion_tokens"] == 50
    
    print("  ✓ Response conversion works correctly")
    print(f"  Converted Anthropic response to OpenAI format")
    
    # Test text-only response
    anthropic_text_response = {
        "id": "msg_789",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "The revenue was $1 million."}
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 200, "output_tokens": 20}
    }
    
    openai_text_response = convert_anthropic_response_to_openai(anthropic_text_response)
    
    assert openai_text_response["choices"][0]["message"]["content"] == "The revenue was $1 million."
    assert "tool_calls" not in openai_text_response["choices"][0]["message"] or \
           len(openai_text_response["choices"][0]["message"].get("tool_calls", [])) == 0
    assert openai_text_response["choices"][0]["finish_reason"] == "stop"
    
    print("  ✓ Text-only response conversion works correctly")


def main():
    print("=" * 60)
    print("Testing Anthropic Adapter")
    print("=" * 60)
    
    try:
        test_is_anthropic_model()
        test_tool_conversion()
        test_message_conversion()
        test_response_conversion()
        
        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
        
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
