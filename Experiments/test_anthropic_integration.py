"""
Test Anthropic Models with Tools

Quick integration test to verify Anthropic models work with tools.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from Agents.substrate import LLMClient
from Experiments.anthropic_adapter import (
    is_anthropic_model,
    convert_tools_to_anthropic,
    convert_messages_to_anthropic,
    convert_anthropic_response_to_openai
)

def test_anthropic_with_tools():
    """Test calling an Anthropic model with tools"""
    
    print("=" * 60)
    print("Testing Anthropic Model with Tools")
    print("=" * 60)
    
    # Initialize client
    client = LLMClient()
    
    # Test model
    model = "dev-anthropic-claude-haiku-4-5"  # Using haiku for speed
    
    # OpenAI format tools
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g., San Francisco, CA"
                        }
                    },
                    "required": ["location"]
                }
            }
        }
    ]
    
    # OpenAI format messages
    openai_messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when needed."},
        {"role": "user", "content": "What's the weather in Seattle?"}
    ]
    
    # Convert to Anthropic format
    system_prompt, anthropic_messages = convert_messages_to_anthropic(openai_messages)
    anthropic_tools = convert_tools_to_anthropic(openai_tools)
    
    print(f"\nModel: {model}")
    print(f"System prompt: {system_prompt}")
    print(f"Messages: {anthropic_messages}")
    print(f"Tools: {anthropic_tools}")
    
    # Build Anthropic request
    request = {
        "messages": anthropic_messages,
        "max_tokens": 1024,
        "system": system_prompt,
        "tools": anthropic_tools
    }
    
    print("\n--- Sending request to Anthropic API ---")
    
    try:
        response = client.send_request(
            model_name=model,
            request=request,
            endpoint="chat"
        )
        
        print(f"\nRaw Anthropic response type: {type(response)}")
        print(f"Response keys: {response.keys() if response else 'None'}")
        
        if response and 'error' in response:
            print(f"\n❌ API Error: {response['error']}")
            return False
        
        # Check if response has Anthropic structure
        if response and 'content' in response and isinstance(response.get('content'), list):
            print("\n✓ Got Anthropic-style response!")
            
            # Convert to OpenAI format
            openai_response = convert_anthropic_response_to_openai(response)
            
            print(f"\nConverted to OpenAI format:")
            print(f"  Finish reason: {openai_response['choices'][0]['finish_reason']}")
            
            message = openai_response['choices'][0]['message']
            print(f"  Content: {message.get('content', '(none)')}")
            
            if message.get('tool_calls'):
                print(f"  Tool calls: {len(message['tool_calls'])}")
                for tc in message['tool_calls']:
                    print(f"    - {tc['function']['name']}: {tc['function']['arguments']}")
            
            print("\n✓ Anthropic adapter working correctly!")
            return True
            
        elif response and 'choices' in response:
            # Already in OpenAI format (shouldn't happen but let's check)
            print("\n⚠ Got OpenAI-style response (unexpected but okay)")
            print(f"Response: {response}")
            return True
            
        else:
            print(f"\n❌ Unexpected response format: {response}")
            return False
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_anthropic_without_tools():
    """Test calling an Anthropic model without tools"""
    
    print("\n" + "=" * 60)
    print("Testing Anthropic Model without Tools")
    print("=" * 60)
    
    # Initialize client
    client = LLMClient()
    
    # Test model
    model = "dev-anthropic-claude-haiku-4-5"
    
    # Simple message
    openai_messages = [
        {"role": "system", "content": "You are a helpful assistant. Be brief."},
        {"role": "user", "content": "What is 2+2?"}
    ]
    
    # Convert to Anthropic format
    system_prompt, anthropic_messages = convert_messages_to_anthropic(openai_messages)
    
    # Build Anthropic request
    request = {
        "messages": anthropic_messages,
        "max_tokens": 100,
        "system": system_prompt
    }
    
    print(f"\nModel: {model}")
    print("Sending simple request without tools...")
    
    try:
        response = client.send_request(
            model_name=model,
            request=request,
            endpoint="chat"
        )
        
        if response and 'content' in response:
            # Convert to OpenAI format
            openai_response = convert_anthropic_response_to_openai(response)
            content = openai_response['choices'][0]['message'].get('content', '')
            print(f"Response: {content}")
            print("\n✓ Simple request working!")
            return True
        elif response and 'choices' in response:
            content = response['choices'][0]['message'].get('content', '')
            print(f"Response: {content}")
            return True
        else:
            print(f"❌ Unexpected response: {response}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


if __name__ == "__main__":
    success = True
    success = test_anthropic_without_tools() and success
    success = test_anthropic_with_tools() and success
    
    print("\n" + "=" * 60)
    if success:
        print("All integration tests passed! ✓")
    else:
        print("Some tests failed! ✗")
    print("=" * 60)
