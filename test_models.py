"""
Test script to figure out how different models work with the Substrate API.
"""

import sys
sys.path.insert(0, '.')

from Agents.substrate import LLMClient

# Models to test
MODELS_TO_TEST = [
    "dev-anthropic-claude-opus-4-1",
    "dev-anthropic-claude-sonnet-4-5", 
    "dev-anthropic-claude-haiku-4-5",
    "dev-gpt-41-longco-2025-04-14",
    "dev-gpt-45-preview",
    "dev-gpt-5-chat-jj",
]

def test_model(client, model_name):
    """Test a model with a simple chat request"""
    print(f"\n{'='*60}")
    print(f"Testing: {model_name}")
    print(f"{'='*60}")
    
    # Try chat endpoint
    request = {
        "messages": [
            {"role": "user", "content": "Say hello in one word."}
        ],
        "max_tokens": 50,
        "temperature": 0.0
    }
    
    try:
        print(f"Trying chat endpoint...")
        response = client._send_request(
            model_name=model_name,
            request=request,
            endpoint="chat"
        )
        print(f"✅ Chat endpoint works!")
        if 'choices' in response:
            content = response['choices'][0].get('message', {}).get('content', '')
            print(f"Response: {content[:100]}")
        else:
            print(f"Response: {response}")
        return "chat"
    except Exception as e:
        print(f"❌ Chat endpoint failed: {e}")
    
    return None


def main():
    print("Initializing LLM Client...")
    client = LLMClient(use_dev_capacity=True)
    
    results = {}
    
    for model in MODELS_TO_TEST:
        endpoint = test_model(client, model)
        results[model] = endpoint
    
    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for model, endpoint in results.items():
        status = f"✅ {endpoint}" if endpoint else "❌ Failed"
        print(f"{model}: {status}")


if __name__ == "__main__":
    main()
